
"""
FaceLab-ER v1.0
自主训练的七类面部表情识别基准模型
支持 FER+ 多人标注软标签学习

数据文件：
data/fer2013.csv
data/fer2013new.csv
"""

import os
import re
import csv
import json
import random
import argparse
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

CLASSES = [
    "neutral", "happiness", "surprise",
    "sadness", "anger", "disgust", "fear"
]

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_data(data_dir):
    image_file = os.path.join(data_dir, "fer2013.csv")
    label_file = os.path.join(data_dir, "fer2013new.csv")

    if not os.path.exists(image_file) or not os.path.exists(label_file):
        raise FileNotFoundError(
            "请在 data 文件夹中放入 fer2013.csv 和 fer2013new.csv"
        )

    images = pd.read_csv(image_file)
    labels = pd.read_csv(label_file)

    labels.columns = [str(c).strip() for c in labels.columns]
    images.columns = [str(c).strip() for c in images.columns]

    required = ["pixels", "Usage"]
    if not all(c in images.columns for c in required):
        raise ValueError("fer2013.csv 缺少 pixels 或 Usage 列")

    label_columns = {c.lower(): c for c in labels.columns}
    if "image name" not in label_columns:
        raise ValueError("fer2013new.csv 缺少 Image name 列")

    missing = [c for c in CLASSES if c not in label_columns]
    if missing:
        raise ValueError(f"标签文件缺少类别：{missing}")

    # 通过文件名中的编号对应 FER2013 原始图片
    image_col = label_columns["image name"]
    indices = labels[image_col].astype(str).str.extract(r"(\d+)")[0]

    if indices.notna().all():
        labels["_index"] = indices.astype(int)
        images["_index"] = np.arange(len(images))
        merged = labels.merge(
            images[["_index", "pixels", "Usage"]],
            on="_index",
            how="inner",
            suffixes=("_label", "_image")
        )
    elif len(labels) == len(images):
        labels = labels.copy()
        labels["pixels"] = images["pixels"].values
        labels["Usage_image"] = images["Usage"].values
        merged = labels
    else:
        raise ValueError("无法匹配图片与 FER+ 标签，请检查文件格式")

    usage_col = (
        "Usage_label" if "Usage_label" in merged.columns
        else "Usage"
    )

    if usage_col not in merged.columns:
        usage_col = "Usage_image"

    samples = []

    for _, row in merged.iterrows():
        try:
            pixels = np.fromstring(str(row["pixels"]), sep=" ")
            if len(pixels) != 48 * 48:
                continue

            target = np.array(
                [float(row[label_columns[c]]) for c in CLASSES],
                dtype=np.float32
            )

            # 去除非七类情绪的投票，只保留有效投票
            target = np.maximum(target, 0)
            total = target.sum()

            if total <= 0:
                continue

            target /= total

            samples.append({
                "image": pixels.reshape(48, 48).astype(np.uint8),
                "target": target,
                "usage": str(row[usage_col]).strip().lower()
            })

        except (ValueError, TypeError, KeyError):
            continue

    if not samples:
        raise ValueError("没有读取到有效图片，请检查数据格式")

    print(f"有效样本数：{len(samples)}")
    return samples


class FERDataset(Dataset):
    def __init__(self, samples, training=False):
        self.samples = samples

        if training:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(8),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        image = Image.fromarray(item["image"], mode="L")
        image = self.transform(image)
        target = torch.tensor(item["target"], dtype=torch.float32)
        return image, target


class FaceLabCNN(nn.Module):
    """自行定义的 CNN 基准网络"""

    def __init__(self, num_classes=7):
        super().__init__()

        def block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            )

        self.features = nn.Sequential(
            block(1, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def soft_cross_entropy(logits, targets):
    log_probs = torch.log_softmax(logits, dim=1)
    return -(targets * log_probs).sum(dim=1).mean()


def evaluate(model, loader, device):
    model.eval()
    predictions = []
    targets = []
    losses = []

    with torch.no_grad():
        for images, soft_targets in loader:
            images = images.to(device)
            soft_targets = soft_targets.to(device)

            logits = model(images)
            losses.append(
                soft_cross_entropy(logits, soft_targets).item()
            )

            predictions.extend(logits.argmax(1).cpu().numpy())
            targets.extend(soft_targets.argmax(1).cpu().numpy())

    accuracy = accuracy_score(targets, predictions)
    macro_f1 = f1_score(
        targets, predictions,
        average="macro", zero_division=0
    )

    return (
        float(np.mean(losses)),
        accuracy,
        macro_f1,
        np.array(targets),
        np.array(predictions)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs("outputs", exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("运行设备：", device)

    samples = load_data(args.data)

    train_samples = [
        x for x in samples
        if x["usage"] == "training"
    ]
    val_samples = [
        x for x in samples
        if x["usage"] == "publictest"
    ]
    test_samples = [
        x for x in samples
        if x["usage"] == "privatetest"
    ]

    if not train_samples or not val_samples:
        raise ValueError(
            "未找到 Training 或 PublicTest 数据，"
            "请检查 FER+ Usage 列"
        )

    print("训练集：", len(train_samples))
    print("验证集：", len(val_samples))
    print("保留测试集：", len(test_samples))

    train_loader = DataLoader(
        FERDataset(train_samples, True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        FERDataset(val_samples),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model = FaceLabCNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_f1 = -1
    history = []

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []

        for images, soft_targets in train_loader:
            images = images.to(device)
            soft_targets = soft_targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = soft_cross_entropy(logits, soft_targets)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        train_loss = float(np.mean(epoch_losses))

        val_loss, val_acc, val_f1, _, _ = evaluate(
            model, val_loader, device
        )

        scheduler.step(val_loss)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Accuracy: {val_acc:.4f} | "
            f"Macro-F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "epoch": epoch + 1,
                "val_macro_f1": val_f1,
                "seed": args.seed
            }, "outputs/best_model.pt")

    pd.DataFrame(history).to_csv(
        "outputs/training_history.csv", index=False
    )

    # 仅在训练完成后，对保留测试集进行一次最终评估
    if test_samples:
        test_loader = DataLoader(
            FERDataset(test_samples),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0
        )

        checkpoint = torch.load(
            "outputs/best_model.pt",
            map_location=device,
            weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
            model, test_loader, device
        )

        print("\n最终保留测试集结果：")
        print("Test Loss:", test_loss)
        print("Test Accuracy:", test_acc)
        print("Test Macro-F1:", test_f1)

        report = classification_report(
            y_true, y_pred,
            labels=list(range(7)),
            target_names=CLASSES,
            output_dict=True,
            zero_division=0
        )

        with open(
            "outputs/test_report.json", "w",
            encoding="utf-8"
        ) as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        pd.DataFrame(
            confusion_matrix(y_true, y_pred, labels=list(range(7))),
            index=CLASSES,
            columns=CLASSES
        ).to_csv("outputs/confusion_matrix.csv")

    print("\n训练完成。结果保存在 outputs 文件夹。")


if __name__ == "__main__":
    main()
