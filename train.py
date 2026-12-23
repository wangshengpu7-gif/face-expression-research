
"""
FaceLab-ER v2.0
Facial Expression Research Model

Research components:
1. FER2013 / FER+ CSV loader
2. ResNet50 backbone
3. SE Attention
4. FER+ soft-label learning
5. Class-balanced soft cross entropy
6. Train / validation / test evaluation
7. Best checkpoint and research reports

Class order:
angry, disgust, fear, happy, sad, surprise, neutral
"""

import os
import json
import random
import argparse
import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral"
]

# FER+ vote columns
FERPLUS_COLUMNS = {
    "neutral": "neutral",
    "happiness": "happy",
    "surprise": "surprise",
    "sadness": "sad",
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear"
}

FER_LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything()

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("artifacts", exist_ok=True)


# --------------------------------------------------
# 2. Dataset loading
# --------------------------------------------------

def find_column(df, name):
    name = name.lower().strip()

    for col in df.columns:
        if str(col).lower().strip() == name:
            return col

    return None


def parse_pixels(value):
    try:
        pixels = np.fromstring(str(value), sep=" ", dtype=np.float32)

        if pixels.size != 48 * 48:
            return None

        image = pixels.reshape(48, 48)
        image = np.clip(image, 0, 255).astype(np.uint8)

        return image

    except Exception:
        return None


def read_dataset(csv_path):

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    pixel_col = find_column(df, "pixels")
    emotion_col = find_column(df, "emotion")

    if pixel_col is None:
        raise ValueError("CSV must contain a pixels column.")

    vote_columns = {}

    for original_name, class_name in FERPLUS_COLUMNS.items():
        col = find_column(df, original_name)

        if col is not None:
            vote_columns[class_name] = col

    images = []
    targets = []
    hard_labels = []

    for _, row in df.iterrows():

        image = parse_pixels(row[pixel_col])

        if image is None:
            continue

        distribution = np.zeros(7, dtype=np.float32)

        # Prefer genuine FER+ human voting distributions
        if len(vote_columns) == 7:

            for class_index, class_name in enumerate(CLASSES):

                col = vote_columns[class_name]

                try:
                    distribution[class_index] = max(
                        0, float(row[col])
                    )
                except (ValueError, TypeError):
                    distribution[class_index] = 0

        # Fallback to the ordinary FER2013 emotion label
        if distribution.sum() <= 0:

            if emotion_col is None:
                continue

            try:
                emotion = int(row[emotion_col])
            except (ValueError, TypeError):
                continue

            if emotion not in FER_LABELS:
                continue

            distribution[emotion] = 1.0

        distribution /= distribution.sum()

        images.append(image)
        targets.append(distribution)
        hard_labels.append(int(np.argmax(distribution)))

    if not images:
        raise ValueError(
            "No valid images found. Check the CSV format."
        )

    print(f"Loaded images: {len(images)}")

    return images, targets, hard_labels


# --------------------------------------------------
# 3. Image preprocessing
# --------------------------------------------------

class ExpressionDataset(Dataset):

    def __init__(self, images, targets, training=False):

        self.images = images
        self.targets = targets

        if training:
            self.transform = transforms.Compose([
                transforms.Resize((96, 96)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((96, 96)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = Image.fromarray(
            self.images[index]
        ).convert("RGB")

        image = self.transform(image)

        target = torch.tensor(
            self.targets[index],
            dtype=torch.float32
        )

        return image, target


# --------------------------------------------------
# 4. SE Attention mechanism
# --------------------------------------------------

class SEAttention(nn.Module):

    def __init__(self, channels, reduction=16):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):

        batch, channels, _, _ = x.size()

        weights = self.pool(x).view(batch, channels)

        weights = self.fc(weights)

        weights = weights.view(
            batch, channels, 1, 1
        )

        return x * weights


# --------------------------------------------------
# 5. ResNet50 + Attention
# --------------------------------------------------

class FaceLabModel(nn.Module):

    def __init__(self, pretrained=False):

        super().__init__()

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        backbone = models.resnet50(
            weights=weights
        )

        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4
        )

        self.attention = SEAttention(2048)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 7)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.attention(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        return self.classifier(x)


# --------------------------------------------------
# 6. Soft-label loss with class balancing
# --------------------------------------------------

class SoftLabelLoss(nn.Module):

    def __init__(self, class_weights):

        super().__init__()

        self.register_buffer(
            "class_weights",
            class_weights
        )

    def forward(self, logits, targets):

        log_probs = F.log_softmax(logits, dim=1)

        weighted_targets = (
            targets * self.class_weights.unsqueeze(0)
        )

        loss = -(
            weighted_targets * log_probs
        ).sum(dim=1)

        normalizer = weighted_targets.sum(dim=1).clamp_min(1e-8)

        return (loss / normalizer).mean()


# --------------------------------------------------
# 7. Evaluation
# --------------------------------------------------

def evaluate(model, loader):

    model.eval()

    predictions = []
    labels = []
    probabilities = []
    target_distributions = []

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(DEVICE)

            logits = model(images)

            probs = torch.softmax(logits, dim=1)

            predictions.extend(
                probs.argmax(dim=1).cpu().numpy()
            )

            labels.extend(
                targets.argmax(dim=1).numpy()
            )

            probabilities.extend(
                probs.cpu().numpy()
            )

            target_distributions.extend(
                targets.numpy()
            )

    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    target_distributions = np.asarray(target_distributions)

    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    uar = recall_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    soft_cross_entropy = -np.mean(
        np.sum(
            target_distributions *
            np.log(np.clip(probabilities, 1e-8, 1.0)),
            axis=1
        )
    )

    brier_score = np.mean(
        np.sum(
            (probabilities - target_distributions) ** 2,
            axis=1
        )
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "uar": float(uar),
        "soft_cross_entropy": float(soft_cross_entropy),
        "brier_score": float(brier_score),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=range(7)
        ).tolist(),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=range(7),
            target_names=CLASSES,
            output_dict=True,
            zero_division=0
        )
    }


# --------------------------------------------------
# 8. Training process
# --------------------------------------------------

def train(args):

    print("=" * 55)
    print("FaceLab-ER v2.0")
    print("Device:", DEVICE)
    print("=" * 55)

    images, targets, labels = read_dataset(args.csv)

    # 70% train / 15% validation / 15% test
    indices = np.arange(len(images))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=42,
        stratify=labels
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=42,
        stratify=np.array(labels)[temp_idx]
    )

    def subset(indexes):

        return (
            [images[i] for i in indexes],
            [targets[i] for i in indexes]
        )

    train_images, train_targets = subset(train_idx)
    val_images, val_targets = subset(val_idx)
    test_images, test_targets = subset(test_idx)

    train_dataset = ExpressionDataset(
        train_images, train_targets, True
    )

    val_dataset = ExpressionDataset(
        val_images, val_targets, False
    )

    test_dataset = ExpressionDataset(
        test_images, test_targets, False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Calculate class frequencies from training labels only
    train_distribution = np.sum(
        np.asarray(train_targets),
        axis=0
    )

    class_weights = 1.0 / np.maximum(
        train_distribution, 1.0
    ) ** 0.5

    class_weights = class_weights / class_weights.mean()

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE
    )

    model = FaceLabModel(
        pretrained=args.pretrained
    ).to(DEVICE)

    criterion = SoftLabelLoss(class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_f1 = -1.0
    patience = 0

    history = []

    for epoch in range(args.epochs):

        model.train()

        running_loss = 0.0

        for batch_images, batch_targets in train_loader:

            batch_images = batch_images.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_images)

            loss = criterion(
                logits,
                batch_targets
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(
            len(train_loader), 1
        )

        val_metrics = evaluate(model, val_loader)

        scheduler.step(val_metrics["macro_f1"])

        record = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "validation": val_metrics
        }

        history.append(record)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:

            best_f1 = val_metrics["macro_f1"]

            patience = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "architecture": "ResNet50_SEAttention",
                    "best_validation_macro_f1": best_f1,
                    "image_size": 96
                },
                "artifacts/best_model.pth"
            )

        else:

            patience += 1

        if patience >= args.early_stopping:
            print("Early stopping.")
            break

    # Load the best validation checkpoint for final testing
    checkpoint = torch.load(
        "artifacts/best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_metrics = evaluate(model, test_loader)

    results = {
        "model": "FaceLab-ER v2.0",
        "architecture": "ResNet50 + SE Attention",
        "label_learning": "FER+ soft-label distribution",
        "classes": CLASSES,
        "samples": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx)
        },
        "best_validation_macro_f1": best_f1,
        "test_metrics": test_metrics,
        "training_history": history
    }

    with open(
        "artifacts/research_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nFINAL TEST RESULTS")
    print(json.dumps(
        test_metrics,
        ensure_ascii=False,
        indent=2
    ))

    print("\nTraining completed.")
    print("Model: artifacts/best_model.pth")
    print("Results: artifacts/research_results.json")


# --------------------------------------------------
# 9. Main
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=str,
        default="data/fer2013new.csv"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001
    )

    parser.add_argument(
        "--pretrained",
        action="store_true"
    )

    parser.add_argument(
        "--early-stopping",
        type=int,
        default=5
    )

    args = parser.parse_args()

    train(args)
