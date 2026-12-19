"""Optional PyTorch ResNet-18 training script for PoultryDetect.

Note:
    The production Flask web app (app.py) serves the pre-trained TensorFlow/Keras
    MobileNetV2 model stored in ``poultry_disease_model.h5`` (224x224 RGB scaled
    to [0, 1]). This script preserves the repository's original PyTorch ResNet-18
    experimentation pipeline for retraining or benchmarking on ImageFolder data
    organized under ``data/train``, ``data/val``, and ``data/test``.
"""

import csv
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18


def main() -> None:
    train_data_path = Path("data/train")
    val_data_path = Path("data/val")
    test_data_path = Path("data/test")

    missing = [str(p) for p in (train_data_path, val_data_path, test_data_path) if not p.exists()]
    if missing:
        print(
            "Dataset directories not found: " + ", ".join(missing) + "\n"
            "Expected ImageFolder layout:\n"
            "  data/train/<class_name>/*.jpg\n"
            "  data/val/<class_name>/*.jpg\n"
            "  data/test/<class_name>/*.jpg"
        )
        sys.exit(1)

    # Data Preparation
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    num_workers = int(os.environ.get("NUM_WORKERS", "2"))
    pin_memory = torch.cuda.is_available()
    batch_size = int(os.environ.get("BATCH_SIZE", "32"))
    num_epochs = int(os.environ.get("EPOCHS", "40"))

    train_dataset = datasets.ImageFolder(train_data_path, transform=data_transforms)
    val_dataset = datasets.ImageFolder(val_data_path, transform=data_transforms)
    test_dataset = datasets.ImageFolder(test_data_path, transform=data_transforms)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    class_labels = train_dataset.classes
    num_classes = len(class_labels)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {torch.cuda.get_device_name()}" if torch.cuda.is_available() else "Training on CPU")
    print(f"Classes ({num_classes}): {class_labels}")

    # Model
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(device)

    # Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3)

    # Training
    output_dir = Path("resnet18")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_file = output_dir / "training_log.csv"
    best_model_path = output_dir / "best.pt"
    best_val_loss = float("inf")

    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Val Loss", "Train Acc", "Val Acc", "LR", "Time (s)"])

    for epoch in range(num_epochs):
        model.train()
        train_loss, correct_train, total_train = 0.0, 0, 0
        start = time.time()

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        train_acc = 100.0 * correct_train / max(total_train, 1)

        # Validation
        model.eval()
        val_loss, correct_val, total_val = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        val_acc = 100.0 * correct_val / max(total_val, 1)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)

        elapsed = time.time() - start
        with csv_file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                train_loss / max(len(train_loader), 1),
                val_loss / max(len(val_loader), 1),
                train_acc,
                val_acc,
                current_lr,
                elapsed,
            ])

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.6f} | Time: {elapsed:.2f}s"
        )

    # Testing
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    model.eval()
    correct_test, total_test, test_loss = 0, 0, 0.0
    true_labels, pred_labels = [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct_test += (preds == labels).sum().item()
            total_test += labels.size(0)
            true_labels.extend(labels.cpu().numpy())
            pred_labels.extend(preds.cpu().numpy())

    test_acc = 100.0 * correct_test / max(total_test, 1)
    print(f"Test Accuracy: {test_acc:.2f}%, Loss: {test_loss / max(len(test_loader), 1):.4f}")

    # Confusion Matrix
    conf_matrix = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()
    print(classification_report(true_labels, pred_labels, target_names=class_labels))


if __name__ == "__main__":
    main()
