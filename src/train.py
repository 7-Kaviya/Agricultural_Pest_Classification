"""
Trains the pest classifier.

Usage:
    python src/train.py

Strategy:
  1. Freeze the pretrained backbone and train only the new classifier head
     for FREEZE_BACKBONE_EPOCHS epochs (fast, stabilizes the new layers).
  2. Unfreeze the whole network and fine-tune end-to-end at a lower
     effective learning rate for the remaining epochs.
  3. Track validation accuracy each epoch, save the best checkpoint, and
     stop early if validation accuracy doesn't improve for
     EARLY_STOPPING_PATIENCE epochs.
"""
import json
import os
import time

import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    BACKBONE,
    BEST_MODEL_PATH,
    DATA_DIR,
    DEVICE,
    EARLY_STOPPING_PATIENCE,
    FREEZE_BACKBONE_EPOCHS,
    LEARNING_RATE,
    MODELS_DIR,
    NUM_EPOCHS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from dataset import build_dataloaders
from model import build_model, set_backbone_trainable

import random
import numpy as np


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, total_correct, total_samples = 0.0, 0, 0
    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


def main():
    set_seed()
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")
    train_loader, val_loader, test_loader, class_names = build_dataloaders(DATA_DIR)

    model, _ = build_model(BACKBONE, num_classes=len(class_names), pretrained=True)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    epochs_without_improvement = 0

    print(f"\nPhase 1: training classifier head only ({FREEZE_BACKBONE_EPOCHS} epochs)")
    set_backbone_trainable(model, BACKBONE, trainable=False)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )

    total_epochs = NUM_EPOCHS
    for epoch in range(1, total_epochs + 1):
        if epoch == FREEZE_BACKBONE_EPOCHS + 1:
            print("\nPhase 2: unfreezing full network for fine-tuning")
            set_backbone_trainable(model, BACKBONE, trainable=True)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LEARNING_RATE / 10, weight_decay=WEIGHT_DECAY,
            )

        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)
        elapsed = time.time() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:2d}/{total_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "backbone": BACKBONE,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                BEST_MODEL_PATH,
            )
            print(f"  -> New best model saved (val_acc={val_acc:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping: no improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                break

    with open(os.path.join(OUTPUTS_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")
    print(f"Best model saved to: {BEST_MODEL_PATH}")
    print("Run `python src/evaluate.py` to evaluate on the held-out test set.")


if __name__ == "__main__":
    main()
