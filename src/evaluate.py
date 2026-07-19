"""
Evaluates the best saved checkpoint on the held-out test set.
Produces: accuracy, classification report, and a confusion matrix plot.

Usage:
    python src/evaluate.py
"""
import os

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from config import BEST_MODEL_PATH, DATA_DIR, DEVICE, OUTPUTS_DIR
from dataset import build_dataloaders
from model import build_model


def main():
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"No checkpoint found at {BEST_MODEL_PATH}. Run `python src/train.py` first."
        )

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    backbone = checkpoint["backbone"]

    model, _ = build_model(backbone, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    _, _, test_loader, _ = build_dataloaders(DATA_DIR)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print(f"\nCheckpoint from epoch {checkpoint['epoch']} (val_acc={checkpoint['val_acc']:.4f})")
    print("\nClassification report on held-out test set:")
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=3)
    print(report)

    with open(os.path.join(OUTPUTS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Agricultural Pest Classifier")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"\nConfusion matrix saved to: {cm_path}")
    print(f"Classification report saved to: {os.path.join(OUTPUTS_DIR, 'classification_report.txt')}")


if __name__ == "__main__":
    main()
