"""
Run inference on a single image with the trained model.

Usage:
    python src/inference.py path/to/image.jpg
"""
import sys

import torch
from PIL import Image

from config import BEST_MODEL_PATH, DEVICE
from dataset import get_eval_transforms
from model import build_model


def load_model():
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    backbone = checkpoint["backbone"]

    model, _ = build_model(backbone, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, class_names


def predict(image_path: str, model=None, class_names=None, top_k: int = 3):
    if model is None or class_names is None:
        model, class_names = load_model()

    transform = get_eval_transforms()
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    top_probs, top_idxs = torch.topk(probs, k=min(top_k, len(class_names)))
    results = [
        (class_names[idx], prob.item())
        for idx, prob in zip(top_idxs.cpu().numpy(), top_probs.cpu().numpy())
    ]
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/inference.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    results = predict(image_path)

    print(f"\nPredictions for '{image_path}':")
    for label, prob in results:
        print(f"  {label:15s} {prob * 100:5.1f}%")
