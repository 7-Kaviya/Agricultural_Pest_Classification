"""
Gradio web demo for the Agricultural Pest Classifier.

Run locally:
    python app.py
Then open the printed local URL (add share=True below for a public link).
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import gradio as gr
import torch

from config import BEST_MODEL_PATH
from inference import load_model, predict

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError(
        f"No trained model found at {BEST_MODEL_PATH}.\n"
        "Train one first with: python src/train.py"
    )

MODEL, CLASS_NAMES = load_model()


def classify_image(image):
    if image is None:
        return {}
    tmp_dir = tempfile.gettempdir()
    tmp_path = os.path.join(tmp_dir, "_gradio_input.jpg")
    image.save(tmp_path)
    results = predict(tmp_path, model=MODEL, class_names=CLASS_NAMES, top_k=len(CLASS_NAMES))
    return {label: prob for label, prob in results}


demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload a pest photo"),
    outputs=gr.Label(num_top_classes=5, label="Predicted pest"),
    title="🐛 Agricultural Pest Classifier",
    description=(
        "Upload a photo of an agricultural pest to classify it into one of 12 categories: "
        f"{', '.join(CLASS_NAMES)}. "
        "Model: EfficientNet-B0 fine-tuned via transfer learning."
    ),
    examples=None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
