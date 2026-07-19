# 🐛 Agricultural Pest Classifier

An end-to-end deep learning project that classifies images into 12 agricultural pest
categories (ants, bees, beetles, caterpillars, earthworms, earwigs, grasshoppers,
moths, slugs, snails, wasps, weevils), using transfer learning, and ships with a
ready-to-use web demo.

Dataset: [Agricultural Pests Image Dataset](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset) (Kaggle).

## Project structure

```
pest-classifier/
├── requirements.txt
├── app.py                                 # Gradio web demo (inference UI)
├── Pest_Classifier_Colab_Training.ipynb    # One-click Colab GPU training notebook
├── src/
│   ├── config.py           # All hyperparameters & paths in one place
│   ├── download_data.py    # Downloads dataset from Kaggle via kagglehub
│   ├── dataset.py          # Dataset loading, splitting, augmentation
│   ├── model.py            # Transfer-learning model (ResNet50 / EfficientNet-B0)
│   ├── train.py            # Training loop (freeze -> fine-tune, early stopping)
│   ├── evaluate.py         # Test-set metrics + confusion matrix
│   └── inference.py        # Single-image prediction (CLI)
├── models/                 # Saved checkpoints (created after training)
├── data/                   # Dataset goes here (created by download_data.py)
└── outputs/                # Training history, reports, confusion matrix plot
```

## 1. Setup

```bash
cd pest-classifier
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## 2. Get the data

**Option A — automatic (recommended):**

Get a Kaggle API token from https://www.kaggle.com/settings → API → "Create New Token".
This downloads `kaggle.json`. Place it at `~/.kaggle/kaggle.json`, then:

```bash
python src/download_data.py
```

**Option B — manual:** Download the dataset zip directly from the
[Kaggle page](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset),
unzip it, and place the 12 class folders under `data/agricultural-pests-image-dataset/`
so it looks like:

```
data/agricultural-pests-image-dataset/
├── ants/
├── bees/
├── beetles/
...
```

## 3. Train

**Locally with a GPU:**
```bash
python src/train.py
```

**On Google Colab (recommended if your machine has no/weak GPU):**
Zip this whole folder (excluding `data/`, which the notebook downloads fresh) and open
`Pest_Classifier_Colab_Training.ipynb` in Colab. It walks through upload → install →
download data → train → evaluate → download the trained model back to your machine.

Training uses a two-phase transfer-learning strategy (see `src/config.py` to tune):
1. Freeze the pretrained EfficientNet-B0 backbone, train only the new classifier head.
2. Unfreeze the whole network and fine-tune end-to-end at a lower learning rate.

The best checkpoint (by validation accuracy) is saved to `models/best_model.pt`, and
early stopping kicks in if validation accuracy stalls.

To switch backbones, set `BACKBONE = "resnet50"` in `src/config.py`.

## 4. Evaluate

```bash
python src/evaluate.py
```

Outputs a classification report (precision/recall/F1 per class) and a confusion matrix
image, saved to `outputs/`.

## 5. Run inference on one image

```bash
python src/inference.py path/to/some_bug_photo.jpg
```

## 6. Launch the demo app (deployable)

```bash
python app.py
```

Opens a local Gradio web app where you can drag-and-drop or upload a photo and get
the top predicted pest classes with confidence scores. To get a public shareable
link, add `share=True` to `demo.launch()` in `app.py`. For permanent hosting, this
app can be pushed as-is to a [Hugging Face Space](https://huggingface.co/spaces)
(free tier CPU is enough for inference) — just include `requirements.txt`,
`app.py`, `src/`, and `models/`.

## Notes & tips

- **Class imbalance:** the raw Flickr-sourced dataset isn't perfectly balanced across
  the 12 classes. `evaluate.py`'s per-class report will show you if any class is
  underperforming — consider class-weighted loss or extra augmentation if so.
- **Small dataset:** transfer learning (frozen pretrained backbone first) is
  important here since each class only has a few hundred images.
- **GPU memory:** if you hit out-of-memory errors, lower `BATCH_SIZE` in
  `src/config.py`.
- **Reproducibility:** `RANDOM_SEED` in `config.py` controls the train/val/test split
  and initialization so results are repeatable.
