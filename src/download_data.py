"""
Downloads the Agricultural Pests Image Dataset from Kaggle and places it
under the project's data/ directory in the layout expected by dataset.py:

    data/agricultural-pests-image-dataset/
        ants/
        bees/
        beetles/
        ...

Requires a Kaggle account and API credentials. Two ways to authenticate:

1. kagglehub browser login (easiest):
   Just run this script - it will open a browser prompt to log in.

2. kaggle.json API token (for headless/Colab use):
   Place your kaggle.json (from https://www.kaggle.com/settings -> API ->
   Create New Token) at ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME /
   KAGGLE_KEY environment variables) before running this script.
"""
import os
import shutil

import kagglehub

from config import DATA_DIR

DATASET_SLUG = "vencerlanz09/agricultural-pests-image-dataset"


def download() -> str:
    print(f"Downloading dataset '{DATASET_SLUG}' via kagglehub ...")
    cache_path = kagglehub.dataset_download(DATASET_SLUG)
    print(f"Downloaded to cache: {cache_path}")

    os.makedirs(os.path.dirname(DATA_DIR), exist_ok=True)

    if os.path.abspath(cache_path) != os.path.abspath(DATA_DIR):
        if os.path.exists(DATA_DIR):
            print(f"Removing existing directory at {DATA_DIR}")
            shutil.rmtree(DATA_DIR)
        print(f"Copying dataset to {DATA_DIR} ...")
        shutil.copytree(cache_path, DATA_DIR)

    print("Done. Class folders found:")
    for entry in sorted(os.listdir(DATA_DIR)):
        full = os.path.join(DATA_DIR, entry)
        if os.path.isdir(full):
            n = len(
                [f for f in os.listdir(full) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            )
            print(f"  {entry}: {n} images")

    return DATA_DIR


if __name__ == "__main__":
    download()
