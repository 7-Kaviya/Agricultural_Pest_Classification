"""
Central configuration for the Agricultural Pest Classifier project.
Edit values here rather than hardcoding them elsewhere.
"""
import os
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "agricultural-pests-image-dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pt")
CLASS_NAMES_PATH = os.path.join(MODELS_DIR, "class_names.json")

# ---------------------------------------------------------------------------
# Classes (12 pest types in the dataset)
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "ants",
    "bees",
    "beetles",
    "caterpillars",
    "earthworms",
    "earwigs",
    "grasshoppers",
    "moths",
    "slugs",
    "snails",
    "wasps",
    "weevils",
]
NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224          # standard input size for ImageNet-pretrained backbones
BATCH_SIZE = 16
NUM_EPOCHS = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.15           # fraction of data held out for validation
TEST_SPLIT = 0.15          # fraction of data held out for testing
RANDOM_SEED = 42
EARLY_STOPPING_PATIENCE = 5
NUM_WORKERS = 4 if os.name != "nt" else 0  # DataLoader workers (0 on Windows to avoid issues)

# Backbone architecture: "resnet50" or "efficientnet_b0"
BACKBONE = "efficientnet_b0"
FREEZE_BACKBONE_EPOCHS = 3  # train only the classifier head for this many epochs first

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization stats (required when using pretrained backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
