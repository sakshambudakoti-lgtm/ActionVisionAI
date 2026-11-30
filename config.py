
"""
ActionVision AI
Central Configuration
"""

from pathlib import Path
import torch


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

ASSETS_DIR = BASE_DIR / "assets"
APP_DIR = BASE_DIR / "app"
SRC_DIR = BASE_DIR / "src"

OUTPUT_DIR = BASE_DIR / "outputs"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
HISTORY_DIR = OUTPUT_DIR / "history"

TEST_DIR = BASE_DIR / "tests"


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"

MODEL_TYPE = "VideoMAE"

MODEL_PROVIDER = "Hugging Face"

NUM_CLASSES = 400

# Number of frames expected by the pretrained model
NUM_FRAMES = 16

# Input image resolution
IMAGE_SIZE = 224


# ==========================================
# HARDWARE CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_MIXED_PRECISION = DEVICE.type == "cuda"

# Reduce batch size to 1 for single-video inference
BATCH_SIZE = 1


# ==========================================
# VIDEO CONFIGURATION
# ==========================================

SUPPORTED_FORMATS = [
    "mp4",
    "avi",
    "mov",
    "mkv",
]

MAX_VIDEO_SIZE_MB = 200

MAX_VIDEO_DURATION_SECONDS = 600

TARGET_FPS = 2


# ==========================================
# PREDICTION CONFIGURATION
# ==========================================

TOP_K = 5

CONFIDENCE_THRESHOLD = 0.0

ROUND_DIGITS = 2


# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

APP_TITLE = "ActionVision AI"

APP_ICON = "🎬"

LAYOUT = "wide"

SIDEBAR_STATE = "expanded"


# ==========================================
# DIRECTORY INITIALIZATION
# ==========================================

DIRECTORIES = [
    ASSETS_DIR,
    APP_DIR,
    SRC_DIR,
    OUTPUT_DIR,
    PREDICTIONS_DIR,
    HISTORY_DIR,
    TEST_DIR,
]


def create_directories():
    """Create project directories if they do not exist."""

    for directory in DIRECTORIES:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ==========================================
# CONFIGURATION SUMMARY
# ==========================================

def show_config():
    """Display the current project configuration."""

    print("=" * 50)
    print("       ACTIONVISION AI CONFIGURATION")
    print("=" * 50)

    print(f"Model       : {MODEL_NAME}")
    print(f"Model Type  : {MODEL_TYPE}")
    print(f"Classes     : {NUM_CLASSES}")
    print(f"Frames      : {NUM_FRAMES}")
    print(f"Image Size  : {IMAGE_SIZE}")
    print(f"Device      : {DEVICE}")
    print(f"Top-K       : {TOP_K}")

    print("=" * 50)


if __name__ == "__main__":
    create_directories()
    show_config()

    print("\nDirectories initialized successfully!")
