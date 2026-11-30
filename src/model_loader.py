
"""
ActionVision AI
Pretrained VideoMAE Model Loader

Responsibilities:
- Download pretrained VideoMAE weights.
- Load the matching video frame processor.
- Automatically select CPU or CUDA.
- Prepare the model for inference.
"""

import torch

from transformers import (
    VideoMAEForVideoClassification,
    VideoMAEImageProcessor,
)

from config import (
    MODEL_NAME,
    DEVICE,
    NUM_FRAMES,
    IMAGE_SIZE,
)


# ==========================================
# MODEL LOADING
# ==========================================

def load_pretrained_model(
    model_name=MODEL_NAME,
    device=DEVICE,
):
    """
    Download and load the pretrained VideoMAE model.

    Parameters
    ----------
    model_name : str
        Hugging Face model repository ID.

    device : torch.device
        CPU or CUDA device.

    Returns
    -------
    model : VideoMAEForVideoClassification
        Loaded pretrained model.

    processor : VideoMAEImageProcessor
        Matching frame preprocessing component.
    """

    print("\n" + "=" * 55)
    print("          ACTIONVISION AI - MODEL LOADER")
    print("=" * 55)

    print(f"\n[INFO] Model repository: {model_name}")
    print(f"[INFO] Selected device: {device}")

    try:
        # ----------------------------------
        # LOAD IMAGE PROCESSOR
        # ----------------------------------

        print("\n[1/3] Loading VideoMAE image processor...")

        processor = VideoMAEImageProcessor.from_pretrained(
            model_name
        )

        print("[SUCCESS] Image processor loaded.")

        # ----------------------------------
        # LOAD PRETRAINED MODEL
        # ----------------------------------

        print("\n[2/3] Loading pretrained VideoMAE model...")
        print("[INFO] First execution may download model weights.")

        model = VideoMAEForVideoClassification.from_pretrained(
            model_name
        )

        # ----------------------------------
        # MOVE MODEL TO DEVICE
        # ----------------------------------

        print("\n[3/3] Preparing model for inference...")

        model = model.to(device)

        # Disable training-specific behaviour
        model.eval()

        print("[SUCCESS] Model loaded successfully.")

        # ----------------------------------
        # MODEL INFORMATION
        # ----------------------------------

        model_info = {
            "model_name": model_name,
            "architecture": "VideoMAE",
            "num_classes": model.config.num_labels,
            "num_frames": model.config.num_frames,
            "image_size": IMAGE_SIZE,
            "device": str(device),
            "parameters": sum(
                parameter.numel()
                for parameter in model.parameters()
            ),
        }

        print("\n" + "-" * 55)
        print("MODEL INFORMATION")
        print("-" * 55)

        for key, value in model_info.items():
            if key == "parameters":
                value = f"{value:,}"

            print(f"{key.replace('_', ' ').title():20}: {value}")

        print("=" * 55)
        print("ACTIONVISION AI MODEL READY")
        print("=" * 55 + "\n")

        return model, processor

    except Exception as error:
        raise RuntimeError(
            f"Unable to load pretrained model '{model_name}'. "
            f"Check your internet connection, model availability, "
            f"and installed dependencies. Original error: {error}"
        ) from error


# ==========================================
# MODEL INFORMATION
# ==========================================

def get_model_info(model):
    """
    Return useful information about a loaded model.
    """

    return {
        "name": MODEL_NAME,
        "architecture": model.__class__.__name__,
        "num_classes": model.config.num_labels,
        "num_frames": model.config.num_frames,
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "device": str(next(model.parameters()).device),
    }


# ==========================================
# STANDALONE TEST
# ==========================================

if __name__ == "__main__":

    loaded_model, loaded_processor = load_pretrained_model()

    print("Model verification:")
    print("Model type:", type(loaded_model).__name__)
    print("Processor type:", type(loaded_processor).__name__)
    print("Model training mode:", loaded_model.training)

    assert loaded_model.training is False
    assert loaded_model.config.num_labels == 400
    assert loaded_model.config.num_frames == NUM_FRAMES

    print("\nAll model loader checks passed!")
