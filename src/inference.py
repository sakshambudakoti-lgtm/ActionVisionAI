
"""
ActionVision AI
Video Action Recognition - Inference Engine

Responsibilities:
- Load the pretrained VideoMAE model.
- Process extracted video frames.
- Generate action classification predictions.
- Calculate prediction probabilities.
- Return the top-K predicted actions.
"""

import time
import torch

from pathlib import Path

from config import (
    DEVICE,
    TOP_K,
    ROUND_DIGITS,
)

from src.model_loader import load_pretrained_model
from src.video_processor import process_video


# ==========================================
# MODEL INFERENCE
# ==========================================

def predict_frames(
    frames,
    model,
    processor,
    top_k=TOP_K,
):
    """
    Predict human actions from extracted RGB frames.

    Parameters
    ----------
    frames : list
        List of RGB NumPy frames.

    model : VideoMAEForVideoClassification
        Loaded pretrained VideoMAE model.

    processor : VideoMAEImageProcessor
        Matching Hugging Face processor.

    top_k : int
        Number of top predictions to return.

    Returns
    -------
    dict
        Prediction results and inference time.
    """

    if not frames:
        raise ValueError("No frames supplied for prediction.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if model.training:
        model.eval()

    device = next(model.parameters()).device

    expected_frames = model.config.num_frames

    if len(frames) != expected_frames:
        raise ValueError(
            f"Model expects {expected_frames} frames, "
            f"but received {len(frames)}."
        )

    # ----------------------------------
    # PREPROCESS VIDEO FRAMES
    # ----------------------------------

    print("\n[INFO] Preparing video frames for VideoMAE...")

    inputs = processor(
        frames,
        return_tensors="pt",
    )

    # Move tensors to the model's device.
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # ----------------------------------
    # MODEL INFERENCE
    # ----------------------------------

    print("[INFO] Running pretrained VideoMAE inference...")

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    inference_time = time.perf_counter() - start_time

    # ----------------------------------
    # CALCULATE CLASS PROBABILITIES
    # ----------------------------------

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1,
    )[0]

    # Select top-K predictions.
    k = min(top_k, probabilities.shape[-1])

    scores, indices = torch.topk(
        probabilities,
        k=k,
    )

    id2label = model.config.id2label

    predictions = []

    for score, index in zip(scores, indices):

        class_id = index.item()

        label = id2label.get(
            class_id,
            id2label.get(str(class_id), f"Class {class_id}"),
        )

        confidence = score.item() * 100

        predictions.append({
            "class_id": class_id,
            "label": label,
            "confidence": round(
                confidence,
                ROUND_DIGITS,
            ),
            "probability": round(
                score.item(),
                6,
            ),
        })

    # ----------------------------------
    # RETURN RESULTS
    # ----------------------------------

    result = {
        "predicted_action": predictions[0]["label"],
        "confidence": predictions[0]["confidence"],
        "predictions": predictions,
        "inference_time": round(inference_time, 4),
        "device": str(device),
    }

    return result


# ==========================================
# COMPLETE VIDEO PREDICTION
# ==========================================

def predict_video(
    video_path,
    model,
    processor,
    top_k=TOP_K,
):
    """
    Process an uploaded video and predict its action.

    Parameters
    ----------
    video_path : str or Path
        Path to the input video.

    model : pretrained model
        Loaded VideoMAE model.

    processor : image processor
        Matching VideoMAE processor.

    top_k : int
        Number of predictions to return.

    Returns
    -------
    dict
        Complete video analysis results.
    """

    print("\n" + "=" * 55)
    print("          ACTIONVISION AI - VIDEO ANALYSIS")
    print("=" * 55)

    # ----------------------------------
    # VIDEO PREPROCESSING
    # ----------------------------------

    processed = process_video(video_path)

    frames = processed["frames"]

    video_info = processed["video_info"]

    # ----------------------------------
    # ACTION RECOGNITION
    # ----------------------------------

    prediction_result = predict_frames(
        frames=frames,
        model=model,
        processor=processor,
        top_k=top_k,
    )

    # ----------------------------------
    # FINAL RESULT
    # ----------------------------------

    result = {
        "video_info": video_info,
        "predicted_action": prediction_result[
            "predicted_action"
        ],
        "confidence": prediction_result["confidence"],
        "predictions": prediction_result["predictions"],
        "inference_time": prediction_result["inference_time"],
        "device": prediction_result["device"],
    }

    return result


# ==========================================
# RESULT DISPLAY
# ==========================================

def display_results(result):
    """
    Print video classification results.
    """

    print("\n" + "=" * 55)
    print("             ACTION RECOGNITION RESULTS")
    print("=" * 55)

    print("\nVIDEO INFORMATION")

    for key, value in result["video_info"].items():
        print(f"{key.replace('_', ' ').title():20}: {value}")

    print("\nPREDICTED ACTION")
    print("-" * 55)

    print(f"Action      : {result['predicted_action']}")
    print(f"Confidence  : {result['confidence']}%")

    print("\nTOP PREDICTIONS")
    print("-" * 55)

    for rank, prediction in enumerate(
        result["predictions"],
        start=1,
    ):
        print(
            f"{rank}. {prediction['label']:<30} "
            f"{prediction['confidence']}%"
        )

    print("\nPERFORMANCE")
    print("-" * 55)

    print(f"Inference Time : {result['inference_time']} seconds")
    print(f"Device         : {result['device']}")

    print("\n" + "=" * 55)
    print("VIDEO ANALYSIS COMPLETED")
    print("=" * 55)


# ==========================================
# STANDALONE EXECUTION
# ==========================================

if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:

        print(
            "Usage: python -m src.inference <video_path>"
        )

        sys.exit(1)

    video_path = Path(sys.argv[1])

    try:

        # Load pretrained model.
        model, processor = load_pretrained_model()

        # Predict action.
        result = predict_video(
            video_path=video_path,
            model=model,
            processor=processor,
            top_k=TOP_K,
        )

        # Display predictions.
        display_results(result)

    except Exception as error:

        print(f"\n[ERROR] Prediction failed: {error}")

        sys.exit(1)
