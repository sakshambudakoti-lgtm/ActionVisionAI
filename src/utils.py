
"""
ActionVision AI
Utility Functions

Reusable helpers for video processing,
prediction handling and Streamlit interface.
"""

import re
import tempfile

from pathlib import Path

from config import (
    MAX_VIDEO_SIZE_MB,
    SUPPORTED_FORMATS,
)


# ==========================================
# FILE VALIDATION
# ==========================================

def validate_uploaded_file(uploaded_file):
    """
    Validate an uploaded video file.

    Parameters
    ----------
    uploaded_file : Streamlit UploadedFile

    Returns
    -------
    bool
    """

    if uploaded_file is None:
        raise ValueError("No video file uploaded.")

    extension = Path(uploaded_file.name).suffix.lower().lstrip(".")

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported video format: {extension}"
        )

    size_mb = uploaded_file.size / (1024 * 1024)

    if size_mb > MAX_VIDEO_SIZE_MB:
        raise ValueError(
            f"Maximum allowed video size is "
            f"{MAX_VIDEO_SIZE_MB} MB."
        )

    return True


# ==========================================
# TEMPORARY VIDEO STORAGE
# ==========================================

def save_uploaded_video(uploaded_file):
    """
    Save an uploaded video into a temporary file.

    Returns
    -------
    str
        Temporary video file path.
    """

    validate_uploaded_file(uploaded_file)

    extension = Path(uploaded_file.name).suffix.lower()

    temporary_file = tempfile.NamedTemporaryFile(
        suffix=extension,
        prefix="actionvision_",
        delete=False,
    )

    try:
        temporary_file.write(uploaded_file.getvalue())
        temporary_file.flush()
        return temporary_file.name

    finally:
        temporary_file.close()


# ==========================================
# TEMPORARY FILE CLEANUP
# ==========================================

def cleanup_temp_file(file_path):
    """
    Delete a temporary file after processing.
    """

    if not file_path:
        return

    path = Path(file_path)

    if path.exists() and path.is_file():
        path.unlink()


# ==========================================
# FILE SIZE FORMATTING
# ==========================================

def format_file_size(size_bytes):
    """
    Convert bytes into a readable file size.
    """

    size = float(size_bytes)

    units = ["B", "KB", "MB", "GB"]

    for unit in units:

        if size < 1024 or unit == "GB":
            return f"{size:.2f} {unit}"

        size /= 1024

    return f"{size:.2f} GB"


# ==========================================
# TIME FORMATTING
# ==========================================

def format_duration(seconds):
    """
    Convert seconds into HH:MM:SS format.
    """

    seconds = max(0, int(seconds))

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60

    if hours:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"
        )

    return f"{minutes:02d}:{remaining_seconds:02d}"


def format_processing_time(seconds):
    """
    Format inference processing time.
    """

    if seconds < 1:
        return f"{seconds * 1000:.2f} ms"

    return f"{seconds:.2f} seconds"


# ==========================================
# LABEL FORMATTING
# ==========================================

def format_action_label(label):
    """
    Convert model labels into readable text.
    """

    label = str(label).strip()

    label = re.sub(r"[_-]+", " ", label)

    label = re.sub(r"\s+", " ", label)

    return label.title()


# ==========================================
# PREDICTION FORMATTING
# ==========================================

def format_predictions(predictions):
    """
    Prepare prediction results for display.
    """

    formatted = []

    for prediction in predictions:

        formatted.append({
            "class_id": prediction["class_id"],
            "label": format_action_label(
                prediction["label"]
            ),
            "confidence": round(
                float(prediction["confidence"]),
                2,
            ),
            "probability": float(
                prediction["probability"]
            ),
        })

    return formatted


# ==========================================
# PREDICTION SUMMARY
# ==========================================

def get_prediction_summary(result):
    """
    Extract the main prediction information.
    """

    predictions = format_predictions(
        result["predictions"]
    )

    if not predictions:
        raise ValueError("No predictions available.")

    return {
        "action": format_action_label(
            result["predicted_action"]
        ),
        "confidence": float(result["confidence"]),
        "top_prediction": predictions[0],
        "top_predictions": predictions,
        "inference_time": format_processing_time(
            result["inference_time"]
        ),
        "device": result["device"],
    }


# ==========================================
# STANDALONE TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("       ACTIONVISION AI - UTILITY TEST")
    print("=" * 50)

    print("\nFile size:")
    print(format_file_size(15728640))

    print("\nVideo duration:")
    print(format_duration(3665))

    print("\nInference time:")
    print(format_processing_time(0.456))

    print("\nAction label:")
    print(format_action_label("playing_basketball"))

    sample_predictions = [
        {
            "class_id": 1,
            "label": "playing_basketball",
            "confidence": 92.456,
            "probability": 0.92456,
        },
        {
            "class_id": 2,
            "label": "basketball_dunk",
            "confidence": 5.234,
            "probability": 0.05234,
        },
    ]

    print("\nFormatted predictions:")

    for prediction in format_predictions(
        sample_predictions
    ):
        print(prediction)

    print("\nAll utility tests completed!")

