
"""
ActionVision AI
Video Processing Engine

Responsibilities:
- Validate uploaded videos.
- Extract representative frames using OpenCV.
- Convert BGR frames into RGB.
- Return video metadata and frames.
"""

import cv2
import numpy as np

from pathlib import Path

from config import (
    NUM_FRAMES,
    SUPPORTED_FORMATS,
    MAX_VIDEO_SIZE_MB,
    MAX_VIDEO_DURATION_SECONDS,
)


# ==========================================
# VIDEO VALIDATION
# ==========================================

def validate_video(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise ValueError("Video file does not exist.")

    if not video_path.is_file():
        raise ValueError("Path is not a file.")

    extension = video_path.suffix.lower().lstrip(".")

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported video format: {extension}"
        )

    size_mb = video_path.stat().st_size / (1024 * 1024)

    if size_mb > MAX_VIDEO_SIZE_MB:
        raise ValueError(
            f"Video exceeds {MAX_VIDEO_SIZE_MB} MB."
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    cap.release()

    if fps <= 0 or total_frames <= 0:
        raise ValueError("Invalid video metadata.")

    duration = total_frames / fps

    if duration > MAX_VIDEO_DURATION_SECONDS:
        raise ValueError(
            f"Video exceeds {MAX_VIDEO_DURATION_SECONDS} seconds."
        )

    return True


# ==========================================
# VIDEO INFORMATION
# ==========================================

def get_video_info(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to read video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    duration = total_frames / fps if fps > 0 else 0

    cap.release()

    return {
        "filename": Path(video_path).name,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "duration": round(duration, 2),
    }


# ==========================================
# FRAME EXTRACTION
# ==========================================



# ==========================================
# ROBUST SEQUENTIAL FRAME EXTRACTION
# ==========================================

def extract_frames(video_path, num_frames=NUM_FRAMES):
    """
    Extract evenly distributed frames using sequential decoding.

    This avoids unreliable random frame seeking in certain
    MP4 codecs and videos with inaccurate frame metadata.

    Returns
    -------
    list[np.ndarray]
        Extracted RGB frames.
    """

    if num_frames < 1:
        raise ValueError("Number of frames must be positive.")

    validate_video(video_path)

    # ----------------------------------
    # PASS 1: COUNT ACTUALLY DECODED FRAMES
    # ----------------------------------

    print("[INFO] Counting decodable video frames...")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    actual_frames = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            actual_frames += 1

    finally:
        cap.release()

    if actual_frames == 0:
        raise ValueError("Video contains no decodable frames.")

    print(f"[INFO] Actual decoded frames: {actual_frames}")

    # ----------------------------------
    # SELECT FRAME INDICES
    # ----------------------------------

    indices = np.linspace(
        0,
        actual_frames - 1,
        num_frames,
        dtype=np.int64,
    )

    selected_indices = set(indices.tolist())

    print(
        f"[INFO] Selecting {num_frames} representative frames..."
    )

    # ----------------------------------
    # PASS 2: SEQUENTIAL EXTRACTION
    # ----------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to reopen video.")

    frames = []

    try:
        frame_index = 0

        while frame_index < actual_frames:

            success, frame = cap.read()

            if not success or frame is None:
                break

            if frame_index in selected_indices:

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                frames.append(frame)

            frame_index += 1

    finally:
        cap.release()

    # ----------------------------------
    # VALIDATE EXTRACTION
    # ----------------------------------

    if len(frames) != num_frames:
        raise ValueError(
            f"Expected {num_frames} frames, "
            f"but extracted {len(frames)}."
        )

    validate_frames(frames)

    print(
        f"[SUCCESS] Extracted {len(frames)} RGB frames."
    )

    return frames



# ==========================================
# FRAME VALIDATION
# ==========================================

def validate_frames(frames):

    if not isinstance(frames, (list, tuple)):
        raise ValueError("Frames must be a list or tuple.")

    if len(frames) == 0:
        raise ValueError("No frames extracted.")

    for index, frame in enumerate(frames):

        if not isinstance(frame, np.ndarray):
            raise ValueError(
                f"Frame {index} is not a NumPy array."
            )

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Frame {index} must have 3 color channels."
            )

        if frame.size == 0:
            raise ValueError(
                f"Frame {index} is empty."
            )

    return True


# ==========================================
# COMPLETE VIDEO PIPELINE
# ==========================================

def process_video(video_path, num_frames=NUM_FRAMES):

    print(f"\n[INFO] Processing video: {video_path}")

    validate_video(video_path)

    video_info = get_video_info(video_path)

    frames = extract_frames(
        video_path,
        num_frames=num_frames,
    )

    validate_frames(frames)

    print(
        f"[SUCCESS] Extracted {len(frames)} frames."
    )

    return {
        "frames": frames,
        "video_info": video_info,
        "num_frames": len(frames),
    }


# ==========================================
# STANDALONE EXECUTION
# ==========================================

if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print(
            "Usage: python -m src.video_processor <video_path>"
        )
        sys.exit(1)

    video_path = sys.argv[1]

    try:

        result = process_video(video_path)

        print("\nVIDEO INFORMATION")
        print("-" * 40)

        for key, value in result["video_info"].items():
            print(f"{key}: {value}")

        print("\nFRAME INFORMATION")
        print("-" * 40)

        print("Extracted frames:", result["num_frames"])
        print("Frame shape:", result["frames"][0].shape)
        print("Frame datatype:", result["frames"][0].dtype)

        print("\nVideo processing completed successfully!")

    except Exception as error:

        print(f"\n[ERROR] {error}")
        sys.exit(1)
