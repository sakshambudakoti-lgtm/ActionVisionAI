# 🎬 ActionVision AI
### Intelligent Human Action Recognition from Videos using VideoMAE

ActionVision AI is a deep-learning-powered video classification application that recognizes human activities from video clips using a pretrained **VideoMAE Base model fine-tuned on Kinetics-400**.

The application accepts video files, extracts representative frames, processes them through a pretrained transformer-based video recognition model, and displays the most likely human actions with their prediction scores.

It combines computer vision, deep learning, video processing, and an interactive Streamlit dashboard into one application.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-objectives)
3. [Features](#-features)
4. [Technology Stack](#-technology-stack)
5. [Model Information](#-model-information)
6. [Project Architecture](#-project-architecture)
7. [Folder Structure](#-folder-structure)
8. [How the Application Works](#-how-the-application-works)
9. [Understanding the Source Code](#-understanding-the-source-code)
10. [Installation and Setup](#-installation-and-setup)
11. [Running the Application](#-running-the-application)
12. [Testing Individual Modules](#-testing-individual-modules)
13. [Understanding Model Predictions](#-understanding-model-predictions)
14. [Configuration](#-configuration)
15. [Deployment](#-deployment)
16. [Limitations](#-limitations)
17. [Future Improvements](#-future-improvements)
18. [Model License and Attribution](#-model-license-and-attribution)
19. [Author](#-author)

---

## 🧠 Project Overview

Human Action Recognition is a computer vision task that involves identifying and classifying human activities from visual data.

For example, given a video containing a person playing basketball, the system attempts to recognize the activity as basketball-related.

Traditional image classification analyzes individual images. Video action recognition must also consider temporal information, meaning how visual content changes across multiple frames.

ActionVision AI uses VideoMAE, a video transformer architecture designed to learn spatiotemporal representations from video data.

Instead of training a model from scratch, this project uses an existing pretrained model fine-tuned on the Kinetics-400 action recognition dataset.

This makes it possible to build a functional video classification system without collecting and manually labeling a custom dataset.

### Project Type

- Domain: Artificial Intelligence
- Subdomain: Computer Vision
- Task: Video Classification / Human Action Recognition
- Model: VideoMAE Base
- Interface: Streamlit Web Application
- Inference: Local or cloud-based

---

## 🎯 Objectives

The primary objectives of ActionVision AI are:

- Understand how video classification systems work.
- Explore transformer-based architectures for video understanding.
- Integrate a pretrained deep learning model into a Python application.
- Extract representative frames from uploaded videos.
- Perform inference using PyTorch and Hugging Face Transformers.
- Display prediction results through an interactive dashboard.
- Understand modular Python project architecture.
- Deploy a machine learning application using Streamlit Community Cloud.

---

## ✨ Features

### 1. Video Upload

Upload videos through the Streamlit interface.

Supported formats:

- MP4
- AVI
- MOV
- MKV

### 2. Automatic Video Processing

The application:

- Validates the uploaded video.
- Reads video metadata.
- Counts decodable frames.
- Extracts 16 representative frames.
- Converts frames from BGR to RGB.

### 3. Pretrained AI Model

Uses VideoMAE Base fine-tuned on Kinetics-400 to predict human actions.

### 4. Top-K Predictions

Displays the most likely action categories along with their model-generated scores.

### 5. Prediction Visualization

Displays prediction scores using an interactive Plotly chart.

### 6. Video Metadata

Displays:

- Video filename
- Resolution
- Frame rate
- Duration
- Total frame count

### 7. Performance Information

Displays inference execution time and the processing device.

### 8. Analytics Dashboard

Provides a session-based history of previous predictions and action distributions.

### 9. Model Information

Displays the model architecture, number of classes, input frames, parameter count, and model repository.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained VideoMAE integration |
| VideoMAE | Video action recognition |
| OpenCV | Video reading and frame extraction |
| NumPy | Numerical operations |
| Pillow | Image processing support |
| Pandas | Prediction and analytics data |
| Plotly | Interactive visualizations |
| Streamlit | Web application interface |
| Matplotlib | Visualization support |

---

## 🤖 Model Information

### VideoMAE Base Fine-Tuned on Kinetics-400

The project uses:

**Model Repository:**  
https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics

| Property | Value |
|---|---|
| Architecture | VideoMAE Base |
| Model Type | Video Transformer |
| Pretraining / Fine-tuning Dataset | Kinetics-400 |
| Number of Classes | 400 |
| Input Frames | 16 |
| Input Resolution | 224 × 224 |
| Parameters | Approximately 86.53 million |
| Framework | PyTorch |
| Model Provider | Hugging Face |

### What is VideoMAE?

VideoMAE stands for Video Masked Autoencoders.

It is a transformer-based architecture designed for video representation learning.

Unlike conventional image classification models, VideoMAE processes sequences of video frames and learns both spatial and temporal information.

Its underlying architecture uses a video transformer encoder to process spatiotemporal visual tokens.

For this project, the pretrained classification model produces scores for 400 action categories.

### What is Kinetics-400?

Kinetics-400 is a human action recognition dataset containing approximately 400 human action categories.

The pretrained classification model has learned to recognize activities represented in this dataset.

The application does not train on Kinetics-400. It downloads and uses the already fine-tuned model weights.

---

## 🏗️ Project Architecture

The project follows a modular architecture that separates the user interface, configuration, video processing, model loading, inference, and utility functions.

```text
                 USER
                   |
                   v
          +------------------+
          |  Streamlit UI    |
          |     app.py       |
          +------------------+
                   |
                   v
          +------------------+
          |    Dashboard     |
          | app/dashboard.py |
          +------------------+
                   |
                   v
          +------------------+
          |  Video Upload    |
          |   Validation     |
          +------------------+
                   |
                   v
          +------------------+
          | Video Processor  |
          |  OpenCV + NumPy  |
          +------------------+
                   |
                   v
          +------------------+
          | Frame Extraction |
          |    16 Frames     |
          +------------------+
                   |
                   v
          +------------------+
          | VideoMAE Image   |
          |    Processor     |
          +------------------+
                   |
                   v
          +------------------+
          | Pretrained       |
          | VideoMAE Model   |
          +------------------+
                   |
                   v
          +------------------+
          | Softmax and      |
          | Top-K Prediction |
          +------------------+
                   |
                   v
          +------------------+
          | Results and      |
          | Visualization    |
          +------------------+
```

---

## 📁 Folder Structure

```text
ActionVisionAI/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── app/
│   ├── __init__.py
│   ├── styles.py
│   ├── components.py
│   └── dashboard.py
│
├── src/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── video_processor.py
│   ├── inference.py
│   └── utils.py
│
├── assets/
│
├── outputs/
│   ├── predictions/
│   └── history/
│
└── tests/
```

### Root Directory

#### `app.py`

Main entry point of the Streamlit application.

Responsibilities:

- Configure Streamlit page settings.
- Set application title and icon.
- Configure page layout.
- Import and execute the dashboard.

Run the complete application using:

```bash
streamlit run app.py
```

#### `config.py`

Central configuration module.

Contains:

- Project directory paths.
- Model repository name.
- Model configuration.
- Device selection.
- Number of input frames.
- Supported video formats.
- Maximum video size.
- Maximum video duration.
- Top-K prediction settings.
- Output directory configuration.

It also contains the directory initialization function.

---

### `app/` — User Interface Layer

This directory contains the frontend implementation of ActionVision AI.

#### `app/__init__.py`

Marks the directory as a Python package.

It is intentionally empty.

#### `app/styles.py`

Responsible for the visual design of the application.

Contains:

- Global CSS styling.
- Dashboard theme.
- Typography.
- Sidebar styling.
- Metric card styling.
- Prediction card styling.
- Hero section styling.
- Footer styling.

#### `app/components.py`

Contains reusable Streamlit UI components.

Examples:

- `render_metric_card()`
- `render_hero()`
- `render_prediction_card()`
- `render_prediction_chart()`
- `render_video_information()`
- `render_model_information()`
- `render_performance_information()`
- `render_empty_state()`
- `render_section_header()`

The purpose of reusable components is to avoid repeating interface code throughout the dashboard.

#### `app/dashboard.py`

The main dashboard controller.

Responsible for:

- Managing Streamlit session state.
- Displaying application navigation.
- Rendering the overview page.
- Handling video uploads.
- Calling the inference pipeline.
- Displaying prediction results.
- Managing prediction history.
- Displaying analytics.
- Displaying model information.

This module connects the frontend to the backend.

---

### `src/` — Machine Learning and Processing Layer

This directory contains the core application logic.

#### `src/__init__.py`

Marks `src` as a Python package.

It should remain empty.

#### `src/model_loader.py`

Responsible for loading the pretrained VideoMAE model.

Main responsibilities:

1. Load the Hugging Face image processor.
2. Download or retrieve the pretrained model weights.
3. Move the model to the selected device.
4. Set the model to evaluation mode.
5. Display model information.

Important function:

```python
load_pretrained_model()
```

Returns:

```python
model, processor
```

The model is reused for inference rather than reloaded for every video.

#### `src/video_processor.py`

Responsible for reading and processing uploaded videos.

Important functions:

| Function | Responsibility |
|---|---|
| `validate_video()` | Validates the input video |
| `get_video_info()` | Reads video metadata |
| `extract_frames()` | Extracts representative frames |
| `validate_frames()` | Checks extracted frame validity |
| `process_video()` | Runs the complete video processing workflow |

The application extracts 16 representative frames from each video.

Frames are converted from OpenCV's BGR format into RGB format before being passed to the Hugging Face processor.

#### `src/inference.py`

The main prediction engine.

Important functions:

**`predict_frames()`**

- Accepts extracted video frames.
- Processes frames using VideoMAEImageProcessor.
- Moves model inputs to the model device.
- Runs inference without gradient calculation.
- Calculates softmax probabilities.
- Selects the highest-scoring action categories.
- Returns prediction information.

**`predict_video()`**

Combines video processing and model inference.

It accepts a video path and returns video information, predicted action, prediction scores, inference time, and device information.

**`display_results()`**

Displays prediction results in the terminal.

#### `src/utils.py`

Contains reusable helper functions.

Examples:

- Uploaded file validation.
- Temporary video storage.
- Temporary file cleanup.
- File size formatting.
- Duration formatting.
- Processing time formatting.
- Prediction formatting.
- Prediction summary generation.

---

### `assets/`

Stores static application resources.

Examples:

- Logos.
- Icons.
- Images.
- Other UI resources.

### `outputs/`

Stores generated application outputs.

#### `outputs/predictions/`

Reserved for prediction-related output files.

#### `outputs/history/`

Reserved for prediction history files.

The current dashboard's history is session-based; persistent history storage should be implemented separately if required.

### `tests/`

Reserved for automated tests.

Possible test modules:

- `test_config.py`
- `test_video_processor.py`
- `test_model_loader.py`
- `test_inference.py`
- `test_utils.py`

---

## ⚙️ How the Application Works

The application follows a sequence of operations.

### Step 1: Video Upload

The user selects a video through the Streamlit file uploader.

The application checks:

- File extension.
- File size.
- File validity.
- Video metadata.

### Step 2: Video Processing

OpenCV opens the video and reads its frames.

The application counts the actual decodable frames and selects 16 representative frames distributed across the video.

This avoids depending entirely on potentially inaccurate video frame-count metadata.

### Step 3: Frame Preparation

The extracted frames are converted from BGR to RGB.

The Hugging Face VideoMAE image processor then prepares the frames for model input.

The resulting tensor is passed to the model.

### Step 4: Model Inference

The pretrained VideoMAE model processes the video tensor.

Inference runs in evaluation mode with gradient calculations disabled.

### Step 5: Probability Calculation

The model generates logits.

Softmax converts these logits into normalized class probabilities:

```python
probabilities = torch.softmax(outputs.logits, dim=-1)
```

### Step 6: Top-K Selection

The application selects the highest-scoring predictions.

For example:

```text
1. Playing basketball     78.42%
2. Playing volleyball      8.13%
3. Basketball dunk         4.67%
4. Dribbling basketball    3.91%
5. Shooting basketball     1.84%
```

These values are illustrative, not measured results.

### Step 7: Results Display

The application displays:

- Primary predicted action.
- Model-generated prediction score.
- Top-K predictions.
- Video metadata.
- Processing time.
- Device information.
- Prediction visualizations.

---

## 💻 Installation and Setup

### Prerequisites

Install the following:

- Python 3.11 or 3.12.
- Git.
- A compatible operating system.
- Internet access for the initial model download.

A CUDA-compatible NVIDIA GPU is optional. CPU inference is also supported, although it may be slower.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ActionVisionAI.git
```

Navigate into the project directory:

```bash
cd ActionVisionAI
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .env
```

Activate it:

```powershell
.\.env\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .env
source .env/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch build compatible with your CUDA environment using the official PyTorch installation selector.

### 4. Initialize project directories

```bash
python config.py
```

### 5. Start the application

```bash
streamlit run app.py
```

Open the local application at:

```text
http://localhost:8501
```

---

## 🧪 Testing Individual Modules

Each backend module can be tested independently.

### Test Configuration

```bash
python config.py
```

### Test Model Loader

```bash
python -m src.model_loader
```

The first execution may download the model weights.

### Test Video Processing

```bash
python -m src.video_processor "path/to/video.mp4"
```

### Test Inference

```bash
python -m src.inference "path/to/video.mp4"
```

### Test UI Component Imports

```bash
python -c "from app.components import *; print('Components imported successfully')"
```

### Compile Python Files

```bash
python -m compileall app src config.py
```

---

## 📊 Understanding Model Predictions

The application returns prediction scores for the most likely action categories.

These scores are generated by applying softmax to the model's output logits.

A prediction score is not necessarily the real-world probability that the action is correct.

For example, a score of 90% should be interpreted as the model assigning approximately 0.90 of its output probability to that class for the processed video input.

It does not mean the model is guaranteed to be 90% accurate.

The quality of a prediction depends on several factors:

- Video quality.
- Camera angle.
- Lighting conditions.
- Visibility of the activity.
- Temporal coverage.
- Similarity to the classes learned by the model.

---

## ⚙️ Configuration

Most application settings are centralized in `config.py`.

| Setting | Description |
|---|---|
| `MODEL_NAME` | Hugging Face model repository |
| `NUM_CLASSES` | Number of action categories |
| `NUM_FRAMES` | Number of extracted frames |
| `IMAGE_SIZE` | Input image resolution |
| `DEVICE` | CPU or CUDA device |
| `BATCH_SIZE` | Configured batch size |
| `SUPPORTED_FORMATS` | Accepted video extensions |
| `MAX_VIDEO_SIZE_MB` | Maximum video file size |
| `MAX_VIDEO_DURATION_SECONDS` | Maximum video duration |
| `TOP_K` | Number of predictions to display |
| `TARGET_FPS` | Configured target FPS |

The current inference implementation processes one video at a time.

---

## ☁️ Deployment

### Deploying on Streamlit Community Cloud

ActionVision AI can be deployed using Streamlit Community Cloud.

#### Step 1: Push the project to GitHub

Create a GitHub repository and push the project source code.

Make sure the repository includes:

- `app.py`
- `config.py`
- `requirements.txt`
- `app/`
- `src/`
- `README.md`
- `.gitignore`

Do not upload your virtual environment or large temporary video files.

#### Step 2: Open Streamlit Community Cloud

Visit:

https://share.streamlit.io/

Sign in using GitHub.

#### Step 3: Create a new application

Select:

- Repository: Your ActionVisionAI repository.
- Branch: `main`.
- Main file path: `app.py`.

#### Step 4: Configure the Python version

Select the Python version compatible with your dependencies.

#### Step 5: Deploy

Click Deploy and wait for the environment and dependencies to be installed.

The initial deployment may take longer because PyTorch, Transformers, and model dependencies need to be installed.

#### Step 6: Verify the application

Test:

- Application startup.
- Model download.
- Video upload.
- Frame extraction.
- Prediction generation.
- Prediction visualization.

**Important:** Streamlit Community Cloud has finite compute and memory resources. VideoMAE Base is a relatively large model, so CPU inference may be slow or may exceed available resources. Test the deployed application before sharing it as production-ready.

---

## ⚠️ Limitations

Current project limitations include:

1. **Pretrained Model Dependency:** Predictions are limited to the capabilities and categories of the pretrained Kinetics-400 model.
2. **Fixed Frame Count:** The current implementation extracts 16 representative frames.
3. **Inference Performance:** CPU-based inference can take considerable time.
4. **Prediction Reliability:** Model scores are not calibrated accuracy estimates.
5. **Session-Based History:** Prediction history is not currently a permanent database.
6. **Resource Requirements:** Loading VideoMAE Base requires significant memory and processing resources.
7. **Video Duration:** Long videos are restricted by the configured maximum duration.

---

## 🚀 Future Improvements

Potential improvements include:

- Real-time webcam action recognition.
- Video playback with sampled-frame visualization.
- Persistent prediction history using SQLite or PostgreSQL.
- Export predictions as CSV or JSON.
- Downloadable analysis reports.
- Support for additional pretrained video models.
- Model benchmarking.
- Batch video processing.
- Improved temporal sampling strategies.
- GPU acceleration.
- Docker-based deployment.
- Automated unit and integration tests.

---

## 📜 Model License and Attribution

This project uses the pretrained model:

**MCG-NJU/VideoMAE Base Fine-Tuned on Kinetics-400**

Model repository:

https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics

The model repository specifies a **CC BY-NC 4.0** license.

Review the original model license and attribution requirements before redistributing model weights or using the model commercially.

The project source code and the pretrained model have separate licensing considerations. Do not assume that the model's license automatically applies to every part of this application.

---

## 👨‍💻 Author

**ActionVision AI**

Developed as a computer vision and deep learning project to explore pretrained video understanding models and practical AI application development.

### Built With

Python · PyTorch · Hugging Face · OpenCV · Streamlit

---

⭐ If you find this project interesting, consider giving the repository a star!
