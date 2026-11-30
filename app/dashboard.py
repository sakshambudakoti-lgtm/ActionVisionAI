
"""
ActionVision AI
Main Streamlit Dashboard

Responsibilities:
- Application navigation.
- Overview dashboard.
- Video upload and analysis.
- Prediction visualization.
- Analytics and prediction history.
- Model information.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from datetime import datetime

from config import (
    APP_TITLE,
    APP_ICON,
    MODEL_NAME,
    NUM_CLASSES,
    SUPPORTED_FORMATS,
    TOP_K,
    MAX_VIDEO_SIZE_MB,
)

from src.model_loader import load_pretrained_model
from src.inference import predict_video
from src.utils import (
    save_uploaded_video,
    cleanup_temp_file,
)

from app.styles import (
    apply_global_styles,
    render_brand,
    render_page_header,
    render_footer,
)

from app.components import (
    render_metric_card,
    render_hero,
    render_prediction_card,
    render_prediction_chart,
    render_video_information,
    render_model_information,
    render_performance_information,
    render_empty_state,
    render_section_header,
)


# ==========================================
# MODEL RESOURCE MANAGEMENT
# ==========================================

@st.cache_resource(show_spinner=False)
def get_model():
    """
    Load and cache the pretrained VideoMAE model.

    The model remains in memory between Streamlit reruns.
    """

    return load_pretrained_model()


# ==========================================
# SESSION STATE
# ==========================================

def initialize_session_state():
    """
    Initialize application session variables.
    """

    if "history" not in st.session_state:
        st.session_state.history = []

    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False


# ==========================================
# SIDEBAR
# ==========================================

def render_sidebar():
    """
    Render application sidebar and navigation.
    """

    with st.sidebar:

        render_brand()

        st.markdown("---")

        st.caption("WORKSPACE")

        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Video Analysis",
                "Analytics",
                "About Model",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")

        st.markdown("### Model Status")

        if st.session_state.model_loaded:
            st.success("Model loaded")
        else:
            st.info("Model loads on first analysis")

        st.markdown("---")

        st.markdown("### Model Details")

        st.caption("Architecture")
        st.write("VideoMAE Base")

        st.caption("Classification Classes")
        st.write(f"{NUM_CLASSES} Actions")

        st.markdown("---")

        st.caption("ACTIONVISION AI")
        st.caption("Powered by PyTorch + Hugging Face")

    return page


# ==========================================
# OVERVIEW PAGE
# ==========================================

def render_overview():
    """
    Display the main dashboard overview.
    """

    render_page_header(
        "Overview",
        "Your intelligent video action recognition workspace.",
    )

    render_hero()

    history = st.session_state.history

    total_analyses = len(history)

    average_confidence = (
        sum(item["confidence"] for item in history)
        / total_analyses
        if total_analyses else 0
    )

    last_action = (
        history[-1]["action"]
        if history else "No analysis yet"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric_card(
            "Total Analyses",
            total_analyses,
            "Videos analyzed in this session",
            "🎬",
        )

    with col2:
        render_metric_card(
            "Action Classes",
            NUM_CLASSES,
            "Available prediction categories",
            "🧠",
        )

    with col3:
        render_metric_card(
            "Average Confidence",
            f"{average_confidence:.2f}%",
            "Across session predictions",
            "📊",
        )

    with col4:
        render_metric_card(
            "Last Prediction",
            last_action,
            "Most recently analyzed action",
            "✨",
        )

    st.markdown("---")

    render_section_header(
        "Getting Started",
        "Start analyzing videos with pretrained artificial intelligence.",
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="content-card">
                <h3>🎥 Video Analysis</h3>
                <p>
                    Upload a video and let VideoMAE recognize
                    the activity happening in the clip.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "Start Video Analysis",
            use_container_width=True,
        ):
            st.session_state.selected_page = "Video Analysis"
            st.rerun()

    with col2:

        st.markdown(
            """
            <div class="content-card">
                <h3>📈 Analytics</h3>
                <p>
                    Explore prediction history, confidence
                    scores and action distributions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "Explore Analytics",
            use_container_width=True,
        ):
            st.session_state.selected_page = "Analytics"
            st.rerun()

    st.markdown("---")

    render_section_header(
        "Model Overview",
        "Information about the pretrained recognition engine.",
    )

    render_model_information()


# ==========================================
# VIDEO ANALYSIS PAGE
# ==========================================

def render_video_analysis():
    """
    Upload and analyze videos.
    """

    render_page_header(
        "Video Analysis",
        "Upload a video and recognize the human activity.",
    )

    uploaded_file = st.file_uploader(
        "Upload your video",
        type=SUPPORTED_FORMATS,
        help=(
            f"Supported formats: {', '.join(SUPPORTED_FORMATS)}. "
            f"Maximum size: {MAX_VIDEO_SIZE_MB} MB."
        ),
    )

    if uploaded_file is None:

        render_empty_state()

        st.caption(
            "The model analyzes 16 representative frames "
            "from your uploaded video."
        )

        return

    # ----------------------------------
    # VIDEO VALIDATION
    # ----------------------------------

    if uploaded_file.size > MAX_VIDEO_SIZE_MB * 1024 * 1024:

        st.error(
            f"Video exceeds the {MAX_VIDEO_SIZE_MB} MB limit."
        )

        return

    st.markdown("### Video Preview")

    st.video(uploaded_file.getvalue())

    st.caption(
        f"Filename: {uploaded_file.name} | "
        f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB"
    )

    st.markdown("---")

    # ----------------------------------
    # PREDICTION SETTINGS
    # ----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        top_k = st.slider(
            "Number of predictions",
            min_value=1,
            max_value=10,
            value=TOP_K,
        )

    with col2:

        st.markdown("**Recognition Model**")
        st.info("VideoMAE Base · Kinetics-400")

    # ----------------------------------
    # ANALYZE BUTTON
    # ----------------------------------

    if st.button(
        "Analyze Video",
        use_container_width=True,
        type="primary",
    ):

        temporary_path = None

        try:

            with st.spinner(
                "Loading AI model and analyzing your video..."
            ):

                # Save uploaded video.
                temporary_path = save_uploaded_video(
                    uploaded_file
                )

                # Load cached model.
                model, processor = get_model()

                st.session_state.model_loaded = True

                # Perform inference.
                result = predict_video(
                    video_path=temporary_path,
                    model=model,
                    processor=processor,
                    top_k=top_k,
                )

                # Save current prediction.
                st.session_state.last_result = result

                # Add to session history.
                st.session_state.history.append({
                    "filename": uploaded_file.name,
                    "action": result["predicted_action"],
                    "confidence": result["confidence"],
                    "inference_time": result["inference_time"],
                    "timestamp": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                })

            st.success("Video analysis completed successfully!")

        except Exception as error:

            st.error(
                f"Unable to analyze video: {error}"
            )

        finally:

            if temporary_path:
                cleanup_temp_file(temporary_path)

    # ----------------------------------
    # DISPLAY PREDICTION
    # ----------------------------------

    result = st.session_state.last_result

    if result is None:
        return

    st.markdown("---")

    render_section_header(
        "Recognition Results",
        "AI-generated action classification results.",
    )

    render_prediction_card(result)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        render_video_information(
            result["video_info"]
        )

    with col2:
        render_performance_information(result)

    st.markdown("---")

    render_section_header(
        "Top Predictions",
        "Highest scoring action categories.",
    )

    render_prediction_chart(
        result["predictions"]
    )


# ==========================================
# ANALYTICS PAGE
# ==========================================

def render_analytics():
    """
    Display prediction history and analytics.
    """

    render_page_header(
        "Analytics",
        "Explore your video recognition activity.",
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No analysis history available. "
            "Analyze a video to generate analytics."
        )

        return

    dataframe = pd.DataFrame(history)

    total = len(dataframe)

    average_confidence = dataframe[
        "confidence"
    ].mean()

    average_time = dataframe[
        "inference_time"
    ].mean()

    unique_actions = dataframe[
        "action"
    ].nunique()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric_card(
            "Analyses",
            total,
            "Videos processed",
            "🎬",
        )

    with col2:
        render_metric_card(
            "Avg Confidence",
            f"{average_confidence:.2f}%",
            "Mean top prediction score",
            "📊",
        )

    with col3:
        render_metric_card(
            "Avg Inference",
            f"{average_time:.2f}s",
            "Model execution time",
            "⚡",
        )

    with col4:
        render_metric_card(
            "Unique Actions",
            unique_actions,
            "Distinct predicted labels",
            "🧠",
        )

    st.markdown("---")

    render_section_header(
        "Action Distribution",
        "Frequency of predicted action categories.",
    )

    distribution = (
        dataframe["action"]
        .value_counts()
        .reset_index()
    )

    distribution.columns = [
        "Action",
        "Count",
    ]

    figure = px.bar(
        distribution,
        x="Action",
        y="Count",
        color="Count",
        text="Count",
        color_continuous_scale=[
            "#312E81",
            "#6366F1",
            "#A78BFA",
        ],
    )

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1"),
        coloraxis_showscale=False,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    st.markdown("---")

    render_section_header(
        "Prediction History",
        "Videos analyzed during this session.",
    )

    display_dataframe = dataframe.rename(
        columns={
            "filename": "Video",
            "action": "Predicted Action",
            "confidence": "Confidence (%)",
            "inference_time": "Inference Time (s)",
            "timestamp": "Timestamp",
        }
    )

    st.dataframe(
        display_dataframe,
        use_container_width=True,
        hide_index=True,
    )

    if st.button(
        "Clear Prediction History",
        type="secondary",
    ):

        st.session_state.history = []
        st.session_state.last_result = None

        st.rerun()


# ==========================================
# ABOUT MODEL PAGE
# ==========================================

def render_about_model():
    """
    Display technical model information.
    """

    render_page_header(
        "About Model",
        "Learn about the intelligence behind ActionVision AI.",
    )

    render_hero(
        title="Powered by VideoMAE",
        description=(
            "A pretrained video understanding architecture "
            "designed to recognize human activities from "
            "sequences of video frames."
        ),
    )

    render_model_information()

    st.markdown("---")

    render_section_header(
        "Technical Architecture",
        "How the application recognizes human activities.",
    )

    steps = [
        (
            "01",
            "Video Input",
            "Upload a supported video file.",
        ),
        (
            "02",
            "Frame Extraction",
            "OpenCV extracts 16 representative RGB frames.",
        ),
        (
            "03",
            "Preprocessing",
            "The Hugging Face processor resizes and normalizes frames.",
        ),
        (
            "04",
            "VideoMAE Inference",
            "The pretrained transformer processes the video clip.",
        ),
        (
            "05",
            "Classification",
            "The model returns scores for 400 action categories.",
        ),
    ]

    for number, title, description in steps:

        with st.container(border=True):

            col1, col2 = st.columns([1, 8])

            with col1:
                st.markdown(f"### {number}")

            with col2:
                st.markdown(f"**{title}**")
                st.caption(description)

    st.markdown("---")

    render_section_header(
        "Pretrained Model",
        "Original model repository and documentation.",
    )

    st.markdown(
        f"""
        **Model ID:** `{MODEL_NAME}`

        **Framework:** PyTorch

        **Provider:** Hugging Face

        **Dataset used for fine-tuning:** Kinetics-400

        [View original model repository](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)
        """
    )

    st.info(
        "ActionVision AI uses an existing pretrained model. "
        "The application does not train the underlying "
        "VideoMAE architecture."
    )

    st.warning(
        "This checkpoint is distributed under CC BY-NC 4.0. "
        "Review its license before any commercial use."
    )


# ==========================================
# MAIN DASHBOARD
# ==========================================

def run_dashboard():
    """
    Main dashboard entry point.
    """

    apply_global_styles()

    initialize_session_state()

    # Handle navigation from overview buttons.
    pages = [
        "Overview",
        "Video Analysis",
        "Analytics",
        "About Model",
    ]

    if "selected_page" in st.session_state:

        selected = st.session_state.pop("selected_page")

        if selected in pages:
            st.session_state["navigation"] = selected

    page = render_sidebar()

    # ----------------------------------
    # PAGE ROUTING
    # ----------------------------------

    if page == "Overview":

        render_overview()

    elif page == "Video Analysis":

        render_video_analysis()

    elif page == "Analytics":

        render_analytics()

    elif page == "About Model":

        render_about_model()

    render_footer()
