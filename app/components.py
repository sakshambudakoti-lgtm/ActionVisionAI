
"""
ActionVision AI
Reusable Streamlit UI Components

Responsibilities:
- Display dashboard metric cards.
- Display prediction results.
- Visualize top action predictions.
- Display video metadata.
- Display model information.
"""

import html
import textwrap

import streamlit as st
import pandas as pd
import plotly.express as px

from config import MODEL_NAME, NUM_CLASSES


def render_html(markup):
    """Render HTML directly using Streamlit's HTML renderer."""
    st.html(textwrap.dedent(markup).strip())


# ==========================================
# METRIC CARD
# ==========================================

def render_metric_card(
    title,
    value,
    description="",
    icon="📊",
):
    """Display a reusable dashboard metric card."""

    safe_title = html.escape(str(title))
    safe_value = html.escape(str(value))
    safe_description = html.escape(str(description))
    safe_icon = html.escape(str(icon))

    render_html(f"""
        <div class="metric-card">
            <div style="
                display:flex;
                justify-content:space-between;
                align-items:center;
            ">
                <div class="metric-label">{safe_title}</div>
                <div style="font-size:22px;">{safe_icon}</div>
            </div>

            <div class="metric-value">{safe_value}</div>
            <div class="metric-description">{safe_description}</div>
        </div>
    """)


# ==========================================
# HERO SECTION
# ==========================================

def render_hero(
    title="Understand every action.",
    description=(
        "Transform ordinary videos into intelligent "
        "action insights using pretrained deep learning."
    ),
):
    """Display the application hero section."""

    safe_title = html.escape(str(title))
    safe_description = html.escape(str(description))

    render_html(f"""
        <div class="hero-card">
            <div style="
                color:#A5B4FC;
                font-size:12px;
                font-weight:700;
                letter-spacing:2px;
                margin-bottom:12px;
            ">
                INTELLIGENT VIDEO ANALYTICS
            </div>

            <div class="hero-title">{safe_title}</div>
            <div class="hero-description">{safe_description}</div>
        </div>
    """)


# ==========================================
# PREDICTION CARD
# ==========================================

def render_prediction_card(result):
    """Display the primary action prediction."""

    action = html.escape(
        str(result.get("predicted_action", "Unknown"))
    )

    confidence = float(result.get("confidence", 0))

    render_html(f"""
        <div class="prediction-card">
            <div class="prediction-label">
                PRIMARY DETECTED ACTION
            </div>

            <div class="prediction-action">{action}</div>

            <div class="prediction-confidence">
                {confidence:.2f}% confidence
            </div>
        </div>
    """)


# ==========================================
# TOP PREDICTIONS VISUALIZATION
# ==========================================

def render_prediction_chart(predictions):
    """Display top predictions using a horizontal bar chart."""

    if not predictions:
        st.info("No prediction data available.")
        return

    dataframe = pd.DataFrame([
        {
            "Action": prediction["label"],
            "Confidence": float(prediction["confidence"]),
        }
        for prediction in predictions
    ])

    dataframe = dataframe.sort_values(
        "Confidence",
        ascending=True,
    )

    figure = px.bar(
        dataframe,
        x="Confidence",
        y="Action",
        orientation="h",
        text="Confidence",
        color="Confidence",
        color_continuous_scale=[
            "#312E81",
            "#6366F1",
            "#A78BFA",
        ],
        range_color=[0, 100],
    )

    figure.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False,
    )

    figure.update_layout(
        template="plotly_dark",
        title=None,
        xaxis_title="Confidence (%)",
        yaxis_title=None,
        xaxis=dict(
            range=[0, 110],
            showgrid=True,
            gridcolor="#26334A",
        ),
        yaxis=dict(showgrid=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#CBD5E1",
            family="Inter",
        ),
        coloraxis_showscale=False,
        margin=dict(
            l=10,
            r=35,
            t=15,
            b=30,
        ),
        height=max(260, len(dataframe) * 65),
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )


# ==========================================
# VIDEO INFORMATION
# ==========================================

def render_video_information(video_info):
    """Display uploaded video metadata."""

    st.markdown("### Video Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Resolution",
            video_info.get("resolution", "Unknown"),
        )

        st.metric(
            "Frame Rate",
            f"{video_info.get('fps', 0)} FPS",
        )

    with col2:
        st.metric(
            "Duration",
            f"{video_info.get('duration', 0)} sec",
        )

        st.metric(
            "Total Frames",
            video_info.get("total_frames", 0),
        )

    st.caption(
        f"Filename: {video_info.get('filename', 'Unknown')}"
    )


# ==========================================
# MODEL INFORMATION
# ==========================================

def render_model_information(model=None):
    """Display pretrained model information."""

    st.markdown("### Model Information")

    if model is not None:
        model_name = model.__class__.__name__
        num_classes = model.config.num_labels
        num_frames = model.config.num_frames

        parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        parameter_text = f"{parameters / 1_000_000:.2f}M"

    else:
        model_name = "VideoMAE"
        num_classes = NUM_CLASSES
        num_frames = 16
        parameter_text = "86.53M"

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Architecture", model_name)
        st.metric("Action Classes", num_classes)

    with col2:
        st.metric("Input Frames", num_frames)
        st.metric("Parameters", parameter_text)

    with st.expander("Model Repository"):
        st.code(MODEL_NAME, language="text")

        st.markdown(
            "[View model on Hugging Face]"
            "(https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)"
        )


# ==========================================
# PERFORMANCE INFORMATION
# ==========================================

def render_performance_information(result):
    """Display inference performance metrics."""

    st.markdown("### Processing Performance")

    inference_time = float(
        result.get("inference_time", 0)
    )

    device = result.get("device", "Unknown")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Inference Time",
            f"{inference_time:.3f} sec",
        )

    with col2:
        st.metric(
            "Processing Device",
            device.upper(),
        )


# ==========================================
# EMPTY STATE
# ==========================================

def render_empty_state():
    """Display a friendly message before video upload."""

    render_html("""
        <div class="content-card" style="
            text-align:center;
            padding:45px 20px;
        ">
            <div style="font-size:48px;">🎬</div>

            <div style="
                font-size:20px;
                font-weight:700;
                color:#FFFFFF;
                margin:15px 0 8px;
            ">
                Ready to analyze your video?
            </div>

            <div style="
                color:#94A3B8;
                font-size:14px;
            ">
                Upload a video to discover the human action
                using our pretrained AI model.
            </div>
        </div>
    """)


# ==========================================
# SECTION HEADER
# ==========================================

def render_section_header(title, subtitle=""):
    """Display a reusable section heading."""

    safe_title = html.escape(str(title))
    safe_subtitle = html.escape(str(subtitle))

    render_html(f"""
        <div style="margin:20px 0 15px;">
            <div style="
                font-size:21px;
                font-weight:700;
                color:#FFFFFF;
            ">
                {safe_title}
            </div>

            <div style="
                font-size:13px;
                color:#94A3B8;
                margin-top:5px;
            ">
                {safe_subtitle}
            </div>
        </div>
    """)
