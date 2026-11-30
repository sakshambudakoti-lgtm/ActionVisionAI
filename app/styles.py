
"""
ActionVision AI
Custom Streamlit UI Styling
"""

import streamlit as st


# ==========================================
# GLOBAL THEME
# ==========================================

def apply_global_styles():
    """
    Apply the global ActionVision AI theme.
    """

    st.markdown(
        """
        <style>

        /* ==================================
           GLOBAL CONFIGURATION
        ================================== */

        @import url(
            'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
        );

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(
                    circle at 10% 0%,
                    rgba(99, 102, 241, 0.10),
                    transparent 35%
                ),
                #0B0F19;

            color: #F8FAFC;
        }

        /* ==================================
           MAIN CONTAINER
        ================================== */

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1450px;
        }

        /* ==================================
           SIDEBAR
        ================================== */

        [data-testid="stSidebar"] {
            background: #101625;
            border-right: 1px solid #202B40;
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 2rem;
        }

        /* ==================================
           HEADINGS
        ================================== */

        h1, h2, h3 {
            color: #F8FAFC !important;
            font-weight: 700 !important;
            letter-spacing: -0.5px;
        }

        p, span, label {
            color: #CBD5E1;
        }

        /* ==================================
           BRAND
        ================================== */

        .brand-title {
            font-size: 27px;
            font-weight: 800;
            letter-spacing: -1px;
            color: #FFFFFF;
        }

        .brand-accent {
            color: #818CF8;
        }

        .brand-subtitle {
            font-size: 12px;
            color: #94A3B8;
            margin-top: -5px;
        }

        /* ==================================
           PAGE HEADER
        ================================== */

        .page-title {
            font-size: 34px;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -1px;
            margin-bottom: 5px;
        }

        .page-subtitle {
            font-size: 14px;
            color: #94A3B8;
            margin-bottom: 28px;
        }

        /* ==================================
           HERO SECTION
        ================================== */

        .hero-card {
            background:
                linear-gradient(
                    135deg,
                    #202B50 0%,
                    #27245A 50%,
                    #171C38 100%
                );

            border: 1px solid rgba(129, 140, 248, 0.25);
            border-radius: 20px;
            padding: 32px;
            margin-bottom: 24px;

            box-shadow:
                0 15px 40px rgba(0, 0, 0, 0.25);
        }

        .hero-title {
            font-size: 31px;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 10px;
        }

        .hero-description {
            font-size: 14px;
            line-height: 1.8;
            color: #CBD5E1;
        }

        /* ==================================
           METRIC CARDS
        ================================== */

        .metric-card {
            background: #141D2E;
            border: 1px solid #26334A;
            border-radius: 16px;
            padding: 20px;
            min-height: 125px;
        }

        .metric-label {
            color: #94A3B8;
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.7px;
        }

        .metric-value {
            color: #FFFFFF;
            font-size: 28px;
            font-weight: 800;
            margin-top: 10px;
        }

        .metric-description {
            color: #818CF8;
            font-size: 12px;
            margin-top: 5px;
        }

        /* ==================================
           CONTENT CARDS
        ================================== */

        .content-card {
            background: #141D2E;
            border: 1px solid #26334A;
            border-radius: 16px;
            padding: 22px;
            margin-bottom: 18px;
        }

        /* ==================================
           PREDICTION CARD
        ================================== */

        .prediction-card {
            background:
                linear-gradient(
                    135deg,
                    #1D2946,
                    #252451
                );

            border: 1px solid #5555A8;
            border-radius: 18px;
            padding: 25px;
            margin-top: 15px;
        }

        .prediction-label {
            color: #A5B4FC;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
        }

        .prediction-action {
            font-size: 30px;
            font-weight: 800;
            color: #FFFFFF;
            margin-top: 10px;
        }

        .prediction-confidence {
            color: #C4B5FD;
            font-size: 18px;
            font-weight: 700;
            margin-top: 8px;
        }

        /* ==================================
           BUTTONS
        ================================== */

        .stButton > button {
            background: linear-gradient(
                135deg,
                #6366F1,
                #8B5CF6
            );

            color: white !important;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 10px 20px;
            min-height: 44px;

            transition: all 0.2s ease;
        }

        .stButton > button:hover {
            background: linear-gradient(
                135deg,
                #4F46E5,
                #7C3AED
            );

            border: none;
            transform: translateY(-1px);
            box-shadow: 0 5px 20px rgba(99,102,241,0.25);
        }

        /* ==================================
           FILE UPLOADER
        ================================== */

        [data-testid="stFileUploader"] {
            background: #141D2E;
            border: 1px dashed #59658A;
            border-radius: 14px;
            padding: 12px;
        }

        /* ==================================
           INPUTS
        ================================== */

        .stTextInput input,
        .stSelectbox div[data-baseweb="select"] {
            background-color: #141D2E;
            color: #FFFFFF;
        }

        /* ==================================
           DIVIDERS
        ================================== */

        hr {
            border-color: #26334A;
        }

        /* ==================================
           FOOTER
        ================================== */

        .app-footer {
            text-align: center;
            color: #64748B;
            font-size: 12px;
            padding: 25px 0;
            margin-top: 40px;
            border-top: 1px solid #26334A;
        }

        /* ==================================
           SCROLLBAR
        ================================== */

        ::-webkit-scrollbar {
            width: 7px;
        }

        ::-webkit-scrollbar-track {
            background: #0B0F19;
        }

        ::-webkit-scrollbar-thumb {
            background: #374151;
            border-radius: 10px;
        }

        /* ==================================
           RESPONSIVE
        ================================== */

        @media (max-width: 768px) {

            .page-title {
                font-size: 27px;
            }

            .hero-title {
                font-size: 24px;
            }

            .hero-card {
                padding: 22px;
            }

            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# REUSABLE UI ELEMENTS
# ==========================================

def render_brand():
    """
    Display the ActionVision AI brand.
    """

    st.markdown(
        """
        <div class="brand-title">
            Action<span class="brand-accent">Vision</span> AI
        </div>

        <div class="brand-subtitle">
            INTELLIGENT VIDEO ANALYTICS
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title, subtitle):
    """
    Display a consistent page heading.
    """

    st.markdown(
        f"""
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    """
    Display the application footer.
    """

    st.markdown(
        """
        <div class="app-footer">
            ActionVision AI · Powered by VideoMAE
            <br>
            Built with Python, PyTorch and Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )
