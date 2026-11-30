
"""
ActionVision AI
Application Entry Point

Run using:
    streamlit run app.py
"""

import streamlit as st

from config import (
    APP_TITLE,
    APP_ICON,
    LAYOUT,
    SIDEBAR_STATE,
)

from app.dashboard import run_dashboard


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=LAYOUT,
    initial_sidebar_state=SIDEBAR_STATE,
)


# ==========================================
# APPLICATION
# ==========================================

def main():
    """
    Start ActionVision AI.
    """

    run_dashboard()


if __name__ == "__main__":
    main()
