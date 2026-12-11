"""p053 public website: one entry point for both pages, with sidebar navigation.

Run locally:  python -m streamlit run app/main.py
"""
from pathlib import Path
import streamlit as st

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="p053 · Momentum strategies", page_icon="📉", layout="wide", initial_sidebar_state="expanded")

pages = [st.Page(HERE / "dashboard.py", title="Final presentation", icon="📈", url_path="presentation", default=True),
         st.Page(HERE / "research_review.py", title="Occudo technical review", icon="🧪", url_path="review")]
page = st.navigation(pages, position="sidebar")
with st.sidebar:
    st.markdown('<div class="sb-title">IEOR E4511 · p053</div>'
                '<div class="sb-sub">Portfolio Hedging and Timing for Momentum Strategies</div>', unsafe_allow_html=True)
    st.caption("Final presentation: sections A–F, following the final report. "
               "Occudo technical review: seven workstreams with methods, issues and follow-ups.")
    st.caption("Summary results only: monthly series and result tables. No licensed daily or stock-level data.")
page.run()
