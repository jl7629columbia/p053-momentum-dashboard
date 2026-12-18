"""p053 public website: one entry point for both pages, with sidebar navigation.

Run locally:  python -m streamlit run app/main.py
"""
from pathlib import Path
import streamlit as st

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="p053 · Momentum strategies", page_icon="📉", layout="wide", initial_sidebar_state="expanded")

pages = [st.Page(HERE / "dashboard.py", title="Final report", icon="📈", url_path="report", default=True),
         st.Page(HERE / "research_review.py", title="Occudo technical review", icon="🧪", url_path="review")]
page = st.navigation(pages, position="sidebar")
with st.sidebar:
    st.markdown('<div class="sb-title">IEOR E4511 · p053</div>'
                '<div class="sb-sub">Portfolio Hedging and Timing for Momentum Strategies</div>', unsafe_allow_html=True)
    st.caption("Final report: results in sections A–F, numbers from the final report. "
               "Occudo technical review: seven workstreams with methods, issues and follow-ups.")
    st.caption("Summary results only: monthly series and result tables. No licensed daily or stock-level data.")
    st.caption("Release: final, December 17, 2026 · matches the 39-page final report (PDF in the code repository).")
page.run()
