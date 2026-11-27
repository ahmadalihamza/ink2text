import streamlit as st

from src.config import ROOT
from src.interface import about, analytics, comparison_page, dashboard, lab, recognition

st.set_page_config(page_title="Ink2Text AI", page_icon="✒️", layout="wide")
st.html(f"<style>{(ROOT / 'assets/lab.css').read_text(encoding='utf-8')}</style>")

recognition_page = st.Page(recognition, title="Recognition", icon=":material/ink_pen:",
                           url_path="recognition")


def home():
    dashboard(recognition_page)


pages = [
    st.Page(home, title="Dashboard", icon=":material/dashboard:", default=True),
    recognition_page,
    st.Page(lab, title="AI Processing Lab", icon=":material/experiment:", url_path="lab"),
    st.Page(comparison_page, title="Model Comparison", icon=":material/compare:", url_path="comparison"),
    st.Page(analytics, title="Training & Analytics", icon=":material/monitoring:", url_path="analytics"),
    st.Page(about, title="About", icon=":material/info:", url_path="about"),
]
page = st.navigation(pages, position="hidden")
with st.sidebar:
    st.html('<div class="lab-brand"><div class="lab-mark" aria-hidden="true">IT</div>'
            '<div><strong>Ink2Text AI</strong><small>Handwriting research lab</small></div></div>')
    for item in pages:
        st.page_link(item, label=item.title, icon=item.icon)
    st.divider()
    st.caption("CSC-342 · Fall 2026")
page.run()
