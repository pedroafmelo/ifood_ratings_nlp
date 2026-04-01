# -*- coding: UTF-8 -*-
"""Entry point — App Streamlit de Reviews da Hamburgueria"""

from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="🍔 Reviews Dashboard",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_PATH    = Path(__file__).resolve().parent.parent
DATA_PATH   = APP_PATH / "data"
MODELS_PATH = APP_PATH / "outputs" / "models"

DATA_PATH.mkdir(exist_ok=True)

from simulation import SimulationPage
from dashboard  import DashboardPage

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🍔 Reviews App")
    st.markdown("---")
    page = st.radio(
        "Navegação",
        ["📊 Dashboard", "✍️ Simular Avaliação"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("Projeto NLP — Modelagem de Dados não Estruturados")

# ── Routing ───────────────────────────────────────────────────────────────────

if page == "📊 Dashboard":
    DashboardPage(DATA_PATH, MODELS_PATH)()

elif page == "✍️ Simular Avaliação":
    SimulationPage(DATA_PATH)()