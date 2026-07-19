import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from frontend.user.app import main as user_main
from frontend.admin.admin import main as admin_main


st.set_page_config(
    page_title="Eshwar AI",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.sidebar.title("💧 Eshwar AI")

portal = st.sidebar.radio(
    "Portal",
    [
        "🧑 User Portal",
        "🛡 Governance Console",
    ],
)

if portal == "🧑 User Portal":
    user_main()
else:
    admin_main()