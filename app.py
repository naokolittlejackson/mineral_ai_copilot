from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

from src.recommend import generate_recommendations
from src.rag_utils import load_vectorstore

# ---------------------------
# Paths
# ---------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------
# Page setup
# ---------------------------
st.set_page_config(page_title="Mineral Process AI Copilot", layout="wide")

st.title("Mineral Process AI Copilot")
st.write(
    "Predict process outcomes, generate operating recommendations, and search SOPs and incident logs."
)

# ---------------------------
# Load models
# ---------------------------
recovery_model = joblib.load(MODELS_DIR / "recovery_model.pkl")
impurity_model = joblib.load(MODELS_DIR / "impurity_model.pkl")
energy_model = joblib.load(MODELS_DIR / "energy_model.pkl")
risk_model = joblib.load(MODELS_DIR / "risk_model.pkl")

# ---------------------------
# Tabs
# ---------------------------
tab1, tab2 = st.tabs(["Process Copilot", "Engineering Assistant"])

with tab1:
    st.header("Process Prediction and Recommendation")

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.slider("Temperature (°C)", 60.0, 110.0, 92.0)
        ph = st.slider("pH", 5.5, 8.5, 6.7)
        flow_rate = st.slider("Flow Rate (L/min)", 80.0, 160.0, 130.0)
        pressure = st.slider("Pressure (bar)", 2.0, 8.5, 6.2)

    with col2:
        reagent_dose = st.slider("Reagent Dose (mg/L)", 20.0, 80.0, 45.0)
        feed_grade = st.slider("Feed Grade (%)", 1.0, 4.0, 2.4)
        particle_size = st.slider("Particle Size (microns)", 70.0, 160.0, 115.0)

    input_data = {
        "temperature": temperature,
        "ph": ph,
        "flow_rate": flow_rate,
        "pressure": pressure,
        "reagent_dose": reagent_dose,
        "feed_grade": feed_grade,
        "particle_size": particle_size
    }

    if st.button("Run Process Copilot"):
        results = generate_recommendations(
            input_data,
            recovery_model,
            impurity_model,
            energy_model,
            risk_model
        )

        baseline = results["baseline"]
        recommended_settings = results["recommended_settings"]
        recommended_outcomes = results["recommended_outcomes"]

        st.subheader("Baseline Predicted Outcomes")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recovery %", baseline["recovery_pct"])
        m2.metric("Impurity %", baseline["impurity_pct"])
        m3.metric("Energy (kWh)", baseline["energy_kwh"])
        m4.metric("Risk Flag", baseline["risk_flag"])

        st.subheader("Recommended Settings")
        st.json(recommended_settings)

        st.subheader("Recommended Predicted Outcomes")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric(
            "Recovery %",
            recommended_outcomes["recovery_pct"],
            delta=round(recommended_outcomes["recovery_pct"] - baseline["recovery_pct"], 2)
        )
        r2.metric(
            "Impurity %",
            recommended_outcomes["impurity_pct"],
            delta=round(recommended_outcomes["impurity_pct"] - baseline["impurity_pct"], 2)
        )
        r3.metric(
            "Energy (kWh)",
            recommended_outcomes["energy_kwh"],
            delta=round(recommended_outcomes["energy_kwh"] - baseline["energy_kwh"], 2)
        )
        r4.metric(
            "Risk Flag",
            recommended_outcomes["risk_flag"],
            delta=recommended_outcomes["risk_flag"] - baseline["risk_flag"]
        )

with tab2:
    st.header("Engineering Assistant")

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = load_vectorstore()

    query = st.text_input("Ask about SOPs, incidents, maintenance, or process conditions")

    if st.button("Search Engineering Docs") and query.strip():
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(query)

        st.subheader("Retrieved Context")
        for i, doc in enumerate(docs, start=1):
            st.markdown(f"**Result {i}**")
            st.write(doc.page_content)
            st.markdown("---")