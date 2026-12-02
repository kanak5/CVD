"""Streamlit demo. Run: streamlit run app.py"""
import json

import streamlit as st

from src import config
from src.predict import load_artifact, predict_one

st.set_page_config(page_title="CVD Detection", page_icon="❤️", layout="wide")
st.title("Cardiovascular Disease Detection")
st.caption("Educational project. Not a medical diagnosis.")

try:
    art = load_artifact()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

tab_predict, tab_perf = st.tabs(["Predict", "Model performance"])

with tab_predict:
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 18, 100, 54)
    sex = c2.selectbox("Sex", ["M", "F"])
    cp = c3.selectbox("Chest pain type", ["ASY", "ATA", "NAP", "TA"],
                      help="ASY=asymptomatic, ATA=atypical angina, NAP=non-anginal, TA=typical angina")
    bp = c1.number_input("Resting BP (mm Hg)", 0, 300, 130)
    chol = c2.number_input("Cholesterol (mg/dl, 0 = unknown)", 0, 700, 220)
    fbs = c3.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1])
    ecg = c1.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    hr = c2.number_input("Max heart rate", 40, 250, 140)
    ang = c3.selectbox("Exercise-induced angina", ["N", "Y"])
    old = c1.number_input("Oldpeak (ST depression)", -3.0, 8.0, 1.0, step=0.1)
    slope = c2.selectbox("ST slope", ["Up", "Flat", "Down"])

    if st.button("Predict risk", type="primary"):
        res = predict_one({
            "Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": bp,
            "Cholesterol": chol, "FastingBS": fbs, "RestingECG": ecg,
            "MaxHR": hr, "ExerciseAngina": ang, "Oldpeak": old, "ST_Slope": slope,
        })
        m1, m2 = st.columns(2)
        m1.metric("Estimated risk", f"{res['risk_probability']:.1%}")
        m2.metric("Risk level", res["risk_level"].upper())
        st.progress(min(res["risk_probability"], 1.0))
        (st.error if res["prediction"] else st.success)(
            "Flagged as likely cardiovascular disease" if res["prediction"]
            else "Not flagged")
        with st.expander("Details"):
            st.json(res)

with tab_perf:
    m = art["metrics"]
    st.write(f"**Model:** {art['model_name']}  |  **Trained:** {art['trained_at']}")
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", m["roc_auc"], help=f"95% CI {m['roc_auc_95ci']}")
    b.metric("Recall", m["recall_sensitivity"])
    c.metric("Specificity", m["specificity"])
    d.metric("Precision", m["precision"])
    out = config.OUT_DIR
    for img in ["roc_pr.png", "confusion_matrix.png", "feature_importance.png",
                "model_comparison.png", "learning_curve.png", "calibration.png"]:
        if (out / img).exists():
            st.image(str(out / img), caption=img.replace("_", " ").replace(".png", "").title())
