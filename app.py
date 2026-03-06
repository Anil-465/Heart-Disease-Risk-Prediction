import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Heart Risk — ClearInsight", layout="wide", page_icon="❤️")

# --- Load saved artifacts with friendly errors ---
try:
    model = joblib.load("knn_heart_model.pkl")
    scaler = joblib.load("heart_scaler.pkl")
    expected_columns = joblib.load("heart_columns.pkl")
except Exception as e:
    st.set_page_config(page_title="Heart Risk — Missing files")
    st.title("Heart Risk — Configuration Error")
    st.error("Model or preprocessing files not found. Make sure knn_heart_model.pkl, heart_scaler.pkl and heart_columns.pkl exist in the app folder.")
    st.exception(e)
    st.stop()


# --- Stylish header ---
st.markdown(
    """
    <div style='background:linear-gradient(90deg,#ff6b6b,#f6d365);padding:18px;border-radius:10px'>
      <h1 style='color:white;margin:0;padding:0'>Heart Disease Risk — ClearInsight</h1>
      <p style='color:rgba(255,255,255,0.9);margin:6px 0 0 0'>A concise, modern interface to assess your heart disease risk.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- Layout: input panel and results panel ---
left, right = st.columns([1, 1.2])

with left:
    st.header("Your Details")
    age = st.slider("Age", 18, 100, 40, help="Age in years")
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 250, 120, help="Typical resting systolic pressure")
    cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200, help="Total serum cholesterol")
    max_hr = st.slider("Max Heart Rate Achieved", 60, 220, 150, help="Highest heart rate achieved during exercise")
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, step=0.1, help="Depression induced by exercise relative to rest")

with right:
    st.header("Clinical Factors")
    sex = st.selectbox("Sex", ["M", "F"], help="Biological sex")
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"], help="Typical/atypical angina or asymptomatic")
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], help="0 = No, 1 = Yes")
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"], help="Electrocardiographic results")
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"], help="N = No, Y = Yes")
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"], help="Slope of the peak exercise ST segment")


# --- Predict action and result display ---
cols = st.columns([0.6, 1, 0.6])
with cols[1]:
    predict_btn = st.button("Predict Risk", use_container_width=True)

if predict_btn:
    # Build input vector
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1,
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    # Prediction and probability (if available)
    try:
        proba = model.predict_proba(scaled_input)[0][1]
    except Exception:
        proba = float(model.predict(scaled_input)[0])

    risk_pct = round(float(proba) * 100, 1)

    # Visual result block
    st.markdown("---")
    rcol1, rcol2 = st.columns([1, 2])
    with rcol1:
        st.metric(label="Estimated Risk", value=f"{risk_pct}%")
        st.progress(min(1.0, float(proba)))
    with rcol2:
        if proba >= 0.6:
            st.error("⚠️ High risk of heart disease — consult a clinician.")
        elif proba >= 0.3:
            st.warning("⚠️ Moderate risk — consider lifestyle changes and screening.")
        else:
            st.success("✅ Low risk — maintain a healthy lifestyle.")

    # Short, precise guidance
    st.markdown("**Recommendations (concise):**")
    if proba >= 0.6:
        st.markdown("- See a cardiologist for further testing (ECG, stress test, imaging).")
        st.markdown("- Address modifiable risks: BP, cholesterol, smoking, physical activity.")
    elif proba >= 0.3:
        st.markdown("- Discuss results with your primary care provider.")
        st.markdown("- Lifestyle: diet, regular exercise, monitor BP and cholesterol.")
    else:
        st.markdown("- Keep routines: regular checkups, maintain activity and balanced diet.")

    # Details expander for transparency
    with st.expander("Show input & model details"):
        st.subheader("Input features")
        st.dataframe(input_df.T, use_container_width=True)
        st.subheader("Scaled input (first 10 values)")
        st.write(np.round(scaled_input.flatten()[:10], 4))
        st.write({"probability": proba, "prediction_label": int(proba >= 0.5)})

    st.markdown("---")
    st.caption("Model: KNN (pretrained). This tool provides estimates and is not a medical diagnosis.")
