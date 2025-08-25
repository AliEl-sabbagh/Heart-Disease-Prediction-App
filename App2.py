import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("/content/tuned_decision_tree_pipeline.pkl")

st.title("❤️ Heart Disease Prediction App")
st.write("Fill in the details below to predict heart disease risk.")

# Feature inputs (6 important features)
cp = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=120)
exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0–3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])

# Convert categorical to numerical (same encoding as training dataset)
cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
exang_map = {"No": 0, "Yes": 1}
thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}

features = [[
    cp_map[cp],
    thalach,
    exang_map[exang],
    oldpeak,
    ca,
    thal_map[thal]
]]

# Prediction
if st.button("🔍 Predict"):
    prediction = model.predict(features)[0]
    if prediction == 1:
        st.error("⚠️ The model predicts: **High Risk of Heart Disease**")
    else:
        st.success("✅ The model predicts: **Low Risk of Heart Disease**")
