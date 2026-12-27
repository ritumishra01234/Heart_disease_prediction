import streamlit as st
import pandas as pd
import joblib

model = joblib.load('logistic_regression_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')

st.title("Heart Stroke Prediction by ritu")
st.markdown("Provide the following details to check your heart stroke risk:")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain = st.selectbox("Chest pain type", [1, 2, 3, 4])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
thal = st.selectbox("Thalassemia", [3, 6, 7])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)

if st.button("Predict"):
    raw_input = {
        "age": age,
        "sex": 1 if sex == "Male" else 0,
        "chest pain type": chest_pain,
        'resting_bp': resting_bp,
        'cholestoral': cholesterol,
        'fasting blood sugar': fasting_bs,
        'max heart rate': max_hr,
        'thal': thal
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
         st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")