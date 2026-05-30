import streamlit as st
import pandas as pd
import numpy as np

import joblib

# --------------------------
# Load model and preprocessors
# --------------------------


import tensorflow as tf


model = tf.keras.models.load_model(
    "churn_model.h5",
    compile=False
)

scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# --------------------------
# App title
# --------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

st.title("📞 AI-Powered Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer will churn."
)

# --------------------------
# User Inputs
# --------------------------

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

SeniorCitizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

Partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)

Dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)

tenure = st.slider(
    "Tenure (Months)",
    0,
    72,
    12
)

PhoneService = st.selectbox(
    "Phone Service",
    ["Yes", "No"]
)

MultipleLines = st.selectbox(
    "Multiple Lines",
    [
        "No",
        "Yes",
        "No phone service"
    ]
)

InternetService = st.selectbox(
    "Internet Service",
    [
        "DSL",
        "Fiber optic",
        "No"
    ]
)

OnlineSecurity = st.selectbox(
    "Online Security",
    [
        "Yes",
        "No",
        "No internet service"
    ]
)

OnlineBackup = st.selectbox(
    "Online Backup",
    [
        "Yes",
        "No",
        "No internet service"
    ]
)

DeviceProtection = st.selectbox(
    "Device Protection",
    [
        "Yes",
        "No",
        "No internet service"
    ]
)

TechSupport = st.selectbox(
    "Tech Support",
    [
        "Yes",
        "No",
        "No internet service"
    ]
)

StreamingTV = st.selectbox(
    "Streaming TV",
    [
        "Yes",
        "No",
        "No internet service"
    ]
)

StreamingMovies = st.selectbox(
    "Streaming Movies",
    [
        "Yes",
        "No",
        "No internet service"
    ]
)

Contract = st.selectbox(
    "Contract",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)

PaperlessBilling = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

MonthlyCharges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=50.0
)

TotalCharges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

# --------------------------
# Prediction
# --------------------------

if st.button("Predict Churn"):

    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    # Encode categorical columns

    for col in input_data.columns:

        if col in label_encoders:

            input_data[col] = (
                label_encoders[col]
                .transform(input_data[col])
            )

    # Scale

    input_scaled = scaler.transform(
        input_data
    )

    prediction = model.predict(
        input_scaled
    )

    probability = prediction[0][0]

    st.subheader("Prediction Result")

    st.write(
        f"Churn Probability: {probability:.2%}"
    )

    if probability > 0.5:
        st.error(
            "Customer likely to churn ❌"
        )
    else:
        st.success(
            "Customer likely to stay ✅"
        )