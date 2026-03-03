# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 19:04:50 2025

@author: Sonal
"""
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load Data
df = pd.read_csv("Hotel Reservations.csv")  

# Identify Categorical Columns
categorical_features = df.select_dtypes(include=['object']).columns.tolist()
categorical_features.remove("booking_status")  # Target column should not be encoded here

# Apply Label Encoding
label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Store encoders for later decoding if needed

# Define Features & Target
X = df.drop(columns=["booking_status"])  
y = df["booking_status"]  

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# ---- Streamlit UI ----
st.title("Hotel Cancellation Prediction")

# User Inputs
user_inputs = {}
for col in X.columns:
    if col in categorical_features:
        user_inputs[col] = st.selectbox(f"{col}", df[col].unique())  
    else:
        user_inputs[col] = st.number_input(f"{col}", float(df[col].min()), float(df[col].max()))

# Convert user input to dataframe
if st.button("Predict Cancellation"):
    input_df = pd.DataFrame([user_inputs])

    # Encode categorical features with error handling for unseen labels
    for col in categorical_features:
        if col in label_encoders:
            le = label_encoders[col]
            input_df[col] = input_df[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)  # Assign -1 for unseen values

    # Make Prediction
    prediction = rf_model.predict(input_df)
    st.write("Prediction:", "Cancelled" if prediction[0] == 1 else "Not Cancelled")
