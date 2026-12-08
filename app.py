import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Rental Demand Predictor", page_icon="🚲", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "bike_model.pkl")
    encoder = joblib.load(MODEL_DIR / "encoder.pkl")
    with open(MODEL_DIR / "features.json", "r", encoding="utf-8") as f:
        feature_columns = json.load(f)
    return model, encoder, feature_columns

st.title("🚲 Bike-Sharing Rental Demand Prediction")
st.write(
    "Enter the date, time, and weather conditions to estimate the total number "
    "of bikes likely to be rented."
)
st.info("Temperature, feels-like temperature, humidity, and windspeed use the dataset's normalized 0–1 scale.")

try:
    model, encoder, feature_columns = load_artifacts()
except Exception as exc:
    st.error("Could not load the saved model files. Check that the model folder contains bike_model.pkl, encoder.pkl, and features.json.")
    st.exception(exc)
    st.stop()

with st.form("prediction_form"):
    st.subheader("Date and time")
    c1, c2, c3 = st.columns(3)
    with c1:
        year_label = st.selectbox("Year", [2011, 2012], index=1)
        month = st.selectbox("Month", list(range(1, 13)), index=5)
    with c2:
        day = st.selectbox("Day of month", list(range(1, 32)), index=14)
        hour = st.slider("Hour", min_value=0, max_value=23, value=8)
    with c3:
        weekday = st.selectbox("Weekday (0 = Sunday, 6 = Saturday)", list(range(7)), index=1)

    st.subheader("Calendar conditions")
    c4, c5, c6 = st.columns(3)
    with c4:
        season = st.selectbox("Season", ["springer", "summer", "fall", "winter"])
    with c5:
        holiday = st.selectbox("Holiday?", ["No", "Yes"])
    with c6:
        workingday = st.selectbox("Working day?", ["Working Day", "No work"])

    st.subheader("Weather conditions")
    c7, c8 = st.columns(2)
    with c7:
        weathersit = st.selectbox("Weather", ["Clear", "Mist", "Light Snow", "Heavy Rain"])
        temp = st.slider("Temperature (normalized)", 0.0, 1.0, 0.50, 0.01)
        atemp = st.slider("Feels-like temperature (normalized)", 0.0, 1.0, 0.50, 0.01)
    with c8:
        humidity = st.slider("Humidity (normalized)", 0.0, 1.0, 0.60, 0.01)
        windspeed = st.slider("Windspeed (normalized)", 0.0, 1.0, 0.20, 0.01)

    submitted = st.form_submit_button("Predict bike demand", type="primary", use_container_width=True)

if submitted:
    categorical_input = pd.DataFrame([{
        "season": season,
        "holiday": holiday,
        "workingday": workingday,
        "weathersit": weathersit,
    }])

    encoded_array = encoder.transform(categorical_input)
    encoded_columns = encoder.get_feature_names_out(
        ["season", "holiday", "workingday", "weathersit"]
    )
    encoded_df = pd.DataFrame(encoded_array, columns=encoded_columns)

    numeric_df = pd.DataFrame([{
        "year": float(year_label),
        "month": float(month),
        "hour": int(hour),
        "weekday": int(weekday),
        "temp": float(temp),
        "atemp": float(atemp),
        "humidity": float(humidity),
        "windspeed": float(windspeed),
        "day": int(day),
    }])

    model_input = pd.concat([numeric_df, encoded_df], axis=1)
    model_input = model_input.reindex(columns=feature_columns, fill_value=0)
    prediction = float(np.asarray(model.predict(model_input)).ravel()[0])
    prediction = max(0, int(round(prediction)))

    st.success("Prediction completed!")
    st.metric("Estimated total bike rentals", f"{prediction:,} bikes")
    st.caption("This is a machine-learning estimate based on the model trained in your notebook.")
