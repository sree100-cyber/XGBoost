import streamlit as st
import pickle
import pandas as pd
import numpy as np

with open("xgb_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title(" California Housing Price Predictor")
st.write("Enter the details below to estimate the **median house value**")

longitude = st.number_input("Longitude", value=-118.5)
latitude = st.number_input("Latitude", value=34.2)
housing_median_age = st.number_input("Housing Median Age", value=30)
total_rooms = st.number_input("Total Rooms", value=4000)
total_bedrooms = st.number_input("Total Bedrooms", value=800)
population = st.number_input("Population", value=1500)
households = st.number_input("Households", value=500)
median_income = st.number_input("Median Income (in 10k USD)", value=5.0)

ocean_proximity = st.selectbox(
    "Ocean Proximity",
    ["INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
)

ocean_cols = ["ocean_proximity_INLAND", "ocean_proximity_ISLAND",
              "ocean_proximity_NEAR BAY", "ocean_proximity_NEAR OCEAN"]
ocean_data = {col: 0 for col in ocean_cols}
ocean_data[f"ocean_proximity_{ocean_proximity}"] = 1

input_data = {
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    **ocean_data
}

df_input = pd.DataFrame([input_data])

if st.button("Predict"):
    df_input_scaled = scaler.transform(df_input)
    prediction = model.predict(df_input_scaled)[0]
    st.success(f"Predicted Median House Value: **${prediction:,.2f}**")
