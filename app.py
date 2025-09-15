import numpy as np
import pandas as pd
import joblib
import streamlit as st

# -------------------------------
# Load required models and scaler
# -------------------------------
try:
    model = joblib.load("linear_regression_model.pkl")
    scaler = joblib.load("scaler.pkl")
except FileNotFoundError:
    st.error("❌ Model or scaler file not found. Please make sure 'linear_regression_model.pkl' and 'scaler.pkl' are in the same directory.")
    st.stop()

# -------------------------------
# Streamlit App UI
# -------------------------------
st.set_page_config(page_title="Ocean Acidification Prediction App", layout="wide")
st.title("🌊 Ocean Acidification Prediction App")
st.markdown("Predict Ocean Acidification (pH levels) based on various parameters.")

# Load the dataset for preview
try:
    df = pd.read_csv('C:/Users/vikra/OneDrive/Documents/ocean-acidification-data.csv')
except FileNotFoundError:
    st.warning("⚠️ Data file not found. Only prediction will work.")
    df = None

# -------------------------------
# Data Preview Section
# -------------------------------
if df is not None:
    st.header("📊 Data Preview")
    st.write("First few rows of the dataset:")
    st.dataframe(df.head())

    if 'year' in df.columns and 'Ocean_acidification(in_PH)' in df.columns:
        df_sorted = df.sort_values('year')
        df_plot = df_sorted.set_index('year')
        st.subheader("📈 Ocean Acidification Over Time")
        st.line_chart(df_plot['Ocean_acidification(in_PH)'])

# -------------------------------
# Model Input Section
# -------------------------------
st.header("⚙️ Model Input")
st.write("Set the input values below to predict Ocean Acidification (pH).")

# Define input fields
year = st.number_input("Year", min_value=1900, max_value=2100, value=2025, step=1)
gas = st.number_input("Gas (TWh, direct energy)", value=5000.0, step=100.0)
oil = st.number_input("Oil (TWh, direct energy)", value=6000.0, step=100.0)
coal = st.number_input("Coal (TWh, direct energy)", value=7000.0, step=100.0)
nuclear = st.number_input("Nuclear (% of direct primary energy)", min_value=0.0, max_value=100.0, value=10.0, step=0.1)
renewables = st.number_input("Renewables (% of direct primary energy)", min_value=0.0, max_value=100.0, value=15.0, step=0.1)
fossil = st.number_input("Fossil Fuels (% of direct primary energy)", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
Annual_GHG = st.number_input("Annual GHG Emission (billion tons)", value=30.0, step=0.1)
Global_avg_temp = st.number_input("Global Average Temperature (°C anomaly)", value=1.2, step=0.01)
Global_warm_cont = st.number_input("Global Warming Contribution from Fossil Fuels (fraction)", value=0.7, step=0.01)
CO2_emissions = st.number_input("CO2 Emissions from Fossil Fuels (billion tons)", value=35.0, step=0.1)
Deaths = st.number_input("Deaths from Natural Disasters", value=1000, step=1)

# -------------------------------
# Prepare input for prediction
# -------------------------------
input_data = pd.DataFrame({
    'year': [year],
    'Gas(TWh,direct energy)': [gas],
    'Oil(TWh,direct energy)': [oil],
    'Cole(TWh,direct energy)': [coal],
    'Nuclear (% direct primary energy)': [nuclear],
    'Renewables (% direct primary energy)': [renewables],
    'Fossil fuels (% direct primary energy)': [fossil],
    'Annual_GHG_emision_(in_billion_tons)': [Annual_GHG],
    'Global_average_temperature': [Global_avg_temp],
    'Global_warming_contribution_from_fossil_fuels': [Global_warm_cont],
    'Co2_emissions_from_fossil_fuels(in billion tons)': [CO2_emissions],
    'number_death_from_natural_disasters': [Deaths]
})

# Scale inputs & predict
X_input = scaler.transform(input_data)
prediction = model.predict(X_input)[0]

# -------------------------------
# Prediction Result
# -------------------------------
st.header("🎯 Prediction Result")
st.metric(label="Predicted Ocean pH", value=f"{prediction:.3f}")
