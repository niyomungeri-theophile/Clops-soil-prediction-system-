import streamlit as st
import numpy as np
import pandas as pd
import joblib

# -------------------------------
# Load Trained Model
# -------------------------------
try:
    model = joblib.load("clopsprediction.pkl")  # your saved model
except FileNotFoundError:
    st.error("❌ Error: clopsprediction.pkl file not found!")
    model = None

# -------------------------------
# Load Dataset for Ranges
# -------------------------------
try:
    df = pd.read_csv("Crop_recommendation.csv")
except FileNotFoundError:
    st.warning("⚠️ Dataset not found. Input ranges will not be shown.")
    df = None

# -------------------------------
# Page Title & Info Section
# -------------------------------
st.title("🌾 Crop Recommendation Dashboard")

st.info(
    """
    ### System designed to help farmers predict suitable crops based on soil parameters  
    Developed by **Eng. Theophile**, supported by **Eshuli TV Ltd.**  
    🌱 *Enter soil and environmental parameters below to get the recommended crop.*
    """
)

# -------------------------------
# Function to get min & max range
# -------------------------------
def get_range(feature):
    if df is not None and feature in df.columns:
        return round(df[feature].min(), 2), round(df[feature].max(), 2)
    else:
        return None, None

# -------------------------------
# Input Fields
# -------------------------------
col1, col2, col3 = st.columns(3)
N_min, N_max = get_range("N")
N = col1.number_input(f"Nitrogen (N) [{N_min} - {N_max}]", value=N_min if N_min else 0, step=1)

P_min, P_max = get_range("P")
P = col2.number_input(f"Phosphorus (P) [{P_min} - {P_max}]", value=P_min if P_min else 0, step=1)

K_min, K_max = get_range("K")
K = col3.number_input(f"Potassium (K) [{K_min} - {K_max}]", value=K_min if K_min else 0, step=1)

col4, col5, col6 = st.columns(3)
temp_min, temp_max = get_range("temperature")
temperature = col4.number_input(f"Temperature (°C) [{temp_min} - {temp_max}]", value=temp_min if temp_min else 25.0, step=0.1)

hum_min, hum_max = get_range("humidity")
humidity = col5.number_input(f"Humidity (%) [{hum_min} - {hum_max}]", value=hum_min if hum_min else 50.0, step=0.1)

ph_min, ph_max = get_range("ph")
ph = col6.number_input(f"Soil pH [{ph_min} - {ph_max}]", value=ph_min if ph_min else 6.5, step=0.1)

rain_min, rain_max = get_range("rainfall")
rainfall = st.number_input(f"Rainfall (mm) [{rain_min} - {rain_max}]", value=rain_min if rain_min else 100.0, step=0.1)

# -------------------------------
# Range Checking
# -------------------------------
out_of_range = False
if df is not None:
    if N < N_min or N > N_max: out_of_range = True
    if P < P_min or P > P_max: out_of_range = True
    if K < K_min or K > K_max: out_of_range = True
    if temperature < temp_min or temperature > temp_max: out_of_range = True
    if humidity < hum_min or humidity > hum_max: out_of_range = True
    if ph < ph_min or ph > ph_max: out_of_range = True
    if rainfall < rain_min or rainfall > rain_max: out_of_range = True

if out_of_range:
    st.warning("⚠️ Some inputs are outside the recommended range from the dataset!")

# -------------------------------
# Explanation Function
# -------------------------------
def explain_prediction(crop, N, P, K, temperature, humidity, ph, rainfall):
    """Simple rule-based reasoning for explanation"""
    if crop.lower() == "rice":
        return f"Rice grows best in **warm and humid** conditions with **high rainfall ({rainfall} mm)** and **moderate nitrogen ({N})**."
    elif crop.lower() == "maize":
        return f"Maize prefers **moderate rainfall** and **well-drained soil** with **balanced NPK ({N}, {P}, {K})** values."
    elif crop.lower() == "chickpea":
        return f"Chickpea thrives in **dry conditions** with **low humidity ({humidity}%)** and **moderate temperature ({temperature}°C)**."
    elif crop.lower() == "kidneybeans":
        return f"Kidney beans prefer **cool temperatures ({temperature}°C)**, **moderate rainfall**, and **neutral soil pH ({ph})**."
    elif crop.lower() == "cotton":
        return f"Cotton grows well in **warm climates** with **low humidity** and **balanced nitrogen ({N})**."
    else:
        return f"The model suggests **{crop}** based on your soil and climate parameters."

# -------------------------------
# Prediction Section
# -------------------------------
st.subheader("🔍 Predict Suitable Crop")

if st.button("Predict Crop"):
    if model is not None:
        try:
            # Convert all inputs to float to avoid string errors
            input_data = np.array([[float(N), float(P), float(K),
                                    float(temperature), float(humidity),
                                    float(ph), float(rainfall)]])

            # Make prediction
            prediction = model.predict(input_data)
            crop_name = str(prediction[0]).capitalize()

            # Show results and explanation
            st.success("🎉 Congratulations! Thank you for using this system. I wish you success in your farming journey!")
            st.success(f"✅ Recommended Crop: **{crop_name}**")
            st.info("🧠 " + explain_prediction(crop_name, N, P, K, temperature, humidity, ph, rainfall))
            st.balloons()

        except ValueError as e:
            st.error(f"⚠️ Invalid input: Please enter only numbers.\n\nDetails: {e}")
        except Exception as e:
            st.error(f"⚠️ Error during prediction: {e}")
    else:
        st.error("❌ Model not loaded. Please ensure your model file is available.")
