import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(
    page_title="🔥 Forest Fire Risk Prediction",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🔥 Algerian Forest Fire Risk Predictor")
st.markdown("Predict Fire Weather Index (FWI) using machine learning")
st.markdown("---")

# Sidebar information
with st.sidebar:
    st.markdown("### 🔥 PROJECT INFO")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Accuracy", "82%", "R² Score")
    with col2:
        st.metric("Model", "LassoCV", "5-Fold CV")
    
    st.divider()
    
    st.markdown("""
    **Purpose:** Predict Forest Fire Weather Index (FWI) for early detection and risk assessment.
    
    **Region:** Algeria (Bejaia & Sidi Bel Abbes)
    
    **Input Features (9):**
    - 🌡️ Temperature, RH
    - 💧 Rainfall, Wind Speed
    - 🔥 Fire Codes: FFMC, DMC, ISI
    - 📍 Classification, Region
    """)
    
    st.divider()
    
    st.markdown("**Status**: ✅ Production Ready")
    st.markdown("**Last Updated**: 2025")

# Main content
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🌡️ Environmental Factors")
    
    temperature = st.slider(
        "Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=25.0,
        step=0.5
    )
    
    humidity = st.slider(
        "Humidity (%)",
        min_value=0,
        max_value=100,
        value=60,
        step=1
    )
    
    wind_speed = st.slider(
        "Wind Speed (km/h)",
        min_value=0.0,
        max_value=50.0,
        value=5.0,
        step=0.5
    )
    
    rainfall = st.slider(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=50.0,
        value=0.0,
        step=0.5
    )

with col2:
    st.markdown("### 🔥 Fire Indices")
    
    ffmc = st.slider(
        "FFMC",
        min_value=0,
        max_value=100,
        value=60,
        step=1,
        help="Fine Fuel Moisture Code"
    )
    
    dmc = st.slider(
        "DMC",
        min_value=0,
        max_value=300,
        value=100,
        step=5,
        help="Duff Moisture Code"
    )
    
    isi = st.slider(
        "ISI",
        min_value=0,
        max_value=50,
        value=10,
        step=1,
        help="Initial Spread Index"
    )
    
    classes = st.selectbox(
        "Classification",
        options=[0, 1],
        format_func=lambda x: "Not Fire" if x == 0 else "Fire"
    )
    
    region = st.selectbox(
        "Region",
        options=[0, 1],
        format_func=lambda x: "Bejaia" if x == 0 else "Sidi Bel Abbes"
    )

# Prediction
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    predict_btn = st.button("🎯 PREDICT FWI", use_container_width=True)

if predict_btn:
    try:
        # Load trained model and scaler
        with open("models/lin_reg_algerian.pkl", "rb") as f:
            model = pickle.load(f)
        
        with open("models/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        
        # Prepare input data (9 features): [Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]
        input_data = np.array([[
            temperature, humidity, wind_speed, rainfall,
            ffmc, dmc, isi, classes, region
        ]])
        
        # Scale and predict
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        
        # Display results
        st.success("✅ Prediction Complete!")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="Fire Weather Index",
                value=f"{prediction:.2f}",
            )
        
        with col2:
            risk_level = "🔴 HIGH" if prediction > 10 else "🟡 MEDIUM" if prediction > 5 else "🟢 LOW"
            st.metric(
                label="Risk Level",
                value=risk_level,
            )
        
        with col3:
            st.metric(
                label="Accuracy",
                value="82%",
                help="R² Score"
            )
        
        st.divider()
        
        if prediction < 5:
            st.success("🟢 **LOW RISK** - Favorable conditions. Minimal fire danger.")
        elif prediction < 10:
            st.warning("🟡 **MEDIUM RISK** - Moderate conditions. Watch for fire activity.")
        else:
            st.error("🔴 **HIGH RISK** - Dangerous conditions. High fire potential.")
        
    except FileNotFoundError:
        st.error("❌ Model files not found! Check models/ directory.")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# Footer
st.divider()
st.caption("🔥 Forest Fire Risk Predictor | LassoCV Model | 2025")
