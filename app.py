# ============================================
# SIMPLE PROFESSIONAL APP - GUARANTEED VISIBLE
# AI-Based Plastic Waste Detection
# ============================================

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from streamlit_option_menu import option_menu
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Page config
st.set_page_config(
    page_title="AquaGuard - Plastic Detection",
    page_icon="🌊",
    layout="wide"
)

# Simple clean CSS
st.markdown("""
    <style>
    .main-title {
        color: #1e3c72;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
    }
    .sub-title {
        color: #666;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background-color: #1e3c72;
        color: white;
        border-radius: 10px;
        padding: 10px 30px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Session state
if 'history' not in st.session_state:
    st.session_state.history = []
if 'total_scans' not in st.session_state:
    st.session_state.total_scans = 0
if 'plastic_detected' not in st.session_state:
    st.session_state.plastic_detected = 0
if 'clean_detected' not in st.session_state:
    st.session_state.clean_detected = 0

# Load model
@st.cache_resource
def load_trained_model():
    return load_model("model/best_model.keras")

model = load_trained_model()

IMAGE_SIZE = (224, 224)
CLASS_NAMES = {0: "No Plastic Detected", 1: "Plastic Detected"}

def predict_image(img):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(IMAGE_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array, verbose=0)[0][0]
    predicted_class = 1 if prediction > 0.5 else 0
    confidence = float(prediction if predicted_class == 1 else (1 - prediction))
    return predicted_class, confidence, prediction

# Sidebar
with st.sidebar:
    st.title("🌊 AquaGuard")
    st.markdown("**AI Water Quality Monitor**")
    st.markdown("---")
    
    selected = option_menu(
        menu_title=None,
        options=["Home", "Detect", "Camera", "Analytics", "About"],
        icons=["house", "search", "camera", "graph-up", "info-circle"],
        default_index=0,
    )
    
    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    st.metric("Total Scans", st.session_state.total_scans)
    st.metric("Plastic Found", st.session_state.plastic_detected)
    st.metric("Clean Water", st.session_state.clean_detected)

# HOME PAGE
if selected == "Home":
    st.markdown("<h1 class='main-title'>🌊 AquaGuard AI</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Protecting Our Water Bodies with AI</p>", unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🎯 Accuracy", "94%")
    col2.metric("⚡ Speed", "< 2s")
    col3.metric("🌍 Monitoring", "24/7")
    col4.metric("🤖 Type", "AI Powered")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌟 What is AquaGuard?")
        st.info("""
        AquaGuard is an AI-powered system that detects plastic 
        waste in water bodies using advanced deep learning. 
        Our mission is to protect aquatic ecosystems.
        """)
        
        st.subheader("🎯 How It Works")
        st.success("""
        **1.** Upload or capture water body image  
        **2.** AI analyzes using MobileNetV2  
        **3.** Get instant plastic detection  
        **4.** Take action to protect water
        """)
    
    with col2:
        st.subheader("🌱 Why It Matters")
        st.warning("""
        🐢 **8M tons** of plastic enters oceans yearly  
        💀 **1M+ animals** die from plastic each year  
        🌍 **70%** of marine debris is plastic  
        ⏳ **450 years** for plastic to decompose
        """)
        
        st.subheader("🚀 Features")
        st.info("""
        ✅ Real-time detection  
        ✅ Camera & upload support  
        ✅ Detailed analytics  
        ✅ History tracking  
        ✅ Risk assessment
        """)
    
    st.markdown("---")
    st.markdown("### 🎯 Ready to Start?")
    st.write("Navigate to **Detect** or **Camera** to begin scanning!")

# DETECT PAGE
elif selected == "Detect":
    st.markdown("<h1 class='main-title'>🔍 Image Detection</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Upload an image to detect plastic waste</p>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "📤 Choose an image",
        type=["jpg", "jpeg", "png"]
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📷 Uploaded Image")
            st.image(image, use_container_width=True)
        
        with st.spinner("🔍 Analyzing..."):
            predicted_class, confidence, raw_score = predict_image(image)
        
        st.session_state.total_scans += 1
        if predicted_class == 1:
            st.session_state.plastic_detected += 1
        else:
            st.session_state.clean_detected += 1
        
        st.session_state.history.append({
            'Time': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'Result': CLASS_NAMES[predicted_class],
            'Confidence': f"{confidence*100:.2f}%"
        })
        
        with col2:
            st.subheader("📊 Detection Result")
            
            if predicted_class == 1:
                st.error(f"⚠️ **PLASTIC DETECTED!**")
                st.metric("Confidence", f"{confidence*100:.2f}%")
                st.progress(confidence)
                st.warning("🚨 Cleanup intervention recommended!")
            else:
                st.success(f"✅ **CLEAN WATER!**")
                st.metric("Confidence", f"{confidence*100:.2f}%")
                st.progress(confidence)
                st.info("✨ No plastic waste detected!")
        
        st.markdown("---")
        st.subheader("📈 Detailed Analysis")
        
        col3, col4, col5 = st.columns(3)
        col3.metric("Prediction", CLASS_NAMES[predicted_class])
        col4.metric("Confidence", f"{confidence*100:.2f}%")
        
        risk = ("🔴 HIGH" if confidence > 0.85 and predicted_class == 1
                else "🟡 MEDIUM" if confidence > 0.65 and predicted_class == 1
                else "🟢 LOW")
        col5.metric("Risk Level", risk)
        
        # Charts
        st.subheader("📊 Probability Chart")
        plastic_prob = float(raw_score) * 100
        no_plastic_prob = (1 - float(raw_score)) * 100
        
        df = pd.DataFrame({
            'Category': ['Plastic', 'No Plastic'],
            'Probability': [plastic_prob, no_plastic_prob]
        })
        
        fig = px.bar(df, x='Category', y='Probability', color='Category',
                     color_discrete_map={'Plastic': '#ee0979', 'No Plastic': '#00b09b'},
                     text='Probability')
        fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={'text': "Confidence Score"},
            gauge={'axis': {'range': [None, 100]},
                   'bar': {'color': "#1e3c72"},
                   'steps': [
                       {'range': [0, 50], 'color': "lightgray"},
                       {'range': [50, 75], 'color': "yellow"},
                       {'range': [75, 100], 'color': "lightgreen"}]}
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Download report
        report = f"""
AQUAGUARD AI - DETECTION REPORT
================================
Date       : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Result     : {CLASS_NAMES[predicted_class]}
Confidence : {confidence*100:.2f}%
Risk Level : {risk}
================================
        """
        st.download_button("📥 Download Report", data=report,
                          file_name="report.txt", mime="text/plain")
    else:
        st.info("👆 Please upload an image to start detection")

# CAMERA PAGE
elif selected == "Camera":
    st.markdown("<h1 class='main-title'>📸 Camera Detection</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Capture image from camera</p>", unsafe_allow_html=True)
    
    camera_image = st.camera_input("Take a picture")
    
    if camera_image is not None:
        image = Image.open(camera_image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📷 Captured Image")
            st.image(image, use_container_width=True)
        
        with st.spinner("🔍 Analyzing..."):
            predicted_class, confidence, raw_score = predict_image(image)
        
        st.session_state.total_scans += 1
        if predicted_class == 1:
            st.session_state.plastic_detected += 1
        else:
            st.session_state.clean_detected += 1
        
        with col2:
            st.subheader("📊 Result")
            if predicted_class == 1:
                st.error(f"⚠️ **PLASTIC DETECTED!**")
            else:
                st.success(f"✅ **CLEAN WATER!**")
            
            st.metric("Confidence", f"{confidence*100:.2f}%")
            st.progress(confidence)

# ANALYTICS PAGE
elif selected == "Analytics":
    st.markdown("<h1 class='main-title'>📊 Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Detection statistics & history</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("🔍 Total Scans", st.session_state.total_scans)
    col2.metric("⚠️ Plastic", st.session_state.plastic_detected)
    col3.metric("✅ Clean", st.session_state.clean_detected)
    
    if st.session_state.total_scans > 0:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🥧 Distribution")
            fig = px.pie(values=[st.session_state.plastic_detected,
                                 st.session_state.clean_detected],
                        names=['Plastic', 'Clean'],
                        color_discrete_sequence=['#ee0979', '#00b09b'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("📊 Bar Chart")
            df = pd.DataFrame({
                'Category': ['Plastic', 'Clean Water'],
                'Count': [st.session_state.plastic_detected,
                         st.session_state.clean_detected]
            })
            fig = px.bar(df, x='Category', y='Count', color='Category',
                        color_discrete_map={'Plastic': '#ee0979',
                                          'Clean Water': '#00b09b'})
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("📜 History")
        if st.session_state.history:
            df_hist = pd.DataFrame(st.session_state.history)
            st.dataframe(df_hist, use_container_width=True)
            
            csv = df_hist.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "history.csv", "text/csv")
        
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.total_scans = 0
            st.session_state.plastic_detected = 0
            st.session_state.clean_detected = 0
            st.rerun()
    else:
        st.info("📊 No data yet. Start scanning!")

# ABOUT PAGE
elif selected == "About":
    st.markdown("<h1 class='main-title'>ℹ️ About AquaGuard</h1>", unsafe_allow_html=True)
    
    st.info("""
    ### 🌊 Our Mission
    AquaGuard uses AI to protect water bodies from plastic pollution.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        ### 🤖 Tech Stack
        - **Frontend:** Streamlit
        - **Backend:** Python
        - **AI Model:** MobileNetV2
        - **Framework:** TensorFlow
        - **Charts:** Plotly
        """)
        
        st.warning("""
        ### 📊 Performance
        - **Accuracy:** 94%
        - **Precision:** 93%
        - **Recall:** 94%
        - **F1-Score:** 94%
        """)
    
    with col2:
        st.info("""
        ### 🎯 How It Works
        1. Image preprocessing
        2. MobileNetV2 feature extraction
        3. Classification
        4. Confidence calculation
        5. Result display
        """)
        
        st.success("""
        ### 🌱 Impact
        ✅ Real-time monitoring  
        ✅ Faster cleanup  
        ✅ Data-driven action  
        ✅ Awareness building
        """)
    
    st.markdown("---")
    st.markdown("### 💚 Together We Can Save Our Waters! 🌊")

# Footer
st.markdown("---")
st.markdown("<center>🌊 AquaGuard AI © 2024 | Built with ❤️ for our Planet</center>",
            unsafe_allow_html=True)