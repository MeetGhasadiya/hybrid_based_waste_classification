import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
from utils.feature_extractor import extract_features
from utils.predictor import predict, class_names

# Page configuration
st.set_page_config(
    page_title="Waste Classification AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Header
st.markdown("# ♻️ Waste Classification AI")
st.markdown("**Intelligent waste type classification using machine learning**")
st.divider()

# Sidebar
with st.sidebar:
    st.markdown("### 📋 About")
    st.markdown("""
    This application uses a trained SVM model to classify waste materials including:
    - Battery
    - Biological waste
    - Cardboard
    - Clothes
    - Glass
    - Metal
    - Paper
    - Plastic
    - Shoes
    - Trash
    """)

# Main content
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📸 Upload Image")
    uploaded_file = st.file_uploader("Choose an image to classify", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

with col2:
    if uploaded_file:
        st.markdown("### 🔍 Analysis Results")
        
        with st.spinner("🔄 Processing image..."):
            features = extract_features(image)
            probs = predict(features)

        # Get sorted predictions
        sorted_indices = np.argsort(probs)[::-1]
        top_class = class_names[sorted_indices[0]]
        top_confidence = probs[sorted_indices[0]] * 100

        # Display top prediction with metric
        st.markdown("#### 🎯 Primary Classification")
        col_pred1, col_pred2 = st.columns([2, 1])
        with col_pred1:
            st.metric(label="Predicted Waste Type", value=top_class.upper())
        with col_pred2:
            st.metric(label="Confidence", value=f"{top_confidence:.1f}%")

# Full predictions section
st.divider()
st.markdown("### 📊 Detailed Prediction Analysis")

if uploaded_file:
    # Create prediction dataframe
    prediction_df = pd.DataFrame({
        'Waste Type': [class_names[i] for i in sorted_indices],
        'Confidence (%)': [probs[i] * 100 for i in sorted_indices],
        'Rank': range(1, len(sorted_indices) + 1)
    })
    
    # Display as columns: top 3 predictions
    st.markdown("#### Top 3 Predictions")
    cols = st.columns(3)
    for idx, col in enumerate(cols):
        with col:
            i = sorted_indices[idx]
            st.markdown(f"""
            <div class='metric-card'>
                <h4 style='margin: 0; color: #1f77b4;'>{idx + 1}. {class_names[i].title()}</h4>
                <p style='margin: 0.5rem 0 0 0; font-size: 1.3rem; font-weight: bold;'>{probs[i]*100:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Progress bar
            st.progress(probs[i], text=f"{probs[i]*100:.1f}%")
    
    # Full table of all predictions
    st.markdown("#### All Predictions")
    
    # Create a more detailed view
    all_pred_data = []
    for rank, idx in enumerate(sorted_indices, 1):
        all_pred_data.append({
            'Rank': rank,
            'Waste Type': class_names[idx].title(),
            'Confidence': f"{probs[idx]*100:.2f}%",
            'Probability Score': probs[idx]
        })
    
    pred_df = pd.DataFrame(all_pred_data)
    
    # Display table with bar chart
    st.dataframe(
        pred_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Probability Score": st.column_config.ProgressColumn(
                "Confidence Visualization",
                min_value=0,
                max_value=1,
            ),
        }
    )
    
    # Export section
    st.divider()
    st.markdown("### 💾 Export Results")
    
    col_exp1, col_exp2 = st.columns(2)
    
    with col_exp1:
        csv = pred_df.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name="waste_classification_results.csv",
            mime="text/csv"
        )
    
    with col_exp2:
        st.markdown(f"**Top Prediction:** {top_class.upper()} ({top_confidence:.2f}%)")

else:
    st.info("👆 Please upload an image to get started with waste classification")

