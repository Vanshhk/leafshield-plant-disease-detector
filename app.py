import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

 
# Set page configuration
st.set_page_config(
    page_title="LeafShield - Plant Disease Detector",
    page_icon="🌱",
    layout="centered"
)

# Custom CSS for Premium Design
st.markdown("""
    <style>
    /* Main layout styling */
    .reportview-container {
        background: #f5f7f5;
    }
    
    /* Header card style */
    .header-box {
        background-color: #e8f5e9;
        padding: 24px;
        border-radius: 16px;
        border-left: 8px solid #2e7d32;
        margin-bottom: 25px;
    }
    
    /* Disease alert box styles */
    .prediction-box-healthy {
        background-color: #e8f5e9;
        border: 1px solid #a5d6a7;
        padding: 20px;
        border-radius: 12px;
        color: #1b5e20;
    }
    .prediction-box-diseased {
        background-color: #ffebee;
        border: 1px solid #ffcdd2;
        padding: 20px;
        border-radius: 12px;
        color: #b71c1c;
    }
    </style>
""", unsafe_allow_html=True)

# List of classes sorted alphabetically (exactly matches flow_from_directory ordering)
CLASS_NAMES = [
    'Apple - Apple Scab',
    'Apple - Black Rot',
    'Apple - Cedar Apple Rust',
    'Apple - Healthy',
    'Corn - Cercospora Leaf Spot (Gray Leaf Spot)',
    'Corn - Common Rust',
    'Corn - Northern Leaf Blight',
    'Corn - Healthy',
    'Pepper Bell - Bacterial Spot',
    'Pepper Bell - Healthy',
    'Potato - Early Blight',
    'Potato - Late Blight',
    'Potato - Healthy',
    'Tomato - Bacterial Spot',
    'Tomato - Early Blight',
    'Tomato - Late Blight',
    'Tomato - Leaf Mold',
    'Tomato - Septoria Leaf Spot',
    'Tomato - Spider Mites (Two-spotted Spider Mite)',
    'Tomato - Target Spot',
    'Tomato - Tomato Yellow Leaf Curl Virus',
    'Tomato - Tomato Mosaic Virus',
    'Tomato - Healthy'
]

# Model path
MODEL_PATH = "plant_classifier.keras"

# Cache model loading to avoid repeating on every rerun
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        # Load the keras model
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load the model
model = load_model()

# Header banner
st.markdown("""
    <div class="header-box">
        <h1 style="margin: 0; color: #1b5e20; font-family: sans-serif;">🌱 LeafShield</h1>
        <p style="margin: 5px 0 0 0; color: #4caf50; font-size: 1.1rem; font-weight: 500;">
            Instant Plant Disease Detection powered by Deep Learning
        </p>
    </div>
""", unsafe_allow_html=True)

if model is None:
    st.warning(f"⚠️ **Model file '{MODEL_PATH}' not found!**")
    st.info("""
        If you cloned this repository, run `python merge_model.py` to combine `plant_classifier.keras.part1` and `plant_classifier.keras.part2`.
        To retrain the CNN model from scratch, run `python project.py`, which will create `plant_classifier.keras` in this directory and automatically activate this web application.
    """)
else:
    st.write("Upload an image of a plant leaf to diagnose its health status.")

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file...", 
        type=["jpg", "jpeg", "png"],
        help="Select a high-quality close-up photo of a single leaf."
    )

    if uploaded_file is not None:
        # Load and display user image
        image = Image.open(uploaded_file)
        
        # Center column layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Uploaded Leaf Image")
            
        with col2:
            st.markdown("### Diagnosis Status")
            with st.spinner("Analyzing image patterns..."):
                # Preprocess image to match training parameters (256, 256, 3)
                img = image.resize((256, 256))
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                # Normalize pixels to [0, 1] range as done by rescale=1./255 in ImageDataGenerator
                img_array = img_array / 255.0
                img_array = np.expand_dims(img_array, axis=0) # Add batch dimension

                # Make predictions
                predictions = model.predict(img_array)[0]
                
                # Get the highest score
                predicted_idx = np.argmax(predictions)
                confidence = predictions[predicted_idx]
                predicted_class = CLASS_NAMES[predicted_idx]
                
                # Determine if healthy or diseased based on class label
                is_healthy = "healthy" in predicted_class.lower()

                # Display custom card
                if is_healthy:
                    st.markdown(f"""
                        <div class="prediction-box-healthy">
                            <h3 style="margin-top:0; color:#2e7d32;">✅ Healthy Leaf Detected</h3>
                            <p style="font-size: 1.1rem; margin-bottom: 5px;"><strong>Diagnosis:</strong> {predicted_class}</p>
                            <p style="font-size: 0.95rem; margin: 0;"><strong>Confidence:</strong> {confidence * 100:.2f}%</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="prediction-box-diseased">
                            <h3 style="margin-top:0; color:#c62828;">⚠️ Disease Detected</h3>
                            <p style="font-size: 1.1rem; margin-bottom: 5px;"><strong>Diagnosis:</strong> {predicted_class}</p>
                            <p style="font-size: 0.95rem; margin: 0;"><strong>Confidence:</strong> {confidence * 100:.2f}%</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
            st.write("")
            
            # Show top 3 confidence levels
            st.markdown("#### Top 3 Probabilities")
            top_3_indices = np.argsort(predictions)[-3:][::-1]
            for idx in top_3_indices:
                prob = predictions[idx]
                st.write(f"**{CLASS_NAMES[idx]}**")
                st.progress(float(prob))

# Footer
st.markdown("""
    <hr style="border: none; border-top: 1px solid #ddd; margin-top: 50px;">
    <div style="text-align: center; color: #777; font-size: 0.85rem;">
        LeafShield Application • Built with Streamlit and TensorFlow
    </div>
""", unsafe_allow_html=True)
