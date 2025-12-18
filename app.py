import streamlit as st
from model import load_model_and_scaler, predict_audio
from utils.file_manager import save_uploaded_file, cleanup_temp_file
from utils.error_handler import handle_error

# Load model and scaler once at the beginning
@st.cache_resource
def load_resources():
    """Load model and scaler with caching."""
    return load_model_and_scaler()

# Streamlit UI
st.set_page_config(page_title="Pump Sound Health Checker", layout="centered")

st.title("🛠️ Pump Sound Health Checker")
st.write("Upload or record a `.wav` file. The system will detect if the pump sound is **normal** or **abnormal**.")

# Load model and scaler
try:
    model, scaler = load_resources()
except Exception as e:
    st.error(handle_error(e))
    st.stop()

uploaded_file = st.file_uploader("📤 Upload a .wav file", type=["wav"])

if uploaded_file is not None:
    tmp_file_path = save_uploaded_file(uploaded_file)
    
    try:
        st.audio(tmp_file_path, format='audio/wav')
        
        with st.spinner("Analyzing audio..."):
            try:
                prob = predict_audio(tmp_file_path, model, scaler)
                
                if prob < 0.5:
                    st.error("🚨 Abnormal sound detected! Please check your pump.")
                else:
                    st.success("✅ Sound appears normal. No issues detected.")
                
                st.write(f"**Prediction score:** `{prob:.3f}`")
                
            except Exception as e:
                error_message = handle_error(e)
                st.error(error_message)
    finally:
        # Clean up temporary file
        cleanup_temp_file(tmp_file_path)
else:
    st.info("Please upload a `.wav` file to begin.")
