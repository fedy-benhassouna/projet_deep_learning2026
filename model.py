import tensorflow as tf
import joblib
import librosa
from feature_extraction import extract_combined_features


def load_model_and_scaler(model_path="autoencoder.h5", scaler_path="scaler.joblib"):
    """Load the trained model and scaler."""
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_audio(audio_file, model, scaler):
    """Predict if the audio represents a normal or abnormal sound."""
    audio, sr = librosa.load(audio_file, sr=None)
    features = extract_combined_features(audio, sr).reshape(1, -1)
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled, verbose=0)[0][0]
    return prediction

