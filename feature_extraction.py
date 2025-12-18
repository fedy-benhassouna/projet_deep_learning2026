import librosa
import numpy as np


def extract_mfccs(audio, sample_rate, n_mfcc=13):
    """Extract MFCC features from audio."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
    return np.mean(mfccs.T, axis=0)


def extract_spectral_features(audio, sample_rate):
    """Extract spectral features from audio."""
    centroids = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0]
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)[0]
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate)[0]
    return np.mean(centroids), np.mean(rolloff), np.mean(contrast)


def extract_temporal_features(audio):
    """Extract temporal features from audio."""
    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    autocorr = librosa.autocorrelate(audio)
    return np.mean(zcr), np.mean(autocorr)


def extract_combined_features(audio, sample_rate):
    """Extract combined features from audio."""
    mfccs = extract_mfccs(audio, sample_rate)
    spectral = extract_spectral_features(audio, sample_rate)
    temporal = extract_temporal_features(audio)
    return np.concatenate([mfccs, spectral, temporal])

