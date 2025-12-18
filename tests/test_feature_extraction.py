import unittest
import numpy as np
import librosa
from feature_extraction import (
    extract_mfccs,
    extract_spectral_features,
    extract_temporal_features,
    extract_combined_features
)


class TestFeatureExtraction(unittest.TestCase):
    """Test cases for feature extraction functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Generate a synthetic audio signal for testing
        duration = 1.0  # 1 second
        sample_rate = 22050
        t = np.linspace(0, duration, int(sample_rate * duration))
        # Generate a simple sine wave
        self.audio = np.sin(2 * np.pi * 440 * t)  # 440 Hz tone
        self.sample_rate = sample_rate
    
    def test_extract_mfccs(self):
        """Test MFCC extraction."""
        mfccs = extract_mfccs(self.audio, self.sample_rate, n_mfcc=13)
        self.assertEqual(len(mfccs), 13)
        self.assertIsInstance(mfccs, np.ndarray)
    
    def test_extract_spectral_features(self):
        """Test spectral feature extraction."""
        spectral = extract_spectral_features(self.audio, self.sample_rate)
        self.assertEqual(len(spectral), 3)
        self.assertIsInstance(spectral, tuple)
        # Check that values are reasonable (positive for centroids and rolloff)
        self.assertGreater(spectral[0], 0)  # Spectral centroid
        self.assertGreater(spectral[1], 0)  # Spectral rolloff
    
    def test_extract_temporal_features(self):
        """Test temporal feature extraction."""
        temporal = extract_temporal_features(self.audio)
        self.assertEqual(len(temporal), 2)
        self.assertIsInstance(temporal, tuple)
        # Zero crossing rate should be between 0 and 1
        self.assertGreaterEqual(temporal[0], 0)
        self.assertLessEqual(temporal[0], 1)
    
    def test_extract_combined_features(self):
        """Test combined feature extraction."""
        features = extract_combined_features(self.audio, self.sample_rate)
        # Should have 13 MFCCs + 3 spectral + 2 temporal = 18 features
        self.assertEqual(len(features), 18)
        self.assertIsInstance(features, np.ndarray)
        # Check that all values are finite
        self.assertTrue(np.all(np.isfinite(features)))
    
    def test_extract_combined_features_shape(self):
        """Test that combined features have the correct shape for model input."""
        features = extract_combined_features(self.audio, self.sample_rate)
        # Should be 1D array
        self.assertEqual(features.ndim, 1)
        # Should be reshapeable to (1, 18) for model input
        features_reshaped = features.reshape(1, -1)
        self.assertEqual(features_reshaped.shape, (1, 18))


if __name__ == '__main__':
    unittest.main()

