import unittest
import os
import numpy as np
import tempfile
from unittest.mock import patch, MagicMock
from model import load_model_and_scaler, predict_audio


class TestModel(unittest.TestCase):
    """Test cases for model loading and prediction functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model_path = "autoencoder.h5"
        self.scaler_path = "scaler.joblib"
    
    def test_load_model_and_scaler_files_exist(self):
        """Test that model and scaler files exist."""
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            model, scaler = load_model_and_scaler()
            self.assertIsNotNone(model)
            self.assertIsNotNone(scaler)
        else:
            self.skipTest("Model or scaler files not found")
    
    @patch('model.tf.keras.models.load_model')
    @patch('model.joblib.load')
    def test_load_model_and_scaler_calls(self, mock_joblib_load, mock_tf_load):
        """Test that load_model_and_scaler calls the correct functions."""
        mock_model = MagicMock()
        mock_scaler = MagicMock()
        mock_tf_load.return_value = mock_model
        mock_joblib_load.return_value = mock_scaler
        
        model, scaler = load_model_and_scaler()
        
        mock_tf_load.assert_called_once_with(self.model_path)
        mock_joblib_load.assert_called_once_with(self.scaler_path)
        self.assertEqual(model, mock_model)
        self.assertEqual(scaler, mock_scaler)
    
    def test_predict_audio_with_mock(self):
        """Test predict_audio function with mocked dependencies."""
        # Create a temporary audio file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_file_path = tmp_file.name
            # Write some dummy data (not a real audio file, but sufficient for testing structure)
            tmp_file.write(b'dummy audio data')
        
        try:
            # Mock the dependencies
            with patch('model.librosa.load') as mock_librosa_load, \
                 patch('model.extract_combined_features') as mock_extract_features, \
                 patch('model.np') as mock_np:
                
                # Setup mocks
                mock_audio = np.array([0.1, 0.2, 0.3])
                mock_sr = 22050
                mock_librosa_load.return_value = (mock_audio, mock_sr)
                
                mock_features = np.random.rand(18)
                mock_extract_features.return_value = mock_features
                
                mock_features_reshaped = mock_features.reshape(1, -1)
                mock_np.array.return_value = mock_features_reshaped
                
                # Mock model and scaler
                mock_model = MagicMock()
                mock_model.predict.return_value = np.array([[0.7]])
                mock_scaler = MagicMock()
                mock_scaler.transform.return_value = mock_features_reshaped
                
                # Call the function
                result = predict_audio(tmp_file_path, mock_model, mock_scaler)
                
                # Assertions
                self.assertIsInstance(result, (float, np.floating))
                mock_librosa_load.assert_called_once_with(tmp_file_path, sr=None)
                mock_extract_features.assert_called_once()
                mock_scaler.transform.assert_called_once()
                mock_model.predict.assert_called_once()
        finally:
            # Clean up
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)
    
    def test_predict_audio_return_type(self):
        """Test that predict_audio returns a float value."""
        # This test requires actual model files
        if not (os.path.exists(self.model_path) and os.path.exists(self.scaler_path)):
            self.skipTest("Model or scaler files not found")
        
        # Create a minimal test audio file
        # Note: This would require a real audio file or librosa to generate one
        # For now, we'll skip if files don't exist
        self.skipTest("Requires actual audio file for full test")


if __name__ == '__main__':
    unittest.main()

