import tempfile
import os


def save_uploaded_file(uploaded_file):
    """Save the uploaded file temporarily."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_file_path = tmp_file.name
    return tmp_file_path


def cleanup_temp_file(file_path):
    """Delete a temporary file."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        # Log error but don't raise to avoid breaking the flow
        print(f"Warning: Could not delete temporary file {file_path}: {e}")

