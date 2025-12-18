def handle_error(exception):
    """Handle exceptions and return a user-friendly error message."""
    error_type = type(exception).__name__
    
    # Custom error messages for common issues
    if "No such file" in str(exception) or "FileNotFoundError" in error_type:
        return "❌ Fichier non trouvé. Veuillez vérifier que le fichier existe."
    elif "librosa" in str(exception).lower():
        return "❌ Erreur lors du traitement audio. Veuillez vérifier que le fichier est un fichier audio valide."
    elif "model" in str(exception).lower() or "tensorflow" in str(exception).lower():
        return "❌ Erreur lors du chargement du modèle. Veuillez vérifier que les fichiers 'autoencoder.h5' et 'scaler.joblib' sont présents."
    else:
        return f"❌ Une erreur s'est produite: {str(exception)}"

