# 🛠️ Pump Sound Health Checker - Détection d'Anomalies des Pompes Industrielles
# réaliser par : Fedy Ben Hassouna , Yassine Najar , Eya ElHamdi , Rayen Ayedi Boukhchina
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.10+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Un système intelligent de détection d'anomalies pour les pompes industrielles basé sur l'analyse audio et l'apprentissage profond. Ce projet utilise un auto-encodeur pour identifier les sons anormaux dans les enregistrements audio de pompes industrielles, permettant une maintenance prédictive efficace.

## 📋 Table des Matières

- [À Propos](#-à-propos)
- [Fonctionnalités](#-fonctionnalités)
- [Architecture du Projet](#-architecture-du-projet)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Structure Technique](#-structure-technique)
- [Tests](#-tests)
- [Technologies Utilisées](#-technologies-utilisées)
- [Contribution](#-contribution)
- [Licence](#-licence)

## 🎯 À Propos

Ce projet fait partie d'une initiative de maintenance prédictive pour les équipements industriels. Il utilise des techniques d'apprentissage non supervisé pour détecter les anomalies dans les sons émis par les pompes industrielles, sans nécessiter d'exemples d'anomalies étiquetées pendant l'entraînement.

### Objectifs

- **Détection Précoce** : Identifier les anomalies avant qu'elles ne deviennent critiques
- **Maintenance Prédictive** : Réduire les temps d'arrêt et les coûts de maintenance
- **Analyse Automatisée** : Fournir une analyse rapide et fiable des enregistrements audio
- **Interface Intuitive** : Interface web simple pour l'analyse en temps réel

## ✨ Fonctionnalités

- 🎵 **Analyse Audio en Temps Réel** : Upload et analyse de fichiers audio `.wav`
- 🔍 **Extraction de Caractéristiques Avancée** : 
  - Coefficients MFCC (Mel-Frequency Cepstral Coefficients)
  - Caractéristiques spectrales (centroïde, rolloff, contraste)
  - Caractéristiques temporelles (taux de passage par zéro, autocorrélation)
- 🤖 **Modèle d'Apprentissage Profond** : Auto-encodeur entraîné pour la détection d'anomalies
- 📊 **Interface Web Interactive** : Application Streamlit conviviale
- 🧪 **Tests Unitaires** : Suite de tests complète pour garantir la qualité du code
- 🛡️ **Gestion d'Erreurs Robuste** : Messages d'erreur clairs et informatifs

## 📁 Architecture du Projet

```
DL_Project/
├── app.py                              # Application Streamlit principale
├── feature_extraction.py               # Extraction de caractéristiques audio
├── model.py                            # Chargement et prédiction du modèle
├── requirements.txt                    # Dépendances Python
├── autoencoder.h5                      # Modèle entraîné (auto-encodeur)
├── scaler.joblib                       # Scaler pour la normalisation
├── industrial-pump-sound-classification.ipynb  # Notebook d'analyse et d'entraînement
├── utils/                              # Modules utilitaires
│   ├── __init__.py
│   ├── file_manager.py                 # Gestion des fichiers uploadés
│   └── error_handler.py               # Gestion des erreurs
└── tests/                              # Tests unitaires
    ├── __init__.py
    ├── test_feature_extraction.py      # Tests d'extraction de caractéristiques
    └── test_model.py                   # Tests du modèle
```

## 🚀 Installation

### Prérequis

- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Étapes d'Installation

1. **Cloner le dépôt** (ou télécharger les fichiers)
   ```bash
   git clone <url-du-repo>
   cd DL_Project
   ```

2. **Créer un environnement virtuel** (recommandé)
   ```bash
   python -m venv venv
   
   # Sur Windows
   venv\Scripts\activate
   
   # Sur Linux/Mac
   source venv/bin/activate
   ```

3. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

4. **Vérifier que les fichiers du modèle sont présents**
   - `autoencoder.h5` : Modèle entraîné
   - `scaler.joblib` : Scaler pour la normalisation

## 💻 Utilisation

### Application Web (Streamlit)

1. **Lancer l'application**
   ```bash
   streamlit run app.py
   ```

2. **Utiliser l'interface**
   - Ouvrir votre navigateur à l'adresse affichée (généralement `http://localhost:8501`)
   - Cliquer sur "Upload a .wav file" pour sélectionner un fichier audio
   - Attendre l'analyse automatique
   - Consulter les résultats :
     - ✅ **Normal** : Le son semble normal (score > 0.5)
     - 🚨 **Anormal** : Anomalie détectée (score < 0.5)

### Utilisation en Ligne de Commande

```python
from model import load_model_and_scaler, predict_audio

# Charger le modèle et le scaler
model, scaler = load_model_and_scaler()

# Prédire sur un fichier audio
prediction = predict_audio("chemin/vers/fichier.wav", model, scaler)

# Interpréter le résultat
if prediction < 0.5:
    print("🚨 Son anormal détecté!")
else:
    print("✅ Son normal détecté.")
```

### Utilisation dans un Notebook Jupyter

Consultez le fichier `industrial-pump-sound-classification.ipynb` pour des exemples d'utilisation détaillés, incluant :
- Chargement et préprocessing des données
- Extraction de caractéristiques
- Entraînement du modèle
- Évaluation et visualisation des résultats

## 🔧 Structure Technique

### Extraction de Caractéristiques

Le système extrait 18 caractéristiques par fichier audio :

- **13 coefficients MFCC** : Représentent la structure spectrale du signal
- **3 caractéristiques spectrales** :
  - Centroïde spectral : Fréquence moyenne pondérée
  - Rolloff spectral : Fréquence en dessous de laquelle 85% de l'énergie est concentrée
  - Contraste spectral : Mesure de la différence entre les pics et les vallées
- **2 caractéristiques temporelles** :
  - Taux de passage par zéro (ZCR) : Mesure de la fréquence des changements de signe
  - Autocorrélation : Mesure de la similarité du signal avec lui-même décalé

### Modèle d'Apprentissage

- **Architecture** : Auto-encodeur avec couches denses
- **Entraînement** : Apprentissage non supervisé sur des sons normaux uniquement
- **Principe** : Le modèle apprend à reconstruire les sons normaux. Les sons anormaux produisent une erreur de reconstruction élevée.

### Pipeline de Prédiction

1. Chargement du fichier audio avec `librosa`
2. Extraction des 18 caractéristiques
3. Normalisation avec le scaler pré-entraîné
4. Prédiction avec le modèle auto-encodeur
5. Interprétation du score (seuil à 0.5)

## 🧪 Tests

Le projet inclut une suite de tests unitaires pour garantir la qualité du code.

### Exécuter les Tests

```bash
# Tous les tests
python -m pytest tests/

# Tests spécifiques
python -m pytest tests/test_feature_extraction.py
python -m pytest tests/test_model.py

# Avec couverture de code
python -m pytest tests/ --cov=. --cov-report=html
```

### Structure des Tests

- **test_feature_extraction.py** : Tests pour l'extraction de caractéristiques
  - Extraction MFCC
  - Extraction de caractéristiques spectrales
  - Extraction de caractéristiques temporelles
  - Extraction combinée

- **test_model.py** : Tests pour le modèle
  - Chargement du modèle et du scaler
  - Fonction de prédiction
  - Gestion des erreurs

## 🛠️ Technologies Utilisées

- **Python 3.8+** : Langage de programmation principal
- **TensorFlow 2.10+** : Framework d'apprentissage profond
- **Streamlit** : Framework pour l'interface web
- **Librosa** : Bibliothèque d'analyse audio
- **NumPy** : Calculs numériques
- **Scikit-learn** : Machine learning et preprocessing
- **Joblib** : Sauvegarde et chargement de modèles
- **Pytest** : Framework de tests

## 📊 Résultats et Performance

Le modèle a été entraîné sur un sous-ensemble du **MIMII Dataset** (Machine sound dataset for malfunctioning industrial machine investigation). Les métriques de performance incluent :

- **Précision** : Capacité à identifier correctement les anomalies
- **Rappel** : Capacité à détecter toutes les anomalies
- **Score F1** : Mesure combinée de précision et rappel

*Note : Les métriques exactes dépendent du dataset et des paramètres d'entraînement.*

## 🤝 Contribution

Les contributions sont les bienvenues ! Pour contribuer :

1. Fork le projet
2. Créer une branche pour votre fonctionnalité (`git checkout -b feature/AmazingFeature`)
3. Commit vos changements (`git commit -m 'Add some AmazingFeature'`)
4. Push vers la branche (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

### Guidelines de Contribution

- Suivre les conventions de code Python (PEP 8)
- Ajouter des tests pour les nouvelles fonctionnalités
- Mettre à jour la documentation si nécessaire
- S'assurer que tous les tests passent

## 📝 Licence

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

## 👤 Auteur

**Pump-Net Project**

- Projet : Détection d'anomalies des pompes industrielles
- Dataset : MIMII Dataset (Machine sound dataset)

## 🙏 Remerciements

- **MIMII Dataset** : Pour avoir fourni les données d'entraînement
- **Librosa** : Pour les outils d'analyse audio
- **TensorFlow** : Pour le framework d'apprentissage profond
- **Streamlit** : Pour le framework d'interface web

## 📞 Support

Pour toute question ou problème :

1. Vérifier la section [Issues](../../issues) pour des problèmes connus
2. Créer une nouvelle issue si le problème n'existe pas
3. Consulter la documentation dans le notebook Jupyter

## 🔮 Améliorations Futures

- [ ] Support pour d'autres formats audio (MP3, FLAC, etc.)
- [ ] Interface pour l'enregistrement audio en direct
- [ ] Visualisation des caractéristiques extraites
- [ ] Historique des analyses
- [ ] Export des résultats en PDF/CSV
- [ ] API REST pour l'intégration avec d'autres systèmes
- [ ] Support multi-utilisateurs
- [ ] Amélioration du modèle avec des architectures plus avancées

---

**Note** : Ce projet est destiné à des fins éducatives et de recherche. Pour une utilisation en production, des tests supplémentaires et une validation approfondie sont recommandés.

