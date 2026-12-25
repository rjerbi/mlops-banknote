
import os
import joblib
import mlflow
import mlflow.sklearn

# 1. Connexion à la base MLflow du TP2
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Charger le modèle champion
model = mlflow.sklearn.load_model(
    "models:/banknote-model@champion"
)

# 3. Créer le dossier model s'il n'existe pas
os.makedirs("model", exist_ok=True)

# 4. Exporter le modèle
joblib.dump(model, "model/banknote_model.joblib")

print("Champion exporté dans model/banknote_model.joblib")
