import mlflow
from mlflow import MlflowClient

# 1. Connexion à la même base MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Récupérer les runs de notre expérience
runs = mlflow.search_runs(
    experiment_names=["banknote-classification"],
    order_by=["metrics.f1 DESC"]
)

if runs.empty:
    raise ValueError("Aucun run trouvé dans MLflow.")

# 3. Sélectionner le meilleur run selon le F1-score
best = runs.iloc[0]

run_id = best["run_id"]
nom = best["tags.mlflow.runName"]
f1 = best["metrics.f1"]

print("Meilleur run :", nom)
print("F1-score :", f1)

# 4. Enregistrer le modèle dans le Registry
result = mlflow.register_model(
    f"runs:/{run_id}/model",
    "banknote-model"
)

# 5. Attribuer l'alias champion
client = MlflowClient()

client.set_registered_model_alias(
    "banknote-model",
    "champion",
    result.version
)

print("Alias champion -> version", result.version)