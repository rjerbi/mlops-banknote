
import mlflow
import mlflow.sklearn
import pandas as pd

# 1. Connexion à MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Charger le modèle champion
model = mlflow.sklearn.load_model(
    "models:/banknote-model@champion"
)

# 3. Afficher les variables attendues
print("Variables attendues :")
print(list(model.feature_names_in_))

# 4. Préparer un nouvel exemple
billet = pd.DataFrame([
    {
        "variance": 3.6216,
        "skewness": 8.6661,
        "curtosis": -2.8073,
        "entropy": -0.44699
    }
])

# 5. Respecter l'ordre des variables
billet = billet[list(model.feature_names_in_)]

# 6. Effectuer la prédiction
prediction = model.predict(billet)[0]

# 7. Afficher le résultat
print("Classe prédite :", prediction)
