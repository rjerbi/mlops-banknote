import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field



app = FastAPI(title="API Banknote Authentication")

# Charger le modèle une seule fois au démarrage
model = joblib.load("model/banknote_model.joblib")



class Banknote(BaseModel):

    variance: float = Field(allow_inf_nan=False)
    skewness: float = Field(allow_inf_nan=False)
    curtosis: float = Field(allow_inf_nan=False)
    entropy: float = Field(allow_inf_nan=False)




@app.get("/health")
def health():

    return {"status": "ok"}



@app.post("/predict")
def predict(billet: Banknote):

    # Transformer les données en DataFrame
    ligne = pd.DataFrame([billet.model_dump()])

    # Respecter les variables et leur ordre
    ligne = ligne[list(model.feature_names_in_)]

    # Effectuer la prédiction
    prediction = int(model.predict(ligne)[0])

    return {
        "predicted_class": prediction,
        "message": "Prédiction effectuée avec succès"
    }
