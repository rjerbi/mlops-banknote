import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("banknote-classification")



df = pd.read_csv("data/banknote_authentication.csv")

X = df[["variance", "skewness", "curtosis", "entropy"]]
y = df["class"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


def lancer_essai(nom, n_estimators, max_depth):

    with mlflow.start_run(run_name=nom):

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )

        # Entraînement
        model.fit(X_train, y_train)

        # Prédictions
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        # Calcul des métriques
        acc = accuracy_score(y_test, pred)

        precision = precision_score(
            y_test, pred, zero_division=0
        )

        recall = recall_score(
            y_test, pred, zero_division=0
        )

        f1 = f1_score(
            y_test, pred, zero_division=0
        )

        roc_auc = roc_auc_score(y_test, proba)

        pr_auc = average_precision_score(y_test, proba)

        # Enregistrer les paramètres
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param(
            "features",
            "variance,skewness,curtosis,entropy"
        )
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        # Enregistrer les métriques
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("pr_auc", pr_auc)

        # Enregistrer le modèle comme artefact
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )

        print(
            nom,
            "-> Accuracy:", round(acc, 4),
            "| F1:", round(f1, 4),
            "| ROC-AUC:", round(roc_auc, 4),
            "| PR-AUC:", round(pr_auc, 4)
        )



lancer_essai("essai-1", 100, 5)

lancer_essai("essai-2", 200, 10)

lancer_essai("essai-3", 100, None)