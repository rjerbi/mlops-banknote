
# 1. Image de base avec Python
FROM python:3.12-slim

# 2. Dossier de travail
WORKDIR /app

# 3. Copier les dépendances
COPY requirements.txt .

# 4. Installer les bibliothèques
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copier le code de l'API
COPY app.py .

# 6. Copier le modèle exporté
COPY model/ model/

# 7. Exposer le port de l'API
EXPOSE 8000

# 8. Démarrer l'application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]