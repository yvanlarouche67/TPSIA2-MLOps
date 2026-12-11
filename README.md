# Prédiction de la consommation énergétique des véhicules électriques (MLOps)

Pipeline bout-en-bout de préparation de données, d'entraînement comparatif de modèles de régression, de suivi des expériences avec **MLflow**, d'exposition via une API **FastAPI**, de surveillance du **Data Drift** et d'automatisation avec **pytest** et **GitHub Actions**.

## 1. Contexte et objectif métier

L'objectif du projet est d'estimer la consommation énergétique d'un véhicule électrique (exprimée en `kWh`) à partir de paramètres de conduite et d'environnement :
- vitesse moyenne (`vitesse_kmh`),
- accélération (`acceleration`),
- température ambiante (`temperature_c`, dérivée des conditions météorologiques lorsque nécessaire).

Une estimation fiable de la consommation en `kWh` aide à mieux anticiper l'autonomie, planifier la recharge et analyser l'impact des conditions climatiques (notamment les basses températures) sur la performance énergétique.

---

## 2. Architecture et structure du dépôt

```text
.
├── .github/workflows/
│   └── ci-cd.yml                  # Pipeline CI : ruff, pytest + couverture (>= 80 %), build Docker
├── tests/
│   ├── test_pipeline_ev.py        # Tests extraction, nettoyage, anti-fuite, entraînement et MLflow
│   ├── test_api_ev.py             # Tests endpoints FastAPI (/health, /metrics, /predict) et codes d'erreur
│   ├── test_monitoring_drift_ev.py# Tests journalisation JSONL, PSI, KS et simulation de drift
│   └── test_monitoring_dashboard.py# Tests agrégation métriques et génération du dashboard HTML
├── api_ev.py                      # API REST FastAPI + métriques Prometheus + X-Request-ID
├── dashboard_monitoring_ev.py     # Synthèse opérationnelle et génération du dashboard HTML
├── main_appel_sections.py         # Orchestration principale par sections du pipeline
├── main_appel_sections_2.py       # Variante d'exécution modulaire des sections
├── mlflow.db                      # Base SQLite locale pour le suivi MLflow
├── monitoring_drift_ev.py         # Détection PSI/KS, simulation de drift et rapport JSON
├── pipeline_ev_sections_2.py      # Extraction, validation, prétraitement, modèles, GridSearchCV et MLflow
├── registre_mlflow_ev.py          # Gestion des versions, alias (champion), rollback et manifest.json
├── requirements.txt               # Dépendances principales du projet
├── requirements-api.txt           # Dépendances allégées pour l'API / conteneur
├── taches.py                      # Point d'entrée CLI unifié (installation, pipeline, tests, API, Docker)
└── README.md                      # Documentation principale du dépôt
```

---

## 3. Sources de données, qualité et limites

### Sources utilisées

- **`EV_Energy_Consumption_Dataset.csv`** : données de consommation énergétique de véhicules électriques et conditions associées.
  - **Source :** Kaggle (`https://www.kaggle.com/datasets/ziya07/ev-energy-consumption-dataset`, auteur : `ziya07`)
  - **Dimensions :** 5 000 lignes × 19 colonnes
  - **Variables clés :** `Speed_kmh`, `Acceleration_ms2`, `Temperature_C`, `Slope_%`, `Driving_Mode`, `Road_Type`, `Battery_State_%`, `Battery_Temperature_C`, `Energy_Consumption_kWh`
  - **Fréquence de mise à jour :** Annuelle
  - **Conditions de licence :** CC0 1.0 Universel (Domaine public — Aucun droit d'auteur) : renonciation mondiale à tous les droits d'auteur et droits voisins dans la mesure permise par la loi. Autorise la copie, la modification, la distribution et l'utilisation (y compris commerciale et académique) sans autorisation préalable, sans garantie ni responsabilité de l'auteur et sans implication d'approbation par celui-ci.

- **`ADAS_EV_Dataset.csv`** : données de conduite/télémétrie véhicule électrique fusionnées et harmonisées avec la source principale.
  - **Source :** Kaggle (`https://www.kaggle.com/datasets/ziya07/adas-ev-dataset`, auteur : `ziya07`)
  - **Dimensions :** 10 000 lignes × 15 colonnes
  - **Variables clés :** `speed_kmh`, `acceleration_mps2`, `battery_level`, `energy_consumption`, `regen_braking_usage`, `weather_condition`, `road_type`, `traffic_density`
  - **Fréquence de mise à jour :** Annuelle
  - **Conditions de licence :** CC0 1.0 Universel (Domaine public — Aucun droit d'auteur) : renonciation mondiale à tous les droits d'auteur et droits voisins dans la mesure permise par la loi. Autorise la copie, la modification, la distribution et l'utilisation (y compris commerciale et académique) sans autorisation préalable, sans garantie ni responsabilité de l'auteur et sans implication d'approbation par celui-ci.

- **`Donnees_Finales_Nettoyees.csv`** : jeu consolidé et nettoyé utilisé comme référence par défaut (`Donnees_VE_Fusionnees_Nettoyees.csv` / `Donnees_Finales_Nettoyees.csv`).
  - **Dimensions :** 15 000 lignes × 35 colonnes sur le fichier fusionné de base (nettoyage, filtrage et préparation réalisés par le pipeline).

L'association de ces deux sources permet de croiser des mesures de consommation énergétique (`kWh`) et de conditions thermiques avec des variables de conduite et d'état météorologique afin d'entraîner et d'évaluer un modèle de régression sur une variété de régimes de vitesse, d'accélération et de température.


### Règles de qualité et limites connues
- **Traçabilité :** génération d'un manifeste d'extraction (`manifest_extraction.json`) contenant l'horodatage, les sources lues, les dimensions et le nombre d'enregistrements.
- **Anti-fuite de données (*No Data Leakage*) :** la séparation `Train / Test` est effectuée avant l'ajustement de `StandardScaler` sur les variables explicatives et de `PowerTransformer` (méthode Yeo-Johnson) sur la variable cible.
- **Contraintes physiques :** filtrage des valeurs non finies (`NaN`, `inf`) et vérification des bornes physiques sur la vitesse, l'accélération, la température et la consommation.
- **Limites du modèle :** le modèle ne capte pas explicitement tous les facteurs physiques externes (masse/charge du véhicule, dénivelé de la route, utilisation du chauffage/climatisation CVC, pression des pneus ou vieillissement de la batterie) et peut montrer une sensibilité accrue sur les plages extrêmes (ex. : froid intense).

---

## 4. Installation et configuration

### Prérequis
- **Python 3.12** (vérifier avec `py -3.12 --version` sous Windows ou `python3.12 --version` sous Linux/macOS)
- **Git** et, optionnellement, **Docker** pour l'exécution en conteneur

### Installation des dépendances
Via `taches.py` :

```bash
py -3.12 taches.py installer
```

Ou directement avec `pip` :

```bash
pip install -r requirements.txt
# Pour l'environnement API uniquement :
pip install -r requirements-api.txt
```

### Variables d'environnement utiles
- `MLFLOW_TRACKING_URI` : URI de suivi MLflow (par défaut `sqlite:///mlflow.db`).
- `ARTIFACTS_DIR` : répertoire contenant les artefacts du modèle (`best_gbr_model.joblib`, `scaler.joblib`, `power_transformer.joblib`, `metadata_modele.json`).
- `MODEL_VERSION` : identifiant ou libellé de version exposé par l'API.
- `LOG_LEVEL` : niveau de journalisation (`INFO`, `DEBUG`, `WARNING`, `ERROR`).

Aucun secret, mot de passe ou jeton d'accès ne doit être placé dans le dépôt.

---

## 5. Exécution du pipeline et gestion MLflow

### Exécuter le pipeline d'entraînement et d'évaluation
Le pipeline compare plusieurs modèles de régression (`LinearRegression` avec résumé OLS, `DecisionTreeRegressor`, `RandomForestRegressor` et `GradientBoostingRegressor`), optimise le `GradientBoostingRegressor` par validation croisée (`GridSearchCV`), évalue les performances sur l'échelle réelle en `kWh` (dont l'erreur par tranche de température) et journalise paramètres, métriques, empreintes SHA-256 et artefacts dans MLflow.

```bash
py -3.12 taches.py pipeline
# ou directement :
python main_appel_sections.py
```

### Lancer l'interface MLflow
```bash
py -3.12 taches.py mlflow
```

### Gérer les versions, l'alias `champion` et le rollback
Utiliser `registre_mlflow_ev.py` pour lister les versions enregistrées, promouvoir une exécution (`run_id`) vers l'alias `champion`, basculer vers une version précédente (`utiliser-version`) ou mettre à jour `manifest.json` :

```bash
python registre_mlflow_ev.py --help
```

---

## 6. Déploiement de l'API et conteneurisation

### Démarrer l'API FastAPI en local
```bash
py -3.12 taches.py api
```

L'API expose notamment :
- `GET /health` : vérification de l'état du service et du chargement des artefacts ;
- `GET /metrics` : métriques au format Prometheus (`ev_api_requests_total`, `ev_api_request_duration_seconds`, `ev_api_predictions_total`, `ev_api_last_predicted_kwh`, `ev_api_model_info`) ;
- `POST /predict` : prédiction de consommation énergétique en `kWh` avec validation Pydantic, vérification des règles physiques (`422` / `400` / `503` / `500`) et propagation de l'en-tête `X-Request-ID`.

### Exemple de requête (`POST /predict`)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-req-001" \
  -d '{
    "vitesse_kmh": 85.0,
    "acceleration": 0.4,
    "temperature_c": 12.0
  }'
```

### Commandes Docker (si un `Dockerfile` est présent à la racine)
```bash
py -3.12 taches.py image
py -3.12 taches.py conteneur
py -3.12 taches.py arreter
```

---

## 7. Monitoring, observabilité et détection de drift

- **Journalisation des prédictions :** chaque prédiction peut être enregistrée dans `logs/predictions.jsonl`.
- **Tableau de bord de suivi :** `dashboard_monitoring_ev.py` agrège les informations système/hôte, les statistiques des prédictions, les métriques d'évaluation et l'état du drift pour produire `logs/dashboard_monitoring.html`.
- **Analyse et simulation de Data Drift :** `monitoring_drift_ev.py` compare la distribution de référence à un jeu récent (ou simulé) via le **PSI** (*Population Stability Index*) et le test de **Kolmogorov-Smirnov** (`ks_2samp`), produit `logs/rapport_data_drift.json` et recommande des actions correctives.

```bash
python monitoring_drift_ev.py --simuler-drift
python dashboard_monitoring_ev.py
```

### Repères d'interprétation du drift
- **Data Drift :** dérive de la distribution des variables d'entrée (ex. : changement de vitesse moyenne ou de température).
- **Concept Drift :** modification de la relation statistique/physique entre les variables d'entrée et la consommation `kWh`.
- **Model Performance Drift :** dégradation mesurée des métriques de prédiction (`MAE`, `RMSE`) lorsque les valeurs réelles (`kWh`) deviennent disponibles.

---

## 8. Tests automatisés et CI/CD

### Lancer les tests et la vérification qualité
```bash
py -3.12 taches.py tests
ruff check .
```

La suite `pytest` vérifie le pipeline, l'API, le monitoring, le drift et la génération du tableau de bord avec un objectif de couverture d'au moins `80 %`.

### Intégration continue (GitHub Actions)
Le workflow `.github/workflows/ci-cd.yml` s'exécute sur `push` et `pull_request` (branches `main` et `master`) ainsi que manuellement (`workflow_dispatch`) afin de contrôler la qualité du code (`ruff`), exécuter `pytest` avec contrôle de couverture et valider la construction de l'image Docker lorsque le `Dockerfile` est présent.

---

## 9. Scénario de démonstration rapide (environ 3 minutes)

1. Lancer `py -3.12 taches.py tests` pour montrer que la suite de tests passe avec une couverture supérieure à `80 %`.
2. Ouvrir l'interface MLflow (`py -3.12 taches.py mlflow`) pour présenter les expériences, les métriques en `kWh` et le registre (`champion` / rollback).
3. Démarrer l'API (`py -3.12 taches.py api`), appeler `GET /health` et `POST /predict`, puis consulter `/metrics`.
4. Exécuter une simulation de drift (`python monitoring_drift_ev.py --simuler-drift`) et ouvrir `logs/dashboard_monitoring.html`.

---

## 10. Livrables associés

Ce dépôt accompagne le rapport technique et la présentation du TP intégrateur MLOps. Avant le dépôt final sur GitHub, vérifier que le fichier `.gitignore` exclut uniquement les environnements locaux, caches, secrets et fichiers temporaires sans masquer le code source, les tests, les workflows ni la documentation.