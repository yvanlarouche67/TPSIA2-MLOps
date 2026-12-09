# Prédiction de la consommation énergétique d'un véhicule électrique (MLOps)

Projet intégrateur MLOps (`TPMPDSIA`) visant à prédire la consommation énergétique d'un véhicule électrique (en `kWh`) à partir des paramètres de conduite et des conditions environnementales. Ce projet met en œuvre un pipeline de préparation et d'entraînement reproductible, le suivi des expériences sous MLflow, une API REST FastAPI validée par Pydantic, des tests automatisés avec `pytest`, un Feature Store local avec Feast (`0.69.0`) et un déploiement conteneurisé sous Docker.

## Sources de données et licences

- **EV Energy Consumption Dataset** (`EV_Energy_Consumption_Dataset.csv`) :
  - **Source** : Kaggle (`https://www.kaggle.com/datasets/ziya07/ev-energy-consumption-dataset`, auteur : `ziya07`)
  - **Dimensions** : 5 000 lignes × 19 colonnes
  - **Variables clés** : `Speed_kmh`, `Acceleration_ms2`, `Temperature_C`, `Slope_%`, `Driving_Mode`, `Road_Type`, `Battery_State_%`, `Battery_Temperature_C`, `Energy_Consumption_kWh`
- **ADAS-EV Dataset** (`ADAS_EV_Dataset.csv`) :
  - **Source** : Kaggle (`https://www.kaggle.com/datasets/ziya07/adas-ev-dataset`, auteur : `ziya07`)
  - **Dimensions** : 10 000 lignes × 15 colonnes
  - **Variables clés** : `speed_kmh`, `acceleration_mps2`, `battery_level`, `energy_consumption`, `regen_braking_usage`, `weather_condition`, `road_type`, `traffic_density`
- **Jeu consolidé / nettoyé** (`Donnees_VE_Fusionnees_Nettoyees.csv` / `Donnees_Finales_Nettoyees.csv`) :
  - **Dimensions** : 15 000 lignes × 35 colonnes sur le fichier fusionné de base (nettoyage, filtrage et préparation réalisés par le pipeline)
  - **Licence et confidentialité** : vérifier la licence spécifique de chaque jeu de données sur sa fiche Kaggle avant toute diffusion externe ; usage académique sans données personnelles (PII).

## Architecture et composants clés

- `pipeline_ev_sections.py` et `main_appel_sections.py` : ingestion, nettoyage, préparation des données, entraînement et export des artefacts.
- `api_ev.py` : API REST FastAPI servie par Uvicorn (`GET /health`, `POST /predict`, `GET /docs`) avec validation des entrées par Pydantic et chargement des artefacts (`joblib`) au démarrage.
- `feast_service.py` et `feature_repo/` : service d'interrogation Feast (`lire_features_en_ligne`, `lire_features_historiques`, `predire_depuis_feast`), registre local, source Parquet et magasin en ligne SQLite.
- `test_pipeline_ev.py` et `test_api_ev.py` : tests automatisés du pipeline et des endpoints de l'API avec `pytest`.
- `Dockerfile`, `.dockerignore` et `requirements.txt` : construction et exécution de l'image `api-consommation-ve:1.0` (conteneur `ve-api`, port `8000`) avec `scikit-learn==1.8.0`.
- `mlflow.db`, `mlruns/` et `artifacts/` : suivi des expériences, métriques et artefacts sérialisés du modèle (`best_gbr_model.joblib`, `scaler.joblib`, `power_transformer.joblib`).

## Prérequis et installation

- **Python** : version `3.12` ou supérieure.
- **Docker** : Docker Desktop démarré pour l'exécution en conteneur.

Depuis la racine du projet :

```bash
python --version
pip install -r requirements.txt
```

## Exécution du pipeline et régénération des données

Pour régénérer les données préparées, exécuter l'entraînement et enregistrer les artefacts :

```bash
python main_appel_sections.py
```

Pour consulter l'interface MLflow locale :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Déploiement avec Docker et validation de l'API

```bash
docker build --no-cache -t api-consommation-ve:1.0 .
docker run -d --name ve-api -p 8000:8000 api-consommation-ve:1.0
docker logs ve-api
```

Endpoints disponibles lorsque le conteneur tourne sur le port `8000` :

- `GET http://127.0.0.1:8000/health` : état de santé de l'API et chargement du modèle.
- `POST http://127.0.0.1:8000/predict` : prédiction de consommation en `kWh`.
- `GET http://127.0.0.1:8000/docs` : documentation interactive Swagger UI.

Exemple de requête `POST /predict` :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"vitesse_kmh\": 80, \"acceleration_ms2\": 0.2, \"temperature_c\": -5}"
```

## Tests automatisés et arrêt du conteneur

```bash
pytest -v test_api_ev.py
docker stop ve-api
docker ps -a --filter "name=ve-api"
```

## Étape 3 : Suivi des expériences (MLflow), traçabilité et procédure de rollback

### 1. Architecture de suivi des expériences

L'ensemble des entraînements du modèle de prédiction de la consommation énergétique est tracé localement à l'aide de **MLflow** :

- **Backend Store (métadonnées, paramètres et métriques)** : base SQLite locale `mlflow.db`
- **Artifact Store (modèles et transformateurs sérialisés)** : répertoire local `mlruns/`
- **Nom de l'expérience** : `Consommation_Energie_VE_MLOps`

Lancement de l'interface web MLflow sous Windows (en mode monoprocessus pour éviter les conflits de sockets Multi-Worker) :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1
```

### 2. Synthèse des validations et sauvegarde de référence

- Interface MLflow démarrée sur `sqlite:///mlflow.db` (`http://127.0.0.1:5000`, `--workers 1`) et expérience `Consommation_Energie_VE_MLOps` inspectée.
- Comparaison des runs `GradientBoosting_Optimal` (`f27c952edfb74591944abbc57d29735d` et `03b5bfab430c4189aeb1b29a8fffd462`) validée : `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`, `test_size=0.3`, `random_state=42`, `rmse_test_kwh=0.974`, `mae_test_kwh=0.72`, `r2_train=0.826`, `r2_test=0.816`.
- Artefacts vérifiés dans MLflow (`preprocessing_et_modele/best_gbr_model.joblib`, `power_transformer.joblib`, `scaler.joblib`).
- Sauvegarde de référence `artifacts_backup_v1/` créée et procédure de comparaison et rollback documentée.

## Étape 4 : Gestion des caractéristiques avec Feast (Feature Store)

### Fonctionnement et architecture retenue

Feast (`0.69.0`) centralise la définition des entités et des vues de caractéristiques afin d'éviter le décalage entre entraînement et inférence (*training-serving skew*), tout en permettant de gérer l'historique horodaté (*offline store*) et l'accès rapide par entité (*online store*).

| Composant | Rôle dans le pipeline | Fichier / Emplacement |
| :--- | :--- | :--- |
| **Configuration du dépôt** | Définit le projet `consommation_ve_mlops`, le registre local et les magasins hors ligne / en ligne | `feature_repo/feature_store.yaml` |
| **Définition des entités et vues** | Déclare l'entité `vehicule` (`vehicule_id`) et la vue `ev_telemetry_view` (`Vitesse_Unifiee`, `Acceleration_Unifiee`, `Temperature_Unifiee`) | `feature_repo/ev_features.py` |
| **Offline Store (Parquet)** | Stocke l'historique horodaté pour les jointures temporelles (*point-in-time joins*) lors de l'entraînement | `feature_repo/data/ev_telemetry.parquet` |
| **Online Store (SQLite)** | Sert les dernières valeurs matérialisées à faible latence pour l'inférence | `feature_repo/data/online_store.db` |
| **Service d'interrogation** | Encapsule `lire_features_en_ligne`, `lire_features_historiques` et `predire_depuis_feast` (`StandardScaler` + `PowerTransformer`) | `feast_service.py` |

### Commandes de déploiement et de mise à jour du Feature Store

```bash
# 1. Enregistrer les définitions d'entités et de FeatureViews dans le registre
cd feature_repo
feast apply

# 2. Matérialiser les caractéristiques vers le magasin en ligne SQLite
feast materialize 2026-12-04T00:00:00 2026-12-07T00:00:00
```

### Évolution et ajout d'une nouvelle caractéristique

L'intégration de Feast prépare l'ajout futur de variables contextuelles ou agrégées par véhicule ou tronçon (ex. consommation moyenne glissante, dénivelé, état de santé de la batterie) :

1. Ajouter la nouvelle colonne dans `feature_repo/data/ev_telemetry.parquet`.
2. Déclarer le nouveau `Field(name="...", dtype=Float32)` dans `feature_repo/ev_features.py`.
3. Relancer `feast apply` puis `feast materialize` depuis `feature_repo/`.

## Bilan du projet MLOps

Ce TP intégrateur a permis de mettre en place un cycle de vie MLOps complet et reproductible pour la prédiction de consommation d'un véhicule électrique :

- **Préparation et modélisation** : nettoyage et unification des sources de données, entraînement du modèle `GradientBoosting` et sauvegarde des transformateurs (`scaler.joblib`, `power_transformer.joblib`).
- **Suivi et gouvernance des modèles** : journalisation des expérimentations sous MLflow (`mlflow.db` et `mlruns/`) et conservation d'une copie de référence (`artifacts_backup_v1/`).
- **Déploiement et tests** : exposition via FastAPI/Uvicorn, conteneurisation Docker et validation automatisée par `pytest`.
- **Feature Store (Feast)** : mise en place d'un dépôt Feast opérationnel (`feature_repo/`) et d'un module `feast_service.py` validé pour la lecture historique, la lecture en ligne et l'inférence complète.