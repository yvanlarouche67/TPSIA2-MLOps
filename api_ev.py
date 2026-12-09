# -*- coding: utf-8 -*-
"""
API FastAPI pour la prédiction de consommation énergétique d'un véhicule électrique (kWh).
"""

import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("api_ev")

DOSSIER_ARTEFACTS = os.getenv("ARTIFACTS_DIR", "artifacts")
VERSION_MODELE = os.getenv("MODEL_VERSION", "best_gbr_v1")

# Bornes physiques : vitesse [0.0, 260.0[, accélération [-15.0, 15.0], température [-50.0, 60.0]
VITESSE_MIN = 0.0
VITESSE_MAX_EXCL = 260.0
ACCEL_MIN = -15.0
ACCEL_MAX = 15.0
TEMP_MIN = -50.0
TEMP_MAX = 60.0

COLONNES_BRUTES = [
    "Vitesse_Unifiee",
    "Acceleration_Unifiee",
    "Temperature_Unifiee",
]
COLONNES_ZSCORE = [f"{col}_ZScore" for col in COLONNES_BRUTES]
CLES_ARTEFACTS_REQUISES = ("modele", "scaler", "power_transformer")

# Métriques techniques et applicatives (Prometheus)
REQUETES_TOTAL = Counter(
    "ev_api_requests_total",
    "Nombre total de requêtes HTTP reçues par l'API VE",
    ["method", "path", "status_code"],
)
LATENCE_REQUETES_SEC = Histogram(
    "ev_api_request_duration_seconds",
    "Durée de traitement des requêtes HTTP en secondes",
    ["method", "path"],
)
PREDICTIONS_TOTAL = Counter(
    "ev_api_predictions_total",
    "Nombre total de prédictions énergétiques réussies",
    ["version_modele"],
)
DERNIERE_PREDICTION_KWH = Gauge(
    "ev_api_last_predicted_kwh",
    "Dernière valeur de consommation prédite en kWh",
    ["version_modele"],
)
INFO_MODELE = Gauge(
    "ev_api_model_info",
    "Indicateur actif de la version du modèle déployé",
    ["version_modele", "artifacts_dir"],
)


class RequetePrediction(BaseModel):
    """Schéma d'entrée pour une requête de prédiction de consommation."""

    vitesse_kmh: float = Field(..., description="Vitesse du véhicule en km/h")
    acceleration_ms2: float = Field(..., description="Accélération en m/s²")
    temperature_c: float = Field(..., description="Température ambiante en °C")


class ReponsePrediction(BaseModel):
    """Schéma de réponse retourné par l'endpoint /predict."""

    consommation_predite_kwh: float
    vitesse_kmh: float
    acceleration_ms2: float
    temperature_c: float
    version_modele: str
    request_id: str


def charger_artefacts(dossier_artefacts: str = DOSSIER_ARTEFACTS) -> dict[str, Any]:
    """Charge le modèle, le scaler et le transformateur de cible depuis le disque."""
    chemins = {
        "modele": os.path.join(dossier_artefacts, "best_gbr_model.joblib"),
        "scaler": os.path.join(dossier_artefacts, "scaler.joblib"),
        "power_transformer": os.path.join(
            dossier_artefacts, "power_transformer.joblib"
        ),
    }
    fichiers_manquants = [
        nom for nom, chemin in chemins.items() if not os.path.exists(chemin)
    ]
    if fichiers_manquants:
        raise FileNotFoundError(
            f"Artefacts manquants dans '{dossier_artefacts}' : {', '.join(fichiers_manquants)}"
        )

    return {
        "modele": joblib.load(chemins["modele"]),
        "scaler": joblib.load(chemins["scaler"]),
        "power_transformer": joblib.load(chemins["power_transformer"]),
    }


def _artefacts_valides(artefacts: Any) -> bool:
    """Vérifie que le dictionnaire d'artefacts est non vide et complet."""
    if not isinstance(artefacts, dict) or not artefacts:
        return False
    return all(
        cle in artefacts and artefacts[cle] is not None
        for cle in CLES_ARTEFACTS_REQUISES
    )


def valider_regles_physiques(
    vitesse_kmh: float,
    acceleration_ms2: float,
    temperature_c: float,
    request_id: str | None = None,
) -> None:
    """Valide que les grandeurs physiques sont finies et respectent les bornes."""
    prefixe = f"[request_id={request_id}] " if request_id else ""

    for nom, val in (
        ("vitesse_kmh", vitesse_kmh),
        ("acceleration_ms2", acceleration_ms2),
        ("temperature_c", temperature_c),
    ):
        if not math.isfinite(val):
            raise HTTPException(
                status_code=400,
                detail=f"{prefixe}La valeur de '{nom}' ({val}) doit être un nombre fini.",
            )

    if vitesse_kmh < VITESSE_MIN or vitesse_kmh >= VITESSE_MAX_EXCL:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{prefixe}Règle physique violée pour 'vitesse_kmh' ({vitesse_kmh}) : "
                f"attendu dans [{VITESSE_MIN}, {VITESSE_MAX_EXCL}[."
            ),
        )

    if acceleration_ms2 < ACCEL_MIN or acceleration_ms2 > ACCEL_MAX:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{prefixe}Règle physique violée pour 'acceleration_ms2' ({acceleration_ms2}) : "
                f"attendu dans [{ACCEL_MIN}, {ACCEL_MAX}]."
            ),
        )

    if temperature_c < TEMP_MIN or temperature_c > TEMP_MAX:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{prefixe}Règle physique violée pour 'temperature_c' ({temperature_c}) : "
                f"attendu dans [{TEMP_MIN}, {TEMP_MAX}]."
            ),
        )


def calculer_prediction_kwh(
    artefacts: dict[str, Any], requete: RequetePrediction
) -> float:
    """Calcule la prédiction de consommation en kWh à partir des artefacts et de la requête."""
    df_brut = pd.DataFrame(
        [
            {
                "Vitesse_Unifiee": requete.vitesse_kmh,
                "Acceleration_Unifiee": requete.acceleration_ms2,
                "Temperature_Unifiee": requete.temperature_c,
            }
        ],
        columns=COLONNES_BRUTES,
    )
    X_scaled = pd.DataFrame(
        artefacts["scaler"].transform(df_brut),
        columns=COLONNES_ZSCORE,
    )
    y_pred_trans = artefacts["modele"].predict(X_scaled)
    df_pred_trans = pd.DataFrame(
        np.asarray(y_pred_trans).reshape(-1, 1),
        columns=["Energy_Consumption_Unifiee"],
    )
    y_pred_kwh = (
        artefacts["power_transformer"].inverse_transform(df_pred_trans).ravel()[0]
    )

    resultat = float(y_pred_kwh)
    if not math.isfinite(resultat):
        raise ValueError("La prédiction produite n'est pas un nombre fini.")
    return resultat


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge les artefacts au démarrage de l'application si disponibles."""
    app.state.artefacts_dir = DOSSIER_ARTEFACTS
    INFO_MODELE.labels(
        version_modele=VERSION_MODELE, artifacts_dir=app.state.artefacts_dir
    ).set(1)
    try:
        app.state.artefacts = charger_artefacts(app.state.artefacts_dir)
        logger.info(
            "evenement=demarrage_api artefacts_charges=true dossier=%s",
            app.state.artefacts_dir,
        )
    except FileNotFoundError as exc:
        app.state.artefacts = None
        logger.warning("evenement=demarrage_api artefacts_charges=false raison=%s", exc)
    yield
    logger.info("evenement=arret_api version_modele=%s", VERSION_MODELE)


app = FastAPI(
    title="API Prédiction Consommation VE",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def ajouter_request_id(request: Request, call_next):
    """Ajoute un identifiant unique à chaque requête et journalise la latence et les métriques."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    debut = time.perf_counter()

    response = await call_next(request)
    duree_sec = time.perf_counter() - debut
    duree_ms = duree_sec * 1000.0
    chemin = request.url.path

    response.headers["X-Request-ID"] = request_id
    REQUETES_TOTAL.labels(
        method=request.method,
        path=chemin,
        status_code=str(response.status_code),
    ).inc()
    LATENCE_REQUETES_SEC.labels(method=request.method, path=chemin).observe(duree_sec)

    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
        request_id,
        request.method,
        chemin,
        response.status_code,
        duree_ms,
    )
    return response


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Vérifie l'état du service et la disponibilité des artefacts."""
    dossier = getattr(request.app.state, "artefacts_dir", DOSSIER_ARTEFACTS)
    artefacts = getattr(request.app.state, "artefacts", None)
    if not _artefacts_valides(artefacts):
        try:
            artefacts = charger_artefacts(dossier)
            request.app.state.artefacts = artefacts
        except FileNotFoundError:
            artefacts = None

    return {
        "status": "ok",
        "artefacts_charges": _artefacts_valides(artefacts),
        "version_modele": VERSION_MODELE,
    }


@app.get("/metrics")
def metrics() -> Response:
    """Expose les métriques au format texte Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=ReponsePrediction)
def predict(requete: RequetePrediction, request: Request):
    """Prédit la consommation énergétique en kWh pour un état de conduite donné."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    valider_regles_physiques(
        requete.vitesse_kmh,
        requete.acceleration_ms2,
        requete.temperature_c,
        request_id=request_id,
    )

    dossier = getattr(request.app.state, "artefacts_dir", DOSSIER_ARTEFACTS)
    artefacts = getattr(request.app.state, "artefacts", None)

    if not _artefacts_valides(artefacts):
        if artefacts is None and not hasattr(request.app.state, "_artefacts_override"):
            try:
                artefacts = charger_artefacts(dossier)
                request.app.state.artefacts = artefacts
            except FileNotFoundError:
                artefacts = None

    if not _artefacts_valides(artefacts):
        raise HTTPException(
            status_code=503,
            detail="Service indisponible : artefacts du modèle absents ou incomplets.",
        )

    try:
        consommation = calculer_prediction_kwh(artefacts, requete)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Erreur lors de l'inférence (request_id=%s) : %s", request_id, exc
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Erreur interne lors de l'inférence.",
                "request_id": request_id,
            },
            headers={"X-Request-ID": request_id},
        )

    PREDICTIONS_TOTAL.labels(version_modele=VERSION_MODELE).inc()
    DERNIERE_PREDICTION_KWH.labels(version_modele=VERSION_MODELE).set(consommation)

    if os.getenv("ENABLE_PREDICTION_LOG", "0") == "1":
        try:
            from monitoring_drift_ev import journaliser_prediction

            journaliser_prediction(
                vitesse_kmh=requete.vitesse_kmh,
                acceleration_ms2=requete.acceleration_ms2,
                temperature_c=requete.temperature_c,
                consommation_predite_kwh=consommation,
                version_modele=VERSION_MODELE,
                request_id=request_id,
            )
        except Exception as exc:
            logger.warning(
                "Journalisation ignorée (request_id=%s) : %s", request_id, exc
            )

    return ReponsePrediction(
        consommation_predite_kwh=consommation,
        vitesse_kmh=requete.vitesse_kmh,
        acceleration_ms2=requete.acceleration_ms2,
        temperature_c=requete.temperature_c,
        version_modele=VERSION_MODELE,
        request_id=request_id,
    )
