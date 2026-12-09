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
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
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
        "power_transformer": os.path.join(dossier_artefacts, "power_transformer.joblib"),
    }
    fichiers_manquants = [nom for nom, chemin in chemins.items() if not os.path.exists(chemin)]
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
    return all(cle in artefacts and artefacts[cle] is not None for cle in CLES_ARTEFACTS_REQUISES)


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


def calculer_prediction_kwh(artefacts: dict[str, Any], requete: RequetePrediction) -> float:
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
    y_pred_kwh = artefacts["power_transformer"].inverse_transform(
        np.asarray(y_pred_trans).reshape(-1, 1)
    ).ravel()[0]

    resultat = float(y_pred_kwh)
    if not math.isfinite(resultat):
        raise ValueError("La prédiction produite n'est pas un nombre fini.")
    return resultat


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge les artefacts au démarrage de l'application si disponibles."""
    app.state.artefacts_dir = DOSSIER_ARTEFACTS
    try:
        app.state.artefacts = charger_artefacts(app.state.artefacts_dir)
        logger.info("Artefacts chargés depuis '%s'.", app.state.artefacts_dir)
    except FileNotFoundError as exc:
        app.state.artefacts = None
        logger.warning("Démarrage sans artefacts préchargés : %s", exc)
    yield


app = FastAPI(
    title="API Prédiction Consommation VE",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def ajouter_request_id(request: Request, call_next):
    """Ajoute un identifiant unique à chaque requête et journalise la latence."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    debut = time.perf_counter()

    response = await call_next(request)
    duree_ms = (time.perf_counter() - debut) * 1000.0
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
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
        logger.exception("Erreur lors de l'inférence (request_id=%s) : %s", request_id, exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Erreur interne lors de l'inférence.", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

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
            logger.warning("Journalisation ignorée (request_id=%s) : %s", request_id, exc)

    return ReponsePrediction(
        consommation_predite_kwh=consommation,
        vitesse_kmh=requete.vitesse_kmh,
        acceleration_ms2=requete.acceleration_ms2,
        temperature_c=requete.temperature_c,
        version_modele=VERSION_MODELE,
        request_id=request_id,
    )