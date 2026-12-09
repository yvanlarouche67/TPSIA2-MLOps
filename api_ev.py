# -*- coding: utf-8 -*-
"""
API d'inférence FastAPI pour prédire la consommation d'énergie
d'un véhicule électrique (en kWh).
"""

from contextlib import asynccontextmanager
import logging
import math
import os
import uuid
import joblib
from fastapi import FastAPI, HTTPException, Request
import numpy as np
import pandas as pd
from pydantic import BaseModel

DOSSIER_ARTEFACTS = os.getenv("ARTIFACTS_DIR", "artifacts")
VERSION_MODELE = os.getenv("MODEL_VERSION", "gbr-v1")

COLONNES_BRUTES = [
    "Vitesse_Unifiee",
    "Acceleration_Unifiee",
    "Temperature_Unifiee",
]
COLONNES_Z = [f"{col}_ZScore" for col in COLONNES_BRUTES]

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("api_ev")


class RequetePredictionEV(BaseModel):
    """Schéma d'entrée validé pour une requête de prédiction en kWh."""

    vitesse_kmh: float
    acceleration_ms2: float
    temperature_c: float

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "vitesse_kmh": 80.0,
                    "acceleration_ms2": 0.2,
                    "temperature_c": -5.0,
                }
            ]
        }
    }


class ReponsePredictionEV(BaseModel):
    """Schéma de réponse retourné par le point de terminaison /predict."""

    consommation_predite_kwh: float
    vitesse_kmh: float
    acceleration_ms2: float
    temperature_c: float
    version_modele: str
    request_id: str


def valider_regles_physiques(
    vitesse_kmh: float,
    acceleration_ms2: float,
    temperature_c: float,
    request_id: str = "n/a",
) -> None:
    """Valide les contraintes physiques réalistes d'un VE (HTTP 400 si violées)."""
    valeurs = {
        "vitesse_kmh": vitesse_kmh,
        "acceleration_ms2": acceleration_ms2,
        "temperature_c": temperature_c,
    }
    for nom, val in valeurs.items():
        if not math.isfinite(val):
            logger.warning(
                "evenement=rejet_validation request_id=%s champ=%s raison=non_fini",
                request_id,
                nom,
            )
            raise HTTPException(
                status_code=400,
                detail=f"Règle physique violée : {nom} doit être un nombre fini.",
            )

    if not (0.0 <= vitesse_kmh <= 250.0):
        logger.warning(
            "evenement=rejet_validation request_id=%s champ=vitesse_kmh valeur=%s",
            request_id,
            vitesse_kmh,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                f"Règle physique violée : vitesse_kmh ({vitesse_kmh}) "
                "doit être comprise entre 0.0 et 250.0 km/h."
            ),
        )

    if not (-15.0 <= acceleration_ms2 <= 15.0):
        logger.warning(
            "evenement=rejet_validation request_id=%s champ=acceleration_ms2 valeur=%s",
            request_id,
            acceleration_ms2,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                f"Règle physique violée : acceleration_ms2 ({acceleration_ms2}) "
                "doit être comprise entre -15.0 et 15.0 m/s²."
            ),
        )

    if not (-50.0 <= temperature_c <= 60.0):
        logger.warning(
            "evenement=rejet_validation request_id=%s champ=temperature_c valeur=%s",
            request_id,
            temperature_c,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                f"Règle physique violée : temperature_c ({temperature_c}) "
                "doit être comprise entre -50.0 et 60.0 °C."
            ),
        )


def charger_artefacts(dossier: str = DOSSIER_ARTEFACTS) -> dict:
    """Charge le modèle et les transformateurs depuis le disque."""
    chemin_modele = os.path.join(dossier, "best_gbr_model.joblib")
    chemin_scaler = os.path.join(dossier, "scaler.joblib")
    chemin_pt = os.path.join(dossier, "power_transformer.joblib")

    for chemin in (chemin_modele, chemin_scaler, chemin_pt):
        if not os.path.exists(chemin):
            raise FileNotFoundError(f"Artefact introuvable : {chemin}")

    return {
        "model": joblib.load(chemin_modele),
        "scaler": joblib.load(chemin_scaler),
        "pt": joblib.load(chemin_pt),
    }


def calculer_prediction_kwh(artefacts: dict, requete: RequetePredictionEV) -> float:
    """Exécute la prédiction en kWh à partir des artefacts chargés en mémoire."""
    df_entree_brut = pd.DataFrame(
        [[requete.vitesse_kmh, requete.acceleration_ms2, requete.temperature_c]],
        columns=COLONNES_BRUTES,
    )
    X_scaled_df = pd.DataFrame(
        artefacts["scaler"].transform(df_entree_brut),
        columns=COLONNES_Z,
    )
    y_pred_yeo = artefacts["model"].predict(X_scaled_df).reshape(-1, 1)
    y_pred_yeo_df = pd.DataFrame(y_pred_yeo, columns=["Energy_Consumption_Unifiee"])
    y_pred_kwh = float(artefacts["pt"].inverse_transform(y_pred_yeo_df)[0, 0])

    if not np.isfinite(y_pred_kwh):
        raise ValueError("La prédiction générée n'est pas un nombre fini.")

    return y_pred_kwh


def _obtenir_request_id(request: Request | None) -> str:
    if request is not None:
        entete = request.headers.get("X-Request-ID")
        if entete:
            return entete.strip()[:64]
    return uuid.uuid4().hex[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge les artefacts au démarrage de l'API et libère les ressources à l'arrêt."""
    logger.info(
        "evenement=demarrage_api version_modele=%s dossier_artefacts=%s",
        VERSION_MODELE,
        DOSSIER_ARTEFACTS,
    )
    try:
        app.state.artefacts = charger_artefacts(DOSSIER_ARTEFACTS)
    except Exception as exc:
        app.state.artefacts = {}
        logger.error("evenement=erreur_chargement_artefacts erreur=%s", exc)
    yield
    if hasattr(app.state, "artefacts"):
        app.state.artefacts.clear()
    logger.info("evenement=arret_api version_modele=%s", VERSION_MODELE)


app = FastAPI(
    title="API Consommation Énergie VE",
    description="Service d'inférence MLOps prédisant la consommation d'un véhicule électrique en kWh.",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def verifier_sante():
    """Vérifie que le service et les artefacts requis sont disponibles."""
    artefacts = getattr(app.state, "artefacts", {})
    est_pret = all(k in artefacts for k in ("model", "scaler", "pt"))
    return {
        "status": "ok" if est_pret else "degraded",
        "artefacts_charges": est_pret,
        "version_modele": VERSION_MODELE,
        "dossier_artefacts": DOSSIER_ARTEFACTS,
    }


@app.post("/predict", response_model=ReponsePredictionEV)
def predire(requete: RequetePredictionEV, request: Request):
    """Calcule la consommation énergétique prédite en kWh pour un état donné du véhicule."""
    request_id = _obtenir_request_id(request)
    artefacts = getattr(app.state, "artefacts", {})
    if not all(k in artefacts for k in ("model", "scaler", "pt")):
        logger.error("evenement=service_indisponible request_id=%s", request_id)
        raise HTTPException(
            status_code=503, detail="Les artefacts du modèle ne sont pas chargés."
        )

    valider_regles_physiques(
        requete.vitesse_kmh,
        requete.acceleration_ms2,
        requete.temperature_c,
        request_id=request_id,
    )

    try:
        kwh = calculer_prediction_kwh(artefacts, requete)
    except Exception as exc:
        logger.exception(
            "evenement=erreur_inference request_id=%s erreur=%s",
            request_id,
            exc,
        )
        raise HTTPException(
            status_code=500, detail=f"Erreur lors de l'inférence : {exc}"
        ) from exc

    logger.info(
        "evenement=prediction_ok request_id=%s version_modele=%s kwh=%.4f",
        request_id,
        VERSION_MODELE,
        kwh,
    )

    return ReponsePredictionEV(
        consommation_predite_kwh=kwh,
        vitesse_kmh=requete.vitesse_kmh,
        acceleration_ms2=requete.acceleration_ms2,
        temperature_c=requete.temperature_c,
        version_modele=VERSION_MODELE,
        request_id=request_id,
    )