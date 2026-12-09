# -*- coding: utf-8 -*-
"""
Tests d'API (FastAPI TestClient) pour le service de prédiction de consommation VE.
"""

import math
import os
import pytest
from fastapi.testclient import TestClient

import api_ev


@pytest.fixture
def client():
    """Fournit un client de test FastAPI avec le cycle de vie (lifespan) exécuté."""
    with TestClient(api_ev.app) as test_client:
        yield test_client


@pytest.mark.skipif(
    not os.path.exists(os.path.join(api_ev.DOSSIER_ARTEFACTS, "best_gbr_model.joblib")),
    reason="Artefacts absents dans le dossier configuré pour l'API.",
)
def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["artefacts_charges"] is True
    assert "version_modele" in data


@pytest.mark.skipif(
    not os.path.exists(os.path.join(api_ev.DOSSIER_ARTEFACTS, "best_gbr_model.joblib")),
    reason="Artefacts absents dans le dossier configuré pour l'API.",
)
def test_predict_valide_et_request_id(client):
    payload = {"vitesse_kmh": 80.0, "acceleration_ms2": 0.2, "temperature_c": -5.0}
    headers = {"X-Request-ID": "test-req-123"}

    response = client.post("/predict", json=payload, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["consommation_predite_kwh"], float)
    assert data["vitesse_kmh"] == 80.0
    assert data["acceleration_ms2"] == 0.2
    assert data["temperature_c"] == -5.0
    assert data["version_modele"] == api_ev.VERSION_MODELE
    assert data["request_id"] == "test-req-123"


def test_predict_donnees_invalides_422(client):
    payload_incomplet = {"vitesse_kmh": 80.0, "temperature_c": -5.0}
    response = client.post("/predict", json=payload_incomplet)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"vitesse_kmh": -20.0, "acceleration_ms2": 0.2, "temperature_c": -5.0},
        {"vitesse_kmh": 260.0, "acceleration_ms2": 0.2, "temperature_c": -5.0},
        {"vitesse_kmh": 80.0, "acceleration_ms2": -20.0, "temperature_c": -5.0},
        {"vitesse_kmh": 80.0, "acceleration_ms2": 20.0, "temperature_c": -5.0},
        {"vitesse_kmh": 80.0, "acceleration_ms2": 0.2, "temperature_c": -60.0},
        {"vitesse_kmh": 80.0, "acceleration_ms2": 0.2, "temperature_c": 70.0},
    ],
)
def test_predict_regles_physiques_violees_400(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "Règle physique violée" in response.json()["detail"]


def test_predict_valeur_non_finie_400(client):
    # JSON standard n'accepte pas NaN/Infinity; on teste directement la fonction métier
    with pytest.raises(api_ev.HTTPException) as exc_info:
        api_ev.valider_regles_physiques(80.0, math.nan, -5.0, request_id="req-nan")
    assert exc_info.value.status_code == 400
    assert "nombre fini" in exc_info.value.detail


def test_predict_503_si_artefacts_absents(client, monkeypatch):
    monkeypatch.setattr(api_ev.app.state, "artefacts", {})
    payload = {"vitesse_kmh": 80.0, "acceleration_ms2": 0.2, "temperature_c": -5.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 503


def test_charger_artefacts_manquant(tmp_path):
    with pytest.raises(FileNotFoundError):
        api_ev.charger_artefacts(str(tmp_path))


def test_predict_500_si_erreur_inference(client, monkeypatch):
    def _plante(_artefacts, _requete):
        raise RuntimeError("échec simulé")

    monkeypatch.setattr(api_ev, "calculer_prediction_kwh", _plante)
    payload = {"vitesse_kmh": 80.0, "acceleration_ms2": 0.2, "temperature_c": -5.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 500
