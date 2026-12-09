# -*- coding: utf-8 -*-
"""
Tests pour l'endpoint /metrics et la génération du tableau de bord de monitoring.
"""

import json
from pathlib import Path

from fastapi.testclient import TestClient

import api_ev
from dashboard_monitoring_ev import (
    construire_synthese_monitoring,
    generer_dashboard_html,
)


def test_endpoint_metrics_prometheus():
    with TestClient(api_ev.app) as client:
        resp_health = client.get("/health")
        assert resp_health.status_code == 200

        resp_metrics = client.get("/metrics")
        assert resp_metrics.status_code == 200
        assert "ev_api_requests_total" in resp_metrics.text
        assert "ev_api_request_duration_seconds" in resp_metrics.text


def test_construction_et_generation_dashboard_html(tmp_path: Path):
    pred_file = tmp_path / "predictions.jsonl"
    drift_file = tmp_path / "drift.json"
    eval_file = tmp_path / "eval.json"
    html_out = tmp_path / "dashboard.html"

    pred_file.write_text(
        json.dumps({"version_modele": "best_gbr_v1", "consommation_predite_kwh": 12.5})
        + "\n",
        encoding="utf-8",
    )
    drift_file.write_text(
        json.dumps(
            {
                "statut_global": "eleve",
                "alerte_declenchee": True,
                "seuil_psi_alerte": 0.25,
                "variables": {
                    "temperature_c": {
                        "n_reference": 1000,
                        "n_courant": 200,
                        "moyenne_reference": 10.0,
                        "moyenne_courante": -8.0,
                        "psi": 4.2,
                        "ks_statistique": 0.7,
                        "statut_drift": "eleve",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    eval_file.write_text(
        json.dumps(
            {
                "version_modele": "best_gbr_v1",
                "metriques_kwh": {"rmse_kwh": 1.25, "mae_kwh": 0.9},
            }
        ),
        encoding="utf-8",
    )

    synthese = construire_synthese_monitoring(
        chemin_predictions=pred_file,
        chemin_drift=drift_file,
        chemin_evaluation=eval_file,
    )
    assert synthese["predictions"]["nb_predictions"] == 1
    assert synthese["drift"]["statut_global"] == "eleve"

    genere = generer_dashboard_html(synthese, chemin_sortie=html_out)
    assert genere.exists()
    html_texte = genere.read_text(encoding="utf-8")
    assert "Monitoring &amp; Observabilité" in html_texte
    assert "temperature_c" in html_texte
