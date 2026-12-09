# -*- coding: utf-8 -*-
"""
Tests unitaires pour la journalisation des prédictions, la détection
et la simulation contrôlée de data drift (monitoring_drift_ev.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from monitoring_drift_ev import (
    calculer_psi,
    charger_predictions_jsonl,
    classifier_statut_drift,
    evaluer_data_drift,
    executer_monitoring_drift,
    journaliser_prediction,
    simuler_data_drift,
)


def _df_reference_test(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    return pd.DataFrame(
        {
            "Vitesse_Unifiee": rng.uniform(20.0, 110.0, size=n),
            "Acceleration_Unifiee": rng.normal(0.0, 0.8, size=n),
            "Temperature_Unifiee": rng.normal(12.0, 8.0, size=n),
        }
    )


def test_journaliser_et_charger_predictions_jsonl(tmp_path: Path):
    fichier_log = tmp_path / "predictions.jsonl"
    rec1 = journaliser_prediction(
        vitesse_kmh=85.0,
        acceleration_ms2=0.2,
        temperature_c=-5.0,
        consommation_predite_kwh=12.4,
        version_modele="best_gbr_v1",
        request_id="req-1",
        duree_ms=9.5,
        chemin_log=fichier_log,
    )
    journaliser_prediction(
        vitesse_kmh=50.0,
        acceleration_ms2=-0.1,
        temperature_c=15.0,
        consommation_predite_kwh=7.2,
        version_modele="best_gbr_v1",
        request_id="req-2",
        chemin_log=fichier_log,
    )

    assert rec1["request_id"] == "req-1"
    assert rec1["duree_ms"] == 9.5

    df = charger_predictions_jsonl(fichier_log)
    assert len(df) == 2
    assert list(df["request_id"]) == ["req-1", "req-2"]


def test_psi_sans_drift_vs_avec_drift():
    rng = np.random.default_rng(7)
    ref = rng.normal(60.0, 15.0, size=500)
    similaire = rng.normal(60.5, 15.0, size=500)
    derive = rng.normal(95.0, 15.0, size=500)

    psi_faible = calculer_psi(ref, similaire)
    psi_eleve = calculer_psi(ref, derive)

    assert psi_faible < 0.10
    assert psi_eleve > 0.25


def test_classifier_statut_drift():
    assert classifier_statut_drift(0.02, 0.65) == "aucun"
    assert classifier_statut_drift(0.14, 0.40) == "modere"
    assert classifier_statut_drift(0.32, 0.001) == "eleve"


def test_simulation_controlee_et_rapport_drift(tmp_path: Path):
    df_ref = _df_reference_test(n=250)
    ref_csv = tmp_path / "ref.csv"
    rapport_json = tmp_path / "rapport_drift.json"
    df_ref.to_csv(ref_csv, index=False)

    df_sim = simuler_data_drift(df_ref, n_echantillons=150, random_state=42)
    assert len(df_sim) == 150
    assert float(df_sim["temperature_c"].mean()) < float(
        df_ref["Temperature_Unifiee"].mean()
    )
    assert float(df_sim["vitesse_kmh"].mean()) > float(df_ref["Vitesse_Unifiee"].mean())

    rapport = executer_monitoring_drift(
        chemin_reference=ref_csv,
        chemin_rapport=rapport_json,
        simuler=True,
        n_simulation=150,
        random_state=42,
    )

    assert rapport_json.exists()
    assert rapport["mode"] == "simulation_controlee"
    assert rapport["statut_global"] == "eleve"
    assert rapport["alerte_declenchee"] is True
    assert rapport["nb_variables_evaluees"] == 3
    assert len(rapport["mesures_correctives"]) > 0

    contenu_relus = json.loads(rapport_json.read_text(encoding="utf-8"))
    assert contenu_relus["statut_global"] == "eleve"


def test_evaluer_data_drift_donnees_similaires():
    df_ref = _df_reference_test(n=400)
    df_cur = pd.DataFrame(
        {
            "vitesse_kmh": df_ref["Vitesse_Unifiee"]
            .sample(frac=1.0, random_state=1)
            .to_numpy(),
            "acceleration_ms2": df_ref["Acceleration_Unifiee"]
            .sample(frac=1.0, random_state=2)
            .to_numpy(),
            "temperature_c": df_ref["Temperature_Unifiee"]
            .sample(frac=1.0, random_state=3)
            .to_numpy(),
        }
    )
    rapport = evaluer_data_drift(
        df_ref,
        df_cur,
        mapping_colonnes={
            "vitesse_kmh": "Vitesse_Unifiee",
            "acceleration_ms2": "Acceleration_Unifiee",
            "temperature_c": "Temperature_Unifiee",
        },
    )
    assert rapport["statut_global"] == "aucun"
    assert rapport["alerte_declenchee"] is False


def test_calculer_psi_serie_vide_leve_erreur():
    with pytest.raises(ValueError):
        calculer_psi(np.array([]), np.array([1.0, 2.0]))
