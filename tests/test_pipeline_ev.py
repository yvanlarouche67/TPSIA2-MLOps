# -*- coding: utf-8 -*-
"""
Tests unitaires (pytest) pour valider l'extraction, la préparation des données,
l'absence de fuite de données (Data Leakage), l'entraînement, l'évaluation,
le suivi MLflow, le versionnage d'artefacts et l'inférence en kWh.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import PowerTransformer, StandardScaler

import pipeline_ev_sections as pev
from pipeline_ev_sections import (
    evaluer_erreurs_et_limites,
    justifier_choix_modeles,
    predire_consommation_kwh,
    section1_charger_et_preparer_donnees,
    section2_analyse_exploratoire,
    section3_preparer_train_test,
    section4_entrainer_modeles_comparatifs,
    section5_optimiser_modele,
    section7_enregistrer_mlflow_et_artefacts,
    valider_et_nettoyer_contraintes,
)


def _jeu_donnees_synthetique(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    vitesse = rng.uniform(10.0, 120.0, size=n)
    accel = rng.uniform(-2.0, 2.5, size=n)
    temp = rng.uniform(-15.0, 30.0, size=n)
    # Consommation positive réaliste liée à vitesse, accélération et froid
    conso = (
        8.0
        + 0.08 * vitesse
        + 1.5 * np.maximum(accel, 0.0)
        + 0.12 * np.maximum(15.0 - temp, 0.0)
        + rng.normal(0.0, 0.5, size=n)
    )
    conso = np.clip(conso, 1.0, None)
    return pd.DataFrame(
        {
            "Timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
            "Temperature_Unifiee": temp,
            "Energy_Consumption_Unifiee": conso,
            "Acceleration_Unifiee": accel,
            "Vitesse_Unifiee": vitesse,
        }
    )


def test_section1_colonnes_et_completude():
    """Vérifie que les données nettoyées contiennent les colonnes attendues sans NaN."""
    df = section1_charger_et_preparer_donnees()
    colonnes_attendues = [
        "Timestamp",
        "Temperature_Unifiee",
        "Energy_Consumption_Unifiee",
        "Acceleration_Unifiee",
        "Vitesse_Unifiee",
    ]
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    for col in colonnes_attendues:
        assert col in df.columns

    vars_model = [
        "Temperature_Unifiee",
        "Energy_Consumption_Unifiee",
        "Acceleration_Unifiee",
        "Vitesse_Unifiee",
    ]
    assert df[vars_model].isna().sum().sum() == 0


def test_section2_resume_iqr_sans_graphiques():
    """Vérifie le calcul des statistiques et bornes IQR sans afficher de graphiques."""
    df = _jeu_donnees_synthetique(n=60)
    resume = section2_analyse_exploratoire(df, afficher_graphiques=False)
    for col in (
        "Temperature_Unifiee",
        "Energy_Consumption_Unifiee",
        "Acceleration_Unifiee",
        "Vitesse_Unifiee",
    ):
        assert col in resume
        assert resume[col]["iqr_inf"] <= resume[col]["iqr_sup"]


def test_valider_et_nettoyer_contraintes_filtre_aberrants_et_types():
    """Vérifie la coercition numérique, l'exclusion des inf/NaN et le filtrage physique."""
    df_sale = pd.DataFrame(
        {
            "Vitesse_Unifiee": ["80.0", "320.0", "50.0", np.inf, None],
            "Acceleration_Unifiee": [0.2, 0.5, -0.3, 0.1, 0.0],
            "Temperature_Unifiee": [-5.0, 10.0, -80.0, 15.0, 5.0],
            "Energy_Consumption_Unifiee": [12.0, 18.0, 7.0, 10.0, 9.0],
        }
    )
    df_valide = valider_et_nettoyer_contraintes(df_sale, filtrer_aberrants=True)
    assert len(df_valide) == 1
    assert float(df_valide["Vitesse_Unifiee"].iloc[0]) == pytest.approx(80.0)


def test_valider_et_nettoyer_contraintes_colonne_manquante():
    """Vérifie qu'une colonne obligatoire absente déclenche ValueError."""
    df_incomplet = pd.DataFrame(
        {
            "Vitesse_Unifiee": [60.0],
            "Acceleration_Unifiee": [0.1],
            "Energy_Consumption_Unifiee": [10.0],
        }
    )
    with pytest.raises(ValueError, match="Colonnes obligatoires manquantes"):
        valider_et_nettoyer_contraintes(df_incomplet)


def test_section3_sans_fuite_de_donnees_et_standardisation():
    """Vérifie la séparation Train/Test et la standardisation centrée/réduite sur Train."""
    df = section1_charger_et_preparer_donnees()
    prep = section3_preparer_train_test(
        df, test_size=0.3, random_state=42, afficher_graphiques=False
    )

    X_train = prep["X_train"]
    X_test = prep["X_test"]
    y_train = prep["y_train"]
    y_test = prep["y_test"]

    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert set(X_train.index).isdisjoint(set(X_test.index))

    # Sur X_train, la moyenne Z-Score doit être proche de 0 et l'écart-type proche de 1
    assert np.allclose(X_train.mean().values, 0.0, atol=1e-6)
    assert np.allclose(X_train.std(ddof=0).values, 1.0, atol=1e-6)


def test_sections4_et_5_entrainement_optimisation_justification_et_diagnostic(
    monkeypatch,
):
    """Vérifie la comparaison, GridSearchCV, la justification et l'analyse des résidus."""
    df = _jeu_donnees_synthetique(n=90)
    prep = section3_preparer_train_test(
        df, test_size=0.25, random_state=42, afficher_graphiques=False
    )

    grille_rapide = {
        "n_estimators": [20, 40],
        "learning_rate": [0.1],
        "max_depth": [2, 3],
    }
    gs_originale = GridSearchCV

    def _gs_rapide(*args, **kwargs):
        kwargs["param_grid"] = grille_rapide
        kwargs["cv"] = 3
        return gs_originale(*args, **kwargs)

    monkeypatch.setattr(pev, "GridSearchCV", _gs_rapide)

    comp = section4_entrainer_modeles_comparatifs(prep, random_state=42)
    assert "gradient_boosting_initial" in comp["modeles"]

    opt = section5_optimiser_modele(prep, comp, random_state=42)
    assert opt["rmse_kwh"] >= 0.0
    assert opt["mae_kwh"] >= 0.0
    assert np.isfinite(opt["r2_final"])

    justif = justifier_choix_modeles(comp, opt)
    assert "Gradient Boosting (Optimal)" in justif["modeles_evalues"]
    assert opt["justification"]["modele_retenu"] == justif["modele_retenu"]

    diag = opt["diagnostic_erreurs"]
    assert "biais_moyen_kwh" in diag
    assert "erreur_abs_p50_kwh" in diag
    assert "erreur_abs_p90_kwh" in diag
    assert len(diag["limites_et_biais"]) > 0

    diag_direct = evaluer_erreurs_et_limites(
        prep,
        y_pred_kwh=np.ones(len(prep["y_test_raw"])) * 10.0,
        y_test_kwh=prep["y_test_raw"]["Energy_Consumption_Unifiee"].to_numpy(),
    )
    assert np.isfinite(diag_direct["biais_moyen_kwh"])


def test_section7_mlflow_et_versionnage_artefacts(tmp_path, monkeypatch):
    """Vérifie la sauvegarde des artefacts, rapport JSON, métadonnées SHA-256 et run MLflow."""
    df = _jeu_donnees_synthetique(n=60)
    prep = section3_preparer_train_test(
        df, test_size=0.25, random_state=42, afficher_graphiques=False
    )

    grille_rapide = {"n_estimators": [15], "learning_rate": [0.1], "max_depth": [2]}
    gs_originale = GridSearchCV

    def _gs_rapide(*args, **kwargs):
        kwargs["param_grid"] = grille_rapide
        kwargs["cv"] = 2
        return gs_originale(*args, **kwargs)

    monkeypatch.setattr(pev, "GridSearchCV", _gs_rapide)
    comp = section4_entrainer_modeles_comparatifs(prep, random_state=42)
    opt = section5_optimiser_modele(prep, comp, random_state=42)

    mlflow_db = tmp_path / "mlflow.db"
    art_dir = tmp_path / "artifacts"

    res = section7_enregistrer_mlflow_et_artefacts(
        donnees_prep=prep,
        resultats_optimisation=opt,
        nom_experience="Test_Consommation_VE_MLOps",
        dossier_artefacts=str(art_dir),
        tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
        version_modele="1.0.0-test",
        nom_modele_registre="test_ev_energy_gbr",
    )

    assert os.path.exists(res["chemin_modele"])
    assert os.path.exists(res["chemin_scaler"])
    assert os.path.exists(res["chemin_pt"])
    assert os.path.exists(res["chemin_rapport"])
    assert os.path.exists(res["chemin_metadata"])

    meta = json.loads(open(res["chemin_metadata"], encoding="utf-8").read())
    assert meta["version_modele"] == "1.0.0-test"
    assert meta["run_id"] == res["run_id"]
    assert len(meta["sha256"]["best_gbr_model.joblib"]) == 64


def test_inference_predire_consommation_kwh_artefacts_temporaires(tmp_path):
    """Vérifie l'inférence en kWh sur un jeu d'artefacts temporaires isolés."""
    colonnes_brutes = ["Vitesse_Unifiee", "Acceleration_Unifiee", "Temperature_Unifiee"]
    colonnes_z = [f"{col}_ZScore" for col in colonnes_brutes]

    X_synth = pd.DataFrame(
        [
            [30.0, 0.1, 20.0],
            [60.0, 0.3, 10.0],
            [90.0, 0.5, 0.0],
            [110.0, 0.8, -10.0],
            [50.0, -0.2, 5.0],
            [80.0, 0.2, -5.0],
        ],
        columns=colonnes_brutes,
    )
    y_synth = pd.DataFrame(
        {"Energy_Consumption_Unifiee": [4.5, 8.0, 13.5, 19.0, 6.5, 11.5]}
    )

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_synth), columns=colonnes_z)

    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    y_trans = pt.fit_transform(y_synth).ravel()

    model = GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=42)
    model.fit(X_scaled, y_trans)

    joblib.dump(model, tmp_path / "best_gbr_model.joblib")
    joblib.dump(scaler, tmp_path / "scaler.joblib")
    joblib.dump(pt, tmp_path / "power_transformer.joblib")

    pred = predire_consommation_kwh(
        vitesse_kmh=80.0,
        acceleration_ms2=0.2,
        temperature_c=-5.0,
        dossier_artefacts=str(tmp_path),
    )
    assert isinstance(pred, float)
    assert np.isfinite(pred)


@pytest.mark.skipif(
    not os.path.exists(os.path.join("artifacts", "best_gbr_model.joblib")),
    reason="Artefacts non générés : exécuter d'abord la Section 7.",
)
def test_inference_predire_consommation_kwh_artefacts_reels():
    """Vérifie que l'inférence depuis les artefacts de production retourne un kWh valide."""
    pred = predire_consommation_kwh(
        vitesse_kmh=80.0,
        acceleration_ms2=0.2,
        temperature_c=-5.0,
        dossier_artefacts="artifacts",
    )
    assert isinstance(pred, float)
    assert np.isfinite(pred)
    assert pred > 0.0


def test_lire_csv_avec_retry_reussit_apres_echec_temporaire(tmp_path, monkeypatch):
    """Vérifie qu'une erreur transitoire est absorbée et que la lecture réussit ensuite."""
    fichier_csv = tmp_path / "donnees.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(fichier_csv, index=False)

    lectures = {"compteur": 0}
    read_csv_original = pd.read_csv

    def _read_csv_instable(chemin, *args, **kwargs):
        lectures["compteur"] += 1
        if lectures["compteur"] == 1:
            raise OSError("Verrou temporaire simulé")
        return read_csv_original(chemin, *args, **kwargs)

    monkeypatch.setattr(pev.pd, "read_csv", _read_csv_instable)
    monkeypatch.setattr(pev.time, "sleep", lambda _sec: None)

    df = pev._lire_csv_avec_retry(str(fichier_csv), max_tentatives=3, delai_sec=0.0)
    assert lectures["compteur"] == 2
    assert len(df) == 2


def test_lire_csv_avec_retry_echoue_apres_max_tentatives(tmp_path, monkeypatch):
    """Vérifie que RuntimeError est levée si toutes les tentatives échouent."""
    fichier_inexistant = tmp_path / "absent.csv"
    monkeypatch.setattr(pev.time, "sleep", lambda _sec: None)

    with pytest.raises(RuntimeError, match="après 2 tentatives"):
        pev._lire_csv_avec_retry(
            str(fichier_inexistant), max_tentatives=2, delai_sec=0.0
        )


def test_section1_genere_manifeste_tracabilite_sources_brutes(tmp_path):
    """Vérifie la fusion des sources brutes et l'écriture du manifeste JSON."""
    energie_csv = tmp_path / "ev.csv"
    adas_csv = tmp_path / "adas.csv"
    sortie_csv = tmp_path / "nettoye.csv"
    manifeste_json = tmp_path / "manifest_extraction.json"

    pd.DataFrame(
        {
            "Timestamp": ["2026-01-01 00:00:00", "2026-01-01 00:01:00"],
            "Speed_kmh": [60.0, 90.0],
            "Acceleration_ms2": [0.1, 0.3],
            "Temperature_C": [5.0, -2.0],
            "Humidity_%": [70.0, 75.0],
            "Wind_Speed_ms": [3.0, 4.0],
            "Energy_Consumption_kWh": [10.5, 14.2],
        }
    ).to_csv(energie_csv, index=False)

    pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00", "2026-01-01 00:02:00"],
            "speed_kmh": [60.0, 50.0],
            "acceleration_mps2": [0.1, -0.2],
            "energy_consumption": [10.5, 8.1],
            "weather_condition": ["clear", "snowy"],
        }
    ).to_csv(adas_csv, index=False)

    df_out = pev.section1_charger_et_preparer_donnees(
        fichier_energie=str(energie_csv),
        fichier_adas=str(adas_csv),
        fichier_nettoye_fallback=str(sortie_csv),
        fichier_manifeste=str(manifeste_json),
    )

    assert len(df_out) == 3
    assert sortie_csv.exists()
    assert manifeste_json.exists()

    manifeste = json.loads(manifeste_json.read_text(encoding="utf-8"))
    assert manifeste["mode"] == "sources_brutes"
    assert manifeste["lignes_finales"] == 3
    assert len(manifeste["sources"]) == 2
    assert "horodatage_utc" in manifeste
