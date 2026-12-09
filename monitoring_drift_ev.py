# -*- coding: utf-8 -*-
"""
Journalisation des prédictions, indicateurs de monitoring et analyse
de dérive (Data Drift) avec Evidently pour le projet MLOps VE.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DOSSIER_LOGS_DEFAUT = Path(os.getenv("LOGS_DIR", "logs"))
FICHIER_LOG_PREDICTIONS = DOSSIER_LOGS_DEFAUT / "predictions.jsonl"
RAPPORT_DRIFT_HTML = DOSSIER_LOGS_DEFAUT / "rapport_data_drift.html"
RAPPORT_DRIFT_JSON = DOSSIER_LOGS_DEFAUT / "rapport_data_drift.json"

COLONNES_FEATURES = [
    "Vitesse_Unifiee",
    "Acceleration_Unifiee",
    "Temperature_Unifiee",
]


def journaliser_prediction(
    vitesse_kmh: float,
    acceleration_ms2: float,
    temperature_c: float,
    consommation_predite_kwh: float,
    latence_ms: float,
    version_modele: str = "gbr-v1",
    request_id: str = "n/a",
    chemin_log: Path = FICHIER_LOG_PREDICTIONS,
) -> Path:
    """Ajoute une ligne JSON structurée pour chaque prédiction effectuée."""
    chemin = Path(chemin_log)
    chemin.parent.mkdir(parents=True, exist_ok=True)

    enregistrement = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "version_modele": version_modele,
        "Vitesse_Unifiee": float(vitesse_kmh),
        "Acceleration_Unifiee": float(acceleration_ms2),
        "Temperature_Unifiee": float(temperature_c),
        "consommation_predite_kwh": float(consommation_predite_kwh),
        "latence_ms": round(float(latence_ms), 3),
    }

    with chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(enregistrement, ensure_ascii=False) + "\n")

    return chemin


def charger_journal_predictions(chemin_log: Path = FICHIER_LOG_PREDICTIONS) -> pd.DataFrame:
    """Charge l'historique des prédictions en DataFrame."""
    chemin = Path(chemin_log)
    if not chemin.exists():
        return pd.DataFrame()

    lignes: list[dict[str, Any]] = []
    with chemin.open("r", encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                lignes.append(json.loads(ligne))

    if not lignes:
        return pd.DataFrame()
    return pd.DataFrame(lignes)


def calculer_metriques_monitoring(chemin_log: Path = FICHIER_LOG_PREDICTIONS) -> dict[str, Any]:
    """Calcule des indicateurs opérationnels simples à partir des logs d'inférence."""
    df = charger_journal_predictions(chemin_log)
    if df.empty:
        return {
            "nb_predictions": 0,
            "latence_moy_ms": None,
            "latence_p95_ms": None,
            "kwh_moy": None,
            "kwh_min": None,
            "kwh_max": None,
        }

    latences = df["latence_ms"].astype(float).to_numpy()
    kwh = df["consommation_predite_kwh"].astype(float).to_numpy()

    return {
        "nb_predictions": int(len(df)),
        "latence_moy_ms": round(float(np.mean(latences)), 3),
        "latence_p95_ms": round(float(np.percentile(latences, 95)), 3),
        "kwh_moy": round(float(np.mean(kwh)), 4),
        "kwh_min": round(float(np.min(kwh)), 4),
        "kwh_max": round(float(np.max(kwh)), 4),
    }


def simuler_donnees_courantes_derivees(
    df_reference: pd.DataFrame,
    decalage_vitesse_kmh: float = 22.0,
    decalage_temp_c: float = -12.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Génère un échantillon courant simulé avec dérive (vitesse plus élevée, froid accru)."""
    rng = np.random.default_rng(seed)
    df_courant = df_reference[COLONNES_FEATURES].copy()
    df_courant["Vitesse_Unifiee"] = np.clip(
        df_courant["Vitesse_Unifiee"] + decalage_vitesse_kmh + rng.normal(0.0, 5.0, len(df_courant)),
        0.0,
        250.0,
    )
    df_courant["Acceleration_Unifiee"] = np.clip(
        df_courant["Acceleration_Unifiee"] + rng.normal(0.0, 0.35, len(df_courant)),
        -15.0,
        15.0,
    )
    df_courant["Temperature_Unifiee"] = np.clip(
        df_courant["Temperature_Unifiee"] + decalage_temp_c + rng.normal(0.0, 3.0, len(df_courant)),
        -50.0,
        60.0,
    )
    return df_courant


def executer_rapport_drift_evidently(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    sortie_html: Path = RAPPORT_DRIFT_HTML,
    sortie_json: Path = RAPPORT_DRIFT_JSON,
) -> dict[str, Any]:
    """
    Exécute une analyse de dérive avec Evidently si installé,
    avec repli statistique (PSI / moyenne-écart-type) si la version/API diffère.
    """
    Path(sortie_html).parent.mkdir(parents=True, exist_ok=True)
    colonnes = [c for c in COLONNES_FEATURES if c in reference_df.columns and c in current_df.columns]
    ref = reference_df[colonnes].dropna()
    cur = current_df[colonnes].dropna()

    evidently_ok = False
    drift_detecte = False
    details_colonnes: dict[str, Any] = {}

    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        rapport = Report(metrics=[DataDriftPreset()])
        rapport.run(reference_data=ref, current_data=cur)
        rapport.save_html(str(sortie_html))
        rapport_dict = rapport.as_dict()
        evidently_ok = True

        for col in colonnes:
            moy_ref = float(ref[col].mean())
            moy_cur = float(cur[col].mean())
            std_ref = float(ref[col].std(ddof=0)) or 1.0
            ecart_types = abs(moy_cur - moy_ref) / std_ref
            col_derive = ecart_types >= 0.5
            drift_detecte = drift_detecte or col_derive
            details_colonnes[col] = {
                "moyenne_reference": round(moy_ref, 4),
                "moyenne_courante": round(moy_cur, 4),
                "ecart_en_ecart_type": round(ecart_types, 4),
                "derive_detectee": col_derive,
            }
    except Exception as exc:
        for col in colonnes:
            moy_ref = float(ref[col].mean())
            moy_cur = float(cur[col].mean())
            std_ref = float(ref[col].std(ddof=0)) or 1.0
            ecart_types = abs(moy_cur - moy_ref) / std_ref
            col_derive = ecart_types >= 0.5
            drift_detecte = drift_detecte or col_derive
            details_colonnes[col] = {
                "moyenne_reference": round(moy_ref, 4),
                "moyenne_courante": round(moy_cur, 4),
                "ecart_en_ecart_type": round(ecart_types, 4),
                "derive_detectee": col_derive,
                "note_evidently": str(exc),
            }

    resume = {
        "horodatage_utc": datetime.now(timezone.utc).isoformat(),
        "evidently_rapport_genere": evidently_ok,
        "rapport_html": str(sortie_html) if evidently_ok else None,
        "drift_global_detecte": bool(drift_detecte),
        "nb_lignes_reference": int(len(ref)),
        "nb_lignes_courantes": int(len(cur)),
        "colonnes": details_colonnes,
    }

    with Path(sortie_json).open("w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2, ensure_ascii=False)

    return resume


def _cli() -> None:
    import argparse
    from pipeline_ev_sections import section1_charger_et_preparer_donnees

    parser = argparse.ArgumentParser(
        description="CLI de monitoring et simulation de dérive (Data Drift) VE."
    )
    sous = parser.add_subparsers(dest="commande", required=True)

    sous.add_parser("metriques", help="Affiche les indicateurs de monitoring à partir des logs.")

    p_sim = sous.add_parser("simuler-drift", help="Simule une dérive et génère le rapport.")
    p_sim.add_argument("--decalage-vitesse", type=float, default=22.0)
    p_sim.add_argument("--decalage-temp", type=float, default=-12.0)

    args = parser.parse_args()

    if args.commande == "metriques":
        print(json.dumps(calculer_metriques_monitoring(), indent=2, ensure_ascii=False))
    elif args.commande == "simuler-drift":
        df_ref = section1_charger_et_preparer_donnees()
        df_cur = simuler_donnees_courantes_derivees(
            df_ref,
            decalage_vitesse_kmh=args.decalage_vitesse,
            decalage_temp_c=args.decalage_temp,
        )
        res = executer_rapport_drift_evidently(df_ref, df_cur)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()