# -*- coding: utf-8 -*-
"""
Suivi des prédictions et détection de data drift pour le pipeline consommation VE.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

COLONNES_CIBLES: dict[str, str] = {
    "vitesse_kmh": "Vitesse_Unifiee",
    "acceleration_ms2": "Acceleration_Unifiee",
    "temperature_c": "Temperature_Unifiee",
}


def journaliser_prediction(
    *,
    vitesse_kmh: float,
    acceleration_ms2: float,
    temperature_c: float,
    consommation_predite_kwh: float,
    version_modele: str,
    request_id: str,
    duree_ms: float | None = None,
    chemin_log: str | Path = "logs/predictions.jsonl",
) -> dict[str, Any]:
    """Ajoute un enregistrement JSON Lines dans le journal des prédictions."""
    fichier = Path(chemin_log)
    fichier.parent.mkdir(parents=True, exist_ok=True)

    enregistrement: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "version_modele": version_modele,
        "vitesse_kmh": float(vitesse_kmh),
        "acceleration_ms2": float(acceleration_ms2),
        "temperature_c": float(temperature_c),
        "consommation_predite_kwh": float(consommation_predite_kwh),
    }
    if duree_ms is not None:
        enregistrement["duree_ms"] = round(float(duree_ms), 3)

    with fichier.open("a", encoding="utf-8") as f:
        f.write(json.dumps(enregistrement, ensure_ascii=False, allow_nan=False) + "\n")

    return enregistrement


def charger_predictions_jsonl(chemin_log: str | Path = "logs/predictions.jsonl") -> pd.DataFrame:
    """Charge l'historique des prédictions depuis un fichier JSONL."""
    fichier = Path(chemin_log)
    if not fichier.exists() or fichier.stat().st_size == 0:
        return pd.DataFrame(
            columns=[
                "timestamp_utc",
                "request_id",
                "version_modele",
                "vitesse_kmh",
                "acceleration_ms2",
                "temperature_c",
                "consommation_predite_kwh",
            ]
        )

    lignes: list[dict[str, Any]] = []
    with fichier.open("r", encoding="utf-8") as f:
        for num_ligne, ligne in enumerate(f, start=1):
            contenu = ligne.strip()
            if not contenu:
                continue
            try:
                lignes.append(json.loads(contenu))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ligne JSON invalide dans '{fichier}' (ligne {num_ligne})") from exc

    return pd.DataFrame(lignes)


def calculer_psi(
    reference: np.ndarray,
    courant: np.ndarray,
    nb_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Calcule le Population Stability Index (PSI) entre deux distributions numériques."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(courant, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if ref.size == 0 or cur.size == 0:
        raise ValueError("Les séries de référence et courante doivent contenir des valeurs finies.")

    quantiles = np.linspace(0.0, 100.0, nb_bins + 1)
    bornes = np.percentile(ref, quantiles)
    bornes[0] = -np.inf
    bornes[-1] = np.inf
    bornes = np.unique(bornes)

    if bornes.size < 2:
        return 0.0

    prop_ref, _ = np.histogram(ref, bins=bornes)
    prop_cur, _ = np.histogram(cur, bins=bornes)

    pct_ref = np.clip(prop_ref / max(ref.size, 1), eps, None)
    pct_cur = np.clip(prop_cur / max(cur.size, 1), eps, None)

    psi = np.sum((pct_cur - pct_ref) * np.log(pct_cur / pct_ref))
    return float(psi)


def classifier_statut_drift(psi: float, p_value_ks: float, seuil_alpha: float = 0.05) -> str:
    """Classe le niveau de dérive : 'aucun', 'modere' ou 'eleve'."""
    if psi >= 0.25 or (psi >= 0.15 and p_value_ks < seuil_alpha):
        return "eleve"
    if psi >= 0.10 or p_value_ks < seuil_alpha:
        return "modere"
    return "aucun"


def evaluer_data_drift(
    df_reference: pd.DataFrame,
    df_courant: pd.DataFrame,
    mapping_colonnes: dict[str, str] | None = None,
    nb_bins: int = 10,
) -> dict[str, Any]:
    """Évalue le drift variable par variable et produit un rapport structuré."""
    mapping = mapping_colonnes or {}
    resultats_variables: dict[str, dict[str, Any]] = {}
    statuts: list[str] = []

    for col_courante in df_courant.columns:
        col_ref = mapping.get(col_courante, col_courante)
        if col_ref not in df_reference.columns:
            continue
        if not (
            pd.api.types.is_numeric_dtype(df_reference[col_ref])
            and pd.api.types.is_numeric_dtype(df_courant[col_courante])
        ):
            continue

        s_ref = pd.to_numeric(df_reference[col_ref], errors="coerce").dropna().to_numpy(dtype=float)
        s_cur = pd.to_numeric(df_courant[col_courante], errors="coerce").dropna().to_numpy(dtype=float)
        if s_ref.size == 0 or s_cur.size == 0:
            continue

        psi = calculer_psi(s_ref, s_cur, nb_bins=nb_bins)
        ks_stat, p_val = ks_2samp(s_ref, s_cur)
        statut = classifier_statut_drift(psi, float(p_val))
        statuts.append(statut)

        resultats_variables[col_courante] = {
            "colonne_reference": col_ref,
            "n_reference": int(s_ref.size),
            "n_courant": int(s_cur.size),
            "moyenne_reference": round(float(np.mean(s_ref)), 4),
            "moyenne_courante": round(float(np.mean(s_cur)), 4),
            "ecart_type_reference": round(float(np.std(s_ref, ddof=1)), 4) if s_ref.size > 1 else 0.0,
            "ecart_type_courant": round(float(np.std(s_cur, ddof=1)), 4) if s_cur.size > 1 else 0.0,
            "psi": round(psi, 4),
            "ks_statistique": round(float(ks_stat), 4),
            "ks_p_value": round(float(p_val), 6),
            "statut_drift": statut,
        }

    if "eleve" in statuts:
        statut_global = "eleve"
    elif "modere" in statuts:
        statut_global = "modere"
    else:
        statut_global = "aucun"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "statut_global": statut_global,
        "nb_variables_evaluees": len(resultats_variables),
        "variables": resultats_variables,
    }


def executer_monitoring_drift(
    chemin_reference: str | Path = "data/processed/Donnees_Finales_Nettoyees.csv",
    chemin_predictions: str | Path = "logs/predictions.jsonl",
    chemin_rapport: str | Path = "logs/rapport_data_drift.json",
    nb_bins: int = 10,
) -> dict[str, Any]:
    """Charge les données de référence et les prédictions loggées, puis écrit le rapport JSON."""
    ref_path = Path(chemin_reference)
    if not ref_path.exists():
        raise FileNotFoundError(f"Fichier de référence introuvable : '{ref_path}'")

    df_ref = pd.read_csv(ref_path)
    df_preds = charger_predictions_jsonl(chemin_predictions)

    mapping_actif: dict[str, str] = {}
    for col_pred, col_ref in COLONNES_CIBLES.items():
        if col_pred in df_preds.columns and col_ref in df_ref.columns:
            mapping_actif[col_pred] = col_ref

    if df_preds.empty or not mapping_actif:
        rapport: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "statut_global": "indisponible",
            "nb_variables_evaluees": 0,
            "raison": "Aucune prédiction disponible ou colonnes incompatibles dans le journal.",
            "variables": {},
        }
    else:
        rapport = evaluer_data_drift(
            df_reference=df_ref,
            df_courant=df_preds[list(mapping_actif.keys())],
            mapping_colonnes=mapping_actif,
            nb_bins=nb_bins,
        )

    rapport_path = Path(chemin_rapport)
    rapport_path.parent.mkdir(parents=True, exist_ok=True)
    rapport_path.write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return rapport


if __name__ == "__main__":
    sortie = executer_monitoring_drift()
    print(json.dumps(sortie, indent=2, ensure_ascii=False))