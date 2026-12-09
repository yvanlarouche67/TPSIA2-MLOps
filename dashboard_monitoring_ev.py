# -*- coding: utf-8 -*-
"""
Générateur de tableau de bord de monitoring (console + HTML) pour le pipeline VE.
"""

from __future__ import annotations

import html
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _charger_json_si_existe(chemin: Path) -> dict[str, Any]:
    if not chemin.exists():
        return {}
    return json.loads(chemin.read_text(encoding="utf-8"))


def _charger_predictions(chemin_log: Path) -> pd.DataFrame:
    if not chemin_log.exists() or chemin_log.stat().st_size == 0:
        return pd.DataFrame()
    lignes: list[dict[str, Any]] = []
    with chemin_log.open("r", encoding="utf-8") as f:
        for ligne in f:
            contenu = ligne.strip()
            if contenu:
                lignes.append(json.loads(contenu))
    return pd.DataFrame(lignes) if lignes else pd.DataFrame()


def construire_synthese_monitoring(
    *,
    chemin_predictions: str | Path = "logs/predictions.jsonl",
    chemin_drift: str | Path = "logs/rapport_data_drift.json",
    chemin_evaluation: str | Path = "artifacts/rapport_evaluation.json",
) -> dict[str, Any]:
    """Assemble les métriques techniques, métriques modèle/prédictions et résultats de drift."""
    df_preds = _charger_predictions(Path(chemin_predictions))
    rapport_drift = _charger_json_si_existe(Path(chemin_drift))
    rapport_eval = _charger_json_si_existe(Path(chemin_evaluation))

    load_avg = None
    if hasattr(os, "getloadavg"):
        try:
            load_avg = [round(float(x), 3) for x in os.getloadavg()]
        except OSError:
            load_avg = None

    metriques_techniques: dict[str, Any] = {
        "pid": os.getpid(),
        "python_version": platform.python_version(),
        "plateforme": platform.system(),
        "cpu_count": os.cpu_count() or 1,
        "load_avg": load_avg,
        "fichier_predictions_existe": Path(chemin_predictions).exists(),
        "rapport_drift_existe": Path(chemin_drift).exists(),
    }

    stats_predictions: dict[str, Any] = {
        "nb_predictions": int(len(df_preds)),
        "versions_modele": sorted(df_preds["version_modele"].dropna().unique().tolist())
        if not df_preds.empty and "version_modele" in df_preds.columns
        else [],
    }
    if not df_preds.empty and "consommation_predite_kwh" in df_preds.columns:
        conso = (
            pd.to_numeric(df_preds["consommation_predite_kwh"], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
        )
        if conso.size > 0:
            stats_predictions["conso_moyenne_kwh"] = round(float(np.mean(conso)), 4)
            stats_predictions["conso_min_kwh"] = round(float(np.min(conso)), 4)
            stats_predictions["conso_max_kwh"] = round(float(np.max(conso)), 4)

    return {
        "genere_le_utc": datetime.now(timezone.utc).isoformat(),
        "metriques_techniques": metriques_techniques,
        "predictions": stats_predictions,
        "evaluation_modele": rapport_eval.get("metriques_kwh", {}),
        "version_modele_reference": rapport_eval.get(
            "version_modele", os.getenv("MODEL_VERSION", "best_gbr_v1")
        ),
        "drift": {
            "statut_global": rapport_drift.get("statut_global", "indisponible"),
            "alerte_declenchee": bool(rapport_drift.get("alerte_declenchee", False)),
            "seuil_psi_alerte": rapport_drift.get("seuil_psi_alerte", 0.25),
            "variables": rapport_drift.get("variables", {}),
        },
    }


def generer_dashboard_html(
    synthese: dict[str, Any],
    chemin_sortie: str | Path = "logs/dashboard_monitoring.html",
) -> Path:
    """Écrit un tableau de bord HTML lisible pour démonstration et captures d'écran."""
    sortie = Path(chemin_sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)

    tech = synthese["metriques_techniques"]
    preds = synthese["predictions"]
    drift = synthese["drift"]
    eval_kwh = synthese.get("evaluation_modele", {})

    lignes_drift = ""
    for nom_var, infos in drift.get("variables", {}).items():
        lignes_drift += (
            f"<tr>"
            f"<td>{html.escape(str(nom_var))}</td>"
            f"<td>{infos.get('n_reference', '-')}</td>"
            f"<td>{infos.get('n_courant', '-')}</td>"
            f"<td>{infos.get('moyenne_reference', '-')}</td>"
            f"<td>{infos.get('moyenne_courante', '-')}</td>"
            f"<td>{infos.get('psi', '-')}</td>"
            f"<td>{infos.get('ks_statistique', '-')}</td>"
            f"<td><strong>{html.escape(str(infos.get('statut_drift', '-')))}</strong></td>"
            f"</tr>\n"
        )

    if not lignes_drift:
        lignes_drift = '<tr><td colspan="8">Aucune variable de drift évaluée pour le moment.</td></tr>'

    contenu_html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>Dashboard MLOps — Consommation VE</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f5f7fa; color: #1f2937; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #6b7280; font-size: 0.9em; margin-bottom: 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #ffffff; border-radius: 8px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .kpi {{ font-size: 1.6em; font-weight: bold; color: #0f766e; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: #ffffff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e5e7eb; text-align: left; font-size: 0.92em; }}
    th {{ background: #111827; color: #ffffff; }}
  </style>
</head>
<body>
  <h1>Monitoring &amp; Observabilité — Prédiction Consommation VE</h1>
  <div class="meta">Généré le (UTC) : {html.escape(str(synthese["genere_le_utc"]))} | Modèle : {html.escape(str(synthese["version_modele_reference"]))}</div>

  <div class="grid">
    <div class="card">
      <div>Prédictions journalisées</div>
      <div class="kpi">{preds.get("nb_predictions", 0)}</div>
      <div>Moyenne : {preds.get("conso_moyenne_kwh", "-")} kWh</div>
    </div>
    <div class="card">
      <div>Performance modèle (Test kWh)</div>
      <div class="kpi">RMSE {eval_kwh.get("rmse_kwh", "-")}</div>
      <div>MAE : {eval_kwh.get("mae_kwh", "-")} kWh</div>
    </div>
    <div class="card">
      <div>Statut Data Drift</div>
      <div class="kpi">{html.escape(str(drift.get("statut_global", "indisponible")))}</div>
      <div>Alerte : {"OUI" if drift.get("alerte_declenchee") else "NON"} (seuil PSI {drift.get("seuil_psi_alerte", 0.25)})</div>
    </div>
    <div class="card">
      <div>Métriques techniques hôte</div>
      <div class="kpi">CPU : {tech.get("cpu_count", 1)} cœurs</div>
      <div>Python {html.escape(str(tech.get("python_version", "")))} ({html.escape(str(tech.get("plateforme", "")))})</div>
    </div>
  </div>

  <h2>Détail du Data Drift par variable</h2>
  <table>
    <thead>
      <tr>
        <th>Variable</th>
        <th>N réf.</th>
        <th>N courant</th>
        <th>Moy. réf.</th>
        <th>Moy. courante</th>
        <th>PSI</th>
        <th>KS stat</th>
        <th>Statut</th>
      </tr>
    </thead>
    <tbody>
      {lignes_drift}
    </tbody>
  </table>
</body>
</html>
"""
    sortie.write_text(contenu_html, encoding="utf-8")
    return sortie


def executer_dashboard(
    chemin_html: str | Path = "logs/dashboard_monitoring.html",
) -> dict[str, Any]:
    """Construit la synthèse de monitoring, génère le HTML et affiche un résumé."""
    synthese = construire_synthese_monitoring()
    chemin_genere = generer_dashboard_html(synthese, chemin_sortie=chemin_html)
    resultat = {**synthese, "fichier_dashboard_html": str(chemin_genere)}
    print(json.dumps(resultat, indent=2, ensure_ascii=False))
    return resultat


if __name__ == "__main__":
    executer_dashboard()
