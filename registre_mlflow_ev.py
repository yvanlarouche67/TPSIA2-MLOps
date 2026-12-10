"""
Gestion du Model Registry MLflow, de l'alias « champion », du rollback
et du manifeste de traçabilité pour la consommation énergétique VE (kWh).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient

URI_DEFAUT = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIENCE_DEFAUT = os.getenv("MLFLOW_NOM_EXPERIENCE", "Consommation_Energie_VE_MLOps")
MODELE_REGISTRE_DEFAUT = os.getenv("MLFLOW_NOM_MODELE", "consommation-energie-ve-gbr")
ALIAS_DEFAUT = os.getenv("MLFLOW_ALIAS_ACTIF", "champion")
DOSSIER_ARTEFACTS_DEFAUT = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))


def initialiser_client(tracking_uri: str = URI_DEFAUT) -> MlflowClient:
    """Configure MLflow et retourne un MlflowClient."""
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def obtenir_dernier_run_id(
    nom_experience: str = EXPERIENCE_DEFAUT,
    tracking_uri: str = URI_DEFAUT,
) -> str:
    """Retourne le run_id le plus récent de l'expérience MLflow."""
    client = initialiser_client(tracking_uri)
    exp = client.get_experiment_by_name(nom_experience)
    if exp is None:
        raise ValueError(f"Expérience MLflow introuvable : « {nom_experience} ».")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        run_view_type=ViewType.ACTIVE_ONLY,
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(
            f"Aucun run trouvé dans l'expérience « {nom_experience} ». "
            "Exécute d'abord le pipeline (Section 7)."
        )
    return runs[0].info.run_id


def enregistrer_et_promouvoir_run(
    run_id: str,
    nom_modele_registre: str = MODELE_REGISTRE_DEFAUT,
    alias: str = ALIAS_DEFAUT,
    chemin_artefact_modele: str = "model",
    dossier_artefacts: Path = DOSSIER_ARTEFACTS_DEFAUT,
    tracking_uri: str = URI_DEFAUT,
) -> dict[str, Any]:
    """
    Enregistre le modèle d'un run existant dans le Model Registry MLflow,
    lui attribue l'alias cible (ex. 'champion') et met à jour manifest.json.
    """
    client = initialiser_client(tracking_uri)
    run = client.get_run(run_id)
    model_uri = f"runs:/{run_id}/{chemin_artefact_modele}"

    version_enregistree = mlflow.register_model(
        model_uri=model_uri,
        name=nom_modele_registre,
    )
    version_str = str(version_enregistree.version)

    client.set_registered_model_alias(
        name=nom_modele_registre,
        alias=alias,
        version=version_str,
    )

    infos = {
        "action": "enregistrer_et_promouvoir",
        "horodatage_utc": datetime.now(UTC).isoformat(),
        "tracking_uri": tracking_uri,
        "run_id": run_id,
        "nom_modele_registre": nom_modele_registre,
        "version": version_str,
        "alias": alias,
        "model_uri": model_uri,
        "metriques": dict(run.data.metrics),
        "parametres": dict(run.data.params),
    }
    ecrire_manifeste(infos, dossier_artefacts)
    return infos


def basculer_version_alias(
    version: str,
    nom_modele_registre: str = MODELE_REGISTRE_DEFAUT,
    alias: str = ALIAS_DEFAUT,
    dossier_artefacts: Path = DOSSIER_ARTEFACTS_DEFAUT,
    tracking_uri: str = URI_DEFAUT,
    motif: str = "promotion_ou_rollback",
) -> dict[str, Any]:
    """
    Déplace l'alias (ex. 'champion') vers une version existante du registre.
    Permet la promotion d'une nouvelle version ou le rollback vers une version antérieure.
    """
    client = initialiser_client(tracking_uri)
    mv = client.get_model_version(name=nom_modele_registre, version=str(version))

    client.set_registered_model_alias(
        name=nom_modele_registre,
        alias=alias,
        version=str(mv.version),
    )

    run = client.get_run(mv.run_id)
    infos = {
        "action": motif,
        "horodatage_utc": datetime.now(UTC).isoformat(),
        "tracking_uri": tracking_uri,
        "run_id": mv.run_id,
        "nom_modele_registre": nom_modele_registre,
        "version": str(mv.version),
        "alias": alias,
        "model_uri": f"models:/{nom_modele_registre}@{alias}",
        "metriques": dict(run.data.metrics),
    }
    ecrire_manifeste(infos, dossier_artefacts)
    return infos


def lister_versions(
    nom_modele_registre: str = MODELE_REGISTRE_DEFAUT,
    tracking_uri: str = URI_DEFAUT,
) -> list[dict[str, Any]]:
    """Retourne l'historique des versions enregistrées et leurs alias."""
    client = initialiser_client(tracking_uri)
    versions = client.search_model_versions(f"name='{nom_modele_registre}'")
    resultat = []
    for v in sorted(versions, key=lambda item: int(item.version)):
        resultat.append(
            {
                "version": str(v.version),
                "run_id": v.run_id,
                "aliases": list(getattr(v, "aliases", []) or []),
                "source": v.source,
            }
        )
    return resultat


def ecrire_manifeste(
    donnees: dict[str, Any],
    dossier_artefacts: Path = DOSSIER_ARTEFACTS_DEFAUT,
) -> Path:
    """Écrit ou met à jour le fichier manifest.json dans le dossier d'artefacts."""
    dossier = Path(dossier_artefacts)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_manifeste = dossier / "manifest.json"
    with chemin_manifeste.open("w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False)
    return chemin_manifeste


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="CLI de gestion du registre MLflow (promotion / rollback / liste)."
    )
    sous = parser.add_subparsers(dest="commande", required=True)

    p_der = sous.add_parser(
        "dernier-run",
        help="Affiche le dernier run_id de l'expérience MLflow.",
    )
    p_der.add_argument("--experience", default=EXPERIENCE_DEFAUT)
    p_der.add_argument("--uri", default=URI_DEFAUT)

    p_prom = sous.add_parser(
        "promouvoir-run",
        help="Enregistre un run et lui assigne l'alias.",
    )
    p_prom.add_argument("--run-id", required=True, help="Identifiant du run MLflow.")
    p_prom.add_argument("--modele", default=MODELE_REGISTRE_DEFAUT)
    p_prom.add_argument("--alias", default=ALIAS_DEFAUT)
    p_prom.add_argument("--uri", default=URI_DEFAUT)

    p_ver = sous.add_parser(
        "utiliser-version",
        help="Déplace l'alias vers une version donnée (promotion ou rollback).",
    )
    p_ver.add_argument(
        "--version", required=True, help="Numéro de version (ex. 1 ou 2)."
    )
    p_ver.add_argument("--modele", default=MODELE_REGISTRE_DEFAUT)
    p_ver.add_argument("--alias", default=ALIAS_DEFAUT)
    p_ver.add_argument("--motif", default="rollback_ou_promotion")
    p_ver.add_argument("--uri", default=URI_DEFAUT)

    p_lst = sous.add_parser(
        "lister", help="Liste les versions du modèle dans le registre."
    )
    p_lst.add_argument("--modele", default=MODELE_REGISTRE_DEFAUT)
    p_lst.add_argument("--uri", default=URI_DEFAUT)

    args = parser.parse_args()

    if args.commande == "dernier-run":
        print(
            obtenir_dernier_run_id(
                nom_experience=args.experience, tracking_uri=args.uri
            )
        )
    elif args.commande == "promouvoir-run":
        res = enregistrer_et_promouvoir_run(
            run_id=args.run_id,
            nom_modele_registre=args.modele,
            alias=args.alias,
            tracking_uri=args.uri,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.commande == "utiliser-version":
        res = basculer_version_alias(
            version=args.version,
            nom_modele_registre=args.modele,
            alias=args.alias,
            tracking_uri=args.uri,
            motif=args.motif,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.commande == "lister":
        res = lister_versions(nom_modele_registre=args.modele, tracking_uri=args.uri)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
