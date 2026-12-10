#!/usr/bin/env python3
"""
Lanceur de tâches multiplateforme pour le TP MLOps Véhicule Électrique (TPMPDSIA).

Exemples :
    py -3.12 taches.py installer
    py -3.12 taches.py pipeline
    py -3.12 taches.py mlflow
    py -3.12 taches.py feast-appliquer
    py -3.12 taches.py api
    py -3.12 taches.py tests
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
VENV = RACINE / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
FEAST_EXE = VENV / ("Scripts/feast.exe" if os.name == "nt" else "bin/feast")

ENV = {
    **os.environ,
    "PYTHONIOENCODING": "utf-8",
}


def lancer(*args: str, python: bool = True) -> None:
    if python and not PY.exists():
        sys.exit(
            "Environnement .venv absent : lancez d'abord « py -3.12 taches.py installer »."
        )
    commande = [str(PY), *args] if python else list(args)
    print("$", " ".join(commande[1:] if python else commande), flush=True)
    resultat = subprocess.run(commande, check=False, cwd=RACINE, env=ENV)
    if resultat.returncode != 0:
        sys.exit(resultat.returncode)


def py(*args: str) -> None:
    lancer(*args, python=True)


def docker(*args: str) -> None:
    if not shutil.which("docker"):
        sys.exit("Docker est introuvable sur ce poste.")
    lancer("docker", *args, python=False)


def installer(*_) -> None:
    """Crée .venv avec Python 3.12 et installe les dépendances complètes."""
    if sys.version_info[:2] != (3, 12):
        sys.exit(
            f"Python 3.12 requis pour créer l'environnement (actuel : {sys.version.split()[0]}).\n"
            "Sous Windows : py -3.12 taches.py installer"
        )
    if not PY.exists():
        lancer(sys.executable, "-m", "venv", str(VENV), python=False)
    py("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
    py("-m", "pip", "install", "-r", "requirements.txt")
    py("-m", "pip", "check")


def pipeline(*_) -> None:
    """Exécute la préparation des données, l'entraînement et l'export des artefacts."""
    py("main_appel_sections.py")


def mlflow(*_) -> None:
    """Démarre l'interface MLflow locale sur http://127.0.0.1:5000 (1 worker)."""
    py(
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--workers",
        "1",
    )


def feast_appliquer(*_) -> None:
    """Enregistre les définitions Feast et matérialise les features vers SQLite."""
    repo = RACINE / "feature_repo"
    if not FEAST_EXE.exists():
        sys.exit("Exécutable feast introuvable dans .venv.")
    subprocess.run([str(FEAST_EXE), "apply"], cwd=repo, env=ENV, check=True)
    subprocess.run(
        [str(FEAST_EXE), "materialize", "2026-12-04T00:00:00", "2026-12-07T00:00:00"],
        cwd=repo,
        env=ENV,
        check=True,
    )


def feast_demo(*_) -> None:
    """Exécute le service Feast (lecture historique, en ligne et inférence)."""
    py("feast_service.py")


def api(*args: str) -> None:
    """Démarre l'API FastAPI (api_ev.py) avec Uvicorn sur le port 8000."""
    py(
        "-m",
        "uvicorn",
        "api_ev:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--reload",
        *args,
    )


def tests(*args: str) -> None:
    """Lance les tests automatisés avec pytest."""
    py("-m", "pytest", "-v", *args)


def image(*_) -> None:
    """Construit l'image Docker api-consommation-ve:1.0."""
    docker("build", "--no-cache", "-t", "api-consommation-ve:1.0", ".")


def conteneur(*_) -> None:
    """Démarre le conteneur ve-api sur le port 8000."""
    docker(
        "run", "-d", "--name", "ve-api", "-p", "8000:8000", "api-consommation-ve:1.0"
    )


def arreter(*_) -> None:
    """Arrête le conteneur ve-api."""
    docker("stop", "ve-api")


def nettoyer(*_) -> None:
    """Supprime les caches temporaires (hors .venv et artefacts sauvegardés)."""
    for nom in (".pytest_cache", "__pycache__"):
        shutil.rmtree(RACINE / nom, ignore_errors=True)
    for cache in RACINE.rglob("__pycache__"):
        if ".venv" not in cache.parts:
            shutil.rmtree(cache, ignore_errors=True)
    print("Caches nettoyés.")


def aide(*_) -> None:
    """Affiche la liste des tâches disponibles."""
    print(__doc__)
    print("Tâches disponibles :")
    for nom, fn in TACHES.items():
        print(f"  {nom:<18} {(fn.__doc__ or '').strip()}")


TACHES = {
    f.__name__.replace("_", "-"): f
    for f in (
        aide,
        installer,
        pipeline,
        mlflow,
        feast_appliquer,
        feast_demo,
        api,
        tests,
        image,
        conteneur,
        arreter,
        nettoyer,
    )
}

if __name__ == "__main__":
    commande = sys.argv[1] if len(sys.argv) > 1 else "aide"
    if commande not in TACHES:
        print(f"Tâche inconnue : « {commande} ».")
        aide()
        sys.exit(1)
    TACHES[commande](*sys.argv[2:])
