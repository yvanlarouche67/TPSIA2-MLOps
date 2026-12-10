"""
Script d'appel par section permettant d'exécuter et de corriger unitairement
chaque étape du pipeline, incluant la journalisation MLflow.

Auteur : Yvan Larouche
"""

import argparse

from pipeline_ev_sections import (
    predire_consommation_kwh,
    section1_charger_et_preparer_donnees,
    section2_analyse_exploratoire,
    section3_preparer_train_test,
    section4_entrainer_modeles_comparatifs,
    section5_optimiser_modele,
    section6_visualiser_resultats,
    section7_enregistrer_mlflow_et_artefacts,
)


def executer_pipeline(section: str = "tout", afficher_graphiques: bool = True):
    """Exécute uniquement la section demandée (et ses dépendances minimales) ou tout le pipeline."""
    print(f"=== EXÉCUTION DU PIPELINE (MODE : {section.upper()}) ===")

    # Section 1 : chargement et nettoyage des données
    df_nettoye = section1_charger_et_preparer_donnees()
    if section == "1":
        print("Section 1 terminée avec succès.")
        return {"df_nettoye": df_nettoye}

    # Section 2 : analyse exploratoire
    if section in ("2", "tout"):
        resume_iqr = section2_analyse_exploratoire(
            df_nettoye, afficher_graphiques=afficher_graphiques
        )
        if section == "2":
            print("Section 2 terminée avec succès.")
            return {"df_nettoye": df_nettoye, "resume_iqr": resume_iqr}

    # Section 3 : prétraitement et séparation Train/Test sans fuite de données
    donnees_prep = section3_preparer_train_test(
        df_nettoye,
        afficher_graphiques=(afficher_graphiques and section in ("3", "tout")),
    )
    if section == "3":
        print("Section 3 terminée avec succès.")
        return {"donnees_prep": donnees_prep}

    # Section 4 : modèles comparatifs (Baseline)
    resultats_comp = section4_entrainer_modeles_comparatifs(donnees_prep)
    if section == "4":
        print("Section 4 terminée avec succès.")
        return {"donnees_prep": donnees_prep, "resultats_comp": resultats_comp}

    # Section 5 : optimisation par GridSearchCV
    resultats_opt = section5_optimiser_modele(donnees_prep, resultats_comp)
    if section == "5":
        print("Section 5 terminée avec succès.")
        return {"donnees_prep": donnees_prep, "resultats_opt": resultats_opt}

    # Section 6 : visualisations finales
    section6_visualiser_resultats(
        resultats_comp,
        resultats_opt,
        afficher_graphiques=afficher_graphiques,
    )
    if section == "6":
        print("Section 6 terminée avec succès.")
        return {"donnees_prep": donnees_prep, "resultats_opt": resultats_opt}

    # Section 7 : sauvegarde des artefacts et journalisation MLflow
    resultats_mlflow = section7_enregistrer_mlflow_et_artefacts(
        donnees_prep, resultats_opt
    )

    # Test rapide d'inférence depuis les artefacts sauvegardés
    exemple_kwh = predire_consommation_kwh(
        vitesse_kmh=80.0,
        acceleration_ms2=0.2,
        temperature_c=-5.0,
    )
    print(f"Exemple d'inférence (80 km/h, 0.2 m/s², -5 °C) : {exemple_kwh:.4f} kWh")

    print("Pipeline complet avec MLflow terminé avec succès.")
    return {
        "df_nettoye": df_nettoye,
        "donnees_prep": donnees_prep,
        "resultats_comp": resultats_comp,
        "resultats_opt": resultats_opt,
        "resultats_mlflow": resultats_mlflow,
    }


if __name__ == "__main__":
    # Valeurs possibles : "1", "2", "3", "4", "5", "6", "7", ou "tout"
    SECTION_A_EXECUTER = "tout"
    AFFICHER_GRAPHIQUES = False

    parser = argparse.ArgumentParser(
        description="Exécution unitaire par section du pipeline EV."
    )
    parser.add_argument(
        "--section",
        choices=["1", "2", "3", "4", "5", "6", "7", "tout"],
        default=SECTION_A_EXECUTER,
        help="Numéro de section à exécuter unitairement (1 à 7) ou 'tout'.",
    )
    parser.add_argument(
        "--sans-graphiques",
        action="store_true",
        help="Désactive l'affichage bloquant des graphiques matplotlib.",
    )
    args, _ = parser.parse_known_args()

    executer_pipeline(
        section=args.section,
        afficher_graphiques=(AFFICHER_GRAPHIQUES and not args.sans_graphiques),
    )
