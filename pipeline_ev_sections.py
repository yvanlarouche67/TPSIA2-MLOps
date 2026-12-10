"""
Module de fonctions unitaires pour le pipeline d'analyse et de modélisation
de la consommation énergétique d'un véhicule électrique.

Auteur : Yvan Larouche
"""

import hashlib
import json
import logging
import math
import os
import time
from datetime import UTC, datetime

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import scipy.stats as sts
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pipeline_ev")

COLONNES_FEATURES = [
    "Vitesse_Unifiee",
    "Acceleration_Unifiee",
    "Temperature_Unifiee",
]
COLONNE_CIBLE = "Energy_Consumption_Unifiee"


def _calculer_sha256(chemin_fichier: str) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier artefact."""
    h = hashlib.sha256()
    with open(chemin_fichier, "rb") as f:
        for bloc in iter(lambda: f.read(8192), b""):
            h.update(bloc)
    return h.hexdigest()


# =============================================================================
# SECTION 1 - EXTRACTION ET NETTOYAGE DES DONNÉES
# =============================================================================
def _lire_csv_avec_retry(
    chemin: str,
    sep: str = ",",
    max_tentatives: int = 3,
    delai_sec: float = 0.5,
) -> pd.DataFrame:
    """Lit un fichier CSV avec gestion d'exceptions et tentatives de reprise."""
    derniere_erreur: Exception | None = None
    for tentative in range(1, max_tentatives + 1):
        try:
            df = pd.read_csv(chemin, sep=sep)
            if df.empty:
                raise ValueError(f"Le fichier CSV est vide : {chemin}")
            logger.info(
                "evenement=extraction_source_ok fichier=%s lignes=%d colonnes=%d tentative=%d",
                chemin,
                df.shape[0],
                df.shape[1],
                tentative,
            )
            return df
        except (
            OSError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            ValueError,
        ) as exc:
            derniere_erreur = exc
            logger.warning(
                "evenement=echec_tentative_extraction fichier=%s tentative=%d/%d erreur=%s",
                chemin,
                tentative,
                max_tentatives,
                exc,
            )
            if tentative < max_tentatives:
                time.sleep(delai_sec)

    logger.error(
        "evenement=extraction_source_abandonnee fichier=%s erreur=%s",
        chemin,
        derniere_erreur,
    )
    raise RuntimeError(
        f"Impossible d'extraire la source '{chemin}' après {max_tentatives} tentatives : {derniere_erreur}"
    ) from derniere_erreur


def _enregistrer_tracabilite_extraction(
    chemin_manifeste: str,
    details: dict,
) -> None:
    """Enregistre les métadonnées de traçabilité d'extraction au format JSON."""
    os.makedirs(os.path.dirname(chemin_manifeste), exist_ok=True)
    with open(chemin_manifeste, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    logger.info(
        "evenement=manifeste_extraction_sauvegarde fichier=%s", chemin_manifeste
    )


def section1_charger_et_preparer_donnees(
    fichier_energie: str = "data/raw/EV_Energy_Consumption_Dataset.csv",
    fichier_adas: str = "data/raw/ADAS_EV_Dataset.csv",
    fichier_nettoye_fallback: str = "data/processed/Donnees_Finales_Nettoyees.csv",
    fichier_manifeste: str = "data/processed/manifest_extraction.json",
) -> pd.DataFrame:
    """Charge, unifie et nettoie les sources de données avec journalisation et traçabilité."""
    os.makedirs(os.path.dirname(fichier_nettoye_fallback), exist_ok=True)
    logger.info("evenement=debut_extraction_donnees")

    if os.path.exists(fichier_energie) and os.path.exists(fichier_adas):
        donnee1 = _lire_csv_avec_retry(fichier_energie, sep=",")
        donnee2 = _lire_csv_avec_retry(fichier_adas, sep=",")

        try:
            donnee2.rename(columns={"timestamp": "Timestamp"}, inplace=True)
            donnee1["Timestamp"] = pd.to_datetime(donnee1["Timestamp"])
            donnee2["Timestamp"] = pd.to_datetime(donnee2["Timestamp"])
        except Exception as exc:
            logger.error("evenement=erreur_parsing_timestamp erreur=%s", exc)
            raise ValueError(f"Erreur de conversion des horodatages : {exc}") from exc

        df_fusionne = pd.merge(
            donnee1.reset_index(), donnee2, on="Timestamp", how="outer"
        )
        logger.info(
            "evenement=fusion_sources_ok lignes_energie=%d lignes_adas=%d lignes_fusionnees=%d",
            donnee1.shape[0],
            donnee2.shape[0],
            df_fusionne.shape[0],
        )

        colonnes_utiles = [
            "Timestamp",
            "Speed_kmh",
            "Acceleration_ms2",
            "Temperature_C",
            "Humidity_%",
            "Wind_Speed_ms",
            "Energy_Consumption_kWh",
            "speed_kmh",
            "acceleration_mps2",
            "energy_consumption",
            "weather_condition",
        ]
        colonnes_manquantes = [
            c for c in colonnes_utiles if c not in df_fusionne.columns
        ]
        if colonnes_manquantes:
            logger.error(
                "evenement=colonnes_attendues_absentes colonnes=%s", colonnes_manquantes
            )
            raise KeyError(
                f"Colonnes attendues absentes après fusion : {colonnes_manquantes}"
            )

        mat_net = df_fusionne[colonnes_utiles].copy()

        mat_net["Vitesse_Unifiee"] = mat_net["Speed_kmh"].combine_first(
            mat_net["speed_kmh"]
        )
        mat_net["Acceleration_Unifiee"] = mat_net["Acceleration_ms2"].combine_first(
            mat_net["acceleration_mps2"]
        )
        mat_net["Temperature_Unifiee"] = mat_net["Temperature_C"].combine_first(
            mat_net["weather_condition"]
        )
        mat_net["Energy_Consumption_Unifiee"] = mat_net[
            "Energy_Consumption_kWh"
        ].combine_first(mat_net["energy_consumption"])

        mat_net_fin = mat_net[
            [
                "Timestamp",
                "Temperature_Unifiee",
                "Energy_Consumption_Unifiee",
                "Acceleration_Unifiee",
                "Vitesse_Unifiee",
            ]
        ].copy()

        temperature_mapping = {
            "snowy": -1.5,
            "foggy": 2.5,
            "rainy": 8.0,
            "cloudy": 15.0,
            "sunny": 20.0,
            "clear": 20.0,
        }
        mat_net_fin["Temperature_Unifiee"] = (
            mat_net_fin["Temperature_Unifiee"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace(temperature_mapping)
        )
        mat_net_fin["Temperature_Unifiee"] = pd.to_numeric(
            mat_net_fin["Temperature_Unifiee"], errors="coerce"
        )

        nb_avant_dropna = len(mat_net_fin)
        mat_net_fin.dropna(
            subset=[
                "Temperature_Unifiee",
                "Energy_Consumption_Unifiee",
                "Acceleration_Unifiee",
                "Vitesse_Unifiee",
            ],
            inplace=True,
        )
        nb_supprimees_na = nb_avant_dropna - len(mat_net_fin)

        mat_net_fin.to_csv(fichier_nettoye_fallback, index=False, encoding="utf-8")
        logger.info(
            "evenement=extraction_et_unification_terminees lignes_finales=%d lignes_na_supprimees=%d sortie=%s",
            len(mat_net_fin),
            nb_supprimees_na,
            fichier_nettoye_fallback,
        )

        _enregistrer_tracabilite_extraction(
            fichier_manifeste,
            {
                "horodatage_utc": datetime.now(UTC).isoformat(),
                "mode": "sources_brutes",
                "sources": [
                    {
                        "fichier": fichier_energie,
                        "lignes": int(donnee1.shape[0]),
                        "colonnes": int(donnee1.shape[1]),
                    },
                    {
                        "fichier": fichier_adas,
                        "lignes": int(donnee2.shape[0]),
                        "colonnes": int(donnee2.shape[1]),
                    },
                ],
                "lignes_fusionnees": int(df_fusionne.shape[0]),
                "lignes_na_supprimees": int(nb_supprimees_na),
                "lignes_finales": len(mat_net_fin),
                "fichier_sortie": fichier_nettoye_fallback,
            },
        )
        return mat_net_fin

    if os.path.exists(fichier_nettoye_fallback):
        logger.info(
            "evenement=chargement_fallback_nettoye fichier=%s", fichier_nettoye_fallback
        )
        mat_net_fin = _lire_csv_avec_retry(fichier_nettoye_fallback, sep=",")
        if "Unnamed: 0" in mat_net_fin.columns:
            mat_net_fin.drop(columns=["Unnamed: 0"], inplace=True)

        _enregistrer_tracabilite_extraction(
            fichier_manifeste,
            {
                "horodatage_utc": datetime.now(UTC).isoformat(),
                "mode": "fallback_nettoye",
                "sources": [
                    {
                        "fichier": fichier_nettoye_fallback,
                        "lignes": len(mat_net_fin),
                    }
                ],
                "lignes_finales": len(mat_net_fin),
                "fichier_sortie": fichier_nettoye_fallback,
            },
        )
        return mat_net_fin

    logger.error(
        "evenement=aucune_source_disponible energie=%s adas=%s fallback=%s",
        fichier_energie,
        fichier_adas,
        fichier_nettoye_fallback,
    )
    raise FileNotFoundError(
        "Aucun fichier de données trouvé (ni les CSV bruts, ni 'Donnees_Finales_Nettoyees.csv')."
    )


# =============================================================================
# SECTION 2 - ANALYSE EXPLORATOIRE DES DONNÉES (AED / IQR)
# =============================================================================
def section2_analyse_exploratoire(
    df: pd.DataFrame, afficher_graphiques: bool = True
) -> dict:
    """Calcule les statistiques descriptives et les bornes IQR par variable."""
    variables = [
        ("Temperature_Unifiee", "Température Unifiée (°C)"),
        ("Energy_Consumption_Unifiee", "Énergie consommée (kWh)"),
        ("Acceleration_Unifiee", "Accélération Unifiée (m/s²)"),
        ("Vitesse_Unifiee", "Vitesse Unifiée (km/h)"),
    ]

    n_obs = len(df)
    bins_sturges = math.ceil(1 + math.log2(n_obs)) if n_obs > 0 else 15
    print(f"\nNombre d'observations : {n_obs} | Intervalles (Sturges) : {bins_sturges}")

    resume_iqr = {}
    for col, label in variables:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lim_inf = q1 - 1.5 * iqr
        lim_sup = q3 + 1.5 * iqr
        resume_iqr[col] = {
            "moyenne": float(df[col].mean()),
            "ecart_type": float(df[col].std()),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "iqr_inf": float(lim_inf),
            "iqr_sup": float(lim_sup),
        }
        print(f"\n--- {label} ({col}) ---")
        print(f"Moyenne : {df[col].mean():.4f} | Écart-type : {df[col].std():.4f}")
        print(f"Min     : {df[col].min():.4f} | Max        : {df[col].max():.4f}")
        print(f"IQR Inf : {lim_inf:.4f} | IQR Sup    : {lim_sup:.4f}")

        if afficher_graphiques:
            ax = df[col].plot.box(sym="b.", title=f"Boîte à moustaches - {label}")
            ax.set_ylabel(label)
            plt.show()

    return resume_iqr


# =============================================================================
# SECTION 3 - PRÉTRAITEMENT ET SÉPARATION SANS DATA LEAKAGE
# =============================================================================
def valider_et_nettoyer_contraintes(
    df: pd.DataFrame,
    filtrer_aberrants: bool = True,
) -> pd.DataFrame:
    """Valide les types/contraintes et applique un filtrage sur les bornes physiques."""
    requis = set(COLONNES_FEATURES + [COLONNE_CIBLE])
    manquantes = sorted(requis - set(df.columns))
    if manquantes:
        logger.error(
            "evenement=validation_contraintes_echec colonnes_manquantes=%s",
            manquantes,
        )
        raise ValueError(f"Colonnes obligatoires manquantes : {manquantes}")

    df_valide = df.copy()
    for col in COLONNES_FEATURES + [COLONNE_CIBLE]:
        df_valide[col] = pd.to_numeric(df_valide[col], errors="coerce")

    df_valide.replace([np.inf, -np.inf], np.nan, inplace=True)
    avant_na = len(df_valide)
    df_valide.dropna(subset=COLONNES_FEATURES + [COLONNE_CIBLE], inplace=True)
    logger.info(
        "evenement=validation_types_ok lignes_initiales=%d lignes_valides=%d lignes_supprimees=%d",
        avant_na,
        len(df_valide),
        avant_na - len(df_valide),
    )

    if filtrer_aberrants and not df_valide.empty:
        avant_filt = len(df_valide)
        masque_physique = (
            df_valide["Vitesse_Unifiee"].between(0.0, 250.0)
            & df_valide["Acceleration_Unifiee"].between(-15.0, 15.0)
            & df_valide["Temperature_Unifiee"].between(-50.0, 60.0)
            & (df_valide[COLONNE_CIBLE] > 0.0)
        )
        df_valide = df_valide.loc[masque_physique].copy()
        logger.info(
            "evenement=filtrage_bornes_physiques_ok lignes_avant=%d lignes_apres=%d lignes_exclues=%d",
            avant_filt,
            len(df_valide),
            avant_filt - len(df_valide),
        )

    return df_valide


def section3_preparer_train_test(
    df: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
    afficher_graphiques: bool = True,
    filtrer_aberrants: bool = True,
) -> dict:
    """Valide les contraintes, sépare Train/Test puis ajuste StandardScaler et Yeo-Johnson sur Train."""
    df_propre = valider_et_nettoyer_contraintes(df, filtrer_aberrants=filtrer_aberrants)
    colonnes_features = COLONNES_FEATURES
    colonne_cible = COLONNE_CIBLE

    X_raw = df_propre[colonnes_features].copy()
    y_raw = df_propre[[colonne_cible]].copy()

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw, y_raw, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    colonnes_z = [col + "_ZScore" for col in colonnes_features]
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_raw), columns=colonnes_z, index=X_train_raw.index
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_raw), columns=colonnes_z, index=X_test_raw.index
    )

    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    y_train = pt.fit_transform(y_train_raw).ravel()
    y_test = pt.transform(y_test_raw).ravel()

    print("\nVérification Z-Score sur X_train (moyenne ~ 0, std ~ 1) :")
    print(X_train.describe().loc[["mean", "std"]])

    matrix_train = X_train.copy()
    matrix_train["Y_YeoJohnson"] = y_train
    print("\nMatrice de corrélation (Train) :")
    print(matrix_train.corr())

    if afficher_graphiques:
        sts.probplot(
            y_train_raw[colonne_cible],
            dist=sts.norm,
            plot=plt.figure(figsize=(8, 6)).add_subplot(111),
        )
        plt.title("QQ-Plot de la variable cible (Train - Énergie Brute)")
        plt.show()

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        y_train_raw[colonne_cible].hist(bins=50)
        plt.title("Distribution Originale (Train)")
        plt.subplot(1, 2, 2)
        pd.Series(y_train).hist(bins=50)
        plt.title("Distribution Yeo-Johnson (Train)")
        plt.tight_layout()
        plt.show()

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_raw": y_train_raw,
        "y_test_raw": y_test_raw,
        "scaler": scaler,
        "power_transformer": pt,
    }


# =============================================================================
# SECTION 4 - ENTRAÎNEMENT ET COMPARAISON DES MODÈLES DE BASELINE
# =============================================================================
class SaveResult:
    def __init__(self):
        self.scores = {}

    def save_score(
        self,
        algo: str,
        r2_train: float,
        r2_test: float,
        rmse_test: float,
        mae_test: float,
    ):
        self.scores[algo] = {
            "r2_train": round(r2_train, 4),
            "r2_test": round(r2_test, 4),
            "rmse_test": round(rmse_test, 4),
            "mae_test": round(mae_test, 4),
        }

    def show_score(self):
        if not self.scores:
            return
        print("\n" + "=" * 95)
        print("SYNTHÈSE DE L'EXPÉRIMENTATION")
        print("=" * 95)
        print(
            f"{'Algorithme':<32}{'R² Train':<12}{'R² Test':<12}{'RMSE Test':<12}{'MAE Test':<12}{'Diagnostic'}"
        )
        print("-" * 95)

        best_algo = ""
        best_r2 = -99.0

        for algo, m in self.scores.items():
            if m["r2_train"] - m["r2_test"] > 0.15:
                diag = "OVERFITTING"
            elif m["r2_test"] < 0.20:
                diag = "UNDERFITTING"
            else:
                diag = "Bonne généralisation"

            print(
                f"{algo:<32}{m['r2_train']:<12.4f}{m['r2_test']:<12.4f}"
                f"{m['rmse_test']:<12.4f}{m['mae_test']:<12.4f}{diag}"
            )
            if m["r2_test"] > best_r2:
                best_r2 = m["r2_test"]
                best_algo = algo

        print("-" * 95)
        print(f"Meilleur modèle (selon R² Test) : {best_algo} avec R² = {best_r2:.4f}")
        print("=" * 95)


def section4_entrainer_modeles_comparatifs(
    donnees_prep: dict, random_state: int = 42
) -> dict:
    """Entraîne et compare Régression Linéaire, Arbre, Forêt Aléatoire et Gradient Boosting."""
    X_train = donnees_prep["X_train"]
    X_test = donnees_prep["X_test"]
    y_train = donnees_prep["y_train"]
    y_test = donnees_prep["y_test"]

    save_r = SaveResult()
    modeles = {}

    # 1. Régression Linéaire
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    rmse_lr = float(np.sqrt(mean_squared_error(y_test, y_pred_lr)))
    mae_lr = float(mean_absolute_error(y_test, y_pred_lr))
    save_r.save_score(
        "Régression Linéaire (Baseline)",
        r2_score(y_train, lr_model.predict(X_train)),
        r2_score(y_test, y_pred_lr),
        rmse_lr,
        mae_lr,
    )
    modeles["linear_regression"] = lr_model

    # Validation statistique OLS sur Train
    X_ols = sm.add_constant(
        X_train[
            [
                "Temperature_Unifiee_ZScore",
                "Vitesse_Unifiee_ZScore",
                "Acceleration_Unifiee_ZScore",
            ]
        ]
    )
    ols_model = sm.OLS(y_train, X_ols).fit()
    print("\n--- Résumé Statistique OLS (Train) ---")
    print(ols_model.summary())

    # 2. Arbre de Décision
    dt_model = DecisionTreeRegressor(random_state=random_state)
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)
    rmse_dt = float(np.sqrt(mean_squared_error(y_test, y_pred_dt)))
    mae_dt = float(mean_absolute_error(y_test, y_pred_dt))
    save_r.save_score(
        "Arbre de décision",
        r2_score(y_train, dt_model.predict(X_train)),
        r2_score(y_test, y_pred_dt),
        rmse_dt,
        mae_dt,
    )
    modeles["decision_tree"] = dt_model

    # 3. Forêt Aléatoire
    rf_model = RandomForestRegressor(
        n_estimators=100, random_state=random_state, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rmse_rf = float(np.sqrt(mean_squared_error(y_test, y_pred_rf)))
    mae_rf = float(mean_absolute_error(y_test, y_pred_rf))
    save_r.save_score(
        "Forêt Aléatoire",
        r2_score(y_train, rf_model.predict(X_train)),
        r2_score(y_test, y_pred_rf),
        rmse_rf,
        mae_rf,
    )
    modeles["random_forest"] = rf_model

    # 4. Gradient Boosting (Initial)
    gbr_model = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, random_state=random_state
    )
    gbr_model.fit(X_train, y_train)
    y_pred_gbr = gbr_model.predict(X_test)
    rmse_gbr = float(np.sqrt(mean_squared_error(y_test, y_pred_gbr)))
    mae_gbr = float(mean_absolute_error(y_test, y_pred_gbr))
    save_r.save_score(
        "Gradient Boosting (Initial)",
        r2_score(y_train, gbr_model.predict(X_train)),
        r2_score(y_test, y_pred_gbr),
        rmse_gbr,
        mae_gbr,
    )
    modeles["gradient_boosting_initial"] = gbr_model

    save_r.show_score()

    return {
        "modeles": modeles,
        "save_result": save_r,
        "rmse_lr": rmse_lr,
        "rmse_gbr": rmse_gbr,
    }


# =============================================================================
# SECTION 5 - OPTIMISATION DES HYPERPARAMÈTRES (GRID SEARCH) ET ÉVALUATION
# =============================================================================
def justifier_choix_modeles(
    resultats_comparatifs: dict,
    resultats_optimisation: dict,
) -> dict:
    """Formalise et journalise la justification des modèles testés et du choix final."""
    save_r = resultats_comparatifs.get("save_result")
    scores = save_r.scores if save_r is not None else {}

    justification = {
        "modeles_evalues": list(scores.keys()),
        "justification_familles": (
            "LinearRegression sert de baseline linéaire et interprétable; "
            "DecisionTreeRegressor et RandomForestRegressor capturent les non-linéarités "
            "(vitesse, accélération, température); GradientBoostingRegressor réduit "
            "séquentiellement l'erreur résiduelle sur données tabulaires continues."
        ),
        "modele_retenu": "GradientBoostingRegressor (optimisé par GridSearchCV)",
        "parametres_optimaux": resultats_optimisation.get("best_params", {}),
        "r2_test": resultats_optimisation.get("r2_final"),
        "rmse_kwh": resultats_optimisation.get("rmse_kwh"),
        "mae_kwh": resultats_optimisation.get("mae_kwh"),
    }

    logger.info(
        "evenement=justification_modeles_ok modele_retenu=%s r2_test=%.4f rmse_kwh=%.4f",
        justification["modele_retenu"],
        float(justification["r2_test"]),
        float(justification["rmse_kwh"]),
    )
    return justification


def evaluer_erreurs_et_limites(
    donnees_prep: dict,
    y_pred_kwh: np.ndarray,
    y_test_kwh: np.ndarray,
) -> dict:
    """Analyse les résidus en kWh par tranche de température et documente les limites."""
    erreurs = y_pred_kwh - y_test_kwh
    erreurs_abs = np.abs(erreurs)

    biais_moyen_kwh = float(np.mean(erreurs))
    mae_p50_kwh = float(np.percentile(erreurs_abs, 50))
    mae_p90_kwh = float(np.percentile(erreurs_abs, 90))

    df_diag = pd.DataFrame(
        {
            "temperature_z": donnees_prep["X_test"][
                "Temperature_Unifiee_ZScore"
            ].to_numpy(),
            "erreur_abs_kwh": erreurs_abs,
        }
    )

    if "scaler" in donnees_prep and hasattr(donnees_prep["scaler"], "mean_"):
        idx_temp = list(donnees_prep["X_test"].columns).index(
            "Temperature_Unifiee_ZScore"
        )
        temp_brut_test = (
            df_diag["temperature_z"] * np.sqrt(donnees_prep["scaler"].var_[idx_temp])
            + donnees_prep["scaler"].mean_[idx_temp]
        )
        df_diag["temp_c"] = temp_brut_test
        tranches = pd.cut(
            df_diag["temp_c"],
            bins=[-np.inf, 0.0, 15.0, np.inf],
            labels=["froid_le_0c", "frais_0_15c", "doux_gt_15c"],
        )
        mae_par_tranche = {
            str(k): float(v)
            for k, v in df_diag.groupby(tranches, observed=False)["erreur_abs_kwh"]
            .mean()
            .dropna()
            .items()
        }
    else:
        mae_par_tranche = {}

    limites = [
        "Entraîné uniquement sur vitesse, accélération et température unifiées (sans masse/charge, dénivelé, climatisation/chauffage ni état de santé de batterie).",
        "Les prédictions hors de la distribution d'entraînement (vitesses extrêmes ou grands froids/chaleurs) peuvent présenter une précision moindre.",
        "Les métriques reflètent la performance sur l'échantillon test historique et ne garantissent pas l'absence de dérive temporelle ou matérielle.",
    ]

    rapport_evaluation = {
        "biais_moyen_kwh": biais_moyen_kwh,
        "erreur_abs_p50_kwh": mae_p50_kwh,
        "erreur_abs_p90_kwh": mae_p90_kwh,
        "mae_par_tranche_temperature": mae_par_tranche,
        "limites_et_biais": limites,
    }

    logger.info(
        "evenement=evaluation_residus_ok biais_kwh=%.4f p50_kwh=%.4f p90_kwh=%.4f tranches=%s",
        biais_moyen_kwh,
        mae_p50_kwh,
        mae_p90_kwh,
        mae_par_tranche,
    )
    return rapport_evaluation


def section5_optimiser_modele(
    donnees_prep: dict, resultats_comparatifs: dict, random_state: int = 42
) -> dict:
    """Optimise GradientBoostingRegressor via GridSearchCV et évalue en kWh réels."""
    X_train = donnees_prep["X_train"]
    X_test = donnees_prep["X_test"]
    y_train = donnees_prep["y_train"]
    y_test = donnees_prep["y_test"]
    pt = donnees_prep["power_transformer"]
    save_r = resultats_comparatifs["save_result"]

    param_grid = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 4, 5],
    }
    grid_search = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=random_state),
        param_grid=param_grid,
        scoring="r2",
        cv=5,
        n_jobs=-1,
        verbose=1,
    )
    print("\nDémarrage de la recherche par grille (Grid Search)...")
    grid_search.fit(X_train, y_train)
    best_gbr_model = grid_search.best_estimator_

    y_pred_final = best_gbr_model.predict(X_test)
    r2_final = float(r2_score(y_test, y_pred_final))
    rmse_final = float(np.sqrt(mean_squared_error(y_test, y_pred_final)))
    mae_final = float(mean_absolute_error(y_test, y_pred_final))

    save_r.save_score(
        "Gradient Boosting (Optimal)",
        r2_score(y_train, best_gbr_model.predict(X_train)),
        r2_final,
        rmse_final,
        mae_final,
    )

    print(f"Meilleurs hyperparamètres : {grid_search.best_params_}")
    save_r.show_score()

    # Conversion inverse vers l'échelle réelle (kWh) sans avertissement de nom de colonne
    colonne_cible = "Energy_Consumption_Unifiee"
    y_pred_kwh_df = pd.DataFrame(
        y_pred_final.reshape(-1, 1),
        columns=[colonne_cible],
        index=donnees_prep["y_test_raw"].index,
    )
    y_pred_kwh = pt.inverse_transform(y_pred_kwh_df)[:, 0]
    y_test_kwh = donnees_prep["y_test_raw"][colonne_cible].to_numpy()

    rmse_kwh = float(np.sqrt(mean_squared_error(y_test_kwh, y_pred_kwh)))
    mae_kwh = float(mean_absolute_error(y_test_kwh, y_pred_kwh))
    print("\nPerformance métier du modèle optimal sur échelle réelle (kWh) :")
    print(f"RMSE (kWh) : {rmse_kwh:.4f} | MAE (kWh) : {mae_kwh:.4f}")

    resultat_final = {
        "best_model": best_gbr_model,
        "best_params": grid_search.best_params_,
        "r2_final": r2_final,
        "rmse_final": rmse_final,
        "mae_final": mae_final,
        "rmse_kwh": rmse_kwh,
        "mae_kwh": mae_kwh,
    }
    resultat_final["justification"] = justifier_choix_modeles(
        resultats_comparatifs,
        resultat_final,
    )
    resultat_final["diagnostic_erreurs"] = evaluer_erreurs_et_limites(
        donnees_prep,
        y_pred_kwh,
        y_test_kwh,
    )
    return resultat_final


# =============================================================================
# SECTION 6 - VISUALISATION DES RÉSULTATS FINAUX
# =============================================================================
def section6_visualiser_resultats(
    resultats_comparatifs: dict,
    resultats_optimisation: dict,
    afficher_graphiques: bool = True,
) -> None:
    """Affiche les graphiques comparatifs de RMSE et d'importance des variables."""
    if not afficher_graphiques:
        return

    models = [
        "Régression Linéaire (Baseline)",
        "Gradient Boosting (Initial)",
        "Gradient Boosting (Final/Optimal)",
    ]
    rmse_values = [
        resultats_comparatifs["rmse_lr"],
        resultats_comparatifs["rmse_gbr"],
        resultats_optimisation["rmse_final"],
    ]
    colors = ["#FFA07A", "#1E90FF", "#3CB371"]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, rmse_values, color=colors)
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.005,
            f"{yval:.4f}",
            ha="center",
            va="bottom",
        )
    plt.title("Comparaison de la Racine Carrée de l'Erreur Quadratique Moyenne (RMSE)")
    plt.ylabel("RMSE (Plus faible est mieux)")
    plt.ylim(0, max(rmse_values) * 1.15)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.show()

    best_model = resultats_optimisation["best_model"]
    feature_importances = pd.Series(
        best_model.feature_importances_,
        index=["Vitesse (ZScore)", "Accélération (ZScore)", "Température (ZScore)"],
    ).sort_values(ascending=True)

    plt.figure(figsize=(10, 6))
    bars = plt.barh(
        feature_importances.index, feature_importances.values, color="#8B0000"
    )
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{width * 100:.1f}%",
            va="center",
        )
    plt.title("Importance des Variables du Modèle Optimal (Gradient Boosting)")
    plt.xlabel("Proportion d'Importance (Somme = 1.0)")
    plt.xlim(0, 1.08)
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.show()


# =============================================================================
# SECTION 7 - PERSISTANCE DES ARTEFACTS ET SUIVI MLFLOW
# =============================================================================
def section7_enregistrer_mlflow_et_artefacts(
    donnees_prep: dict,
    resultats_optimisation: dict,
    nom_experience: str = "Consommation_Energie_VE_MLOps",
    dossier_artefacts: str = "artifacts",
    tracking_uri: str | None = None,
    version_modele: str = "1.0.0",
    nom_modele_registre: str = "ev_energy_gbr",
) -> dict:
    """Sauvegarde le modèle, ses métadonnées de version et journalise le run dans MLflow."""
    os.makedirs(dossier_artefacts, exist_ok=True)

    uri_cible = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if uri_cible:
        mlflow.set_tracking_uri(uri_cible)

    best_model = resultats_optimisation["best_model"]
    scaler = donnees_prep["scaler"]
    pt = donnees_prep["power_transformer"]

    chemin_modele = os.path.join(dossier_artefacts, "best_gbr_model.joblib")
    chemin_scaler = os.path.join(dossier_artefacts, "scaler.joblib")
    chemin_pt = os.path.join(dossier_artefacts, "power_transformer.joblib")

    joblib.dump(best_model, chemin_modele)
    joblib.dump(scaler, chemin_scaler)
    joblib.dump(pt, chemin_pt)

    chemin_rapport = os.path.join(dossier_artefacts, "rapport_evaluation.json")
    rapport_payload = {
        "version_modele": version_modele,
        "algorithme": "GradientBoostingRegressor",
        "best_params": resultats_optimisation.get("best_params", {}),
        "metriques_yeo_johnson": {
            "r2_test": float(resultats_optimisation["r2_final"]),
            "rmse_test": float(resultats_optimisation["rmse_final"]),
            "mae_test": float(resultats_optimisation["mae_final"]),
        },
        "metriques_kwh": {
            "rmse_kwh": float(resultats_optimisation["rmse_kwh"]),
            "mae_kwh": float(resultats_optimisation["mae_kwh"]),
        },
        "justification": resultats_optimisation.get("justification", {}),
        "diagnostic_erreurs": resultats_optimisation.get("diagnostic_erreurs", {}),
    }
    with open(chemin_rapport, "w", encoding="utf-8") as f:
        json.dump(rapport_payload, f, indent=2, ensure_ascii=False)

    mlflow.set_experiment(nom_experience)

    with mlflow.start_run(run_name=f"GradientBoosting_v{version_modele}") as run:
        run_id = run.info.run_id

        mlflow.set_tags(
            {
                "projet": "consommation_ev_mlops",
                "modele_famille": "gradient_boosting",
                "version_modele": version_modele,
                "unite_metier": "kWh",
                "sans_data_leakage": "true",
            }
        )

        # Paramètres clés du pipeline et du modèle optimal
        mlflow.log_param("version_modele", version_modele)
        mlflow.log_param("algorithme", "GradientBoostingRegressor")
        mlflow.log_param("test_size", 0.3)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("n_train", len(donnees_prep["X_train"]))
        mlflow.log_param("n_test", len(donnees_prep["X_test"]))
        for cle, valeur in resultats_optimisation["best_params"].items():
            mlflow.log_param(cle, valeur)

        # Métriques sur l'espace Yeo-Johnson
        r2_train = float(
            r2_score(
                donnees_prep["y_train"], best_model.predict(donnees_prep["X_train"])
            )
        )
        mlflow.log_metric("r2_train", r2_train)
        mlflow.log_metric("r2_test", float(resultats_optimisation["r2_final"]))
        mlflow.log_metric(
            "rmse_test_yeo_johnson", float(resultats_optimisation["rmse_final"])
        )
        mlflow.log_metric(
            "mae_test_yeo_johnson", float(resultats_optimisation["mae_final"])
        )

        # Métriques métier sur l'échelle réelle (kWh) et résidus
        mlflow.log_metric("rmse_test_kwh", float(resultats_optimisation["rmse_kwh"]))
        mlflow.log_metric("mae_test_kwh", float(resultats_optimisation["mae_kwh"]))

        diag = resultats_optimisation.get("diagnostic_erreurs", {})
        if "biais_moyen_kwh" in diag:
            mlflow.log_metric("biais_moyen_kwh", float(diag["biais_moyen_kwh"]))
        if "erreur_abs_p50_kwh" in diag:
            mlflow.log_metric("erreur_abs_p50_kwh", float(diag["erreur_abs_p50_kwh"]))
        if "erreur_abs_p90_kwh" in diag:
            mlflow.log_metric("erreur_abs_p90_kwh", float(diag["erreur_abs_p90_kwh"]))

        # Métadonnées de version et empreintes SHA-256 des artefacts
        chemin_metadata = os.path.join(dossier_artefacts, "metadata_modele.json")
        metadata_payload = {
            "version_modele": version_modele,
            "run_id": run_id,
            "horodatage_utc": datetime.now(UTC).isoformat(),
            "features_entree": COLONNES_FEATURES,
            "cible": COLONNE_CIBLE,
            "sha256": {
                "best_gbr_model.joblib": _calculer_sha256(chemin_modele),
                "scaler.joblib": _calculer_sha256(chemin_scaler),
                "power_transformer.joblib": _calculer_sha256(chemin_pt),
            },
        }
        with open(chemin_metadata, "w", encoding="utf-8") as f:
            json.dump(metadata_payload, f, indent=2, ensure_ascii=False)

        # Sauvegarde des fichiers artefacts et du modèle MLflow
        mlflow.log_artifact(chemin_modele, artifact_path="preprocessing_et_modele")
        mlflow.log_artifact(chemin_scaler, artifact_path="preprocessing_et_modele")
        mlflow.log_artifact(chemin_pt, artifact_path="preprocessing_et_modele")
        mlflow.log_artifact(chemin_rapport, artifact_path="evaluation")
        mlflow.log_artifact(chemin_metadata, artifact_path="versioning")

        try:
            mlflow.sklearn.log_model(
                best_model,
                name="model",
                registered_model_name=nom_modele_registre,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
        except (
            RuntimeError,
            ValueError,
            TypeError,
            OSError,
            mlflow.MlflowException,
        ) as exc:
            logger.warning("evenement=model_registry_ignore erreur=%s", exc)
            mlflow.sklearn.log_model(
                best_model,
                name="model",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

    logger.info(
        "evenement=mlflow_run_enregistre run_id=%s version=%s artefacts=%s",
        run_id,
        version_modele,
        os.path.abspath(dossier_artefacts),
    )
    print(
        f"\nRun MLflow enregistré avec succès | run_id : {run_id} | version : {version_modele}"
    )
    print(f"Artefacts sauvegardés dans : {os.path.abspath(dossier_artefacts)}")

    return {
        "run_id": run_id,
        "version_modele": version_modele,
        "chemin_modele": chemin_modele,
        "chemin_scaler": chemin_scaler,
        "chemin_pt": chemin_pt,
        "chemin_rapport": chemin_rapport,
        "chemin_metadata": chemin_metadata,
    }


def predire_consommation_kwh(
    vitesse_kmh: float,
    acceleration_ms2: float,
    temperature_c: float,
    dossier_artefacts: str = "artifacts",
) -> float:
    """Recharge les artefacts sauvegardés et retourne une prédiction en kWh."""
    model = joblib.load(os.path.join(dossier_artefacts, "best_gbr_model.joblib"))
    scaler = joblib.load(os.path.join(dossier_artefacts, "scaler.joblib"))
    pt = joblib.load(os.path.join(dossier_artefacts, "power_transformer.joblib"))

    colonnes_brutes = ["Vitesse_Unifiee", "Acceleration_Unifiee", "Temperature_Unifiee"]
    colonnes_z = [col + "_ZScore" for col in colonnes_brutes]

    df_entree_brut = pd.DataFrame(
        [[vitesse_kmh, acceleration_ms2, temperature_c]],
        columns=colonnes_brutes,
    )
    X_scaled_df = pd.DataFrame(scaler.transform(df_entree_brut), columns=colonnes_z)
    y_pred_yeo = model.predict(X_scaled_df).reshape(-1, 1)

    y_pred_yeo_df = pd.DataFrame(y_pred_yeo, columns=["Energy_Consumption_Unifiee"])
    y_pred_kwh = float(pt.inverse_transform(y_pred_yeo_df)[0, 0])
    return y_pred_kwh
