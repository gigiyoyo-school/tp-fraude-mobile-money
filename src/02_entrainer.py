"""T4 : entraînement et comparaison des modèles sur la validation.

Modèles :
  1. Régression logistique régularisée (baseline, ch.5)
  2. LightGBM avec réglages par défaut (ch.7.8)
  3. LightGBM réglé par Optuna (optimisation bayésienne TPE)
  4. CatBoost (challenger, ch.7.9)

Le test n'est PAS utilisé ici : on choisit le modèle et le seuil sur la validation.

Lancement : uv run python src/02_entrainer.py            (tout)
            uv run python src/02_entrainer.py --sans-catboost
"""
import argparse
import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from rich.console import Console
from rich.table import Table
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import (CIBLE, DOSSIER_MODELES, DOSSIER_PREPARE, GRAINE, OPTUNA_DUREE_MAX_S,
                    OPTUNA_NB_ESSAIS, VARIABLES)

console = Console(width=120)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def charger(nom: str):
    df = pd.read_parquet(DOSSIER_PREPARE / f"{nom}.parquet")
    return df[VARIABLES], df[CIBLE].to_numpy()


def seuil_max_f1(y, proba):
    """Seuil de décision qui maximise le F1 sur la validation."""
    precision, rappel, seuils = precision_recall_curve(y, proba)
    f1 = 2 * precision * rappel / np.clip(precision + rappel, 1e-12, None)
    i = int(np.argmax(f1[:-1]))
    return float(seuils[i]), float(f1[i]), float(precision[i]), float(rappel[i])


def evaluer(nom, modele, X_val, y_val, duree, resultats):
    proba = modele.predict_proba(X_val)[:, 1]
    seuil, f1, precision, rappel = seuil_max_f1(y_val, proba)
    resultats[nom] = {
        "auc_pr": float(average_precision_score(y_val, proba)),
        "auc_roc": float(roc_auc_score(y_val, proba)),
        "seuil": seuil, "f1": f1, "precision": precision, "rappel": rappel,
        "duree_s": round(duree, 1),
    }
    joblib.dump(modele, DOSSIER_MODELES / f"{nom}.joblib")
    console.print(f"[green]✔[/] {nom} : AUC PR validation = {resultats[nom]['auc_pr']:.4f} "
                  f"({duree:.0f} s)")


def baseline_logistique(X_tr, y_tr):
    """Logistique pondérée : log sur les variables à forte asymétrie, puis standardisation."""
    asymetriques = ["montant", "dest_nb_recus_avant", "dest_montant_recu_avant", "orig_nb_recus_avant"]
    pretraitement = ColumnTransformer([
        ("log_std", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), asymetriques),
        ("std", StandardScaler(), ["heure"]),
    ], remainder="passthrough")
    modele = Pipeline([
        ("pretraitement", pretraitement),
        ("logistique", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
    ])
    return modele.fit(X_tr, y_tr)


def lightgbm_defaut(X_tr, y_tr, X_val, y_val):
    modele = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, metric="average_precision",
                                random_state=GRAINE, verbose=-1)
    modele.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
               callbacks=[lgb.early_stopping(100, verbose=False)])
    return modele


def lightgbm_optuna(X_tr, y_tr, X_val, y_val):
    def parametres(essai):
        return {
            "learning_rate": essai.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": essai.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": essai.suggest_int("min_child_samples", 20, 500, log=True),
            "subsample": essai.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": essai.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": essai.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": essai.suggest_float("scale_pos_weight", 1.0, 50.0, log=True),
        }

    def construire(p):
        return lgb.LGBMClassifier(n_estimators=3000, subsample_freq=1, metric="average_precision",
                                  random_state=GRAINE, verbose=-1, **p)

    def objectif(essai):
        modele = construire(parametres(essai))
        modele.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                   callbacks=[lgb.early_stopping(100, verbose=False)])
        return average_precision_score(y_val, modele.predict_proba(X_val)[:, 1])

    etude = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=GRAINE))
    with console.status(f"Optuna : jusqu'à {OPTUNA_NB_ESSAIS} essais ou {OPTUNA_DUREE_MAX_S} s..."):
        etude.optimize(objectif, n_trials=OPTUNA_NB_ESSAIS, timeout=OPTUNA_DUREE_MAX_S)
    console.print(f"  {len(etude.trials)} essais, meilleure AUC PR validation = {etude.best_value:.4f}")
    console.print(f"  Meilleurs hyperparamètres : {etude.best_params}")
    (DOSSIER_MODELES / "optuna_meilleurs_parametres.json").write_text(
        json.dumps(etude.best_params, indent=2), encoding="utf-8")

    modele = construire(etude.best_params)
    modele.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
               callbacks=[lgb.early_stopping(100, verbose=False)])
    return modele


def catboost(X_tr, y_tr, X_val, y_val):
    modele = CatBoostClassifier(iterations=600, learning_rate=0.1, depth=6, eval_metric="PRAUC",
                                early_stopping_rounds=100, random_seed=GRAINE,
                                verbose=False, thread_count=-1)
    modele.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
    return modele


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sans-catboost", action="store_true")
    args = parser.parse_args()

    console.rule("[bold]T4 · Entraînement et comparaison sur la validation")
    X_tr, y_tr = charger("train")
    X_val, y_val = charger("validation")
    console.print(f"Train : {len(X_tr):,} lignes, {int(y_tr.sum())} fraudes · "
                  f"Validation : {len(X_val):,} lignes, {int(y_val.sum())} fraudes".replace(",", " "))

    etapes = [
        ("logistique", lambda: baseline_logistique(X_tr, y_tr)),
        ("lightgbm_defaut", lambda: lightgbm_defaut(X_tr, y_tr, X_val, y_val)),
        ("lightgbm_optuna", lambda: lightgbm_optuna(X_tr, y_tr, X_val, y_val)),
    ]
    if not args.sans_catboost:
        etapes.append(("catboost", lambda: catboost(X_tr, y_tr, X_val, y_val)))

    resultats = {}
    for nom, entrainer in etapes:
        console.print(f"\n[bold cyan]▶ {nom}[/]")
        debut = time.perf_counter()
        modele = entrainer()
        evaluer(nom, modele, X_val, y_val, time.perf_counter() - debut, resultats)

    meilleur = max(resultats, key=lambda k: resultats[k]["auc_pr"])
    (DOSSIER_MODELES / "resultats_validation.json").write_text(
        json.dumps({"meilleur_modele": meilleur, "modeles": resultats}, indent=2), encoding="utf-8")

    table = Table(title="Comparaison sur la VALIDATION (seuil choisi pour maximiser le F1)")
    table.add_column("Modèle", no_wrap=True)
    for col in ("AUC PR", "AUC ROC", "Seuil", "Précision", "Rappel", "F1", "Durée (s)"):
        table.add_column(col, justify="right")
    for nom, r in sorted(resultats.items(), key=lambda kv: -kv[1]["auc_pr"]):
        style = "bold green" if nom == meilleur else None
        table.add_row(nom, f"{r['auc_pr']:.4f}", f"{r['auc_roc']:.4f}", f"{r['seuil']:.3f}",
                      f"{r['precision']:.3f}", f"{r['rappel']:.3f}", f"{r['f1']:.3f}",
                      f"{r['duree_s']}", style=style)
    console.print(table)
    console.print(f"[bold green]Modèle retenu (sur la validation) : {meilleur}[/]")


if __name__ == "__main__":
    main()
