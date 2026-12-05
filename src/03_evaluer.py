"""T5 : évaluation finale sur le TEST (une seule fois) et interprétation SHAP.

Le modèle retenu et les seuils ont été choisis sur la validation (02_entrainer.py) :
le test ne sert qu'à mesurer la performance finale.

Lancement : uv run python src/03_evaluer.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from rich.console import Console
from rich.table import Table
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from config import (CIBLE, DOSSIER_FIGURES, DOSSIER_MODELES, DOSSIER_PREPARE, DOSSIER_RAPPORTS,
                    GRAINE, VARIABLES)

console = Console(width=120)


def main() -> None:
    console.rule("[bold]T5 · Évaluation finale sur le test")
    test = pd.read_parquet(DOSSIER_PREPARE / "test.parquet")
    X_test, y_test = test[VARIABLES], test[CIBLE].to_numpy()
    infos = json.loads((DOSSIER_MODELES / "resultats_validation.json").read_text(encoding="utf-8"))
    meilleur = infos["meilleur_modele"]

    lignes, probas = [], {}
    for nom, res_val in infos["modeles"].items():
        modele = joblib.load(DOSSIER_MODELES / f"{nom}.joblib")
        proba = modele.predict_proba(X_test)[:, 1]
        probas[nom] = proba
        pred = (proba >= res_val["seuil"]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        lignes.append({
            "modele": nom,
            "auc_pr": average_precision_score(y_test, proba),
            "auc_roc": roc_auc_score(y_test, proba),
            "precision": precision_score(y_test, pred, zero_division=0),
            "rappel": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "fraudes_detectees": int(tp), "fraudes_manquees": int(fn), "fausses_alertes": int(fp),
            "auc_pr_validation": res_val["auc_pr"],
        })
    resultats = pd.DataFrame(lignes).sort_values("auc_pr", ascending=False)
    resultats.to_csv(DOSSIER_RAPPORTS / "resultats_test.csv", index=False)

    table = Table(title=f"Résultats sur le TEST ({len(y_test):,} transactions, "
                        f"{int(y_test.sum())} fraudes)".replace(",", " "))
    table.add_column("Modèle", no_wrap=True)
    for col in ("AUC PR", "AUC ROC", "Précision", "Rappel", "F1", "Détectées", "Manquées",
                "Fausses alertes", "AUC PR val."):
        table.add_column(col, justify="right")
    for _, r in resultats.iterrows():
        table.add_row(r["modele"], f"{r['auc_pr']:.4f}", f"{r['auc_roc']:.4f}",
                      f"{r['precision']:.3f}", f"{r['rappel']:.3f}", f"{r['f1']:.3f}",
                      str(r["fraudes_detectees"]), str(r["fraudes_manquees"]),
                      str(r["fausses_alertes"]), f"{r['auc_pr_validation']:.4f}",
                      style="bold green" if r["modele"] == meilleur else None)
    console.print(table)

    r = resultats.set_index("modele").loc[meilleur]
    console.print(
        f"[bold]Lecture métier ({meilleur}, retenu sur la validation)[/] : sur {int(y_test.sum())} "
        f"fraudes du test, le modèle en détecte {int(r['fraudes_detectees'])} "
        f"({r['rappel']:.0%}) au prix de {int(r['fausses_alertes'])} fausses alertes ; "
        f"{r['precision']:.0%} des alertes sont de vraies fraudes.")

    # Courbes précision-rappel
    fig, ax = plt.subplots(figsize=(7, 5))
    for nom, proba in probas.items():
        precision, rappel, _ = precision_recall_curve(y_test, proba)
        ax.plot(rappel, precision, label=f"{nom} (AUC PR = {average_precision_score(y_test, proba):.3f})")
    ax.axhline(y_test.mean(), color="grey", linestyle="--", label="Hasard (taux de fraude)")
    ax.set_xlabel("Rappel (part des fraudes détectées)")
    ax.set_ylabel("Précision (part des alertes justifiées)")
    ax.set_title("Courbes précision-rappel sur le test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "03_courbes_precision_rappel.png", dpi=150)
    plt.close(fig)

    # SHAP sur le modèle d'arbres retenu (TreeSHAP, ch.7.13)
    modele_shap = meilleur if meilleur != "logistique" else "lightgbm_optuna"
    console.rule(f"[bold]Interprétation SHAP ({modele_shap})")
    modele = joblib.load(DOSSIER_MODELES / f"{modele_shap}.joblib")
    echantillon = X_test.sample(n=min(10_000, len(X_test)), random_state=GRAINE)
    with console.status("Calcul des valeurs SHAP..."):
        explication = shap.TreeExplainer(modele)(echantillon)
    if explication.values.ndim == 3:  # certaines versions renvoient une sortie par classe
        explication = explication[:, :, 1]

    importance = pd.Series(np.abs(explication.values).mean(axis=0), index=VARIABLES)
    importance = importance.sort_values(ascending=False)
    table = Table(title="Importance globale SHAP (moyenne des |valeurs SHAP|)")
    table.add_column("Variable")
    table.add_column("Importance", justify="right")
    for var, val in importance.items():
        table.add_row(var, f"{val:.4f}")
    console.print(table)

    shap.plots.beeswarm(explication, show=False, max_display=len(VARIABLES))
    plt.title("Effet de chaque variable sur le score de fraude (SHAP)")
    plt.tight_layout()
    plt.savefig(DOSSIER_FIGURES / "04_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # Explication locale : la fraude du test jugée la plus probable par le modèle
    fraudes = X_test[y_test == 1]
    idx = int(np.argmax(modele.predict_proba(fraudes)[:, 1]))
    locale = shap.TreeExplainer(modele)(fraudes.iloc[[idx]])
    if locale.values.ndim == 3:
        locale = locale[:, :, 1]
    shap.plots.waterfall(locale[0], show=False, max_display=len(VARIABLES))
    plt.title("Pourquoi cette transaction est jugée frauduleuse (SHAP)")
    plt.tight_layout()
    plt.savefig(DOSSIER_FIGURES / "05_shap_explication_une_fraude.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    console.print(f"[green]✔[/] Résultats : {DOSSIER_RAPPORTS / 'resultats_test.csv'}")
    console.print(f"[green]✔[/] Figures : {DOSSIER_FIGURES}")


if __name__ == "__main__":
    main()
