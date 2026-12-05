"""T3 : chargement de PaySim, création des variables, découpage 70/15/15 et exploration.

Lancement : uv run python src/01_preparer.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split

from config import (CIBLE, CSV_BRUT, DOSSIER_FIGURES, DOSSIER_PREPARE, GRAINE,
                    TYPES_RETENUS, VARIABLES)

console = Console(width=120)


def charger() -> pd.DataFrame:
    if not CSV_BRUT.exists():
        console.print(f"[bold red]Fichier introuvable :[/] {CSV_BRUT}")
        console.print("Télécharge PaySim sur https://www.kaggle.com/datasets/ealaxi/paysim1 "
                      "et place le CSV dans data/raw/.")
        raise SystemExit(1)
    colonnes = ["step", "type", "amount", "nameOrig", "nameDest", CIBLE]
    with console.status("Lecture du CSV..."):
        df = pd.read_csv(CSV_BRUT, usecols=colonnes, engine="pyarrow")
    console.print(f"[green]✔[/] {len(df):,} transactions chargées".replace(",", " "))
    return df


def ajouter_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Crée les variables en n'utilisant que le passé (aucune information sur la cible)."""
    with console.status("Calcul de l'historique des comptes (ordre chronologique du journal)..."):
        # Ordre chronologique : step croissant, ordre du fichier conservé à step égal
        df = df.sort_values("step", kind="stable").reset_index(drop=True)
        n = len(df)

        # Un code entier par compte, commun aux colonnes émetteur et destinataire
        codes, _ = pd.factorize(pd.concat([df["nameDest"], df["nameOrig"]], ignore_index=True))
        code_dest, code_orig = codes[:n], codes[n:]

        # Historique du destinataire : transactions reçues AVANT la ligne courante
        dest = pd.Series(code_dest)
        df["dest_nb_recus_avant"] = dest.groupby(dest).cumcount().to_numpy()
        cumul = df["amount"].groupby(code_dest).cumsum().to_numpy()
        df["dest_montant_recu_avant"] = cumul - df["amount"].to_numpy()

        # Historique de l'émetteur : nb de fois où il a reçu de l'argent AVANT cette transaction
        position = np.arange(n)
        evenements = pd.DataFrame({
            "compte": np.concatenate([code_dest, code_orig]),
            "position": np.concatenate([position, position]),
            "recu": np.concatenate([np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)]),
        }).sort_values(["compte", "position", "recu"], kind="stable")
        evenements["recus_avant"] = evenements.groupby("compte")["recu"].cumsum() - evenements["recu"]
        envois = evenements[evenements["recu"] == 0].sort_values("position")
        df["orig_nb_recus_avant"] = envois["recus_avant"].to_numpy()

        df["est_transfer"] = (df["type"] == "TRANSFER").astype("int8")
        df["montant"] = df["amount"]
        df["heure"] = (df["step"] % 24).astype("int8")
    console.print("[green]✔[/] Variables créées : " + ", ".join(VARIABLES))
    return df.drop(columns=["nameOrig", "nameDest", "amount"])


def decouper(df: pd.DataFrame):
    """Découpage stratifié 70 / 15 / 15 AVANT toute exploration (règle du ch.1 et du ch.2)."""
    train, reste = train_test_split(df, test_size=0.30, stratify=df[CIBLE], random_state=GRAINE)
    val, test = train_test_split(reste, test_size=0.50, stratify=reste[CIBLE], random_state=GRAINE)
    return train, val, test


def explorer_types(train: pd.DataFrame) -> None:
    table = Table(title="Fraude par type de transaction (train uniquement)")
    for col in ("Type", "Transactions", "Fraudes", "Taux de fraude"):
        table.add_column(col, justify="right")
    resume = train.groupby("type")[CIBLE].agg(["size", "sum", "mean"]).sort_values("sum", ascending=False)
    for type_tx, ligne in resume.iterrows():
        table.add_row(type_tx, f"{int(ligne['size']):,}".replace(",", " "), str(int(ligne["sum"])),
                      f"{ligne['mean']:.3%}")
    console.print(table)


def explorer_classes(train: pd.DataFrame) -> None:
    table = Table(title="Profil des transactions retenues (train, TRANSFER + CASH_OUT)")
    table.add_column("Indicateur")
    table.add_column("Légitimes", justify="right")
    table.add_column("Fraudes", justify="right")
    groupes = {c: train[train[CIBLE] == c] for c in (0, 1)}
    lignes = [
        ("Nombre", lambda g: f"{len(g):,}".replace(",", " ")),
        ("Part de TRANSFER", lambda g: f"{g['est_transfer'].mean():.1%}"),
        ("Montant médian", lambda g: f"{g['montant'].median():,.0f}".replace(",", " ")),
        ("Montant moyen", lambda g: f"{g['montant'].mean():,.0f}".replace(",", " ")),
        ("Montant max", lambda g: f"{g['montant'].max():,.0f}".replace(",", " ")),
        ("Part entre 0h et 5h", lambda g: f"{(g['heure'] < 6).mean():.1%}"),
        ("Dest. : nb reçus avant (médiane)", lambda g: f"{g['dest_nb_recus_avant'].median():.0f}"),
        ("Émetteur déjà crédité avant", lambda g: f"{(g['orig_nb_recus_avant'] > 0).mean():.1%}"),
    ]
    for nom, f in lignes:
        table.add_row(nom, f(groupes[0]), f(groupes[1]))
    console.print(table)

    # Figure 1 : taux de fraude par heure
    taux = train.groupby("heure")[CIBLE].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(taux.index, taux.values, color="#c0392b")
    ax.set_xlabel("Heure de la journée")
    ax.set_ylabel("Taux de fraude (%)")
    ax.set_title("Taux de fraude par heure (train, TRANSFER + CASH_OUT)")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "01_taux_fraude_par_heure.png", dpi=150)
    plt.close(fig)

    # Figure 2 : distribution des montants (échelle log) par classe
    fig, ax = plt.subplots(figsize=(8, 3.5))
    bins = np.linspace(0, 8, 60)
    for c, nom, couleur in ((0, "Légitimes", "#2c7fb8"), (1, "Fraudes", "#c0392b")):
        ax.hist(np.log10(groupes[c]["montant"] + 1), bins=bins, density=True, alpha=0.6,
                label=nom, color=couleur)
    ax.set_xlabel("log10(montant + 1)")
    ax.set_ylabel("Densité")
    ax.set_title("Montants des transactions par classe (train)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "02_montants_par_classe.png", dpi=150)
    plt.close(fig)
    console.print(f"[green]✔[/] Figures enregistrées dans {DOSSIER_FIGURES}")


def main() -> None:
    console.rule("[bold]T3 · Préparation des données PaySim")
    df = ajouter_variables(charger())
    train, val, test = decouper(df)
    explorer_types(train)

    # Décision prise sur le train : on ne garde que les types où la fraude existe
    train, val, test = (d[d["type"].isin(TYPES_RETENUS)] for d in (train, val, test))
    explorer_classes(train)

    table = Table(title="Jeux de données enregistrés")
    for col in ("Jeu", "Transactions", "Fraudes", "Taux"):
        table.add_column(col, justify="right")
    for nom, d in (("train", train), ("validation", val), ("test", test)):
        d[VARIABLES + [CIBLE, "step"]].to_parquet(DOSSIER_PREPARE / f"{nom}.parquet", index=False)
        table.add_row(nom, f"{len(d):,}".replace(",", " "), str(int(d[CIBLE].sum())),
                      f"{d[CIBLE].mean():.3%}")
    console.print(table)
    console.print(f"[green]✔[/] Fichiers parquet dans {DOSSIER_PREPARE}")


if __name__ == "__main__":
    main()
