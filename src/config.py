"""Configuration commune du TP : chemins, graine aléatoire et variables."""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
CSV_BRUT = RACINE / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
DOSSIER_PREPARE = RACINE / "data" / "processed"
DOSSIER_MODELES = RACINE / "models"
DOSSIER_RAPPORTS = RACINE / "reports"
DOSSIER_FIGURES = DOSSIER_RAPPORTS / "figures"

for dossier in (DOSSIER_PREPARE, DOSSIER_MODELES, DOSSIER_FIGURES):
    dossier.mkdir(parents=True, exist_ok=True)

GRAINE = 42
CIBLE = "isFraud"

# Seuls types de transaction où la fraude apparaît (vérifié sur le train dans 01_preparer.py)
TYPES_RETENUS = ["TRANSFER", "CASH_OUT"]

# Variables connues AU MOMENT où la transaction est initiée.
# Exclues volontairement :
#   - les 4 colonnes de soldes (oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest) :
#     la documentation PaySim indique que les fraudes détectées sont annulées, ces colonnes
#     « trahissent » donc la cible (fuite de données) ;
#   - isFlaggedFraud : sortie d'une règle métier du simulateur, pas une donnée observée ;
#   - nameOrig / nameDest bruts : identifiants (on n'en garde que l'historique passé).
VARIABLES = [
    "est_transfer",             # 1 si TRANSFER, 0 si CASH_OUT
    "montant",                  # montant de la transaction
    "heure",                    # heure de la journée (step modulo 24)
    "dest_nb_recus_avant",      # nb de transactions déjà reçues par le compte destinataire
    "dest_montant_recu_avant",  # montant total déjà reçu par le compte destinataire
    "orig_nb_recus_avant",      # nb de fois où le compte émetteur a déjà reçu de l'argent
]

# Budget de réglage des hyperparamètres de LightGBM avec Optuna
OPTUNA_NB_ESSAIS = 40
OPTUNA_DUREE_MAX_S = 300
