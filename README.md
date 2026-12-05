# Détection de fraude Mobile Money par apprentissage automatique

Peut-on repérer une transaction Mobile Money frauduleuse **au moment où elle est initiée** ? Ce projet entraîne et compare plusieurs modèles sur PaySim, un jeu de 6,3 millions de transactions simulées à partir de journaux réels d'un service de mobile money africain. Il explique ensuite les décisions du modèle retenu avec SHAP.

> Projet réalisé dans le cadre du module **Modélisation prédictive** du Master Analyse de Données et Intelligence Artificielle, Université Polytechnique de Bingerville (Côte d'Ivoire), décembre 2026.

## En bref

- **Le problème** : la fraude au Mobile Money (prise de contrôle d'un compte, transfert, puis retrait) coûte cher aux usagers et fait reculer la confiance dans un service devenu central pour l'inclusion financière en Afrique de l'Ouest.
- **La difficulté** : les fraudes sont très rares (environ 3 transactions sur 1 000 parmi les types concernés). Un modèle qui dit « jamais de fraude » a raison 99,7 % du temps et ne sert à rien.
- **Le résultat** : le modèle retenu (LightGBM réglé avec Optuna) détecte **41 % des fraudes** du jeu de test. Il ne signale que 0,18 % des transactions, et **deux alertes sur trois sont de vraies fraudes**.

## Démarche

1. **Préparer** : garder les types de transaction où la fraude existe (TRANSFER et CASH_OUT). Créer des variables connues au moment de la transaction : type, montant, heure, historique du compte destinataire. Découper les données en 70 % apprentissage, 15 % validation et 15 % test.
2. **Entraîner et comparer** quatre modèles sur la validation :
   - une régression logistique (modèle de référence) ;
   - LightGBM avec ses réglages par défaut ;
   - LightGBM réglé avec Optuna ;
   - CatBoost.
3. **Évaluer une seule fois sur le test** le modèle choisi sur la validation, puis expliquer ses décisions avec SHAP.

### Deux choix méthodologiques importants

- **Pas de fuite de données.** La documentation de PaySim indique que les fraudes détectées sont annulées : les 4 colonnes de soldes « trahissent » donc la réponse. Elles sont exclues, tout comme `isFlaggedFraud` (une règle du simulateur). L'historique des comptes est calculé uniquement à partir des transactions passées.
- **Le test n'est utilisé qu'à la fin.** Modèle, hyperparamètres et seuil de décision sont choisis sur la validation.

## Résultats sur le test

415 305 transactions, dont 1 232 fraudes.

| Modèle | AUC PR | AUC ROC | Précision | Rappel | Fraudes détectées | Fausses alertes |
|---|---|---|---|---|---|---|
| CatBoost | 0,487 | 0,939 | 0,68 | 0,41 | 499 | 236 |
| **LightGBM + Optuna (retenu)** | **0,485** | 0,935 | 0,66 | 0,41 | 499 | 263 |
| LightGBM (réglages par défaut) | 0,448 | 0,937 | 0,59 | 0,41 | 506 | 347 |
| Régression logistique | 0,145 | 0,835 | 0,27 | 0,15 | 186 | 499 |

Comment lire ce tableau :
- **Précision** : part des alertes qui sont de vraies fraudes. **Rappel** : part des fraudes détectées.
- **AUC PR** : résume le compromis entre les deux. Un modèle au hasard obtiendrait 0,003.
- **Les arbres de décision boostés font 3,4 fois mieux que la régression logistique.** Ils captent des effets que la logistique ne voit pas, comme le pic de fraude entre 3h et 5h du matin.
- **LightGBM et CatBoost sont à égalité.** LightGBM a été retenu parce qu'il était devant sur la validation. On ne change pas de modèle après avoir vu le test.

![Courbes précision-rappel](reports/figures/03_courbes_precision_rappel.png)

### Ce qui fait monter le score de fraude (SHAP)

Les transactions de nuit, les gros montants et les destinataires sans historique (typiques des comptes « mules ») font monter le score. Le type de transaction n'agit qu'en combinaison avec ces variables.

![Effet de chaque variable (SHAP)](reports/figures/04_shap_beeswarm.png)

## Installation

Prérequis : Python 3.12 et [uv](https://docs.astral.sh/uv/). Sur macOS, LightGBM a aussi besoin d'OpenMP (`brew install libomp`).

```bash
git clone https://github.com/gigiyoyo-school/tp-fraude-mobile-money
cd tp-fraude-mobile-money
uv sync
```

### Données

Les données ne sont pas dans le dépôt (le fichier fait environ 470 Mo).

1. Télécharger PaySim sur Kaggle : <https://www.kaggle.com/datasets/ealaxi/paysim1> (un compte Kaggle est nécessaire).
2. Placer le fichier `PS_20174392719_1491204439457_log.csv` dans `data/raw/` :

```bash
mkdir -p data/raw
mv ~/Downloads/PS_20174392719_1491204439457_log.csv data/raw/
```

## Utilisation

Lancer les scripts dans l'ordre, depuis la racine du projet :

```bash
uv run python src/01_preparer.py    # ~1 min    : variables, découpage, exploration, figures 1 et 2
uv run python src/02_entrainer.py   # ~6-8 min  : entraînement et comparaison sur la validation
uv run python src/03_evaluer.py     # ~1 min    : évaluation finale sur le test, courbes et SHAP
```

- Pour aller plus vite : `uv run python src/02_entrainer.py --sans-catboost`.
- Pour raccourcir le réglage Optuna : baisser `OPTUNA_DUREE_MAX_S` dans `src/config.py`.

## Structure du projet

```
tp-fraude-mobile-money/
├── src/
│   ├── config.py          # chemins, graine aléatoire, liste des variables
│   ├── 01_preparer.py     # chargement, variables, découpage 70/15/15, exploration
│   ├── 02_entrainer.py    # logistique, LightGBM, LightGBM + Optuna, CatBoost
│   └── 03_evaluer.py      # résultats sur le test, courbes précision-rappel, SHAP
├── reports/
│   ├── resultats_test.csv
│   └── figures/           # figures 01 à 05
├── data/                  # non versionné (raw/ et processed/)
├── models/                # non versionné (modèles entraînés)
├── pyproject.toml
└── uv.lock
```

## Reproductibilité

- Graine aléatoire : 42.
- Versions exactes figées dans `uv.lock`. Principales versions : Python 3.12, pandas 3.1.2, scikit-learn 1.9.1, LightGBM 4.7.0, CatBoost 1.2.10, Optuna 5.1.0, SHAP 0.54.1.

## Limites

- **Données simulées** : les performances ne se transposent pas telles quelles à un opérateur réel. Le contraste jour/nuit est probablement amplifié par le simulateur.
- **Découpage aléatoire** : un découpage dans le temps (entraîner sur le passé, prédire le futur) serait plus réaliste.
- **Seuil de décision** : il est choisi pour équilibrer précision et rappel. En pratique, il dépend du coût d'une fraude manquée et de celui d'un client bloqué à tort.

## Références

- Lopez-Rojas, E. A., Elmir, A., Axelsson, S. (2016). *PaySim: A financial mobile money simulator for fraud detection*. EMSS.
- Ke, G. et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree*. NeurIPS.
- Prokhorenkova, L. et al. (2018). *CatBoost: unbiased boosting with categorical features*. NeurIPS.
- Akiba, T. et al. (2019). *Optuna: A next-generation hyperparameter optimization framework*. KDD.
- Lundberg, S., Lee, S.-I. (2017). *A unified approach to interpreting model predictions*. NeurIPS.
- Pandry, G. (2026). *Modélisation prédictive : théorie et pratique*. Support de cours.
