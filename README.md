


# Backtest & Optimisation SMA Crossover — Airbus (`AIR.PA`)

Projet pédagogique en Python visant à explorer une stratégie de suivi de tendance par croisement de moyennes mobiles simples (SMA), évaluer sa robustesse locale et comparer ses performances à un *buy & hold*.

## Objectifs 
Ce projet a avant tout un but pédagogique : découvrir des notions de base en finance (moyennes mobiles simples (SMA),ratio de Sharpe, max drawdown, rendement total/annualisé, l'excess return face au buy & hold, le z-score composite, la robustesse locale par voisinage et le biais d'anticipation) et les manipuler sur un exemple simple en Python en structurant un pipeline de backtest modulaire avec pandas, numpy, yfinance et matplotlib.

## Méthodologie
1. **Signaux (`signals.py`)** : calcul de `ma_fast` (fenêtre courte) et `ma_slow` (fenêtre longue). Si `ma_fast > ma_slow`, la position est maintenue (`1`) ; sinon, sortie du marché (`0`), avec décalage temporel pour éviter l'anticipation.
2. **Grid search & score (`optimization.py`)** : évaluation des couples `(ma_fast, ma_slow)` avec `ma_fast < ma_slow`, puis calcul d'un `z_score` composite standardisé :
   - `0.4` × z-score du **ratio de Sharpe**
   - `0.4` × z-score du **rendement de la stratégie**
   - `0.2` × z-score du **max drawdown** (pénalisant les chutes les plus profondes selon la convention de signe retenue)
3. **Robustesse locale (`optimization.py`)** : comparaison du `z_score` du couple optimal (`RobustnessReport`) avec celui de ses voisins pour vérifier s'il s'agit d'un plateau stable ou d'un pic isolé.
4. **Visualisation (`plotting.py`)** : surface 3D (`ma_fast`, `ma_slow`, `z_score`) mettant en évidence le meilleur couple.

## Structure du projet
- `data.py` : téléchargement (`yfinance`) et nettoyage des cours.
- `signals.py` : moyennes mobiles et positions.
- `backtest.py` : rendements, courbe d'équité et métriques de performance.
- `optimization.py` : grille de backtest, `compute_z_score` et `RobustnessReport`.
- `plotting.py` : tracé de la surface 3D.
- `main.py` : point d'entrée, export des graphiques dans `outputs/` et synthèse en `DataFrame` (incluant `excess_return`).

## Résultats (`AIR.PA`, depuis le 1er janvier 2008)
| Métrique | Stratégie SMA (meilleur couple) | Buy & Hold |
| :--- | :---: | :---: |
| Rendement annualisé | 5,8 % | 10,9 % |

Sur cette fenêtre longue incluant des chocs majeurs (2008–2009, Covid en 2020), le suivi de tendance par SMA reste en retrait face au *buy & hold* brut.
## Visualisation

![Surface 3D du z-score pour AIR.PA depuis 2008](outputs/AIR_PA_2008-01-01_surface.png)

