# Limites de la Régression Linéaire Multiple et Solutions Avancées

Présentation académique sur les pathologies de la régression linéaire multiple et leurs solutions avancées.

## Auteur
**Hicham Kabouri** | 1A-DS | INSEA 2026

## Description

Cette présentation Beamer explore quatre pathologies majeures de la régression linéaire multiple avec validation computationnelle et solutions théoriques :

1. **Multicolinéarité** - VIF, Ridge Regression
2. **Hétéroscédasticité** - Test de Breusch-Pagan, WLS, Erreurs Robustes HC3
3. **Valeurs Aberrantes** - Distance de Cook, M-Estimateur de Huber
4. **Haute Dimension** - Lasso, Elastic Net

## Structure du Projet

```
.
├── main.tex                          # Présentation LaTeX principale
├── main.pdf                          # PDF compilé (20 pages)
├── part1_multicollinearity.py        # Script Python - Multicolinéarité
├── part2_heteroscedasticity.py       # Script Python - Hétéroscédasticité
├── part3_outliers.py                 # Script Python - Valeurs Aberrantes
├── part4_high_dimension.py           # Script Python - Haute Dimension
├── outliers_analysis.png             # Graphique généré
 ─ README.md                         
```

## Prérequis

### LaTeX
- Distribution LaTeX complète (TeX Live, MiKTeX)
- Packages: beamer, tikz, amsmath, booktabs, graphicx

### Python
```bash
pip install numpy pandas matplotlib statsmodels scikit-learn
```

## Utilisation

### Compilation LaTeX
```bash
pdflatex main.tex
pdflatex main.tex  # Seconde passe pour les références
```

### Exécution des Scripts Python
```bash
python part1_multicollinearity.py
python part2_heteroscedasticity.py
python part3_outliers.py
python part4_high_dimension.py
```

## Contenu de la Présentation

### Sections Principales
- **Introduction** - Table des matières
- **Section 1** - Multicolinéarité (Problème, Formulation, Solution, Résultats)
- **Section 2** - Hétéroscédasticité (Problème, Formulation, Solution, Résultats)
- **Section 3** - Valeurs Aberrantes (Problème, Formulation, Solution, Résultats)
- **Section 4** - Haute Dimension (Problème, Formulation, Solution, Résultats)
- **Synthèse** - Cadre de décision unifié
- **Annexes** - Explications détaillées (VIF, Breusch-Pagan, Cook's Distance, Ridge)
- **Références** - Bibliographie académique

### Résultats Expérimentaux

#### Multicolinéarité
- VIF détecté: X0=254.81, X1=10.43, X2=255.81
- Ridge amélioration: 31.3% de réduction d'erreur L2

#### Hétéroscédasticité
- Test Breusch-Pagan: p-value < 0.001
- WLS: 30% de réduction de largeur IC

#### Valeurs Aberrantes
- 15 outliers détectés (Distance de Cook > 0.5)
- Huber: 91.7% d'amélioration MAE

#### Haute Dimension
- Lasso: meilleur R² CV (0.9943)
- Elastic Net: plus parcimonieux
