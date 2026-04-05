"""
PATHOLOGIE 1: Multicolinéarité Sévère - Validation Computationnelle
Auteur: HICHAM KABOURI | 1A-DS | INSEA 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error

np.random.seed(42)

print("="*80)
print("PATHOLOGIE 1: MULTICOLINÉARITÉ SÉVÈRE")
print("="*80)

# Génération de données avec multicolinéarité induite
n, p = 300, 4
X = np.random.randn(n, p)

# Induire multicolinéarité: X[:,2] ≈ 0.85*X[:,0] + 0.15*X[:,1]
X[:, 2] = 0.85 * X[:, 0] + 0.15 * X[:, 1] + np.random.randn(n) * 0.05

# Vraie relation: y = 3*X0 - 1.5*X1 + 2*X3 + bruit
true_coef = np.array([3.0, -1.5, 0.0, 2.0])
y = X @ true_coef + np.random.randn(n) * 0.5

print(f"\n** Dimensions: n={n}, p={p}")
print(f"Vrais coefficients: {true_coef}")

# Calcul du nombre de conditionnement
singular_values = np.linalg.svd(X, compute_uv=False)
condition_number = singular_values.max() / singular_values.min()
print(f"\n** Nombre de conditionnement κ(X) = {condition_number:.2f}")
print(f"   {'** SÉVÈRE (> 30)' if condition_number > 30 else '** Acceptable'}")

# Calcul des VIF
X_with_const = sm.add_constant(X)
vif_data = pd.DataFrame()
vif_data["Variable"] = [f"X{i}" for i in range(p)]
vif_data["VIF"] = [variance_inflation_factor(X_with_const, i+1) for i in range(p)]

print(f"\n** Variance Inflation Factors:")
print(vif_data.to_string(index=False))

# Régression OLS
ols_model = sm.OLS(y, X_with_const).fit()
ols_coef = ols_model.params[1:]
ols_se = ols_model.bse[1:]

print(f"\n** OLS Coefficients:")
for i, (coef, se, true) in enumerate(zip(ols_coef, ols_se, true_coef)):
    print(f"   β{i}: {coef:7.3f} ± {se:.3f} (vrai: {true:6.2f}) | Erreur: {abs(coef-true):.3f}")

# Ridge Regression avec CV
alphas = np.logspace(-2, 3, 50)
ridge_cv = RidgeCV(alphas=alphas, cv=5).fit(X, y)
optimal_lambda = ridge_cv.alpha_
ridge_coef = ridge_cv.coef_

print(f"\n** Ridge Regression (λ optimal = {optimal_lambda:.3f}):")
for i, (coef, true) in enumerate(zip(ridge_coef, true_coef)):
    print(f"   β{i}: {coef:7.3f} (vrai: {true:6.2f}) | Erreur: {abs(coef-true):.3f}")

# Comparaison des erreurs
ols_error = np.linalg.norm(ols_coef - true_coef)
ridge_error = np.linalg.norm(ridge_coef - true_coef)

print(f"\n** Erreur L2 des coefficients:")
print(f"   OLS:   {ols_error:.4f}")
print(f"   Ridge: {ridge_error:.4f}")
print(f"   Amélioration: {(1 - ridge_error/ols_error)*100:.1f}%")

print(f"\n** CONCLUSION: Ridge stabilise les coefficients et réduit l'erreur de {(1 - ridge_error/ols_error)*100:.1f}%")
