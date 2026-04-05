"""
PATHOLOGIE 4: Haute Dimension (p ≳ n) - Validation Computationnelle
Auteur: HICHAM KABOURI | 1A-DS | INSEA 2026
"""

import numpy as np
from sklearn.linear_model import LassoCV, ElasticNetCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_regression

np.random.seed(99)

print("="*80)
print("PATHOLOGIE 4: HAUTE DIMENSION (p ≳ n)")
print("="*80)

# Génération de données haute dimension
n_samples = 200
n_features = 50
n_informative = 8

X, y, true_coef = make_regression(
    n_samples=n_samples, 
    n_features=n_features,
    n_informative=n_informative, 
    coef=True, 
    noise=10,
    random_state=99
)

# Standardisation
scaler = StandardScaler()
X = scaler.fit_transform(X)

print(f"\n** Dimensions: n={n_samples}, p={n_features}")
print(f"Variables informatives: {n_informative}")
print(f"Ratio p/n: {n_features/n_samples:.2f}")
print(f"Vraies variables non-nulles: {np.sum(true_coef != 0)}")

# OLS (si possible)
try:
    ols = LinearRegression().fit(X, y)
    ols_coef = ols.coef_
    ols_nonzero = np.sum(np.abs(ols_coef) > 0.01)
    print(f"\n** OLS:")
    print(f"   Coefficients non-nuls: {ols_nonzero} / {n_features}")
    print(f"   Norme L2: {np.linalg.norm(ols_coef):.3f}")
except Exception as e:
    print(f"\n** OLS: Échec (matrice singulière)")
    ols_coef = None

# Lasso Regression avec CV
lasso = LassoCV(cv=5, max_iter=10000, random_state=42).fit(X, y)
lasso_coef = lasso.coef_
lasso_nonzero = np.sum(lasso_coef != 0)
lasso_alpha = lasso.alpha_

print(f"\n** Lasso (λ optimal = {lasso_alpha:.4f}):")
print(f"   Coefficients non-nuls: {lasso_nonzero} / {n_features}")
print(f"   Norme L1: {np.linalg.norm(lasso_coef, 1):.3f}")
print(f"   Norme L2: {np.linalg.norm(lasso_coef):.3f}")

# Elastic Net avec CV
enet = ElasticNetCV(cv=5, l1_ratio=0.5, max_iter=10000, random_state=42).fit(X, y)
enet_coef = enet.coef_
enet_nonzero = np.sum(enet_coef != 0)
enet_alpha = enet.alpha_

print(f"\n** Elastic Net (λ optimal = {enet_alpha:.4f}, α=0.5):")
print(f"   Coefficients non-nuls: {enet_nonzero} / {n_features}")
print(f"   Norme L1: {np.linalg.norm(enet_coef, 1):.3f}")
print(f"   Norme L2: {np.linalg.norm(enet_coef):.3f}")

# Comparaison avec vrais coefficients
true_nonzero_idx = np.where(true_coef != 0)[0]
lasso_selected = np.where(lasso_coef != 0)[0]
enet_selected = np.where(enet_coef != 0)[0]

lasso_true_positive = len(set(true_nonzero_idx) & set(lasso_selected))
enet_true_positive = len(set(true_nonzero_idx) & set(enet_selected))

print(f"\n** Sélection de Variables:")
print(f"   Vraies variables informatives: {len(true_nonzero_idx)}")
print(f"   Lasso - Vrais positifs: {lasso_true_positive}/{len(true_nonzero_idx)}")
print(f"   Lasso - Faux positifs: {lasso_nonzero - lasso_true_positive}")
print(f"   Elastic Net - Vrais positifs: {enet_true_positive}/{len(true_nonzero_idx)}")
print(f"   Elastic Net - Faux positifs: {enet_nonzero - enet_true_positive}")

# Cross-validation scores
if ols_coef is not None:
    ols_cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring='r2').mean()
    print(f"\n** Performance (R² CV):")
    print(f"   OLS: {ols_cv:.4f}")
else:
    print(f"\n** Performance (R² CV):")

lasso_cv = cross_val_score(lasso, X, y, cv=5, scoring='r2').mean()
enet_cv = cross_val_score(enet, X, y, cv=5, scoring='r2').mean()

print(f"   Lasso: {lasso_cv:.4f}")
print(f"   Elastic Net: {enet_cv:.4f}")

print(f"\n** CONCLUSION: Elastic Net offre le meilleur compromis sparsité/performance")
