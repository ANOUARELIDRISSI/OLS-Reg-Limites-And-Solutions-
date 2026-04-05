"""
PATHOLOGIE 3: Valeurs Aberrantes - Validation Computationnelle
Auteur: HICHAM KABOURI | 1A-DS | INSEA 2026
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import mean_absolute_error

np.random.seed(7)

print("="*80)
print("PATHOLOGIE 3: VALEURS ABERRANTES & NON-NORMALITÉ")
print("="*80)

# Génération de données avec outliers
n = 300
X = np.random.randn(n, 1)
y_true = 3 * X[:,0] + 1.0
y = y_true + np.random.randn(n) * 0.3

# Injection d'outliers (10 observations)
outlier_indices = range(250, 260)
y[outlier_indices] += 8

print(f"\n** Dimensions: n={n}, p=1")
print(f"Nombre d'outliers injectés: {len(outlier_indices)} ({len(outlier_indices)/n*100:.1f}%)")
print(f"Magnitude des outliers: +8 unités")

# OLS Regression
ols = LinearRegression().fit(X, y)
ols_pred = ols.predict(X)
ols_coef = ols.coef_[0]
ols_intercept = ols.intercept_

print(f"\n** OLS Estimation:")
print(f"   Coefficient: {ols_coef:.3f} (vrai: 3.000)")
print(f"   Intercept: {ols_intercept:.3f} (vrai: 1.000)")
print(f"   MAE sur vraies valeurs: {mean_absolute_error(y_true, ols_pred):.3f}")

# Huber Regression
huber = HuberRegressor(epsilon=1.35, alpha=0.0, max_iter=200).fit(X, y)
huber_pred = huber.predict(X)
huber_coef = huber.coef_[0]
huber_intercept = huber.intercept_

print(f"\n** Huber M-Estimator (ε=1.35):")
print(f"   Coefficient: {huber_coef:.3f} (vrai: 3.000)")
print(f"   Intercept: {huber_intercept:.3f} (vrai: 1.000)")
print(f"   MAE sur vraies valeurs: {mean_absolute_error(y_true, huber_pred):.3f}")

# Calcul de Cook's Distance pour OLS
import statsmodels.api as sm

X_with_const = sm.add_constant(X)
ols_sm = sm.OLS(y, X_with_const).fit()
influence = ols_sm.get_influence()
cooks_d = influence.cooks_distance[0]

# Seuil critique: 4/n
threshold = 4 / n
influential_points = np.where(cooks_d > threshold)[0]

print(f"\n** Cook's Distance Analysis:")
print(f"   Seuil critique (4/n): {threshold:.4f}")
print(f"   Points influents détectés: {len(influential_points)}")
print(f"   Indices des points influents: {influential_points[:10].tolist()}...")
print(f"   Max Cook's D: {cooks_d.max():.4f}")

# Comparaison des erreurs
ols_error = abs(ols_coef - 3.0)
huber_error = abs(huber_coef - 3.0)

print(f"\n** Erreur absolue sur le coefficient:")
print(f"   OLS:   {ols_error:.4f}")
print(f"   Huber: {huber_error:.4f}")
print(f"   Amélioration: {(1 - huber_error/ols_error)*100:.1f}%")

print(f"\n** CONCLUSION: Huber résiste aux outliers avec {(1 - huber_error/ols_error)*100:.1f}% d'amélioration")

# Visualisation
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X, y, alpha=0.6, label='Données')
plt.scatter(X[outlier_indices], y[outlier_indices], color='red', s=100, label='Outliers', zorder=5)
plt.plot(X, ols_pred, 'b-', linewidth=2, label=f'OLS (β={ols_coef:.2f})')
plt.plot(X, huber_pred, 'g-', linewidth=2, label=f'Huber (β={huber_coef:.2f})')
plt.plot(X, 3*X + 1, 'k--', linewidth=2, label='Vraie relation')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Comparaison OLS vs Huber avec Outliers')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.stem(range(n), cooks_d, basefmt=' ')
plt.axhline(threshold, color='red', linestyle='--', label=f'Seuil (4/n={threshold:.4f})')
plt.xlabel('Observation')
plt.ylabel("Cook's Distance")
plt.title("Détection des Points Influents")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outliers_analysis.png', dpi=150, bbox_inches='tight')
print("\n** Graphique sauvegardé: outliers_analysis.png")
