"""
PATHOLOGIE 2: Hétéroscédasticité - Validation Computationnelle
Auteur: HICHAM KABOURI | 1A-DS | INSEA 2026
"""

import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

np.random.seed(123)

print("="*80)
print("PATHOLOGIE 2: HÉTÉROSCÉDASTICITÉ")
print("="*80)

# Génération de données avec hétéroscédasticité
n = 400
X_hetero = np.random.randn(n, 2)

# Variance dépend de X[:,1]: σ²(x) = exp(0.5 * X[:,1])
true_beta = np.array([2.0, 1.5])
y_hetero = 2.0 + X_hetero @ true_beta + np.random.randn(n) * np.exp(0.5 * X_hetero[:, 1])

print(f"\n** Dimensions: n={n}, p=2")
print(f"Variance des erreurs: σ²(x) = exp(0.5 * X₁)")

# Régression OLS
X_hetero_const = sm.add_constant(X_hetero)
ols_hetero = sm.OLS(y_hetero, X_hetero_const).fit()

print(f"\n** OLS Estimation:")
print(f"   Coefficients: {ols_hetero.params[1:]}")
print(f"   SE (standard): {ols_hetero.bse[1:]}")

# Test de Breusch-Pagan
bp_stat, bp_pval, bp_fstat, bp_f_pval = het_breuschpagan(ols_hetero.resid, ols_hetero.model.exog)

print(f"\n** Test de Breusch-Pagan:")
print(f"   Statistique LM: {bp_stat:.3f}")
print(f"   p-value: {bp_pval:.4e}")
print(f"   Statistique F: {bp_fstat:.3f}")
print(f"   p-value (F): {bp_f_pval:.4e}")

if bp_pval < 0.05:
    print(f"   ** Rejet de H₀: Hétéroscédasticité détectée (p < 0.05)")
else:
    print(f"   ** Pas d'hétéroscédasticité détectée")

# Erreurs standards robustes HC3
ols_hc3 = ols_hetero.get_robustcov_results(cov_type='HC3')

print(f"\n** Erreurs Standards Robustes (HC3):")
print(f"   SE (HC3): {ols_hc3.bse[1:]}")
print(f"   Ratio HC3/Standard: {ols_hc3.bse[1:] / ols_hetero.bse[1:]}")

# WLS avec poids estimés
resid_squared = ols_hetero.resid ** 2
aux_model = sm.OLS(np.log(resid_squared + 1e-6), X_hetero_const).fit()
sigma_squared_hat = np.exp(aux_model.fittedvalues)
weights = 1 / sigma_squared_hat

wls_model = sm.WLS(y_hetero, X_hetero_const, weights=weights).fit()

print(f"\n** WLS Estimation:")
print(f"   Coefficients: {wls_model.params[1:]}")
print(f"   SE (WLS): {wls_model.bse[1:]}")

# Comparaison des intervalles de confiance
print(f"\n** Intervalles de Confiance à 95% pour β₁:")
ols_ci = ols_hetero.conf_int()[1]
hc3_ci = ols_hc3.conf_int()[1]
wls_ci = wls_model.conf_int()[1]

print(f"   OLS:  [{ols_ci[0]:.3f}, {ols_ci[1]:.3f}] (largeur: {ols_ci[1]-ols_ci[0]:.3f})")
print(f"   HC3:  [{hc3_ci[0]:.3f}, {hc3_ci[1]:.3f}] (largeur: {hc3_ci[1]-hc3_ci[0]:.3f})")
print(f"   WLS:  [{wls_ci[0]:.3f}, {wls_ci[1]:.3f}] (largeur: {wls_ci[1]-wls_ci[0]:.3f})")

print(f"\n** CONCLUSION: HC3 corrige l'inférence, WLS améliore l'efficacité")
