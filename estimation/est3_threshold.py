"""H2: Hansen (1999) panel threshold regression - threshold in GPR z-score.
FWL residualization on FE dummies + controls; grid search; wild bootstrap; LR confidence interval.
"""
import os
import sys
sys.path.insert(0, 'estimation')
from utils import load, OUT, CONTROLS
import numpy as np
import pandas as pd
import statsmodels.api as sm

os.makedirs(OUT, exist_ok=True)
p = load()
p['inflation'] = p['inflation'].clip(p['inflation'].quantile(0.01), p['inflation'].quantile(0.99))


def hansen(df, dep, thr, controls, B=199, seed=42):
    d = df[['iso3', 'quarter', dep, thr] + controls].dropna().copy()
    y = d[dep].values.astype(float)
    x = d[thr].values.astype(float)
    n = len(d)
    # Z: const + country FE + quarter FE + controls
    Z = pd.get_dummies(d['iso3'], prefix='c', drop_first=True, dtype=float)
    Zq = pd.get_dummies(d['quarter'], prefix='q', drop_first=True, dtype=float)
    Z = pd.concat([d[controls].reset_index(drop=True), Z.reset_index(drop=True),
                   Zq.reset_index(drop=True)], axis=1)
    Z = sm.add_constant(Z).values.astype(float)
    k = Z.shape[1]
    P = np.linalg.pinv(Z.T @ Z) @ Z.T          # k x n
    def resid(v):                               # M_Z v  (v: n or n x m)
        return v - Z @ (P @ v)
    yt = resid(y)
    xt = resid(x)
    # restricted (linear) model
    b0 = (xt @ yt) / (xt @ xt)
    ssr0 = float(np.sum((yt - xt * b0) ** 2))
    # grid search
    grid = np.unique(np.quantile(x, np.linspace(0.15, 0.85, 41)))
    def ssr_gamma(xv, yv, g):
        lo = xv * (xv <= g)
        hi = xv * (xv > g)
        X = np.column_stack([resid(lo), resid(hi)])
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        r = yv - X @ beta
        return float(r @ r), beta
    ssrs = np.array([ssr_gamma(x, yt, g)[0] for g in grid])
    i_star = int(np.argmin(ssrs))
    g_star = float(grid[i_star])
    ssr_star = float(ssrs[i_star])
    sigma2 = ssr_star / (n - k - 2)
    lr_actual = (ssr0 - ssr_star) / sigma2
    # restricted fit in original space for wild bootstrap
    Xr = np.column_stack([Z, x])
    m0 = sm.OLS(y, Xr).fit()
    yhat0, e0 = np.asarray(m0.fittedvalues), np.asarray(m0.resid)
    rng = np.random.default_rng(seed)
    lr_boot = np.empty(B)
    for b in range(B):
        v = rng.choice([-1.0, 1.0], size=n)
        ys = yhat0 + e0 * v
        yts = resid(ys)
        ssrs_b = np.array([ssr_gamma(x, yts, g)[0] for g in grid])
        lr_boot[b] = (np.sum((yts - xt * ((xt @ yts) / (xt @ xt))) ** 2) - ssrs_b.min()) / sigma2
    p_boot = (1 + np.sum(lr_boot >= lr_actual)) / (B + 1)
    # LR confidence interval for gamma
    crit = -2 * np.log(1 - np.sqrt(0.95))
    lr_curve = (ssrs - ssr_star) / sigma2
    ci = grid[lr_curve <= crit]
    ci = (float(ci.min()), float(ci.max())) if len(ci) else (np.nan, np.nan)
    # final estimates at gamma* with clustered SE (full dummy model)
    lo = x * (x <= g_star)
    hi = x * (x > g_star)
    Xf = np.column_stack([Z, lo, hi])
    names = list(pd.get_dummies(d['iso3'], prefix='c', drop_first=True).columns)  # placeholder
    cols = [f'z{j}' for j in range(Z.shape[1])] + ['gpr_below', 'gpr_above']
    mf = sm.OLS(y, Xf).fit(cov_type='cluster',
                           cov_kwds={'groups': d['iso3'].values, 'use_correction': True})
    out = {
        'dep_var': dep, 'n': n, 'countries': int(d['iso3'].nunique()),
        'gamma_star': round(g_star, 3), 'gamma_ci_low': round(ci[0], 3), 'gamma_ci_high': round(ci[1], 3),
        'lr_stat': round(lr_actual, 3), 'bootstrap_p': round(p_boot, 4),
        'ssr_linear': round(ssr0, 2), 'ssr_threshold': round(ssr_star, 2),
        'beta_below': round(mf.params[-2], 4), 'se_below': round(mf.bse[-2], 4),
        'p_below': round(mf.pvalues[-2], 4),
        'beta_above': round(mf.params[-1], 4), 'se_above': round(mf.bse[-1], 4),
        'p_above': round(mf.pvalues[-1], 4),
    }
    # Wald test beta_below = beta_above
    R = np.zeros((1, Xf.shape[1])); R[0, -2] = 1; R[0, -1] = -1
    wt = mf.wald_test(R, scalar=True)
    out['p_regime_equal'] = round(float(wt.pvalue), 4)
    return out


res = []
r1 = hansen(p, 'fragility_z', 'gpr_z', CONTROLS)
res.append(r1)
print('TABLE 5 — Hansen threshold regression (dep var: inverse Z-score)')
print(pd.DataFrame([r1]).T.to_string())
r2 = hansen(p, 'npl_ratio', 'gpr_z', CONTROLS)
res.append(r2)
print()
print('Robustness (dep var: NPL ratio)')
print(pd.DataFrame([r2]).T.to_string())
pd.DataFrame(res).to_csv(f'{OUT}/table5_threshold.csv', index=False)
