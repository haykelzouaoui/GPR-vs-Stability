"""H1: Baseline fixed-effects models + panel Granger causality (first-difference panel VAR)."""
import os
import sys
sys.path.insert(0, 'estimation')
from utils import load, ols_cluster, coef_table, OUT, CONTROLS
import numpy as np
import pandas as pd
import statsmodels.api as sm

os.makedirs(OUT, exist_ok=True)
p = load()

# Winsorize highly skewed controls at 1/99 percentiles (full sample)
for v in ['inflation', 'lending_rate', 'npl_ratio', 'roa_after_tax', 'private_credit_gdp']:
    lo, hi = p[v].quantile(0.01), p[v].quantile(0.99)
    p[v] = p[v].clip(lo, hi)

# ---------------- Baseline FE models ----------------
base_specs = [
    ('fragility_z ~ GPR (FE only)', 'fragility_z', ['gpr_z'], True, True),
    ('fragility_z ~ GPR + controls', 'fragility_z', ['gpr_z'] + CONTROLS, True, True),
    ('npl_ratio ~ GPR + controls', 'npl_ratio', ['gpr_z'] + CONTROLS, True, True),
    ('roa_after_tax ~ GPR + controls', 'roa_after_tax', ['gpr_z'] + CONTROLS, True, True),
]
rows = []
for label, dep, regs, fec, feq in base_specs:
    r = ols_cluster(p, dep, regs, fec, feq)
    g = r['params']['gpr_z']
    rows.append({'model': label, 'dep_var': dep, 'gpr_coef': round(g, 4),
                 'se': round(r['bse']['gpr_z'], 4), 'p': round(r['pvalues']['gpr_z'], 4),
                 'n': r['n'], 'countries': r['countries'], 'r2': round(r['r2'], 3)})
t3 = pd.DataFrame(rows)
t3.to_csv(f'{OUT}/table3_baseline_fe.csv', index=False)
print('TABLE 3 — Baseline fixed-effects estimates (country + quarter FE, clustered SE)')
print(t3.to_string(index=False))

# ---------------- Panel Granger causality ----------------
def prepare(df, cols):
    frames = []
    full = pd.period_range('2005Q1', '2024Q4', freq='Q')
    for iso, g in df.groupby('iso3'):
        g = g.copy()
        g['qper'] = pd.PeriodIndex(g['quarter'], freq='Q')
        g = g.set_index('qper').sort_index().reindex(full)
        for c in cols:
            g['d_' + c] = g[c].diff()
            g['d_' + c + '_l1'] = g['d_' + c].shift(1)
            g['d_' + c + '_l2'] = g['d_' + c].shift(2)
        g['iso3'] = iso
        g['quarter'] = g.index.astype(str)
        frames.append(g.reset_index(drop=True))
    return pd.concat(frames, ignore_index=True)


def granger_eq(d, dep, own, other, controls):
    """One equation: d_dep on own lags, other lags, controls, quarter FE. Returns Wald test for other lags."""
    cols = ['d_' + dep, 'd_' + own + '_l1', 'd_' + own + '_l2',
            'd_' + other + '_l1', 'd_' + other + '_l2'] + ['d_' + c for c in controls]
    dd = d[['iso3', 'quarter'] + cols].dropna()
    if dd['iso3'].nunique() < 10 or len(dd) < 200:
        return None
    regs = cols[1:]
    X = dd[regs].copy()
    q = pd.get_dummies(dd['quarter'], prefix='q', drop_first=True, dtype=float)
    X = pd.concat([X, q], axis=1)
    X = sm.add_constant(X).astype(float)
    m = sm.OLS(dd['d_' + dep].astype(float), X).fit(
        cov_type='cluster', cov_kwds={'groups': dd['iso3'], 'use_correction': True})
    names = ['d_' + other + '_l1', 'd_' + other + '_l2']
    R = np.zeros((2, X.shape[1]))
    for i, nm in enumerate(names):
        R[i, X.columns.get_loc(nm)] = 1
    wt = m.wald_test(R, scalar=True)
    return {'wald': float(wt.statistic), 'p': float(wt.pvalue), 'n': int(m.nobs),
            'countries': int(dd['iso3'].nunique())}


PAIRS = [
    ('fragility_z', 'gpr_z', 'Bank fragility <-> GPR'),
    ('npl_ratio', 'gpr_z', 'NPL ratio <-> GPR'),
    ('fragility_z', 'lending_rate', 'Bank fragility <-> lending rate (sovereign funding proxy)'),
    ('gpr_z', 'lending_rate', 'GPR <-> lending rate (sovereign funding proxy)'),
]
CTRL = ['gdp_growth', 'inflation']
rows = []
for a, b, label in PAIRS:
    d = prepare(p, [a, b] + CTRL)
    fwd = granger_eq(d, a, a, b, CTRL)   # does b Granger-cause a?
    rev = granger_eq(d, b, b, a, CTRL)   # does a Granger-cause b?
    for direction, res in ((f'{b} -> {a}', fwd), (f'{a} -> {b}', rev)):
        if res:
            rows.append({'system': label, 'direction': direction,
                         'wald': round(res['wald'], 3), 'p_value': round(res['p'], 4),
                         'n': res['n'], 'countries': res['countries']})
t4 = pd.DataFrame(rows)
t4.to_csv(f'{OUT}/table4_granger.csv', index=False)
print()
print('TABLE 4 — Panel Granger causality tests (first differences, p=2, quarter FE, clustered SE)')
print(t4.to_string(index=False))
