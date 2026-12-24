"""Table 1: summary statistics. Table 2: correlation matrix."""
import os
import sys
sys.path.insert(0, 'estimation')
from utils import load, OUT
import pandas as pd

os.makedirs(OUT, exist_ok=True)
p = load()

VARS = {
    'fragility_z': 'Inverse Bank Z-score',
    'bank_zscore': 'Bank Z-score',
    'npl_ratio': 'NPL ratio (%)',
    'bank_capital_assets': 'Capital/assets (%)',
    'roa_after_tax': 'ROA after tax (%)',
    'liquid_to_deposits': 'Liquid assets/deposits (%)',
    'gpr_z': 'GPR (z-score)',
    'gpr': 'GPR index',
    'vix_q': 'VIX (quarterly mean)',
    'gdp_growth': 'GDP growth (%)',
    'inflation': 'Inflation (%)',
    'lending_rate': 'Lending rate (%)',
    'private_credit_gdp': 'Private credit/GDP (%)',
    'public_debt_securities_gdp': 'Public debt sec./GDP (%)',
}

rows = []
for v, lab in VARS.items():
    s = p[v].dropna()
    rows.append({
        'variable': lab, 'n': len(s), 'countries': p.loc[s.index, 'iso3'].nunique(),
        'mean': round(s.mean(), 3), 'std': round(s.std(), 3),
        'min': round(s.min(), 3), 'p25': round(s.quantile(0.25), 3),
        'median': round(s.median(), 3), 'p75': round(s.quantile(0.75), 3),
        'max': round(s.max(), 3),
    })
t1 = pd.DataFrame(rows)
t1.to_csv(f'{OUT}/table1_summary_stats.csv', index=False)
print('TABLE 1 — Summary statistics')
print(t1.to_string(index=False))

core = ['fragility_z', 'npl_ratio', 'bank_capital_assets', 'liquid_to_deposits',
        'gpr_z', 'vix_q', 'gdp_growth', 'inflation', 'private_credit_gdp']
corr = p[core].corr().round(3)
corr.insert(0, 'variable', [VARS[c] for c in core])
corr.columns = ['variable'] + [VARS[c] for c in core]
corr.to_csv(f'{OUT}/table2_correlations.csv', index=False)
print()
print('TABLE 2 — Correlations (core variables)')
print(corr.to_string(index=False))
