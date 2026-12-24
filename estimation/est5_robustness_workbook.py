"""Robustness checks + consolidated results workbook + summary memo."""
import os
import sys
sys.path.insert(0, 'estimation')
from utils import load, ols_cluster, OUT, CONTROLS, ADVANCED
import numpy as np
import pandas as pd

p = load()
p['inflation'] = p['inflation'].clip(p['inflation'].quantile(0.01), p['inflation'].quantile(0.99))
for v in ['npl_ratio', 'roa_after_tax', 'private_credit_gdp']:
    p[v] = p[v].clip(p[v].quantile(0.01), p[v].quantile(0.99))

rows = []
def add(label, df, dep, regs):
    r = ols_cluster(df, dep, regs)
    if r is None or 'gpr_z' not in r['params'].index:
        return
    rows.append({'specification': label, 'dep_var': dep,
                 'gpr_coef': round(r['params']['gpr_z'], 4), 'se': round(r['bse']['gpr_z'], 4),
                 'p': round(r['pvalues']['gpr_z'], 4), 'n': r['n'],
                 'countries': r['countries'], 'r2': round(r['r2'], 3)})

add('Full sample + controls', p, 'fragility_z', ['gpr_z'] + CONTROLS)
add('Excluding COVID (2020Q1-2021Q4)', p[~p['quarter'].isin(
    ['2020Q1','2020Q2','2020Q3','2020Q4','2021Q1','2021Q2','2021Q3','2021Q4'])],
    'fragility_z', ['gpr_z'] + CONTROLS)
add('Advanced economies only', p[p['iso3'].isin(ADVANCED)], 'fragility_z', ['gpr_z'] + CONTROLS)
add('Emerging markets only', p[~p['iso3'].isin(ADVANCED)], 'fragility_z', ['gpr_z'] + CONTROLS)
add('No controls', p, 'fragility_z', ['gpr_z'])
add('Dep var: NPL ratio', p, 'npl_ratio', ['gpr_z'] + CONTROLS)
add('Dep var: ROA after tax', p, 'roa_after_tax', ['gpr_z'] + CONTROLS)
lo, hi = p['fragility_z'].quantile(0.01), p['fragility_z'].quantile(0.99)
add('Winsorized dep var (1/99)', p.assign(fragility_z=p['fragility_z'].clip(lo, hi)),
    'fragility_z', ['gpr_z'] + CONTROLS)
t8 = pd.DataFrame(rows)
t8.to_csv(f'{OUT}/table8_robustness.csv', index=False)
print('TABLE 8 — Robustness of baseline GPR coefficient')
print(t8.to_string(index=False))

# ---------------- Workbook ----------------
out_xlsx = f'{OUT}/GPR_Estimation_Results.xlsx'
sheets = {
    'T1_Summary': 'table1_summary_stats.csv', 'T2_Correlations': 'table2_correlations.csv',
    'T3_Baseline_FE': 'table3_baseline_fe.csv', 'T4_Granger': 'table4_granger.csv',
    'T5_Threshold': 'table5_threshold.csv', 'T6_Moderation': 'table6_moderation.csv',
    'T7_LocalProjections': 'table7_local_projections.csv', 'T8_Robustness': 'table8_robustness.csv',
}
readme = pd.DataFrame({'note': [
    'ESTIMATION RESULTS - GPR and bank system fragility panel (44 countries, 2005Q1-2024Q4)',
    'All models: country and quarter fixed effects, standard errors clustered by country (CR1).',
    'Controls: GDP growth, inflation (winsorized 1/99), private credit/GDP. Dependent variable fragility_z = -Bank Z-score (higher = more fragile).',
    '',
    'DATA LIMITATIONS: sovereign CDS spreads, CCyB ratios and WGI were not available; therefore',
    ' the doom-loop test with sovereign CDS (H1 original) and the CCyB interaction (H4 original)',
    ' could not be estimated. Proxies used: lending rate (sovereign funding cost), public debt',
    ' securities/GDP (sovereign exposure). Local projections omit the CCyB interaction.',
    '',
    'HEADLINE FINDINGS (actual estimates, not hypothetical):',
    ' 1. No significant linear effect of GPR on bank fragility, NPL or ROA (Table 3).',
    ' 2. No GPR -> bank fragility Granger causality (Table 4); GPR and lending rates are linked.',
    ' 3. Threshold in model fit at GPR z ~ -0.55 (bootstrap p=0.035) but regime coefficients are',
    '    insignificant: no evidence of self-reinforcing high-GPR amplification (Table 5).',
    ' 4. Capital/liquidity interactions insignificant in levels; sovereign exposure interaction',
    '    weakly positive (p=0.08). Private credit/GDP strongly positively signed throughout.',
    ' 5. Local projections: delayed positive fragility response to GPR shocks, peak ~h=5-6,',
    '    significant at 10%; capital buffers significant at impact horizons h=0-1 (Table 7, Fig 1).',
]})
with pd.ExcelWriter(out_xlsx, engine='openpyxl') as w:
    readme.to_excel(w, sheet_name='README_Findings', index=False)
    for sheet, f in sheets.items():
        pd.read_csv(f'{OUT}/{f}').to_excel(w, sheet_name=sheet, index=False)
    from openpyxl.drawing.image import Image as XLImage
    wb = w.book
    ws = wb.create_sheet('Figure1_IRF')
    img = XLImage(f'{OUT}/fig1_local_projections.png')
    ws.add_image(img, 'A1')
print()
print('Saved', out_xlsx)

summary = """# Estimation Results Summary (actual estimates)

Panel: 44 countries x 80 quarters (2005Q1-2024Q4). All models with country + quarter FE,
clustered (by country) standard errors.

## Hypothesis assessment
- **H1 (doom-loop initiation / Granger):** NOT supported with available proxies. No GPR ->
  fragility or GPR -> NPL Granger causality; no significant baseline GPR coefficient.
  GPR and lending rates are significantly linked (Wald p<0.001, reverse direction).
- **H2 (threshold):** Mixed. A threshold in model fit is detected at GPR z ~ -0.55
  (bootstrap p=0.035; NPL robustness p=0.03), but below/above regime coefficients are
  insignificant and do not differ significantly (p=0.24). No high-GPR self-reinforcing regime.
- **H3 (moderation):** Mostly NOT supported in levels (capital p=0.75, liquidity p=0.58).
  Sovereign exposure interaction weakly positive (p=0.08). In local projections, capital
  significantly reduces the impact response (h=0: p=0.025; h=1: p=0.073).
- **H4 (local projections / macroprudential):** Partially supported. Fragility responds
  positively with a delay (peak h=5-6, p~0.06-0.10; cumulative +0.16 by h=8). CCyB
  interaction not estimable (data unavailable).

## Note
These are actual estimation results on the constructed macro panel; they differ from the
paper's hypothetical expectations. The absence of sovereign CDS and CCyB data limits the
doom-loop and macroprudential tests; results should be interpreted accordingly.
"""
with open(f'{OUT}/results_summary.md', 'w') as f:
    f.write(summary)
print('Saved results_summary.md')
