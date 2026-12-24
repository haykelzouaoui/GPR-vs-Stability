"""H3: moderating effects (interactions). H4: local projections of fragility response to GPR shocks."""
import os
import sys
sys.path.insert(0, 'estimation')
from utils import load, ols_cluster, OUT, CONTROLS
import numpy as np
import pandas as pd

os.makedirs(OUT, exist_ok=True)
p = load()
p['inflation'] = p['inflation'].clip(p['inflation'].quantile(0.01), p['inflation'].quantile(0.99))
GAMMA = -0.551  # estimated threshold (Table 5)

# interaction columns
p['gpr_x_capital'] = p['gpr_z'] * p['bank_capital_assets']
p['gpr_x_liquidity'] = p['gpr_z'] * p['liquid_to_deposits']
p['gpr_x_sovereignexp'] = p['gpr_z'] * p['public_debt_securities_gdp']

INT_LABELS = {'gpr_z': 'GPR (z-score)', 'gpr_x_capital': 'GPR x Capital/assets',
              'gpr_x_liquidity': 'GPR x Liquid assets/deposits',
              'gpr_x_sovereignexp': 'GPR x Public debt sec./GDP'}

rows = []
def run_mod(df, label, regs):
    r = ols_cluster(df, 'fragility_z', regs)
    if r is None:
        return
    for name in regs:
        if name in r['params'].index:
            rows.append({'model': label, 'term': INT_LABELS.get(name, name),
                         'coef': round(r['params'][name], 4), 'se': round(r['bse'][name], 4),
                         'p': round(r['pvalues'][name], 4), 'n': r['n'],
                         'countries': r['countries'], 'r2': round(r['r2'], 3)})

run_mod(p, 'M1: GPR + capital & liquidity interactions',
        ['gpr_z', 'gpr_x_capital', 'gpr_x_liquidity'] + CONTROLS)
run_mod(p, 'M2: + sovereign exposure interaction',
        ['gpr_z', 'gpr_x_capital', 'gpr_x_liquidity', 'gpr_x_sovereignexp'] + CONTROLS)
run_mod(p[p['gpr_z'] <= GAMMA], 'M3a: below threshold (gpr_z <= -0.55)',
        ['gpr_z', 'gpr_x_capital', 'gpr_x_liquidity'] + CONTROLS)
run_mod(p[p['gpr_z'] > GAMMA], 'M3b: above threshold (gpr_z > -0.55)',
        ['gpr_z', 'gpr_x_capital', 'gpr_x_liquidity'] + CONTROLS)
t6 = pd.DataFrame(rows)
t6.to_csv(f'{OUT}/table6_moderation.csv', index=False)
print('TABLE 6 — Moderating effects (dep var: inverse Z-score; country + quarter FE, clustered SE)')
print(t6.to_string(index=False))

# ---------------- H4: Local projections ----------------
full = pd.period_range('2005Q1', '2024Q4', freq='Q')
frames = []
for iso, g in p.groupby('iso3'):
    g = g.copy()
    g['qper'] = pd.PeriodIndex(g['quarter'], freq='Q')
    g = g.set_index('qper').sort_index().reindex(full)
    g['iso3'] = iso
    g['quarter'] = g.index.astype(str)
    g['gpr_shock'] = g['gpr_z'].diff()
    g['lag_frag'] = g['fragility_z'].shift(1)
    for h in range(0, 9):
        g[f'dep_h{h}'] = g['fragility_z'].shift(-h) - g['lag_frag']
    g['gpr_shock_x_capital'] = g['gpr_shock'] * g['bank_capital_assets']
    g['gpr_shock_x_crisis'] = g['gpr_shock'] * g['crisis_vix']
    frames.append(g.reset_index(drop=True))
lp = pd.concat(frames, ignore_index=True)

lp_rows = []
for h in range(0, 9):
    dep = f'dep_h{h}'
    # baseline LP
    r = ols_cluster(lp, dep, ['gpr_shock'] + CONTROLS)
    # LP with capital moderation
    r2 = ols_cluster(lp, dep, ['gpr_shock', 'gpr_shock_x_capital'] + CONTROLS)
    # LP with crisis-regime interaction
    r3 = ols_cluster(lp, dep, ['gpr_shock', 'gpr_shock_x_crisis'] + CONTROLS)
    lp_rows.append({
        'horizon': h,
        'beta': round(r['params']['gpr_shock'], 4) if r else np.nan,
        'se': round(r['bse']['gpr_shock'], 4) if r else np.nan,
        'p': round(r['pvalues']['gpr_shock'], 4) if r else np.nan,
        'delta_capital': round(r2['params']['gpr_shock_x_capital'], 5) if r2 else np.nan,
        'p_capital': round(r2['pvalues']['gpr_shock_x_capital'], 4) if r2 else np.nan,
        'delta_crisis': round(r3['params']['gpr_shock_x_crisis'], 4) if r3 else np.nan,
        'p_crisis': round(r3['pvalues']['gpr_shock_x_crisis'], 4) if r3 else np.nan,
        'n': r['n'] if r else np.nan, 'countries': r['countries'] if r else np.nan,
    })
t7 = pd.DataFrame(lp_rows)
t7['cum_beta'] = t7['beta'].cumsum().round(4)
t7.to_csv(f'{OUT}/table7_local_projections.csv', index=False)
print()
print('TABLE 7 — Local projections: response of inverse Z-score to 1 std-dev GPR shock')
print(t7.to_string(index=False))

# IRF plot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(t7['horizon'], t7['beta'], 'o-', color='navy', label='GPR shock effect')
ax.fill_between(t7['horizon'], t7['beta'] - 1.96 * t7['se'], t7['beta'] + 1.96 * t7['se'],
                alpha=0.2, color='navy')
ax.axhline(0, color='gray', lw=0.8)
ax.set_title('Response of bank fragility to GPR shock')
ax.set_xlabel('Quarters ahead (h)'); ax.set_ylabel('Inverse Z-score response')
ax.legend()
ax = axes[1]
ax.plot(t7['horizon'], t7['cum_beta'], 's-', color='darkred', label='Cumulative response')
ax.axhline(0, color='gray', lw=0.8)
ax.set_title('Cumulative response')
ax.set_xlabel('Quarters ahead (h)'); ax.set_ylabel('Cumulative inverse Z-score')
ax.legend()
fig.tight_layout()
fig.savefig(f'{OUT}/fig1_local_projections.png', dpi=150)
print()
print('Saved fig1_local_projections.png')
