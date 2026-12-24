"""Step 3: Merge GPR (quarterly) + World Bank (annual -> quarterly interpolation) + VIX (quarterly).
Output: final balanced panel iso3 x quarter, 2005Q1-2024Q4."""
import numpy as np
import pandas as pd

COUNTRY_NAMES = {
    'ARG':'Argentina','AUS':'Australia','BEL':'Belgium','BRA':'Brazil','CAN':'Canada','CHE':'Switzerland',
    'CHL':'Chile','CHN':'China','COL':'Colombia','DEU':'Germany','DNK':'Denmark','EGY':'Egypt','ESP':'Spain',
    'FIN':'Finland','FRA':'France','GBR':'United Kingdom','HKG':'Hong Kong SAR','HUN':'Hungary',
    'IDN':'Indonesia','IND':'India','ISR':'Israel','ITA':'Italy','JPN':'Japan','KOR':'Korea','MEX':'Mexico',
    'MYS':'Malaysia','NLD':'Netherlands','NOR':'Norway','PER':'Peru','PHL':'Philippines','POL':'Poland',
    'PRT':'Portugal','RUS':'Russia','SAU':'Saudi Arabia','SWE':'Sweden','THA':'Thailand','TUN':'Tunisia',
    'TUR':'Turkiye','TWN':'Taiwan','UKR':'Ukraine','USA':'United States','VEN':'Venezuela','VNM':'Vietnam',
    'ZAF':'South Africa'}

WB_VARS = ['bank_zscore','npl_ratio','bank_capital_assets','roa_after_tax','liquid_to_deposits',
           'gdp_growth','inflation','lending_rate','private_credit_gdp','public_debt_securities_gdp']

# ---- base panel: GPR quarterly (44 countries x 80 quarters) ----
gpr = pd.read_csv('data/gpr_quarterly.csv')
base = gpr.copy()
base['country'] = base['iso3'].map(COUNTRY_NAMES)

# quarter -> fractional time (mid-quarter): year + (q-0.5)/4
base['year'] = base['quarter'].str[:4].astype(int)
base['q'] = base['quarter'].str[-1].astype(int)
base['t'] = base['year'] + (base['q'] - 0.5) / 4.0

# ---- VIX daily -> quarterly mean (global) ----
vix = pd.read_csv('data/vix.csv', parse_dates=['observation_date'])
vix.columns = ['date', 'vix']
vix = vix.dropna()
vix['quarter'] = vix['date'].dt.to_period('Q').astype(str)
vix_q = vix.groupby('quarter')['vix'].mean().reset_index()
vix_q['vix_q'] = vix_q['vix']
vix_q = vix_q[['quarter', 'vix_q']]
base = base.merge(vix_q, on='quarter', how='left')
base['crisis_vix'] = (base['vix_q'] > 30).astype(int)   # global risk regime dummy

# ---- World Bank annual -> quarterly linear interpolation (within observed range only) ----
wb = pd.read_csv('data/wb_annual.csv')
wb = wb[wb['year'].between(2004, 2024)]

interp_frames = []
for iso, grp in wb.groupby('iso3'):
    grp = grp.sort_values('year')
    out = pd.DataFrame({'iso3': iso, 'year': grp['year'].unique()})
    # build full quarterly grid for this country over 2005-2024
    years = np.arange(2005, 2025)
    qs = np.repeat(years, 4)
    qnums = np.tile([1, 2, 3, 4], len(years))
    grid = pd.DataFrame({'iso3': iso, 'year': qs, 'q': qnums})
    grid['t'] = grid['year'] + (grid['q'] - 0.5) / 4.0
    for v in WB_VARS:
        if v not in grp.columns:
            grid[v] = np.nan
            continue
        d = grp[['year', v]].dropna()
        if len(d) < 2:
            grid[v] = np.nan
            continue
        # annual observation located at mid-year t = year + 0.5
        xt = d['year'].values + 0.5
        yt = d[v].values.astype(float)
        vals = np.interp(grid['t'].values, xt, yt, left=np.nan, right=np.nan)
        grid[v] = vals
    interp_frames.append(grid)

qi = pd.concat(interp_frames, ignore_index=True)
qi['quarter'] = qi['year'].astype(str) + 'Q' + qi['q'].astype(str)

panel = base.merge(qi[['iso3', 'quarter'] + WB_VARS], on=['iso3', 'quarter'], how='left')

# ---- derived variables (as defined in the paper) ----
panel['fragility_z'] = -panel['bank_zscore']        # inverse Z-score: higher = more fragile
panel['gpr_shock'] = panel.groupby('iso3')['gpr_z'].diff()  # quarterly GPR shock

panel = panel.sort_values(['iso3', 'quarter']).reset_index(drop=True)
cols = ['iso3', 'country', 'quarter', 'gpr', 'gpr_z', 'gpr_shock', 'vix_q', 'crisis_vix',
        'fragility_z', 'bank_zscore', 'npl_ratio', 'bank_capital_assets', 'roa_after_tax',
        'liquid_to_deposits', 'gdp_growth', 'inflation', 'lending_rate', 'private_credit_gdp',
        'public_debt_securities_gdp']
panel = panel[cols]

import os
os.makedirs('output', exist_ok=True)
panel.to_csv('output/panel_quarterly.csv', index=False)

print('FINAL PANEL:', panel.shape)
print('Countries:', panel['iso3'].nunique(), '| Quarters:', panel['quarter'].nunique(),
      '| Period:', panel['quarter'].min(), '->', panel['quarter'].max())
print()
print('Non-null observations per variable:')
for c in cols[3:]:
    nn = panel[c].notna().sum()
    nc = panel.loc[panel[c].notna(), 'iso3'].nunique()
    print(f'  {c:28s}: {nn:5d} / {len(panel)}  ({nc:2d} countries)')
print()
print(panel.head(6).to_string())
