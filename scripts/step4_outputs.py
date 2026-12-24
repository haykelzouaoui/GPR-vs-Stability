"""Step 4: Write final Excel workbook (panel + raw sources + data dictionary + coverage) and README."""
import pandas as pd
import numpy as np

panel = pd.read_csv('output/panel_quarterly.csv')
wb = pd.read_csv('data/wb_annual.csv')
gpr_q = pd.read_csv('data/gpr_quarterly.csv')

vix = pd.read_csv('data/vix.csv', parse_dates=['observation_date'])
vix.columns = ['date', 'vix_daily']
vix = vix.dropna()
vix['quarter'] = vix['date'].dt.to_period('Q').astype(str)
vix_q = vix.groupby('quarter').agg(vix_quarterly_mean=('vix_daily', 'mean'),
                                   vix_quarterly_max=('vix_daily', 'max')).reset_index()

DICT = [
    ('iso3', 'Country ISO3 code', 'Caldara-Iacoviello GPR country list', 'n/a'),
    ('country', 'Country name', 'World Bank', 'n/a'),
    ('quarter', 'Calendar quarter (e.g. 2005Q1)', 'Constructed', 'n/a'),
    ('gpr', 'Geopolitical Risk index, country level (monthly avg. to quarterly)', 'Caldara & Iacoviello (2022), data_gpr_export.xls, series GPRC_*', 'Index points'),
    ('gpr_z', 'GPR index standardized within country (z-score, full sample)', 'Constructed from gpr', 'z-score'),
    ('gpr_shock', 'Quarterly change in gpr_z (first difference)', 'Constructed', 'z-score change'),
    ('vix_q', 'VIX (CBOE Volatility Index) quarterly mean of daily closes', 'FRED series VIXCLS', 'Index points'),
    ('crisis_vix', 'Global risk regime dummy = 1 if vix_q > 30', 'Constructed', '0/1'),
    ('fragility_z', 'Inverse Bank Z-score = -bank_zscore; higher = more fragile', 'Constructed from GFDD.SI.01', 'index'),
    ('bank_zscore', 'Bank Z-score (buffer of bank solvency)', 'World Bank GFDD.SI.01 (IMF FSI source)', 'index'),
    ('npl_ratio', 'Bank non-performing loans to total gross loans', 'World Bank FB.AST.NPER.ZS (IMF FSI)', '%'),
    ('bank_capital_assets', 'Bank capital to assets ratio', 'World Bank FB.BNK.CAPA.ZS', '%'),
    ('roa_after_tax', 'Bank return on assets, after tax', 'World Bank GFDD.EI.05', '%'),
    ('liquid_to_deposits', 'Liquid assets to deposits and short-term funding', 'World Bank GFDD.SI.06', '%'),
    ('gdp_growth', 'Real GDP growth (annual %)', 'World Bank NY.GDP.MKTP.KD.ZG', '%'),
    ('inflation', 'CPI inflation (annual %)', 'World Bank FP.CPI.TOTL.ZG', '%'),
    ('lending_rate', 'Lending interest rate (%) - policy-rate proxy', 'World Bank FR.INR.LEND', '%'),
    ('private_credit_gdp', 'Private credit by deposit money banks to GDP', 'World Bank GFDD.DI.01', '% of GDP'),
    ('public_debt_securities_gdp', 'Outstanding domestic public debt securities to GDP - sovereign exposure proxy', 'World Bank GFDD.DM.04', '% of GDP'),
]
dd = pd.DataFrame(DICT, columns=['variable', 'description', 'source', 'unit'])

notes = pd.DataFrame({'note': [
    'PANEL: 44 countries x 80 quarters (2005Q1-2024Q4) = 3,520 rows, balanced on GPR/VIX.',
    'GPR: country-level Caldara-Iacoviello index (GPRC_* series), monthly averaged to quarterly, also standardized within country.',
    'World Bank indicators are ANNUAL. They were located at mid-year and linearly interpolated to quarterly frequency',
    '  within each country\'s observed range only (no extrapolation beyond first/last observed year).',
    'VIX: daily FRED closes averaged to quarterly; identical across countries (global variable).',
    'NOT RETRIEVED (free bulk access unavailable from this environment) - add before estimation:',
    '  1. Sovereign CDS spreads (preferred sovereign-risk measure for the doom-loop proxy) - World Bank Global CDS / national sources.',
    '  2. CCyB ratios and large-exposure-limit dummies - BIS Macroprudential Policy Database (data.bis.org dashboard download).',
    '  3. WGI institutional quality (RL.EST, CC.EST) - archived from WDI API; download from Worldwide Governance Indicators site.',
    '  4. Central bank policy rates - IMF IFS (API unavailable); lending_rate included as partial proxy.',
    'INTERPOLATION CAVEAT: quarterly values of annual variables are constructed, not reported. Use annual frequency',
    '  for robustness checks on bank soundness variables.',
]})

cov_rows = []
for c in panel.columns[3:]:
    cov_rows.append({'variable': c, 'non_null': int(panel[c].notna().sum()),
                     'total': len(panel), 'pct': round(100 * panel[c].notna().mean(), 1),
                     'countries': int(panel.loc[panel[c].notna(), 'iso3'].nunique())})
cov = pd.DataFrame(cov_rows)

out = 'output/GPR_BankFragility_Panel_2005-2024.xlsx'
with pd.ExcelWriter(out, engine='openpyxl') as w:
    panel.to_excel(w, sheet_name='Panel_Quarterly', index=False)
    dd.to_excel(w, sheet_name='Data_Dictionary', index=False)
    cov.to_excel(w, sheet_name='Coverage', index=False)
    notes.to_excel(w, sheet_name='README_Notes', index=False)
    wb.to_excel(w, sheet_name='WB_Annual_Raw', index=False)
    gpr_q.to_excel(w, sheet_name='GPR_Quarterly', index=False)
    vix_q.to_excel(w, sheet_name='VIX_Quarterly', index=False)

print('Written:', out)
print()
print(cov.to_string(index=False))
