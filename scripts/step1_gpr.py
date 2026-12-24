import os
os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)
"""Step 1: Extract country-level GPR, convert monthly -> quarterly, standardize."""
import pandas as pd
import numpy as np

df = pd.read_excel('data/gpr_monthly.xls', engine='xlrd')
df['month'] = pd.to_datetime(df['month'])
df = df[(df['month'] >= '2005-01-01') & (df['month'] <= '2024-12-01')].copy()

# Country columns: GPRC_XXX (headline country GPR index)
gpr_cols = [c for c in df.columns if c.startswith('GPRC_')]
countries = {c.replace('GPRC_', ''): c for c in gpr_cols}
print(f'Countries with GPR data: {len(countries)}')
print(sorted(countries.keys()))

# Melt to long format: iso3, month, gpr
rows = []
for iso, col in countries.items():
    sub = df[['month', col]].dropna()
    sub.columns = ['month', 'gpr']
    sub['iso3'] = iso
    rows.append(sub)
long = pd.concat(rows, ignore_index=True)

# Quarterly aggregation (mean of monthly values)
long['quarter'] = long['month'].dt.to_period('Q')
q = long.groupby(['iso3', 'quarter'])['gpr'].mean().reset_index()
q['quarter'] = q['quarter'].astype(str)

# Standardize within country (z-score) -> matches paper's "standardized GPR"
q['gpr_z'] = q.groupby('iso3')['gpr'].transform(lambda x: (x - x.mean()) / x.std(ddof=0))

q = q.sort_values(['iso3', 'quarter'])
q.to_csv('data/gpr_quarterly.csv', index=False)
print()
print('Quarterly GPR panel:', q.shape)
print(q.head(8).to_string())
print()
print('Coverage per country (quarters):')
print(q.groupby('iso3').size().describe())
