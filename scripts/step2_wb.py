import os
os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)
"""Step 2: Fetch World Bank indicators for the 44 GPR countries (annual), concurrent."""
import json
import time
import urllib.request
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

ISOS = ['ARG','AUS','BEL','BRA','CAN','CHE','CHL','CHN','COL','DEU','DNK','EGY','ESP','FIN','FRA',
        'GBR','HKG','HUN','IDN','IND','ISR','ITA','JPN','KOR','MEX','MYS','NLD','NOR','PER','PHL',
        'POL','PRT','RUS','SAU','SWE','THA','TUN','TUR','TWN','UKR','USA','VEN','VNM','ZAF']

INDICATORS = {
    # Fragility / bank soundness (IMF FSI via WDI + GFDD)
    'GFDD.SI.01': 'bank_zscore',                # Bank Z-score
    'FB.AST.NPER.ZS': 'npl_ratio',              # Bank NPL to total gross loans (%)
    'FB.BNK.CAPA.ZS': 'bank_capital_assets',    # Bank capital to assets ratio (%)
    'GFDD.EI.05': 'roa_after_tax',              # Bank ROA after tax (%)
    'GFDD.SI.06': 'liquid_to_deposits',         # Liquid assets to deposits & ST funding (%)
    # Macro controls
    'NY.GDP.MKTP.KD.ZG': 'gdp_growth',          # GDP growth (annual %)
    'FP.CPI.TOTL.ZG': 'inflation',              # CPI inflation (annual %)
    'FR.INR.LEND': 'lending_rate',              # Lending interest rate (%)
    'GFDD.DI.01': 'private_credit_gdp',         # Private credit by deposit money banks to GDP (%)
    # Institutional quality (WGI)
    'RL.EST': 'rule_of_law',                    # Rule of Law estimate
    'CC.EST': 'control_corruption',             # Control of Corruption estimate
    # Sovereign exposure proxy
    'GFDD.DM.04': 'public_debt_securities_gdp', # Outstanding domestic public debt securities to GDP (%)
}

ctys = ';'.join(ISOS)
BASE = 'https://api.worldbank.org/v2/country/{ctys}/indicator/{ind}?format=json&date=2004:2024&per_page=2000'


def fetch(item):
    ind, name = item
    url = BASE.format(ctys=ctys, ind=ind)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                data = json.loads(r.read().decode())
            if len(data) < 2 or data[1] is None:
                return name, pd.DataFrame()
            rows = [{'iso3': d['countryiso3code'], 'year': int(d['date']), name: d['value']}
                    for d in data[1]]
            return name, pd.DataFrame(rows)
        except Exception as e:
            print(f'  retry {attempt+1} {ind}: {type(e).__name__}')
            time.sleep(3)
    print(f'{ind} ({name}): FAILED')
    return name, pd.DataFrame()


with ThreadPoolExecutor(max_workers=4) as ex:
    results = dict(ex.map(fetch, INDICATORS.items()))

frames = [df for df in results.values() if not df.empty]
out = frames[0]
for f in frames[1:]:
    out = out.merge(f, on=['iso3', 'year'], how='outer')
out = out.sort_values(['iso3', 'year'])
out.to_csv('data/wb_annual.csv', index=False)

print()
print('Saved wb_annual.csv:', out.shape, '| countries:', out['iso3'].nunique())
print()
for name in INDICATORS.values():
    if name in out.columns:
        nn = out[name].notna().sum()
        ncountries = out.loc[out[name].notna(), 'iso3'].nunique()
        print(f'  {name:26s}: {nn:5d} obs | {ncountries:2d} countries')
    else:
        print(f'  {name:26s}: NOT FETCHED')
