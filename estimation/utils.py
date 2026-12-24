"""Shared helpers for panel estimations."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

PANEL_PATH = 'output/panel_quarterly.csv'
OUT = 'results'

ADVANCED = ['AUS','BEL','CAN','CHE','DEU','DNK','ESP','FIN','FRA','GBR','HKG','ISR','ITA','JPN',
            'KOR','NLD','NOR','PRT','SWE','USA','TWN']

CONTROLS = ['gdp_growth', 'inflation', 'private_credit_gdp']


def load():
    p = pd.read_csv(PANEL_PATH)
    p['quarter'] = p['quarter'].astype(str)
    p['adv'] = p['iso3'].isin(ADVANCED).astype(int)
    return p


def design(df, regressors, fe_country=True, fe_quarter=True):
    """Build design matrix with FE dummies; returns X (DataFrame) and y-ready frame."""
    X = df[regressors].copy()
    if fe_country:
        c = pd.get_dummies(df['iso3'], prefix='c', drop_first=True, dtype=float)
        X = pd.concat([X, c], axis=1)
    if fe_quarter:
        q = pd.get_dummies(df['quarter'], prefix='q', drop_first=True, dtype=float)
        X = pd.concat([X, q], axis=1)
    X = sm.add_constant(X, has_constant='add')
    return X.astype(float)


def ols_cluster(df, dep, regressors, fe_country=True, fe_quarter=True):
    """OLS with country-clustered (CR1) standard errors. Returns results dict."""
    d = df[[dep, 'iso3', 'quarter'] + regressors].dropna()
    if len(d) == 0:
        return None
    X = design(d, regressors, fe_country, fe_quarter)
    y = d[dep].astype(float)
    m = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': d['iso3'], 'use_correction': True})
    res = {
        'n': int(m.nobs), 'countries': int(d['iso3'].nunique()), 'r2': float(m.rsquared),
        'params': m.params, 'bse': m.bse, 'pvalues': m.pvalues, 'model': m, 'data': d,
    }
    return res


def coef_table(res, labels=None, stars=True):
    """DataFrame of coefficient, SE, p for named regressors."""
    rows = []
    for name in res['params'].index:
        if labels and name not in labels:
            continue
        b, se, pv = res['params'][name], res['bse'][name], res['pvalues'][name]
        if stars:
            st = '***' if pv < 0.01 else '**' if pv < 0.05 else '*' if pv < 0.1 else ''
        else:
            st = ''
        rows.append({'variable': name, 'coef': round(b, 4), 'se': round(se, 4),
                     'p': round(pv, 4), 'signif': st})
    return pd.DataFrame(rows)


def sig_stars(pv):
    return '***' if pv < 0.01 else '**' if pv < 0.05 else '*' if pv < 0.1 else ''
