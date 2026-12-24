# Estimation Results Summary (actual estimates)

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
