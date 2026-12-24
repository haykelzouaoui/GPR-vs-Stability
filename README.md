# GPR-vs-Stability

Panel dataset and reproducible build scripts for the research paper:

> **Geopolitical Risk and the Sovereign–Bank Doom Loop: Threshold Effects and the Moderating Role of Macroprudential Policy**

## Contents

- `scripts/` — build pipeline (Python 3 + pandas), run from the repository root:
  - `step1_gpr.py` — extract country-level GPR index (Caldara–Iacoviello), monthly → quarterly, standardize within country
  - `step2_wb.py` — fetch World Bank indicators (IMF FSI/GFDD bank soundness, macro controls) for the 44 sample countries
  - `step3_merge.py` — merge sources into the quarterly panel and derive variables
  - `step4_outputs.py` — write the Excel workbook (panel, data dictionary, coverage report, notes)
- `output/` — final panel dataset (delivered via pull request):
  - `panel_quarterly.csv` — analysis-ready panel, 3,520 rows × 19 variables
  - `GPR_BankFragility_Panel_2005-2024.xlsx` — workbook with data dictionary and coverage report

## Panel overview

- **Coverage:** 44 countries × 80 quarters (2005Q1–2024Q4), balanced on GPR and VIX
- **Sources (all freely accessible):**
  - Geopolitical risk: Caldara & Iacoviello (2022) GPR index, country series `GPRC_*` — https://www.matteoiacoviello.com/gpr.htm
  - Bank soundness & macro: World Bank WDI/GFDD (IMF FSI-sourced series) — https://data.worldbank.org
  - Global risk regime: VIX (FRED series `VIXCLS`) — https://fred.stlouisfed.org

## Reproduction

```bash
pip install pandas numpy xlrd openpyxl requests
mkdir -p data output
# 1. Download the GPR source file into data/gpr_monthly.xls:
#    https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls
python scripts/step1_gpr.py   # GPR quarterly panel
python scripts/step2_wb.py    # World Bank annual indicators
# 2. Download VIX daily closes into data/vix.csv:
#    https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=2005-01-01&coed=2024-12-31
python scripts/step3_merge.py # merged quarterly panel
python scripts/step4_outputs.py # Excel workbook + data dictionary
```

## Construction notes

- World Bank indicators are annual; they are located at mid-year and **linearly interpolated to quarterly** within each country's observed range only (no extrapolation).
- Derived variables: `fragility_z = -bank_zscore` (higher = more fragile), `gpr_shock` (quarterly first difference of GPR z-score), `crisis_vix` (1 if quarterly VIX mean > 30).

## Known data gaps (to be added before estimation)

1. Sovereign CDS spreads (preferred doom-loop variable) — World Bank Global CDS / national sources
2. CCyB ratios and large-exposure-limit dummies — BIS Macroprudential Policy Database
3. WGI institutional quality (`RL.EST`, `CC.EST`) — archived from the WDI API
4. Central bank policy rates — IMF IFS (`lending_rate` included as partial proxy)
