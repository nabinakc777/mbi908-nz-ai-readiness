# Predicting Government AI Readiness

**A Machine Learning Approach to Benchmarking New Zealand Against Peer Nations Using the Oxford Insights GARI 2025**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)

**Student:** Nabina KC | 270763003
**Programme:** Master of Business Informatics (Level 9), Yoobee Colleges Christchurch
**Supervisor:** Dr. Patricio Galdames
**Capstone:** MBI908, Assessment 3

## Project Summary

New Zealand ranks 37th of 195 countries on the Oxford Insights Government AI
Readiness Index 2025 (score 62.70) — but scores 92.0 on Policy Capacity, one
of the strongest scores in its own peer group, while scoring only 64.3 on
Public Sector Adoption. This project investigates that strategy-to-execution
paradox using two machine learning analyses:

- **Analysis 1 (internal):** PCA + K-Means clustering across 69 GARI
  indicators — confirms NZ empirically clusters with its six assumed SAEI
  peer nations (Denmark, Finland, Ireland, Israel, Singapore, Switzerland).
- **Analysis 2 (external):** Linear Regression + Random Forest across 19
  structural variables (LR R² = 0.889, RF R² = 0.848) — identifies KOF
  Globalisation as the strongest predictor (MDI = 0.443) and finds NZ
  underperforms its structural prediction by −6.72 points.

**Headline finding:** NZ's largest gap versus its SAEI peer average is
**E-Government Service Delivery, at −39.30 points** — the single largest gap
in the dataset, and the project's primary strategic recommendation.

## Repository Contents

```
├── data/               Raw and cleaned source data
├── code/               Python pipeline (5 scripts, run in order)
├── outputs/            Analysis results, figures, and Power BI-ready CSVs
├── requirements.txt    Python dependencies
└── LICENSE             MIT Licence
```

The interactive Power BI dashboard (4 pages: Global Scorecard, Cluster
Analysis, Regression Insights, NZ Benchmarking) is built from the CSVs in
`outputs/powerbi_ready_data/`; the `.pbix` file itself is available on
request as it exceeds convenient repository size for a bundled binary.

## Quick Start

```bash
git clone https://github.com/<your-username>/mbi908-nz-ai-readiness.git
cd mbi908-nz-ai-readiness
pip install -r requirements.txt
python code/01_data_loading.py
python code/02_analysis1_clustering.py
python code/03_merge_external_data.py
python code/04_analysis2_regression.py
python code/05_nz_benchmarking.py
```

## Licence

This project is licensed under the MIT Licence — see [LICENSE](LICENSE) for
details. Underlying third-party datasets (GARI 2025, WDI, WGI, KOF, UN WPP)
retain their own original licences, noted below.

---

## What This Package Contains

This package contains the complete data and code used to produce the findings
reported in Assessment 3, Section 4 (Findings and Analysis). It is organised
into four folders so that raw inputs, cleaned data, processing code, and
results are kept clearly separate.

```
MBI908_Capstone_Data_and_Code/
├── README.md                          <- this file
├── data/
│   ├── raw/                           <- original, untouched source files
│   └── cleaned/                       <- after cleaning and integration
├── code/                              <- Python scripts, run in numbered order
└── outputs/                           <- results: CSVs, figures, Power BI-ready data
```

---

## data/raw/ — Original Source Files (Before Cleaning)

| File | Source | Notes |
|---|---|---|
| `2025_IL_Government_AI_Readiness_Index.xlsx` | Oxford Insights (obtained via academic data request, April 2026) | Original 3-sheet workbook: Global Rankings, Dimensions-Pillars, Indicator Level |
| `wdi_raw.csv` | World Bank World Development Indicators | Direct export from databank.worldbank.org, 2022-2023, 11 indicators |
| `wgi_raw.csv` | World Bank Worldwide Governance Indicators | Direct export, 2022-2023, 6 indicators |
| `KOFGI_2025_public.xlsx` | KOF Swiss Economic Institute | Full historical time series, 1970-2023, all countries |

**Note:** The UN World Population Prospects raw source file
(`WPP2024_GEN_F01_DEMOGRAPHIC_INDICATORS_FULL.xlsx`, ~143MB) is not included
in this package due to file size. It is publicly downloadable from
population.un.org/wpp/Download/Standard/MostUsed/ (select "Compact: estimates
and medium projections"). The cleaned, extracted output of this file (median
age, 2022-2023 only) is provided in `data/cleaned/`.

**Note on the Worldwide Bureaucracy Indicators (WWBI):** The public sector
wage bill variable specified in the original methodology could not be
retrieved due to a persistent World Bank server error encountered across
repeated attempts during the data collection period (April-May 2026). This
is documented as a data availability limitation in Assessment 3, Task 1,
Section 3.2 and Task 2, Section 4.2. The external regression (Analysis 2)
therefore uses 19 of Wang et al. (2024)'s 22 original variables.

---

## data/cleaned/ — After Cleaning and Integration

| File | Description | Produced By |
|---|---|---|
| `gari_2025_integrated.csv` | All 195 countries, 63 raw GARI indicators, merged from the 3-sheet workbook into one flat table | `code/01_data_loading.py` |
| `indicator_metadata.csv` | Pillar, dimension, and indicator name labels for each of the 63 indicator columns | `code/01_data_loading.py` |
| `kof_globalisation_2022_2023.csv` | KOF Globalisation Index filtered to 2022-2023, all 207 countries | `code/03_merge_external_data.py` |
| `kof_2022.csv`, `kof_2023.csv` | KOF Index split into single-year files | `code/03_merge_external_data.py` |
| `un_median_age_2022_2023.csv` | Median age extracted from the UN raw file, 2022-2023, 237 countries | Extracted directly from the UN Excel "Estimates" sheet using openpyxl in read-only streaming mode (the full file is too large to load with pandas directly) |
| `master_dataset_analysis2.csv` | Final merged dataset: GARI score + 19 external variables (WDI + WGI + KOF + UN), 195 countries, country names standardised across all four sources | `code/03_merge_external_data.py` |

**Cleaning steps applied:**
- Country names standardised across GARI, World Bank, KOF, and UN naming
  conventions (e.g. "Korea, Rep." mapped to "Republic of Korea", "Turkey"
  mapped to "Turkiye")
- Two-year lag applied: 2023 value used as primary, falling back to 2022
  where 2023 is missing, following Wang et al. (2024)'s methodology
- Four right-skewed variables log-transformed (GDP per capita, labour force,
  land area, population)
- Missing values imputed using column median, applied only to countries
  retaining less than 30% missing data across the external variable set
  (179 of 195 countries met this threshold and were used in Analysis 2)

---

## code/ — Python Scripts (Run in This Order)

| # | Script | What It Does | Input | Output |
|---|---|---|---|---|
| 1 | `01_data_loading.py` | Loads and parses the 3-sheet GARI workbook; merges into one integrated table; reports missing values | `data/raw/2025_IL_...xlsx` | `data/cleaned/gari_2025_integrated.csv`, `indicator_metadata.csv` |
| 2 | `02_analysis1_clustering.py` | Analysis 1: min-max scaling, PCA (70% variance threshold), K-Means clustering with Elbow/Silhouette optimal-k selection | `gari_2025_integrated.csv` | `outputs/analysis1_clusters.csv`, scree plot, elbow/silhouette plot |
| 3 | `03_merge_external_data.py` | Loads WDI, WGI, KOF, UN sources; standardises country names; builds the master dataset for Analysis 2 | `data/raw/*.csv`, `kof_globalisation_2022_2023.csv`, `un_median_age_2022_2023.csv` | `data/cleaned/master_dataset_analysis2.csv` |
| 4 | `04_analysis2_regression.py` | Analysis 2: VIF diagnostics, Linear Regression (statsmodels OLS), Random Forest (grid search + 10-fold CV), LR vs RF comparison | `master_dataset_analysis2.csv` | `outputs/analysis2_lr_coefficients.csv`, `analysis2_rf_importance.csv`, `analysis2_lr_vs_rf_comparison.csv` |
| 5 | `05_nz_benchmarking.py` | Integrates Analysis 1 + Analysis 2: pillar-level, dimension-level, and predictor-level benchmarking of NZ against SAEI peers; income-quartile bias audit | GARI dimensions sheet, `master_dataset_analysis2.csv`, Analysis 2 outputs | `outputs/stage3_*.csv`, pillar/dimension gap figures |

### How to Re-Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib statsmodels openpyxl --break-system-packages

# Run scripts in order from the project root (paths are relative to data/ and outputs/ folders)
python code/01_data_loading.py
python code/02_analysis1_clustering.py
python code/03_merge_external_data.py
python code/04_analysis2_regression.py
python code/05_nz_benchmarking.py
```

Each script prints its key results to the console and saves CSV/PNG outputs
to the `outputs/` folder, so progress can be verified at every stage without
needing to open the files individually.

---

## outputs/ — Results

| File | Contents |
|---|---|
| `analysis1_clusters.csv` | K-Means cluster assignment (0 or 1) for all 195 countries |
| `analysis2_lr_coefficients.csv` | Linear Regression standardised coefficients, p-values, significance flags for all 19 external variables |
| `analysis2_rf_importance.csv` | Random Forest MDI feature importance for all 19 external variables |
| `analysis2_lr_vs_rf_comparison.csv` | Side-by-side ranking comparison between the two models |
| `stage3_pillar_benchmark.csv` | NZ vs SAEI peer average/best, all 6 GARI pillars |
| `stage3_dimension_benchmark.csv` | NZ vs SAEI peer average/best, all 14 GARI dimensions |
| `stage3_predictor_benchmark.csv` | NZ vs SAEI peer average, top 5 Random Forest predictors |
| `stage3_bias_audit.csv` | Random Forest R² by World Bank income quartile (fairness check) |
| `figures/` | All PNG charts referenced in Assessment 3, Task 1, Section 4 |
| `powerbi_ready_data/` | The 10 CSV files prepared specifically for Power BI Desktop import (see separate Power BI Build Guide document) |

---

## Key Reproducibility Notes

- All scripts use `random_state=42` (or equivalent fixed seeds) wherever
  randomness is involved (K-Means initialisation, train/test split, Random
  Forest), so re-running the code produces identical results.
- The GARI 2025 dataset is licensed under Creative Commons
  Attribution-ShareAlike 4.0 International. Full attribution: Oxford
  Insights. (2025). *Government AI Readiness Index 2025.*
  https://oxfordinsights.com/ai-readiness/government-ai-readiness-index/
- World Bank WDI and WGI data is licensed under Creative Commons
  Attribution 4.0.
- KOF Globalisation Index and UN World Population Prospects data are
  available for free academic use under their respective open access
  policies.

---

## Known Limitations (See Assessment 3 for Full Discussion)

1. **WWBI variable excluded** — public sector wage bill could not be
   retrieved due to a World Bank server error (see `data/raw/` notes above).
2. **GARI framework measures no Treaty compliance or Maori data sovereignty
   indicators** — discussed at length in Assessment 3, Task 1 Section 6.2
   and Task 2 Sections 3 and 6.
3. **Cross-sectional design** — both analyses identify association, not
   causation, consistent with the ethical framework in Assessment 2 and
   Assessment 3, Task 2, Section 1.2.3.

---

*This package accompanies the MBI908 Capstone final report (Assessment 3)
and is intended to allow full reproduction of the reported findings.*
