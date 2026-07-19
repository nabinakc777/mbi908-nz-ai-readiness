"""
MBI908 Capstone — Stage 1: Data Loading and Cleaning
Predicting Government AI Readiness — NZ Benchmarking Study
Student: Nabina KC | 270763003

This script loads the Oxford Insights GARI 2025 dataset and prepares it
for Analysis 1 (K-Means clustering) and Analysis 2 (LR + RF regression).
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

GARI_PATH = 'data/2025_IL_Government_AI_Readiness_Index.xlsx'

# SAEI peer nations (official framework, per supervisor feedback)
SAEI_NATIONS = ['Denmark', 'Finland', 'Ireland', 'Israel', 'Singapore', 'Switzerland']
NZ = 'New Zealand'


def load_global_rankings():
    """Load Sheet 1: Global Rankings — overall GARI score and rank."""
    xl = pd.ExcelFile(GARI_PATH)
    df = xl.parse('Global Rankings', header=1)
    df = df[['Ranking', 'Country', 'Total Score']].dropna(subset=['Country'])
    df.columns = ['rank', 'country', 'gari_score']
    df['country'] = df['country'].str.strip()
    return df.reset_index(drop=True)


def load_dimensions_pillars():
    """Load Sheet 2: Dimensions-Pillars — 6 pillar + 14 dimension scores."""
    xl = pd.ExcelFile(GARI_PATH)
    df = xl.parse('Dimensions-Pillars', header=1)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df = df.dropna(subset=['Country'])
    df['Country'] = df['Country'].str.strip()
    df.columns = [c.strip().lower().replace(' ', '_').replace('&', 'and').replace('-', '_')
                  for c in df.columns]
    return df.reset_index(drop=True)


def load_indicator_level():
    """Load Sheet 3: Indicator Level — 63 raw indicators per country.

    This sheet has a transposed structure: indicators are columns (with
    pillar/dimension/source metadata in the first 4 rows), countries are
    rows starting from row 5 (0-indexed).
    """
    xl = pd.ExcelFile(GARI_PATH)
    raw = xl.parse('Indicator Level', header=None)

    pillar_row = raw.iloc[0].ffill()
    dimension_row = raw.iloc[1].ffill()
    indicator_name_row = raw.iloc[2]

    n_cols = raw.shape[1]
    meta = []
    for i in range(1, n_cols):
        indicator = indicator_name_row[i]
        if pd.isna(indicator):
            continue
        meta.append({'col': f"ind_{i:02d}", 'pillar': pillar_row[i],
                     'dimension': dimension_row[i], 'indicator': indicator})

    data = raw.iloc[5:].copy()
    data.columns = ['country'] + [f"ind_{i:02d}" for i in range(1, n_cols)]
    data = data.dropna(subset=['country']).reset_index(drop=True)
    data['country'] = data['country'].str.strip()

    indicator_cols = [c for c in data.columns if c.startswith('ind_')]
    for c in indicator_cols:
        data[c] = pd.to_numeric(data[c], errors='coerce')

    meta_df = pd.DataFrame(meta)
    return data, meta_df, indicator_cols


def integrate_all_sheets():
    """Merge all three GARI sheets into a single analytical dataset."""
    rankings = load_global_rankings()
    pillars = load_dimensions_pillars()
    indicators, meta_df, indicator_cols = load_indicator_level()

    pillars_only = pillars.drop(columns=['ranking', 'total_score'], errors='ignore')
    merged = rankings.merge(pillars_only, on='country', how='left')
    merged = merged.merge(indicators, on='country', how='left')

    return merged, meta_df, indicator_cols


def missing_value_report(df, indicator_cols):
    """Report missing value % per country for the indicator set."""
    missing_pct = df[indicator_cols].isna().mean(axis=1) * 100
    report = pd.DataFrame({
        'country': df['country'],
        'missing_pct': missing_pct.round(1)
    }).sort_values('missing_pct', ascending=False)
    return report


if __name__ == '__main__':
    print("=" * 70)
    print("STAGE 1 — DATA LOADING AND INTEGRATION")
    print("=" * 70)

    merged, meta_df, indicator_cols = integrate_all_sheets()

    print(f"\nTotal countries: {len(merged)}")
    print(f"Total raw indicators (Analysis 1 input): {len(indicator_cols)}")
    print(f"\nPillar distribution across indicators:")
    print(meta_df['pillar'].value_counts())

    print(f"\n--- New Zealand check ---")
    nz_row = merged[merged['country'] == NZ]
    print(nz_row[['country', 'rank', 'gari_score', 'policy_capacity',
                   'public_sector_adoption']].to_string(index=False))

    print(f"\n--- SAEI peer nations check ---")
    saei_check = merged[merged['country'].isin(SAEI_NATIONS + [NZ])]
    print(saei_check[['country', 'rank', 'gari_score']].sort_values('gari_score',
                                                                      ascending=False).to_string(index=False))

    print(f"\n--- Missing value report (top 10 countries with most missing indicators) ---")
    report = missing_value_report(merged, indicator_cols)
    print(report.head(10).to_string(index=False))

    print(f"\n--- Countries with <20% missing (eligible for Analysis 1) ---")
    eligible = report[report['missing_pct'] < 20]
    print(f"{len(eligible)} of {len(report)} countries eligible")

    merged.to_csv('data/gari_2025_integrated.csv', index=False)
    meta_df.to_csv('data/indicator_metadata.csv', index=False)
    print(f"\nSaved: data/gari_2025_integrated.csv")
    print(f"Saved: data/indicator_metadata.csv")
