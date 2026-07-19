"""
MBI908 Capstone — Stage 2: External Dataset Integration for Analysis 2
Merges World Bank WDI, WGI, KOF Globalisation, and UN Median Age data
with the GARI 2025 dataset, applying a two-year lag (2022-2023 -> 2025).

Student: Nabina KC | 270763003
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

NZ = 'New Zealand'
SAEI_NATIONS = ['Denmark', 'Finland', 'Ireland', 'Israel', 'Singapore', 'Switzerland']

# Country name standardisation map (World Bank / KOF / UN naming -> GARI naming)
NAME_FIXES = {
    'Korea, Rep.': 'Republic of Korea',
    'Korea, Dem. People\'s Rep.': "Democratic People's Republic of Korea",
    'United States': 'United States of America',
    'United Kingdom': 'United Kingdom of Great Britain and Northern Ireland',
    'Russian Federation': 'Russian Federation',
    'Iran, Islamic Rep.': 'Iran (Islamic Republic of)',
    'Egypt, Arab Rep.': 'Egypt',
    'Viet Nam': 'Viet Nam',
    'Vietnam': 'Viet Nam',
    'Czech Republic': 'Czechia',
    'Slovak Republic': 'Slovakia',
    'Lao PDR': "Lao People's Democratic Republic",
    'Kyrgyz Republic': 'Kyrgyzstan',
    'Venezuela, RB': 'Venezuela, Bolivarian Republic of',
    'Yemen, Rep.': 'Yemen',
    'Congo, Dem. Rep.': 'Democratic Republic of the Congo',
    'Congo, Rep.': 'Congo',
    'Moldova': 'Republic of Moldova',
    'Bahamas, The': 'Bahamas',
    'Gambia, The': 'Gambia',
    'Brunei Darussalam': 'Brunei Darussalam',
    'Hong Kong SAR, China': 'Hong Kong',
    'Macao SAR, China': 'Macao',
    'St. Lucia': 'Saint Lucia',
    'St. Kitts and Nevis': 'Saint Kitts and Nevis',
    'St. Vincent and the Grenadines': 'Saint Vincent and the Grenadines',
    'Turkiye': 'Türkiye',
    'Turkey': 'Türkiye',
    'Micronesia, Fed. Sts.': 'Micronesia (Federated States of)',
    "Cote d'Ivoire": "Côte d'Ivoire",
}


def clean_country_name(name):
    return NAME_FIXES.get(name, name)


def load_wdi():
    """Load and reshape World Bank WDI extract (long format -> wide)."""
    df = pd.read_csv('data/wdi_raw.csv')
    df = df.dropna(subset=['Series Name'])
    df = df.rename(columns={'2022 [YR2022]': 'y2022', '2023 [YR2023]': 'y2023'})
    df['y2022'] = pd.to_numeric(df['y2022'], errors='coerce')
    df['y2023'] = pd.to_numeric(df['y2023'], errors='coerce')

    # Use 2023 value, fallback to 2022 if missing (two-year lag window)
    df['value'] = df['y2023'].fillna(df['y2022'])

    pivot = df.pivot_table(index='Country Name', columns='Series Code',
                            values='value', aggfunc='first').reset_index()
    pivot = pivot.rename(columns={'Country Name': 'country'})
    pivot['country'] = pivot['country'].apply(clean_country_name)

    rename_map = {
        'NY.GDP.PCAP.CD': 'gdp_per_capita',
        'IT.NET.USER.ZS': 'internet_usage_pct',
        'NE.CON.GOVT.ZS': 'govt_expenditure_pct_gdp',
        'SE.TER.ENRR': 'tertiary_enrollment_pct',
        'SL.TLF.TOTL.IN': 'labor_force_total',
        'SL.UEM.TOTL.ZS': 'unemployment_pct',
        'AG.LND.TOTL.K2': 'land_area_sqkm',
        'SP.POP.TOTL': 'population_total',
        'SP.URB.TOTL.IN.ZS': 'urban_population_pct',
        'FP.CPI.TOTL.ZG': 'inflation_pct',
        'NY.GDP.PCAP.KD.ZG': 'gdp_per_capita_growth_pct',
    }
    pivot = pivot.rename(columns=rename_map)
    keep_cols = ['country'] + list(rename_map.values())
    return pivot[[c for c in keep_cols if c in pivot.columns]]


def load_wgi():
    """Load and reshape World Bank WGI extract (long format -> wide)."""
    df = pd.read_csv('data/wgi_raw.csv')
    df = df.dropna(subset=['Series Name'])
    df = df.rename(columns={'2022 [YR2022]': 'y2022', '2023 [YR2023]': 'y2023'})
    df['y2022'] = pd.to_numeric(df['y2022'], errors='coerce')
    df['y2023'] = pd.to_numeric(df['y2023'], errors='coerce')
    df['value'] = df['y2023'].fillna(df['y2022'])

    pivot = df.pivot_table(index='Country Name', columns='Series Code',
                            values='value', aggfunc='first').reset_index()
    pivot = pivot.rename(columns={'Country Name': 'country'})
    pivot['country'] = pivot['country'].apply(clean_country_name)

    rename_map = {
        'GOV_WGI_GE.EST': 'government_effectiveness',
        'GOV_WGI_RQ.EST': 'regulatory_quality',
        'GOV_WGI_RL.EST': 'rule_of_law',
        'GOV_WGI_CC.EST': 'control_of_corruption',
        'GOV_WGI_PV.EST': 'political_stability',
        'GOV_WGI_VA.EST': 'voice_accountability',
    }
    pivot = pivot.rename(columns=rename_map)
    keep_cols = ['country'] + list(rename_map.values())
    return pivot[[c for c in keep_cols if c in pivot.columns]]


def load_kof():
    """Load KOF Globalisation Index, using 2023 value (fallback 2022)."""
    df = pd.read_csv('data/kof_globalisation_2022_2023.csv')
    pivot = df.pivot_table(index='country', columns='year', values='KOFGI', aggfunc='first')
    pivot.columns = [f'kofgi_{c}' for c in pivot.columns]
    pivot = pivot.reset_index()
    pivot['kof_globalisation'] = pivot.get('kofgi_2023', pivot.get('kofgi_2022'))
    if 'kofgi_2023' in pivot.columns and 'kofgi_2022' in pivot.columns:
        pivot['kof_globalisation'] = pivot['kofgi_2023'].fillna(pivot['kofgi_2022'])
    pivot['country'] = pivot['country'].apply(clean_country_name)
    return pivot[['country', 'kof_globalisation']]


def load_un_median_age():
    """Load UN median age, using 2023 value (fallback 2022)."""
    df = pd.read_csv('data/un_median_age_2022_2023.csv')
    pivot = df.pivot_table(index='country', columns='year', values='median_age', aggfunc='first')
    pivot.columns = [f'age_{c}' for c in pivot.columns]
    pivot = pivot.reset_index()
    pivot['median_age'] = pivot['age_2023'].fillna(pivot['age_2022']) if 'age_2023' in pivot.columns else pivot.get('age_2022')
    pivot['country'] = pivot['country'].apply(clean_country_name)
    return pivot[['country', 'median_age']]


def build_master_dataset():
    """Merge GARI 2025 with all external variable sources."""
    gari = pd.read_csv('data/gari_2025_integrated.csv')
    wdi = load_wdi()
    wgi = load_wgi()
    kof = load_kof()
    age = load_un_median_age()

    master = gari[['country', 'rank', 'gari_score']].copy()
    master = master.merge(wdi, on='country', how='left')
    master = master.merge(wgi, on='country', how='left')
    master = master.merge(kof, on='country', how='left')
    master = master.merge(age, on='country', how='left')

    return master


if __name__ == '__main__':
    print("=" * 70)
    print("STAGE 2 — EXTERNAL DATASET INTEGRATION (ANALYSIS 2)")
    print("=" * 70)

    master = build_master_dataset()

    external_vars = ['gdp_per_capita', 'internet_usage_pct', 'govt_expenditure_pct_gdp',
                      'tertiary_enrollment_pct', 'labor_force_total', 'unemployment_pct',
                      'land_area_sqkm', 'population_total', 'urban_population_pct',
                      'inflation_pct', 'gdp_per_capita_growth_pct', 'government_effectiveness',
                      'regulatory_quality', 'rule_of_law', 'control_of_corruption',
                      'political_stability', 'voice_accountability', 'kof_globalisation',
                      'median_age']

    print(f"\nTotal countries in master dataset: {len(master)}")
    print(f"Total external variables: {len(external_vars)}")

    print(f"\n--- Missing values per variable ---")
    missing = master[external_vars].isna().sum().sort_values(ascending=False)
    print(missing)

    # Drop countries missing GARI score or with too many missing external vars
    master['missing_external_pct'] = master[external_vars].isna().mean(axis=1) * 100
    complete = master[master['missing_external_pct'] < 30].copy()
    print(f"\nCountries with <30% missing external vars: {len(complete)} of {len(master)}")

    print(f"\n--- New Zealand full row ---")
    nz_row = master[master['country'] == NZ]
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)
    print(nz_row.T)

    print(f"\n--- SAEI peer nations — key external vars ---")
    saei_check = master[master['country'].isin(SAEI_NATIONS + [NZ])]
    print(saei_check[['country', 'gari_score', 'government_effectiveness',
                       'regulatory_quality', 'kof_globalisation', 'gdp_per_capita']].sort_values(
                       'gari_score', ascending=False).to_string(index=False))

    master.to_csv('data/master_dataset_analysis2.csv', index=False)
    print(f"\nSaved: data/master_dataset_analysis2.csv")
