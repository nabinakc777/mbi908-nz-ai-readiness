"""
MBI908 Capstone — Stage 3: New Zealand Benchmarking (RQ3)
Integrates Analysis 1 (clustering) and Analysis 2 (regression) outputs to
benchmark NZ against its SAEI peer group at pillar, dimension, and external
predictor level, generating evidence-based strategic recommendations.

Student: Nabina KC | 270763003
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

NZ = 'New Zealand'
SAEI_NATIONS = ['Denmark', 'Finland', 'Ireland', 'Israel', 'Singapore', 'Switzerland']

PILLAR_COLS = ['policy_capacity', 'ai_infrastructure', 'governance',
               'public_sector_adoption', 'development_and_diffusion', 'resilience']

DIMENSION_COLS = ['policy_vision', 'policy_commitment', 'compute_capacity',
                   'enabling_technical_infrastructure', 'data_quality',
                   'governance_principles', 'regulatory_compliance',
                   'government_digital_policy', 'e_government_delivery',
                   'human_capital', 'ai_sector_maturity', 'ai_technology_diffusion',
                   'societal_transition', 'safety_and_security']


def load_pillar_data():
    xl = pd.ExcelFile('data/2025_IL_Government_AI_Readiness_Index.xlsx')
    df = xl.parse('Dimensions-Pillars', header=1)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df = df.dropna(subset=['Country'])
    df['Country'] = df['Country'].str.strip()
    df.columns = [c.strip().lower().replace(' ', '_').replace('&', 'and').replace('-', '_')
                  for c in df.columns]
    return df


def pillar_level_benchmark(df):
    subset = df[df['country'].isin(SAEI_NATIONS + [NZ])].set_index('country')
    nz_scores = subset.loc[NZ, PILLAR_COLS]
    peer_avg = subset.loc[SAEI_NATIONS, PILLAR_COLS].mean()
    peer_best = subset.loc[SAEI_NATIONS, PILLAR_COLS].max()
    peer_best_country = subset.loc[SAEI_NATIONS, PILLAR_COLS].idxmax()

    gap_table = pd.DataFrame({
        'pillar': PILLAR_COLS,
        'nz_score': nz_scores.values,
        'saei_peer_avg': peer_avg.values,
        'gap_vs_avg': (peer_avg - nz_scores).values,
        'best_peer_score': peer_best.values,
        'best_peer_country': peer_best_country.values,
        'gap_vs_best': (peer_best - nz_scores).values
    }).sort_values('gap_vs_avg', ascending=False)
    return gap_table


def dimension_level_benchmark(df):
    subset = df[df['country'].isin(SAEI_NATIONS + [NZ])].set_index('country')
    nz_scores = subset.loc[NZ, DIMENSION_COLS]
    peer_avg = subset.loc[SAEI_NATIONS, DIMENSION_COLS].mean()
    peer_best = subset.loc[SAEI_NATIONS, DIMENSION_COLS].max()
    peer_best_country = subset.loc[SAEI_NATIONS, DIMENSION_COLS].idxmax()

    gap_table = pd.DataFrame({
        'dimension': DIMENSION_COLS,
        'nz_score': nz_scores.values,
        'saei_peer_avg': peer_avg.values,
        'gap_vs_avg': (peer_avg - nz_scores).values,
        'best_peer_score': peer_best.values,
        'best_peer_country': peer_best_country.values,
        'gap_vs_best': (peer_best - nz_scores).values
    }).sort_values('gap_vs_avg', ascending=False)
    return gap_table


def external_predictor_benchmark():
    master = pd.read_csv('data/master_dataset_analysis2.csv')
    importance = pd.read_csv('outputs/analysis2_rf_importance.csv')

    top5_vars_raw = importance.head(5)['variable'].tolist()
    top5_vars = [v.replace('_log', '') for v in top5_vars_raw]

    subset = master[master['country'].isin(SAEI_NATIONS + [NZ])].set_index('country')

    rows = []
    for var, var_raw in zip(top5_vars, top5_vars_raw):
        if var not in subset.columns:
            continue
        nz_val = subset.loc[NZ, var]
        peer_avg = subset.loc[SAEI_NATIONS, var].mean()
        peer_best = subset.loc[SAEI_NATIONS, var].max()
        peer_best_country = subset.loc[SAEI_NATIONS, var].idxmax()
        rows.append({
            'predictor': var,
            'rf_importance': importance[importance['variable'] == var_raw]['importance'].values[0],
            'nz_value': nz_val,
            'saei_peer_avg': peer_avg,
            'gap_vs_avg': peer_avg - nz_val,
            'best_peer_value': peer_best,
            'best_peer_country': peer_best_country
        })
    return pd.DataFrame(rows)


def income_group_bias_audit():
    master = pd.read_csv('data/master_dataset_analysis2.csv')
    master = master[master['missing_external_pct'] < 30].copy()
    master['income_quartile'] = pd.qcut(master['gdp_per_capita'], 4,
                                          labels=['Q1_Low', 'Q2_LowerMid', 'Q3_UpperMid', 'Q4_High'])

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score

    features = ['gdp_per_capita', 'internet_usage_pct', 'govt_expenditure_pct_gdp',
                'tertiary_enrollment_pct', 'labor_force_total', 'unemployment_pct',
                'land_area_sqkm', 'population_total', 'urban_population_pct',
                'inflation_pct', 'gdp_per_capita_growth_pct', 'government_effectiveness',
                'regulatory_quality', 'rule_of_law', 'control_of_corruption',
                'political_stability', 'voice_accountability', 'kof_globalisation',
                'median_age']

    for col in ['gdp_per_capita', 'labor_force_total', 'land_area_sqkm', 'population_total']:
        master[f'{col}_log'] = np.log(master[col].replace(0, np.nan))
    feat_final = [f'{f}_log' if f'{f}_log' in master.columns else f for f in features]

    X = master[feat_final].fillna(master[feat_final].median())
    y = master['gari_score']

    rf = RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_split=2, random_state=42)
    rf.fit(X, y)
    master['predicted'] = rf.predict(X)
    master['residual'] = master['gari_score'] - master['predicted']

    bias_rows = []
    for q in ['Q1_Low', 'Q2_LowerMid', 'Q3_UpperMid', 'Q4_High']:
        grp = master[master['income_quartile'] == q]
        if len(grp) > 1:
            r2 = r2_score(grp['gari_score'], grp['predicted'])
        else:
            r2 = np.nan
        bias_rows.append({
            'income_quartile': q,
            'n_countries': len(grp),
            'mean_actual': grp['gari_score'].mean(),
            'mean_predicted': grp['predicted'].mean(),
            'mean_residual': grp['residual'].mean(),
            'r2': r2
        })

    return pd.DataFrame(bias_rows)


if __name__ == '__main__':
    print("=" * 70)
    print("STAGE 3 — NEW ZEALAND BENCHMARKING (RQ3)")
    print("=" * 70)

    df = load_pillar_data()

    print("\n--- Pillar-Level Benchmark: NZ vs SAEI Peers ---")
    pillar_gaps = pillar_level_benchmark(df)
    print(pillar_gaps.to_string(index=False))

    print("\n--- Dimension-Level Benchmark: Top 3 Priority Gaps ---")
    dim_gaps = dimension_level_benchmark(df)
    print(dim_gaps.head(3).to_string(index=False))
    print("\n--- Full Dimension-Level Table ---")
    print(dim_gaps.to_string(index=False))

    print("\n--- External Predictor Benchmark (Top 5 RF Predictors) ---")
    pred_gaps = external_predictor_benchmark()
    print(pred_gaps.to_string(index=False))

    print("\n--- Bias Audit by GDP Income Quartile ---")
    bias_report = income_group_bias_audit()
    print(bias_report.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(pillar_gaps))
    colors = ['#B71C1C' if g > 15 else ('#E65100' if g > 5 else '#1B5E20') for g in pillar_gaps['gap_vs_avg']]
    ax.barh(y_pos, pillar_gaps['gap_vs_avg'], color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([p.replace('_', ' ').title() for p in pillar_gaps['pillar']])
    ax.set_xlabel('Gap vs SAEI Peer Average (points)')
    ax.set_title('Figure: NZ Pillar-Level Gaps vs SAEI Peer Average (GARI 2025)')
    ax.invert_yaxis()
    ax.axvline(0, color='black', linewidth=0.8)
    plt.tight_layout()
    plt.savefig('outputs/fig_nz_pillar_gaps.png', dpi=150, facecolor='white')
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 7))
    top_dims = dim_gaps.head(8)
    y_pos = np.arange(len(top_dims))
    colors = ['#B71C1C' if g > 20 else ('#E65100' if g > 10 else '#1B5E20') for g in top_dims['gap_vs_avg']]
    ax.barh(y_pos, top_dims['gap_vs_avg'], color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([d.replace('_', ' ').title() for d in top_dims['dimension']])
    ax.set_xlabel('Gap vs SAEI Peer Average (points)')
    ax.set_title('Figure: Top 8 Dimension-Level Gaps — NZ vs SAEI Peer Average')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig('outputs/fig_nz_dimension_gaps.png', dpi=150, facecolor='white')
    plt.close()

    pillar_gaps.to_csv('outputs/stage3_pillar_benchmark.csv', index=False)
    dim_gaps.to_csv('outputs/stage3_dimension_benchmark.csv', index=False)
    pred_gaps.to_csv('outputs/stage3_predictor_benchmark.csv', index=False)
    bias_report.to_csv('outputs/stage3_bias_audit.csv', index=False)

    print("\nSaved: outputs/stage3_pillar_benchmark.csv")
    print("Saved: outputs/stage3_dimension_benchmark.csv")
    print("Saved: outputs/stage3_predictor_benchmark.csv")
    print("Saved: outputs/stage3_bias_audit.csv")
    print("Saved: outputs/fig_nz_pillar_gaps.png")
    print("Saved: outputs/fig_nz_dimension_gaps.png")
