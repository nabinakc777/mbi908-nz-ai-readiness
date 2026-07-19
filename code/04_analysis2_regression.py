"""
MBI908 Capstone — Analysis 2: External Regression
Linear Regression (baseline) + Random Forest (primary) on World Bank/KOF/UN variables
Student: Nabina KC | 270763003

RQ2: What external structural factors best explain variation in GARI 2025
scores across countries, and how do these findings compare with Wang et al. (2024)?
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

NZ = 'New Zealand'
SAEI_NATIONS = ['Denmark', 'Finland', 'Ireland', 'Israel', 'Singapore', 'Switzerland']

EXTERNAL_VARS = [
    'gdp_per_capita', 'internet_usage_pct', 'govt_expenditure_pct_gdp',
    'tertiary_enrollment_pct', 'labor_force_total', 'unemployment_pct',
    'land_area_sqkm', 'population_total', 'urban_population_pct',
    'inflation_pct', 'gdp_per_capita_growth_pct', 'government_effectiveness',
    'regulatory_quality', 'rule_of_law', 'control_of_corruption',
    'political_stability', 'voice_accountability', 'kof_globalisation',
    'median_age'
]

np.random.seed(42)


def load_and_clean():
    df = pd.read_csv('data/master_dataset_analysis2.csv')
    df = df[df['missing_external_pct'] < 30].copy()
    for col in ['gdp_per_capita', 'labor_force_total', 'land_area_sqkm', 'population_total']:
        df[f'{col}_log'] = np.log(df[col].replace(0, np.nan))
    return df


def get_feature_set(df):
    features = []
    for var in EXTERNAL_VARS:
        log_version = f'{var}_log'
        if log_version in df.columns:
            features.append(log_version)
        else:
            features.append(var)
    return features


def impute_median(df, features):
    X = df[features].copy()
    X = X.fillna(X.median())
    return X


def check_vif(X):
    X_const = sm.add_constant(X)
    vif_data = pd.DataFrame()
    vif_data['feature'] = X_const.columns
    vif_data['VIF'] = [variance_inflation_factor(X_const.values, i)
                        for i in range(X_const.shape[1])]
    return vif_data[vif_data['feature'] != 'const'].sort_values('VIF', ascending=False)


def run_random_forest(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    param_grid = {
        'n_estimators': [100, 200, 500],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10]
    }
    base_rf = RandomForestRegressor(random_state=42)
    grid = GridSearchCV(base_rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_
    y_pred = best_rf.predict(X_test)
    r2_test = r2_score(y_test, y_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred))
    cv_scores = cross_val_score(best_rf, X, y, cv=KFold(10, shuffle=True, random_state=42), scoring='r2')
    return best_rf, grid.best_params_, r2_test, rmse_test, cv_scores, X_test, y_test, y_pred


if __name__ == '__main__':
    print("=" * 70)
    print("ANALYSIS 2 — EXTERNAL REGRESSION (LINEAR REGRESSION + RANDOM FOREST)")
    print("=" * 70)

    df = load_and_clean()
    print(f"\nCountries used in regression: {len(df)}")

    features = get_feature_set(df)
    X = impute_median(df, features)
    y = df['gari_score'].values

    print(f"\nFeatures used ({len(features)}):")
    for f in features:
        print(f"  - {f}")

    print(f"\n--- VIF Check (multicollinearity) ---")
    vif_table = check_vif(X)
    print(vif_table.to_string(index=False))
    high_vif = vif_table[vif_table['VIF'] > 5]
    print(f"\nVariables with VIF > 5: {len(high_vif)}")

    print(f"\n{'='*70}")
    print("STEP 1: LINEAR REGRESSION (BASELINE)")
    print(f"{'='*70}")

    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
    X_const = sm.add_constant(X_scaled)
    ols_model = sm.OLS(y, X_const).fit()
    print(ols_model.summary())

    coef_table = pd.DataFrame({
        'variable': ols_model.params.index,
        'coefficient': ols_model.params.values,
        'p_value': ols_model.pvalues.values,
        'significant': ols_model.pvalues.values < 0.05
    })
    coef_table = coef_table[coef_table['variable'] != 'const'].sort_values('coefficient', key=abs, ascending=False)
    print(f"\n--- Coefficient ranking (by absolute magnitude) ---")
    print(coef_table.to_string(index=False))

    sklearn_lr = LinearRegression()
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    sklearn_lr.fit(X_train, y_train)
    lr_pred = sklearn_lr.predict(X_test)
    lr_r2 = r2_score(y_test, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
    print(f"\nLinear Regression holdout test set: R\u00b2 = {lr_r2:.3f}, RMSE = {lr_rmse:.3f}")

    print(f"\n{'='*70}")
    print("STEP 2: RANDOM FOREST (PRIMARY MODEL)")
    print(f"{'='*70}")

    best_rf, best_params, rf_r2, rf_rmse, cv_scores, X_test_rf, y_test_rf, y_pred_rf = run_random_forest(X, y)
    print(f"\nBest hyperparameters: {best_params}")
    print(f"Random Forest holdout test set: R\u00b2 = {rf_r2:.3f}, RMSE = {rf_rmse:.3f}")
    print(f"10-fold CV R\u00b2 scores: mean = {cv_scores.mean():.3f}, SD = {cv_scores.std():.3f}")

    importance = pd.DataFrame({
        'variable': features,
        'importance': best_rf.feature_importances_
    }).sort_values('importance', ascending=False)
    print(f"\n--- Random Forest Feature Importance (MDI) ---")
    print(importance.to_string(index=False))

    print(f"\n{'='*70}")
    print("COMPARISON: LR COEFFICIENTS vs RF FEATURE IMPORTANCE")
    print(f"{'='*70}")
    comparison = coef_table.merge(importance, left_on='variable', right_on='variable', how='outer')
    comparison['lr_rank'] = comparison['coefficient'].abs().rank(ascending=False)
    comparison['rf_rank'] = comparison['importance'].rank(ascending=False)
    comparison['rank_diff'] = (comparison['lr_rank'] - comparison['rf_rank']).abs()
    comparison = comparison.sort_values('rf_rank')
    print(comparison[['variable', 'coefficient', 'p_value', 'importance', 'lr_rank', 'rf_rank']].to_string(index=False))

    print(f"\n{'='*70}")
    print("NEW ZEALAND: PREDICTED vs ACTUAL GARI SCORE")
    print(f"{'='*70}")
    nz_idx = df[df['country'] == NZ].index
    if len(nz_idx) > 0:
        nz_X = X.loc[nz_idx]
        nz_actual = df.loc[nz_idx, 'gari_score'].values[0]
        nz_pred_rf = best_rf.predict(nz_X)[0]
        print(f"NZ Actual GARI score: {nz_actual:.2f}")
        print(f"NZ Predicted GARI score (Random Forest): {nz_pred_rf:.2f}")
        print(f"Residual: {nz_actual - nz_pred_rf:.2f}")

    print(f"\n--- Feature importance plot ---")
    fig, ax = plt.subplots(figsize=(9, 6))
    top10 = importance.head(10)
    colors = ['#E65100' if ('kof' in v or 'effectiveness' in v or 'regulatory' in v) else '#1F3864' for v in top10['variable']]
    ax.barh(top10['variable'], top10['importance'], color=colors)
    ax.set_xlabel('Feature Importance (MDI)')
    ax.set_title('Figure: Random Forest Top 10 Feature Importance — GARI 2025 Prediction')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig('outputs/fig_rf_importance.png', dpi=150, facecolor='white')
    plt.close()

    coef_table.to_csv('outputs/analysis2_lr_coefficients.csv', index=False)
    importance.to_csv('outputs/analysis2_rf_importance.csv', index=False)
    comparison.to_csv('outputs/analysis2_lr_vs_rf_comparison.csv', index=False)

    print(f"\nSaved: outputs/analysis2_lr_coefficients.csv")
    print(f"Saved: outputs/analysis2_rf_importance.csv")
    print(f"Saved: outputs/analysis2_lr_vs_rf_comparison.csv")
    print(f"Saved: outputs/fig_rf_importance.png")
