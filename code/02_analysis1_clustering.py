"""
MBI908 Capstone — Analysis 1: Internal Clustering
PCA + K-Means on 63 GARI 2025 Indicators
Student: Nabina KC | 270763003

RQ1: What natural clusters emerge when countries are classified based on
their internal profile of GARI 2025 indicators, and where does NZ fit?
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

NZ = 'New Zealand'
SAEI_NATIONS = ['Denmark', 'Finland', 'Ireland', 'Israel', 'Singapore', 'Switzerland']

np.random.seed(42)


def load_data():
    df = pd.read_csv('data/gari_2025_integrated.csv')
    indicator_cols = [c for c in df.columns if c.startswith('ind_')]
    return df, indicator_cols


def preprocess(df, indicator_cols):
    X = df[indicator_cols].copy()
    X = X.fillna(X.median())
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=indicator_cols, index=df.index)
    return X_scaled


def run_pca(X_scaled, variance_threshold=0.70):
    pca_full = PCA().fit(X_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = np.argmax(cumvar >= variance_threshold) + 1
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA: {n_components} components retained, "
          f"{cumvar[n_components-1]*100:.1f}% variance explained")
    return X_pca, pca, cumvar, n_components


def find_optimal_k(X_pca, k_range=range(2, 11)):
    wcss, sil_scores, ch_scores = [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=42)
        labels = km.fit_predict(X_pca)
        wcss.append(km.inertia_)
        sil_scores.append(silhouette_score(X_pca, labels))
        ch_scores.append(calinski_harabasz_score(X_pca, labels))
    return list(k_range), wcss, sil_scores, ch_scores


def fit_final_kmeans(X_pca, k):
    km = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=42)
    labels = km.fit_predict(X_pca)
    return km, labels


if __name__ == '__main__':
    print("=" * 70)
    print("ANALYSIS 1 — INTERNAL CLUSTERING (PCA + K-MEANS)")
    print("=" * 70)

    df, indicator_cols = load_data()
    print(f"\nLoaded {len(df)} countries, {len(indicator_cols)} indicators")

    X_scaled = preprocess(df, indicator_cols)

    print("\n--- PCA ---")
    X_pca, pca, cumvar, n_comp = run_pca(X_scaled, variance_threshold=0.70)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(cumvar)+1), cumvar*100, 'o-', color='#1F3864', linewidth=2)
    ax.axhline(70, color='#E65100', linestyle='--', label='70% threshold')
    ax.axvline(n_comp, color='#2E5FAC', linestyle=':', label=f'{n_comp} components')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Explained Variance (%)')
    ax.set_title('Figure: PCA Scree Plot — GARI 2025 Indicators')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/fig_pca_scree.png', dpi=150, facecolor='white')
    plt.close()

    print("\n--- Optimal k selection ---")
    k_range, wcss, sil_scores, ch_scores = find_optimal_k(X_pca)
    for k, w, s, c in zip(k_range, wcss, sil_scores, ch_scores):
        print(f"k={k}: WCSS={w:.1f}, Silhouette={s:.3f}, Calinski-Harabasz={c:.1f}")

    best_k = k_range[np.argmax(sil_scores)]
    print(f"\nOptimal k (max Silhouette Score): k={best_k}, Silhouette={max(sil_scores):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(k_range, wcss, 'o-', color='#1F3864')
    axes[0].set_xlabel('Number of Clusters (k)')
    axes[0].set_ylabel('WCSS (Inertia)')
    axes[0].set_title('Elbow Method')
    axes[0].grid(alpha=0.3)

    axes[1].plot(k_range, sil_scores, 'o-', color='#E65100')
    axes[1].axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='0.50 threshold')
    axes[1].set_xlabel('Number of Clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Score by k')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/fig_elbow_silhouette.png', dpi=150, facecolor='white')
    plt.close()

    print(f"\n--- Fitting final K-Means with k={best_k} ---")
    km, labels = fit_final_kmeans(X_pca, best_k)
    df['cluster'] = labels

    print("\n--- Cluster sizes ---")
    print(df['cluster'].value_counts().sort_index())

    print(f"\n--- New Zealand's cluster ---")
    nz_cluster = df.loc[df['country'] == NZ, 'cluster'].values[0]
    print(f"New Zealand is in Cluster {nz_cluster}")

    print(f"\n--- Countries in NZ's cluster (Cluster {nz_cluster}) ---")
    same_cluster = df[df['cluster'] == nz_cluster][['country', 'rank', 'gari_score']].sort_values('gari_score', ascending=False)
    print(same_cluster.to_string(index=False))

    print(f"\n--- SAEI peer nations — which cluster are they in? ---")
    saei_clusters = df[df['country'].isin(SAEI_NATIONS + [NZ])][['country', 'rank', 'gari_score', 'cluster']].sort_values('gari_score', ascending=False)
    print(saei_clusters.to_string(index=False))

    matches = saei_clusters[saei_clusters['cluster'] == nz_cluster]['country'].tolist()
    matches = [c for c in matches if c != NZ]
    print(f"\nSAEI nations sharing NZ's empirical cluster: {matches if matches else 'NONE'}")
    print(f"SAEI nations NOT in NZ's cluster: {[c for c in SAEI_NATIONS if c not in matches]}")

    df[['country', 'rank', 'gari_score', 'cluster']].to_csv('outputs/analysis1_clusters.csv', index=False)
    print(f"\nSaved: outputs/analysis1_clusters.csv")
    print(f"Saved: outputs/fig_pca_scree.png")
    print(f"Saved: outputs/fig_elbow_silhouette.png")
