# src/visualization.py
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
from src.utils import AUDIO_FEATURES, OUT_DIR, setup_logging
setup_logging()
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10,6)

def pca_2d_plot(df: pd.DataFrame, cluster_col: str = "cluster_5", cluster_name_col: str = "cluster_5_name"):
    X = df[AUDIO_FEATURES].astype(float).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    pc = pca.fit_transform(X_scaled)
    df['pca1'] = pc[:,0]
    df['pca2'] = pc[:,1]

    plt.figure(figsize=(12,8))
    palette = sns.color_palette("tab10", n_colors=df[cluster_col].nunique())
    sns.scatterplot(data=df, x='pca1', y='pca2', hue=cluster_name_col, palette=palette,
                    s=18, alpha=0.6, linewidth=0)
    plt.title("PCA 2D projection (clusters)")
    plt.xlabel(f"PCA1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    plt.ylabel(f"PCA2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    plt.legend(bbox_to_anchor=(1.02,1), loc='upper left')
    fn = os.path.join(OUT_DIR, "pca_clusters_k5.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=200)
    plt.close()
    return fn

def cluster_means_bar(df: pd.DataFrame, cluster_col: str = "cluster_5"):
    cluster_means = df.groupby(cluster_col)[AUDIO_FEATURES].mean()
    cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
    plt.figure(figsize=(14,8))
    cluster_means_norm.T.plot(kind='bar', figsize=(14,8))
    plt.title("Normalized mean feature values per cluster")
    plt.ylabel("Normalized mean (0-1)")
    plt.xlabel("Feature")
    fn = os.path.join(OUT_DIR, "cluster_feature_means_k5.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=200)
    plt.close()
    return fn

def cluster_heatmap(df: pd.DataFrame, cluster_col: str = "cluster_5"):
    cluster_means = df.groupby(cluster_col)[AUDIO_FEATURES].mean()
    plt.figure(figsize=(10,6))
    sns.heatmap(cluster_means.T, cmap="RdYlBu_r", annot=True, fmt=".3f")
    plt.title("Cluster centroids (mean feature values)")
    fn = os.path.join(OUT_DIR, "cluster_heatmap_k5.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=200)
    plt.close()
    return fn

def feature_distributions(df: pd.DataFrame, important_features=None, cluster_name_col: str = "cluster_5_name"):
    if important_features is None:
        important_features = ["danceability","energy","tempo","acousticness","instrumentalness","speechiness"]
    saved = []
    for col in important_features:
        plt.figure(figsize=(10,5))
        sns.kdeplot(data=df, x=col, hue=cluster_name_col, fill=True, common_norm=False, alpha=0.4)
        plt.title(f"Distribution of {col} by cluster")
        plt.tight_layout()
        fn = os.path.join(OUT_DIR, f"dist_{col}_k5.png")
        plt.savefig(fn, dpi=200)
        plt.close()
        saved.append(fn)
    return saved

def save_all_visuals(df: pd.DataFrame):
    outs = {}
    outs['pca'] = pca_2d_plot(df)
    outs['bar'] = cluster_means_bar(df)
    outs['heatmap'] = cluster_heatmap(df)
    outs['dists'] = feature_distributions(df)
    return outs
