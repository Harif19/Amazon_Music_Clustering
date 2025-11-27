# src/clustering.py
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import argparse
from src.utils import AUDIO_FEATURES, CLUSTER_5_NAMES, save_df, setup_logging
import os

setup_logging()

def elbow_minibatch(X, k_min=1, k_max=10, batch_size=2048, random_state=42):
    inertias = {}
    for k in range(k_min, k_max+1):
        mbk = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=batch_size)
        mbk.fit(X)
        inertias[k] = mbk.inertia_
        print(f"K={k} inertia={mbk.inertia_}")
    return inertias

def evaluate_sample(X_sample, k_range=(2,10)):
    results = {}
    for k in range(k_range[0], k_range[1]+1):
        mbk = MiniBatchKMeans(n_clusters=k, random_state=42)
        labels = mbk.fit_predict(X_sample)
        sil = silhouette_score(X_sample, labels)
        dbi = davies_bouldin_score(X_sample, labels)
        results[k] = {"silhouette": sil, "dbi": dbi}
        print(f"K={k} silhouette={sil:.4f} dbi={dbi:.4f}")
    return results

def fit_final_k(X, n_clusters=5, batch_size=2048):
    mbk = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=batch_size)
    labels = mbk.fit_predict(X)
    return mbk, labels

def run_full_clustering(df: pd.DataFrame, n_clusters: int = 5, scaled=True):
    X = df[AUDIO_FEATURES].astype(float).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X) if scaled else X.values

    print("Fitting MiniBatchKMeans on full dataset ...")
    model, labels = fit_final_k(X_scaled, n_clusters=n_clusters)
    df[f"cluster_{n_clusters}"] = labels
    if n_clusters == 5:
        df[f"cluster_{n_clusters}_name"] = df[f"cluster_{n_clusters}"].map(CLUSTER_5_NAMES)
    return df, model

def save_clustered_df(df, n_clusters=5):
    filename = f"amazon_music_clustered_k{n_clusters}_final.csv"
    path = save_df(df, filename)
    print("Saved clustered dataset to:", path)
    return path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="path to CSV")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sample_size", type=int, default=10000, help="size for silhouette/dbi sampling")
    ns = parser.parse_args()

    df = pd.read_csv(ns.input)
    X = df[AUDIO_FEATURES].astype(float).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Running Elbow (MiniBatchKMeans) on full dataset ...")
    inertias = elbow_minibatch(X_scaled, k_min=1, k_max=10)
    sample_n = min(ns.sample_size, len(X_scaled))
    idx = np.random.RandomState(42).choice(len(X_scaled), sample_n, replace=False)
    X_sample = X_scaled[idx]

    print("Evaluating sample with silhouette & DBI ...")
    eval_results = evaluate_sample(X_sample, k_range=(2,10))

    df_clustered, model = run_full_clustering(df, n_clusters=ns.k, scaled=False)
    save_path = save_clustered_df(df_clustered, n_clusters=ns.k)
    print("Done. Outputs saved in outputs/ folder")
