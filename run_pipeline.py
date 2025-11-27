# run_pipeline.py
import argparse
from src.preprocessing import load_data, clean_genres, select_audio_features, scale_features
from src.clustering import run_full_clustering, elbow_minibatch, evaluate_sample, save_clustered_df
from src.visualization import save_all_visuals
from src.utils import OUT_DIR, setup_logging, save_df, CLUSTER_5_NAMES
import pandas as pd
import numpy as np
import os

setup_logging()

def run_all(input_csv: str, k: int = 5, sample_size: int = 10000):
    print("Loading data...")
    df = load_data(input_csv)
    df = clean_genres(df)
    X = select_audio_features(df)
    scaler, X_scaled = scale_features(X)
    print("Running elbow on full dataset (MiniBatch) ...")
    inertias = elbow_minibatch(X_scaled, k_min=1, k_max=10)
    idx = np.random.RandomState(42).choice(len(X_scaled), min(sample_size, len(X_scaled)), replace=False)
    X_sample = X_scaled[idx]
    eval_results = evaluate_sample(X_sample, k_range=(2,10))
    df_clustered, model = run_full_clustering(df, n_clusters=k, scaled=False)
    if f"cluster_{k}_name" not in df_clustered.columns:
        df_clustered[f"cluster_{k}_name"] = df_clustered[f"cluster_{k}"].map(CLUSTER_5_NAMES)
    out_csv = save_clustered_df(df_clustered, n_clusters=k)
    vis_outputs = save_all_visuals(df_clustered)
    print("Visualizations saved:", vis_outputs)
    return out_csv, vis_outputs, eval_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="path to single_genre_artists.csv")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sample-size", type=int, default=10000)
    args = parser.parse_args()
    run_all(args.input, k=args.k, sample_size=args.sample_size)
