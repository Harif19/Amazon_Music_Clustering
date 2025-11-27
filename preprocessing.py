# src/preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import argparse
from typing import Tuple
from src.utils import AUDIO_FEATURES, save_df, setup_logging
import os

setup_logging()

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def clean_genres(df: pd.DataFrame, col: str = "genres") -> pd.DataFrame:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip("[]").str.replace("'", "").str.replace('"', '')
    return df

def select_audio_features(df: pd.DataFrame):
    features_present = [c for c in AUDIO_FEATURES if c in df.columns]
    if len(features_present) != len(AUDIO_FEATURES):
        missing = set(AUDIO_FEATURES) - set(features_present)
        raise KeyError(f"Missing audio features: {missing}")
    return df[features_present].copy()

def scale_features(X: pd.DataFrame) -> Tuple[StandardScaler, np.ndarray]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return scaler, X_scaled

def sample_df(df: pd.DataFrame, n: int = 10000, random_state: int = 42) -> pd.DataFrame:
    n = min(n, len(df))
    return df.sample(n=n, random_state=random_state).reset_index(drop=True)

def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="path to single_genre_artists.csv")
    parser.add_argument("--sample", type=int, default=0, help="sample size (0 = no sampling)")
    parser.add_argument("--out-prefix", default="preprocessed", help="output prefix")
    ns = parser.parse_args(args)

    df = load_data(ns.input)
    df = clean_genres(df)
    cleaned_path = save_df(df, f"{ns.out_prefix}_cleaned.csv")
    print("Saved cleaned dataframe to:", cleaned_path)

    if ns.sample and ns.sample > 0:
        df_sample = sample_df(df, n=ns.sample)
        sample_path = save_df(df_sample, f"{ns.out_prefix}_sample_{ns.sample}.csv")
        print("Saved sample to:", sample_path)

    X = select_audio_features(df)
    scaler, X_scaled = scale_features(X)
    scaled_path = os.path.join(os.getenv("AMAZON_MUSIC_OUT", "outputs"), f"{ns.out_prefix}_scaled.npz")
    np.savez_compressed(scaled_path, X_scaled=X_scaled)
    print("Saved scaled features to:", scaled_path)

if __name__ == "__main__":
    main()
