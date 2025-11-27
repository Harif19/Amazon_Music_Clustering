# src/utils.py
import os
import pandas as pd
import logging
from typing import List

AUDIO_FEATURES: List[str] = [
    'danceability','energy','loudness','speechiness','acousticness',
    'instrumentalness','liveness','valence','tempo','duration_ms'
]

OUT_DIR = os.environ.get("AMAZON_MUSIC_OUT", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

CLUSTER_5_NAMES = {
    0: "High-Speech Rap / Hip-Hop",
    1: "Acoustic & Emotional Pop",
    2: "High-Energy Global Hits",
    3: "Dance / Latin / Upbeat Pop",
    4: "Instrumental / Indie Chill / Lo-Fi"
}

def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s — %(levelname)s — %(message)s"
    )

def save_df(df: pd.DataFrame, filename: str):
    path = os.path.join(OUT_DIR, filename)
    df.to_csv(path, index=False)
    return path
