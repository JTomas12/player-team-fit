import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

EMBEDDING_COLS = [
    "pass_accuracy",
    "long_pass_pct",
    "cross_pct_of_passes",
    "carry_share",
    "dribble_share",
    "shot_share",
    "duel_share",
    "defensive_duel_share",
    "offensive_duel_share",
    "aerial_duel_share",
    "recovery_share",
    "progressive_action_rate",
    "forward_progress_per_action",
    "wide_action_share",
    "central_action_share",
    "final_third_action_share",
    "attacking_half_action_share",
    "passes_per_possession",
    "shots_per_possession",
    "directness_forward_progress_per_possession",
]


ID_COLS = [
    "player_id",
    "player_name",
    "team_id",
    "team_name",
    "season_name",
    "competition_name",
    "n_events",
    "n_matches",
]


def build_player_embeddings(input_csv: str, output_csv: str):
    df = pd.read_csv(input_csv)

    missing = [c for c in EMBEDDING_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing embedding columns: {missing}")

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    X = df[EMBEDDING_COLS].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    emb_cols = [f"emb_{i}" for i in range(X_scaled.shape[1])]
    emb_df = pd.DataFrame(X_scaled, columns=emb_cols)

    out = pd.concat([df[ID_COLS].reset_index(drop=True), emb_df], axis=1)
    out.to_csv(output_csv, index=False)

    print(f"Saved player embeddings: {output_csv}")
    print(f"Players: {len(out)}")
    print(f"Embedding dimensions: {len(emb_cols)}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    build_player_embeddings(args.input_csv, args.output_csv)


if __name__ == "__main__":
    main()
