import argparse
import os

import numpy as np
import pandas as pd


def build_team_embeddings(input_csv: str, output_csv: str):
    df = pd.read_csv(input_csv)

    emb_cols = [c for c in df.columns if c.startswith("emb_")]

    if not emb_cols:
        raise ValueError("No embedding columns found (emb_*)")

    out_rows = []

    group_cols = ["team_id", "team_name", "season_name", "competition_name"]

    for keys, group in df.groupby(group_cols):
        team_id, team_name, season_name, competition_name = keys

        group = group.copy()

        # weights based on events
        weights = group["n_events"].values.astype(float)
        weights = weights / weights.sum()

        emb_matrix = group[emb_cols].values

        team_emb = np.average(emb_matrix, axis=0, weights=weights)

        row = {
            "team_id": team_id,
            "team_name": team_name,
            "season_name": season_name,
            "competition_name": competition_name,
            "n_players": len(group),
            "total_events": int(group["n_events"].sum()),
        }

        for i, v in enumerate(team_emb):
            row[f"emb_{i}"] = v

        out_rows.append(row)

    out_df = pd.DataFrame(out_rows)

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    out_df.to_csv(output_csv, index=False)

    print(f"Saved team embeddings: {output_csv}")
    print(f"Teams: {len(out_df)}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    build_team_embeddings(args.input_csv, args.output_csv)


if __name__ == "__main__":
    main()
