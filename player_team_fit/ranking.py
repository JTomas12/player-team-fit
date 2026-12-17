import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def load_embeddings(path: str, prefix: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{prefix} file not found: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    emb_cols = [c for c in df.columns if c.startswith("emb_")]

    if not emb_cols:
        raise ValueError(f"No embedding columns found in {prefix} file.")

    return df, emb_cols


def compute_player_team_fit(
    player_csv: str,
    team_csv: str,
    output_csv: str,
    exclude_current_team: bool = False,
):
    players, player_emb_cols = load_embeddings(player_csv, "Player embeddings")
    teams, team_emb_cols = load_embeddings(team_csv, "Team embeddings")

    if player_emb_cols != team_emb_cols:
        raise ValueError(
            "Player and team embedding columns do not match. "
            f"Player cols: {len(player_emb_cols)}, Team cols: {len(team_emb_cols)}"
        )

    player_meta = [
        "player_id",
        "player_name",
        "team_id",
        "team_name",
        "season_name",
        "competition_name",
        "n_events",
        "n_matches",
    ]

    team_meta = [
        "team_id",
        "team_name",
        "season_name",
        "competition_name",
        "n_players",
        "total_events",
    ]

    missing_player_meta = [c for c in player_meta if c not in players.columns]
    missing_team_meta = [c for c in team_meta if c not in teams.columns]

    if missing_player_meta:
        raise ValueError(f"Missing player metadata columns: {missing_player_meta}")

    if missing_team_meta:
        raise ValueError(f"Missing team metadata columns: {missing_team_meta}")

    X_players = (
        players[player_emb_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    )
    X_teams = teams[team_emb_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values

    sim_matrix = cosine_similarity(X_players, X_teams)

    rows = []

    for i, player in players.iterrows():
        for j, team in teams.iterrows():
            if exclude_current_team and int(player["team_id"]) == int(team["team_id"]):
                continue

            rows.append(
                {
                    "player_id": player["player_id"],
                    "player_name": player["player_name"],
                    "player_current_team_id": player["team_id"],
                    "player_current_team_name": player["team_name"],
                    "player_season_name": player["season_name"],
                    "player_competition_name": player["competition_name"],
                    "player_n_events": player["n_events"],
                    "player_n_matches": player["n_matches"],
                    "candidate_team_id": team["team_id"],
                    "candidate_team_name": team["team_name"],
                    "candidate_team_season_name": team["season_name"],
                    "candidate_team_competition_name": team["competition_name"],
                    "candidate_team_n_players": team["n_players"],
                    "candidate_team_total_events": team["total_events"],
                    "cosine_similarity": sim_matrix[i, j],
                }
            )

    out = pd.DataFrame(rows)

    out["fit_rank_for_player"] = (
        out.groupby(
            [
                "player_id",
                "player_current_team_id",
                "player_season_name",
                "player_competition_name",
            ]
        )["cosine_similarity"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    out = out.sort_values(
        ["player_name", "fit_rank_for_player"],
        ascending=[True, True],
    ).reset_index(drop=True)

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    out.to_csv(output_csv, index=False)

    print(f"Saved player-team fit table: {output_csv}")
    print(f"Players: {players['player_id'].nunique()}")
    print(f"Teams: {teams['team_id'].nunique()}")
    print(f"Rows: {len(out)}")

    print("\nPreview:")
    print(out.head(20).to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--player-csv", required=True)
    parser.add_argument("--team-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument(
        "--exclude-current-team",
        action="store_true",
        help="Exclude the player's current team from candidate teams.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    compute_player_team_fit(
        player_csv=args.player_csv,
        team_csv=args.team_csv,
        output_csv=args.output_csv,
        exclude_current_team=args.exclude_current_team,
    )


if __name__ == "__main__":
    main()
