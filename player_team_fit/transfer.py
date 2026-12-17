import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def load_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def get_embedding_cols(df):
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("No embedding columns found.")
    return emb_cols


def unique_match(df, column, value):
    exact = (
        df[column].astype("string").str.strip().str.casefold()
        == value.strip().casefold()
    )
    rows = df.loc[exact]
    if len(rows) != 1:
        raise ValueError(
            f"{value!r} matched {len(rows)} rows in {column}. Filter to one competition and season and use an unambiguous full name."
        )
    return rows.iloc[0]


def simulate_transfer(
    player_csv,
    team_csv,
    target_team,
    incoming_player,
    outgoing_player,
    output_csv,
):
    players = load_csv(player_csv)
    teams = load_csv(team_csv)

    emb_cols = get_embedding_cols(players)

    missing_team_emb = [c for c in emb_cols if c not in teams.columns]
    if missing_team_emb:
        raise ValueError(f"Team file missing embedding columns: {missing_team_emb}")

    target_team_row = unique_match(teams, "team_name", target_team)
    incoming = unique_match(players, "player_name", incoming_player)
    outgoing = unique_match(players, "player_name", outgoing_player)
    if outgoing["team_id"] != target_team_row["team_id"]:
        raise ValueError("Outgoing player must belong to the target team.")
    if incoming["team_id"] == target_team_row["team_id"]:
        raise ValueError("Incoming player already belongs to the target team.")
    for key in ("season_name", "competition_name"):
        if key in players and key in teams and outgoing[key] != target_team_row[key]:
            raise ValueError(f"Outgoing profile does not match the team's {key}.")

    team_emb = target_team_row[emb_cols].values.astype(float)
    incoming_emb = incoming[emb_cols].values.astype(float)
    outgoing_emb = outgoing[emb_cols].values.astype(float)

    total_events = float(target_team_row["total_events"])
    outgoing_events = float(outgoing["n_events"])
    incoming_events = float(incoming["n_events"])

    counts = [total_events, outgoing_events, incoming_events]
    if (
        not np.isfinite(counts).all()
        or min(counts) <= 0
        or outgoing_events > total_events
    ):
        raise ValueError("Invalid event totals.")
    # Keep the original denominator to match the dissertation experiment.
    outgoing_weight = outgoing_events / total_events
    incoming_weight = incoming_events / total_events

    simulated_emb = (
        team_emb - outgoing_weight * outgoing_emb + incoming_weight * incoming_emb
    )

    original_vs_sim = cosine_similarity(
        team_emb.reshape(1, -1),
        simulated_emb.reshape(1, -1),
    )[0][0]

    incoming_fit_before = cosine_similarity(
        incoming_emb.reshape(1, -1),
        team_emb.reshape(1, -1),
    )[0][0]

    incoming_fit_after = cosine_similarity(
        incoming_emb.reshape(1, -1),
        simulated_emb.reshape(1, -1),
    )[0][0]

    outgoing_fit_before = cosine_similarity(
        outgoing_emb.reshape(1, -1),
        team_emb.reshape(1, -1),
    )[0][0]

    shift_size = float(np.linalg.norm(simulated_emb - team_emb))

    row = {
        "target_team_id": target_team_row["team_id"],
        "target_team_name": target_team_row["team_name"],
        "season_name": target_team_row.get("season_name", ""),
        "incoming_player_id": incoming["player_id"],
        "incoming_player_name": incoming["player_name"],
        "incoming_current_team": incoming["team_name"],
        "incoming_events": incoming_events,
        "outgoing_player_id": outgoing["player_id"],
        "outgoing_player_name": outgoing["player_name"],
        "outgoing_current_team": outgoing["team_name"],
        "outgoing_events": outgoing_events,
        "team_total_events": total_events,
        "incoming_weight": incoming_weight,
        "outgoing_weight": outgoing_weight,
        "incoming_fit_before": incoming_fit_before,
        "incoming_fit_after": incoming_fit_after,
        "outgoing_fit_before": outgoing_fit_before,
        "team_identity_similarity_before_after": original_vs_sim,
        "team_identity_shift_size": shift_size,
    }

    for i, v in enumerate(simulated_emb):
        row[f"sim_emb_{i}"] = v

    out = pd.DataFrame([row])

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    out.to_csv(output_csv, index=False)

    print("\nTransfer simulation result:")
    print(
        out[
            [
                "target_team_name",
                "incoming_player_name",
                "outgoing_player_name",
                "incoming_fit_before",
                "outgoing_fit_before",
                "team_identity_similarity_before_after",
                "team_identity_shift_size",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved: {output_csv}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--player-csv", required=True)
    parser.add_argument("--team-csv", required=True)
    parser.add_argument("--target-team", required=True)
    parser.add_argument("--incoming-player", required=True)
    parser.add_argument("--outgoing-player", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    simulate_transfer(
        player_csv=args.player_csv,
        team_csv=args.team_csv,
        target_team=args.target_team,
        incoming_player=args.incoming_player,
        outgoing_player=args.outgoing_player,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
