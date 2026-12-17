import argparse
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

PERIOD_ORDER = {"1H": 0, "2H": 1, "E1": 2, "E2": 3, "P": 4}


def convert_timestamp(ts: pd.Series) -> pd.Series:
    if ts.dtype == "object" or str(ts.dtype).startswith("string"):
        td = pd.to_timedelta(ts, errors="coerce")
        return (td.dt.total_seconds() * 1000).fillna(0).round().astype("int64")
    return pd.to_numeric(ts, errors="coerce").fillna(0).round().astype("int64")


def safe_flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col].fillna(0).astype(int)
    return pd.Series(0, index=df.index, dtype=int)


def normalize_event_type(df: pd.DataFrame) -> pd.Series:
    e = df["type_primary"].astype(str).copy()

    e = np.where(safe_flag(df, "defensive_duel").astype(bool), "defensive_duel", e)
    e = np.where(safe_flag(df, "offensive_duel").astype(bool), "offensive_duel", e)
    e = np.where(safe_flag(df, "aerial_duel").astype(bool), "aerial_duel", e)
    e = np.where(safe_flag(df, "loose_ball_duel").astype(bool), "loose_ball_duel", e)
    e = np.where(safe_flag(df, "dribble").astype(bool), "dribble", e)

    e = np.where(safe_flag(df, "cross").astype(bool), "cross", e)
    e = np.where(safe_flag(df, "long_pass").astype(bool), "long_pass", e)
    e = np.where(safe_flag(df, "carry").astype(bool), "carry", e)

    if "shot_body_part" in df.columns:
        body = df["shot_body_part"].astype(str)
        e = np.where(body == "head_or_other", "head_shot", e)
        e = np.where(body == "right_foot", "right_foot_shot", e)
        e = np.where(body == "left_foot", "left_foot_shot", e)
        e = np.where(
            (pd.Series(e, index=df.index) == "shot") & df["shot_body_part"].isna(),
            "right_foot_shot",
            e,
        )

    e = np.where(safe_flag(df, "save").astype(bool), "save", e)
    e = np.where(safe_flag(df, "yellow_card").astype(bool), "yellow_card", e)
    e = np.where(safe_flag(df, "red_card").astype(bool), "red_card", e)

    return pd.Series(e, index=df.index, name="event_type")


def add_derived_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    goal_flag = safe_flag(df, "goal") | safe_flag(df, "shot_is_goal")
    yellow_flag = safe_flag(df, "yellow_card")
    red_flag = safe_flag(df, "red_card")
    pass_accurate = safe_flag(df, "pass_accurate")

    df["is_pass"] = df["event_type"].isin(["pass", "long_pass", "cross"]).astype(int)
    df["is_long_pass"] = (df["event_type"] == "long_pass").astype(int)
    df["is_cross"] = (df["event_type"] == "cross").astype(int)
    df["is_carry"] = (df["event_type"] == "carry").astype(int)
    df["is_dribble"] = (df["event_type"] == "dribble").astype(int)
    df["is_shot"] = (
        df["event_type"]
        .isin(["right_foot_shot", "left_foot_shot", "head_shot"])
        .astype(int)
    )

    df["is_duel"] = (
        df["event_type"]
        .isin(["defensive_duel", "offensive_duel", "aerial_duel", "loose_ball_duel"])
        .astype(int)
    )
    df["is_def_duel"] = (df["event_type"] == "defensive_duel").astype(int)
    df["is_off_duel"] = (df["event_type"] == "offensive_duel").astype(int)
    df["is_aerial_duel"] = (df["event_type"] == "aerial_duel").astype(int)

    df["is_recovery_like"] = (
        safe_flag(df, "ground_duel_kept_possession")
        | safe_flag(df, "ground_duel_recovered_possession")
        | safe_flag(df, "ground_duel_progressed_with_ball")
        | (df["event_type"] == "interception").astype(int)
    ).astype(int)

    df["goal_flag"] = goal_flag.astype(int)
    df["yellow_flag"] = yellow_flag.astype(int)
    df["red_flag"] = red_flag.astype(int)
    df["pass_accurate_flag"] = ((df["is_pass"] == 1) & (pass_accurate == 1)).astype(int)

    df["is_wide_action"] = ((df["y"] <= 20) | (df["y"] >= 80)).astype(int)
    df["is_central_action"] = ((df["y"] >= 40) & (df["y"] <= 60)).astype(int)
    df["is_final_third_action"] = (df["x"] >= 67).astype(int)
    df["is_attacking_half_action"] = (df["x"] >= 50).astype(int)

    df["end_x"] = df.groupby("match_id")["x"].shift(-1)
    df["end_y"] = df.groupby("match_id")["y"].shift(-1)

    same_team_next = df.groupby("match_id")["team_id"].shift(-1) == df["team_id"]
    same_match_next = df.groupby("match_id")["match_id"].shift(-1) == df["match_id"]

    df["same_team_next"] = (same_team_next & same_match_next).fillna(False)
    df["dx"] = (df["end_x"] - df["x"]).where(df["same_team_next"], np.nan)
    df["dy"] = (df["end_y"] - df["y"]).where(df["same_team_next"], np.nan)

    df["forward_progress"] = df["dx"].clip(lower=0)
    df["progressive_action"] = (df["forward_progress"] >= 10).astype(int)

    return df


def assign_possessions(df: pd.DataFrame) -> pd.DataFrame:
    df = (
        df.sort_values(
            ["match_id", "_period_order", "minute", "second", "match_timestamp", "id"]
        )
        .reset_index(drop=True)
        .copy()
    )

    prev_match = df["match_id"].shift(1)
    prev_team = df["team_id"].shift(1)

    possession_start = (
        (df["match_id"] != prev_match) | (df["team_id"] != prev_team)
    ).astype(int)

    df["possession_id"] = possession_start.groupby(df["match_id"]).cumsum()
    return df


def clean_value(v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


def safe_div(num, den):
    if den == 0 or pd.isna(den):
        return None
    return num / den


def summarize_style_metrics(df: pd.DataFrame, source: str = "") -> Dict:
    event_count = len(df)
    match_count = int(df["match_id"].nunique())
    possessions = df[["match_id", "possession_id"]].drop_duplicates().shape[0]

    passes = int(df["is_pass"].sum())
    accurate_passes = int(df["pass_accurate_flag"].sum())
    long_passes = int(df["is_long_pass"].sum())
    crosses = int(df["is_cross"].sum())
    carries = int(df["is_carry"].sum())
    dribbles = int(df["is_dribble"].sum())
    shots = int(df["is_shot"].sum())
    duels = int(df["is_duel"].sum())
    defensive_duels = int(df["is_def_duel"].sum())
    offensive_duels = int(df["is_off_duel"].sum())
    aerial_duels = int(df["is_aerial_duel"].sum())
    recoveries = int(df["is_recovery_like"].sum())
    yellow_cards = int(df["yellow_flag"].sum())
    red_cards = int(df["red_flag"].sum())
    wide_actions = int(df["is_wide_action"].sum())
    central_actions = int(df["is_central_action"].sum())
    final_third_actions = int(df["is_final_third_action"].sum())
    attacking_half_actions = int(df["is_attacking_half_action"].sum())
    progressive_actions = int(df["progressive_action"].sum())
    sum_forward_progress = float(df["forward_progress"].fillna(0).sum())
    goals = int(df["goal_flag"].sum())

    poss = df.groupby(["match_id", "possession_id"], as_index=False).agg(
        possession_events=("id", "count"),
        possession_passes=("is_pass", "sum"),
        possession_carries=("is_carry", "sum"),
        possession_shots=("is_shot", "sum"),
        possession_progressive=("progressive_action", "sum"),
    )

    profile = {
        "source": source,
        "matches": match_count,
        "events": event_count,
        "possessions": possessions,
        "passes": passes,
        "accurate_passes": accurate_passes,
        "long_passes": long_passes,
        "crosses": crosses,
        "carries": carries,
        "dribbles": dribbles,
        "shots": shots,
        "goals": goals,
        "duels": duels,
        "defensive_duels": defensive_duels,
        "offensive_duels": offensive_duels,
        "aerial_duels": aerial_duels,
        "recoveries": recoveries,
        "yellow_cards": yellow_cards,
        "red_cards": red_cards,
        "wide_actions": wide_actions,
        "central_actions": central_actions,
        "final_third_actions": final_third_actions,
        "attacking_half_actions": attacking_half_actions,
        "progressive_actions": progressive_actions,
        "sum_forward_progress": sum_forward_progress,
        "pass_accuracy": safe_div(accurate_passes, passes),
        "long_pass_pct": safe_div(long_passes, passes),
        "cross_pct_of_passes": safe_div(crosses, passes),
        "carry_share": safe_div(carries, event_count),
        "dribble_share": safe_div(dribbles, event_count),
        "shot_share": safe_div(shots, event_count),
        "duel_share": safe_div(duels, event_count),
        "defensive_duel_share": safe_div(defensive_duels, event_count),
        "offensive_duel_share": safe_div(offensive_duels, event_count),
        "aerial_duel_share": safe_div(aerial_duels, event_count),
        "recovery_share": safe_div(recoveries, event_count),
        "progressive_action_rate": safe_div(progressive_actions, event_count),
        "forward_progress_per_action": safe_div(sum_forward_progress, event_count),
        "wide_action_share": safe_div(wide_actions, event_count),
        "central_action_share": safe_div(central_actions, event_count),
        "final_third_action_share": safe_div(final_third_actions, event_count),
        "attacking_half_action_share": safe_div(attacking_half_actions, event_count),
        "passes_per_match": safe_div(passes, match_count),
        "shots_per_match": safe_div(shots, match_count),
        "goals_per_match": safe_div(goals, match_count),
        "duels_per_match": safe_div(duels, match_count),
        "recoveries_per_match": safe_div(recoveries, match_count),
        "progressive_actions_per_match": safe_div(progressive_actions, match_count),
        "forward_progress_per_match": safe_div(sum_forward_progress, match_count),
        "passes_per_possession": safe_div(passes, possessions),
        "shots_per_possession": safe_div(shots, possessions),
        "directness_forward_progress_per_possession": safe_div(
            sum_forward_progress, possessions
        ),
        "shot_per_100_passes": safe_div(100.0 * shots, passes),
        "goal_per_shot": safe_div(goals, shots),
        "avg_possession_events": float(poss["possession_events"].mean())
        if not poss.empty
        else None,
        "median_possession_events": float(poss["possession_events"].median())
        if not poss.empty
        else None,
        "avg_passes_per_possession_from_table": float(poss["possession_passes"].mean())
        if not poss.empty
        else None,
        "avg_carries_per_possession": float(poss["possession_carries"].mean())
        if not poss.empty
        else None,
        "avg_progressive_actions_per_possession": float(
            poss["possession_progressive"].mean()
        )
        if not poss.empty
        else None,
        "possession_shot_rate": float((poss["possession_shots"] > 0).mean())
        if not poss.empty
        else None,
    }

    return {k: clean_value(v) for k, v in profile.items()}


def build_player_profiles(
    events_path: str, output_dir: str, min_events: int = 500
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_feather(events_path)

    required_cols = [
        "id",
        "match_id",
        "team_id",
        "team_name",
        "player_id",
        "player_name",
        "opponent_team_id",
        "opponent_team_name",
        "match_period",
        "minute",
        "second",
        "match_timestamp",
        "type_primary",
        "x",
        "y",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "" in df.columns:
        df = df.drop(columns=[""])

    df = df.copy()

    if "season_name" not in df.columns:
        df["season_name"] = "unknown_season"

    if "competition_name" not in df.columns:
        df["competition_name"] = "unknown_competition"

    df["match_period"] = df["match_period"].fillna("1H")
    df["_period_order"] = df["match_period"].map(PERIOD_ORDER).fillna(99).astype(int)
    df["minute"] = pd.to_numeric(df["minute"], errors="coerce").fillna(0).astype(int)
    df["second"] = pd.to_numeric(df["second"], errors="coerce").fillna(0).astype(int)
    df["match_timestamp"] = convert_timestamp(df["match_timestamp"])

    df["player_name"] = df["player_name"].fillna("unknown")
    df["team_name"] = df["team_name"].fillna("unknown")
    df["season_name"] = df["season_name"].fillna("unknown_season")
    df["competition_name"] = df["competition_name"].fillna("unknown_competition")

    df = df[
        (df["player_id"].notna())
        & (df["player_name"].notna())
        & (df["player_name"] != "unknown")
    ]

    df["x"] = pd.to_numeric(df["x"], errors="coerce").clip(0, 100).fillna(50)
    df["y"] = pd.to_numeric(df["y"], errors="coerce").clip(0, 100).fillna(50)

    df = df.sort_values(
        ["match_id", "_period_order", "minute", "second", "match_timestamp", "id"]
    ).reset_index(drop=True)

    df["event_type"] = normalize_event_type(df)
    df = add_derived_flags(df)
    df = assign_possessions(df)

    profiles: List[Dict] = []

    group_cols = ["player_id", "team_id", "season_name"]

    for (player_id, team_id, season_name), group in df.groupby(group_cols, dropna=True):
        group = group.copy()

        if len(group) < min_events:
            continue

        player_name = str(group["player_name"].mode().iloc[0])
        team_name = str(group["team_name"].mode().iloc[0])
        competition_name = str(group["competition_name"].mode().iloc[0])

        print(
            f"Processing {player_name} | {team_name} | {season_name} | events={len(group)}"
        )

        profile = {
            "player_id": int(player_id),
            "player_name": player_name,
            "team_id": int(team_id),
            "team_name": team_name,
            "season_name": str(season_name),
            "competition_name": competition_name,
            "profile_type": "player_team_season",
            "n_events": int(len(group)),
            "n_matches": int(group["match_id"].nunique()),
        }

        profile.update(
            summarize_style_metrics(
                group,
                source=f"{player_name} | {team_name} | {season_name}",
            )
        )

        safe_team = str(team_name).replace(" ", "_").replace("/", "_")
        safe_season = str(season_name).replace("/", "_")

        out_path = os.path.join(
            output_dir,
            f"player_{int(player_id)}_{safe_team}_{safe_season}.json",
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)

        profiles.append(profile)

    if not profiles:
        raise RuntimeError(
            f"No player profiles created. Try lowering --min-events below {min_events}."
        )

    summary_df = (
        pd.DataFrame(profiles)
        .sort_values(
            ["team_name", "season_name", "n_events", "player_name"],
            ascending=[True, True, False, True],
        )
        .reset_index(drop=True)
    )

    summary_csv = os.path.join(output_dir, "player_profiles_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    print(f"\nSaved {len(summary_df)} player-team-season profiles to: {output_dir}")
    print(f"Saved summary CSV: {summary_csv}")

    return summary_df


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build player-team-season behavioural profiles for embeddings."
    )
    parser.add_argument("--events-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--min-events", type=int, default=500)
    return parser.parse_args()


def main():
    args = parse_args()
    build_player_profiles(
        events_path=args.events_path,
        output_dir=args.output_dir,
        min_events=args.min_events,
    )


if __name__ == "__main__":
    main()
