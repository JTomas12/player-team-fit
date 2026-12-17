# raw_to_tabular_lem_with_embeddings.py

import argparse
import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .model import EVENT_VARS, LEMTokenizer

TOKENIZER = LEMTokenizer()

DEFAULT_SEQ_LEN = 3
DEFAULT_N_FILES = 4

PERIOD_ORDER = {
    "1H": 0,
    "2H": 1,
    "E1": 2,
    "E2": 3,
    "P": 4,
}


# =========================================================
# General helpers
# =========================================================


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.strip("`").str.strip()
    return df


def convert_timestamp(ts: pd.Series) -> pd.Series:
    if ts.dtype == "object" or str(ts.dtype).startswith("string"):
        td = pd.to_timedelta(ts, errors="coerce")
        return (td.dt.total_seconds() * 1000).fillna(0).round().astype("int64")

    return pd.to_numeric(ts, errors="coerce").fillna(0).round().astype("int64")


def safe_flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    return pd.Series(0, index=df.index, dtype=int)


def get_embedding_cols(df: pd.DataFrame) -> List[str]:
    emb_cols = [c for c in df.columns if c.startswith("emb_")]

    if not emb_cols:
        raise ValueError("No embedding columns found. Expected emb_0, emb_1, ...")

    return sorted(emb_cols, key=lambda c: int(c.replace("emb_", "")))


def infer_file_season_id(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    return int(stem)


def normalize_int_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df = df.copy()

    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =========================================================
# Metadata
# =========================================================


def find_first_existing_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_metadata(
    seasons_csv: Optional[str],
    competitions_csv: Optional[str],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    seasons = None
    competitions = None

    if seasons_csv:
        seasons = pd.read_csv(seasons_csv)
        seasons = clean_columns(seasons)

    if competitions_csv:
        competitions = pd.read_csv(competitions_csv)
        competitions = clean_columns(competitions)

    return seasons, competitions


def add_season_competition_metadata(
    df: pd.DataFrame,
    events_path: str,
    seasons: Optional[pd.DataFrame],
    competitions: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """
    Adds:
      - season_id
      - season_name
      - competition_id
      - competition_name

    The season_id is inferred from the event file name:
      events/188980.feather -> season_id = 188980

    Then seasons.csv is used to find competition_id and season name.
    competitions.csv is used to find competition name.
    """
    df = df.copy()

    file_season_id = infer_file_season_id(events_path)

    season_id = file_season_id
    season_name = None
    competition_id = None
    competition_name = None

    if seasons is not None:
        season_id_col = find_first_existing_col(seasons, ["wy_id", "season_id", "id"])
        season_name_col = find_first_existing_col(seasons, ["name", "season_name"])
        competition_id_col = find_first_existing_col(
            seasons, ["competition_id", "competition_wy_id"]
        )

        if season_id_col is not None:
            season_row = seasons[
                pd.to_numeric(seasons[season_id_col], errors="coerce") == file_season_id
            ]

            if not season_row.empty:
                row = season_row.iloc[0]

                season_id = int(row[season_id_col])

                if season_name_col is not None:
                    season_name = str(row[season_name_col])

                if competition_id_col is not None:
                    competition_id = int(row[competition_id_col])

    if competitions is not None and competition_id is not None:
        comp_id_col = find_first_existing_col(
            competitions, ["wy_id", "competition_id", "id"]
        )
        comp_name_col = find_first_existing_col(
            competitions, ["name", "competition_name"]
        )

        if comp_id_col is not None:
            comp_row = competitions[
                pd.to_numeric(competitions[comp_id_col], errors="coerce")
                == competition_id
            ]

            if not comp_row.empty and comp_name_col is not None:
                competition_name = str(comp_row.iloc[0][comp_name_col])

    if season_name is None:
        season_name = (
            str(df["season_name"].iloc[0])
            if "season_name" in df.columns
            else f"season_{season_id}"
        )

    if competition_id is None:
        if "competition_id" in df.columns:
            competition_id = int(
                pd.to_numeric(df["competition_id"], errors="coerce").dropna().iloc[0]
            )
        else:
            raise ValueError(
                f"Could not infer competition_id for {events_path}. "
                f"Check seasons.csv contains season_id/wy_id={file_season_id}."
            )

    if competition_name is None:
        competition_name = (
            str(df["competition_name"].iloc[0])
            if "competition_name" in df.columns
            else f"competition_{competition_id}"
        )

    df["season_id"] = int(season_id)
    df["season_name"] = str(season_name)
    df["competition_id"] = int(competition_id)
    df["competition_name"] = str(competition_name)

    return df


# =========================================================
# Event normalization
# =========================================================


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

        e_series = pd.Series(e, index=df.index)
        e = np.where(
            (e_series == "shot") & df["shot_body_part"].isna(),
            "right_foot_shot",
            e,
        )

    e = np.where(safe_flag(df, "save").astype(bool), "save", e)

    e = np.where(safe_flag(df, "yellow_card").astype(bool), "yellow_card", e)
    e = np.where(safe_flag(df, "infraction_yellow_card").astype(bool), "yellow_card", e)

    e = np.where(safe_flag(df, "red_card").astype(bool), "red_card", e)
    e = np.where(safe_flag(df, "infraction_red_card").astype(bool), "red_card", e)

    return pd.Series(e, index=df.index, name="e")


def compute_success_a(df: pd.DataFrame, e: pd.Series) -> pd.Series:
    a = pd.Series(0, index=df.index, dtype=np.int16)

    if "pass_accurate" in df.columns:
        a.loc[
            e.isin(["pass", "long_pass", "cross"])
            & (safe_flag(df, "pass_accurate") == 1)
        ] = 1

    if "shot_is_goal" in df.columns:
        is_shot = e.isin(["right_foot_shot", "left_foot_shot", "head_shot"])
        a.loc[is_shot & (safe_flag(df, "shot_is_goal") == 1)] = 1

    for col in [
        "ground_duel_kept_possession",
        "ground_duel_recovered_possession",
        "ground_duel_progressed_with_ball",
    ]:
        if col in df.columns:
            a.loc[safe_flag(df, col) == 1] = 1

    a.loc[e == "carry"] = 1

    return a.astype(np.int16)


# =========================================================
# h flag / team side logic
# =========================================================


def add_h_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    If real home_team_id is unavailable:
      h = 1 for the first team that appears in each match
      h = 0 for the other team

    This is a stable side flag, not necessarily true home/away.
    """
    df = df.copy()

    if "h" in df.columns:
        df["h"] = (
            pd.to_numeric(df["h"], errors="coerce")
            .fillna(0)
            .clip(0, 1)
            .astype(np.int16)
        )
        return df

    if "home_team_id" in df.columns:
        df["h"] = (
            pd.to_numeric(df["team_id"], errors="coerce")
            == pd.to_numeric(df["home_team_id"], errors="coerce")
        ).astype(np.int16)
        return df

    first_team_by_match = (
        df.sort_values(
            ["match_id", "_period_order", "minute", "second", "match_timestamp", "id"]
        )
        .groupby("match_id")["team_id"]
        .first()
    )

    df["_side_a_team_id"] = df["match_id"].map(first_team_by_match)
    df["h"] = (df["team_id"] == df["_side_a_team_id"]).astype(np.int16)

    return df


def add_team_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required = ["team_id", "opponent_team_id"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns needed for team/opposition logic: {missing}")

    df["acting_team_id"] = pd.to_numeric(df["team_id"], errors="coerce").astype("Int64")
    df["opposition_team_id"] = pd.to_numeric(
        df["opponent_team_id"], errors="coerce"
    ).astype("Int64")

    return df


# =========================================================
# Embeddings
# =========================================================


def load_team_embeddings(path: str) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_csv(path)
    df = clean_columns(df)

    required = ["team_id", "season_id", "competition_id"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Team embeddings missing required columns: {missing}")

    emb_cols = get_embedding_cols(df)

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required)

    df["team_id"] = df["team_id"].astype("Int64")
    df["season_id"] = df["season_id"].astype(int)
    df["competition_id"] = df["competition_id"].astype(int)

    keep = required + emb_cols

    df = df[keep].drop_duplicates(
        subset=["team_id", "season_id", "competition_id"],
        keep="first",
    )

    return df, emb_cols


def load_player_embeddings(path: str) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_csv(path)
    df = clean_columns(df)

    required = ["player_id", "team_id", "season_id", "competition_id"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Player embeddings missing required columns: {missing}")

    emb_cols = get_embedding_cols(df)

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required)

    df["player_id"] = df["player_id"].astype("Int64")
    df["team_id"] = df["team_id"].astype("Int64")
    df["season_id"] = df["season_id"].astype(int)
    df["competition_id"] = df["competition_id"].astype(int)

    keep = required + emb_cols

    df = df[keep].drop_duplicates(
        subset=["player_id", "team_id", "season_id", "competition_id"],
        keep="first",
    )

    return df, emb_cols


def add_embeddings(
    df: pd.DataFrame,
    team_embeddings: pd.DataFrame,
    player_embeddings: pd.DataFrame,
    emb_cols: List[str],
) -> pd.DataFrame:
    df = df.copy()

    global_team_avg = (
        team_embeddings[emb_cols].replace([np.inf, -np.inf], np.nan).mean().fillna(0)
    )

    global_player_avg = (
        player_embeddings[emb_cols].replace([np.inf, -np.inf], np.nan).mean().fillna(0)
    )

    # -----------------------------
    # Acting team embedding
    # -----------------------------
    team_map = team_embeddings.rename(
        columns={
            "team_id": "acting_team_id",
            **{c: f"team_{c}" for c in emb_cols},
        }
    )

    df = df.merge(
        team_map,
        on=["acting_team_id", "season_id", "competition_id"],
        how="left",
    )

    # -----------------------------
    # Opposition team embedding
    # -----------------------------
    opp_map = team_embeddings.rename(
        columns={
            "team_id": "opposition_team_id",
            **{c: f"opp_{c}" for c in emb_cols},
        }
    )

    df = df.merge(
        opp_map,
        on=["opposition_team_id", "season_id", "competition_id"],
        how="left",
    )

    # -----------------------------
    # Acting player embedding
    # -----------------------------
    player_map = player_embeddings.rename(
        columns={
            "team_id": "acting_team_id",
            **{c: f"player_{c}" for c in emb_cols},
        }
    )

    df = df.merge(
        player_map,
        on=["player_id", "acting_team_id", "season_id", "competition_id"],
        how="left",
    )

    team_cols = [f"team_{c}" for c in emb_cols]
    opp_cols = [f"opp_{c}" for c in emb_cols]
    player_cols = [f"player_{c}" for c in emb_cols]

    for src_col, out_col in zip(emb_cols, team_cols):
        df[out_col] = df[out_col].fillna(global_team_avg[src_col])

    for src_col, out_col in zip(emb_cols, opp_cols):
        df[out_col] = df[out_col].fillna(global_team_avg[src_col])

    for src_col, player_col, team_col in zip(emb_cols, player_cols, team_cols):
        df[player_col] = df[player_col].fillna(df[team_col])
        df[player_col] = df[player_col].fillna(global_player_avg[src_col])

    all_embedding_cols = team_cols + opp_cols + player_cols

    df[all_embedding_cols] = (
        df[all_embedding_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .astype(np.float32)
    )

    return df


# =========================================================
# Event file -> LEM event table
# =========================================================


def load_events_file(
    events_path: str,
    seasons: Optional[pd.DataFrame],
    competitions: Optional[pd.DataFrame],
) -> pd.DataFrame:
    df = pd.read_feather(events_path)
    df = clean_columns(df)

    if "" in df.columns:
        df = df.drop(columns=[""])

    required = [
        "id",
        "match_id",
        "match_period",
        "minute",
        "second",
        "match_timestamp",
        "type_primary",
        "x",
        "y",
        "team_id",
        "opponent_team_id",
        "player_id",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"{events_path} missing required columns: {missing}")

    df = add_season_competition_metadata(
        df=df,
        events_path=events_path,
        seasons=seasons,
        competitions=competitions,
    )

    for c in ["id", "match_id", "team_id", "opponent_team_id", "player_id"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["id", "match_id", "team_id", "opponent_team_id"])

    df["id"] = df["id"].astype(np.int64)
    df["match_id"] = df["match_id"].astype(np.int64)
    df["team_id"] = df["team_id"].astype("Int64")
    df["opponent_team_id"] = df["opponent_team_id"].astype("Int64")
    df["player_id"] = df["player_id"].astype("Int64")

    df["season_id"] = pd.to_numeric(df["season_id"], errors="coerce").astype(int)
    df["competition_id"] = pd.to_numeric(df["competition_id"], errors="coerce").astype(
        int
    )

    df["match_period"] = df["match_period"].fillna("1H").astype(str)
    df["_period_order"] = df["match_period"].map(PERIOD_ORDER).fillna(99).astype(int)

    df["minute"] = pd.to_numeric(df["minute"], errors="coerce").fillna(0).astype(int)
    df["second"] = pd.to_numeric(df["second"], errors="coerce").fillna(0).astype(int)
    df["match_timestamp"] = convert_timestamp(df["match_timestamp"])

    df["x"] = (
        pd.to_numeric(df["x"], errors="coerce")
        .round()
        .clip(0, 100)
        .fillna(50)
        .astype(np.int16)
    )
    df["y"] = (
        pd.to_numeric(df["y"], errors="coerce")
        .round()
        .clip(0, 100)
        .fillna(50)
        .astype(np.int16)
    )

    df = df.sort_values(
        ["match_id", "_period_order", "minute", "second", "match_timestamp", "id"]
    ).reset_index(drop=True)

    df = add_h_flag(df)
    df = add_team_identity_columns(df)

    return df


def build_lem_event_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    e = normalize_event_type(df)
    a = compute_success_a(df, e)

    sec_abs = (
        df["_period_order"].astype(float) * 10000
        + df["minute"].astype(float) * 60
        + df["second"].astype(float)
    )

    t_raw = sec_abs.groupby(df["match_id"]).diff().fillna(0)
    t = t_raw.clip(lower=0, upper=100).round().astype(np.int16)

    goal_flag = safe_flag(df, "goal") | safe_flag(df, "shot_is_goal")
    yellow_flag = safe_flag(df, "yellow_card") | safe_flag(df, "infraction_yellow_card")
    red_flag = safe_flag(df, "red_card") | safe_flag(df, "infraction_red_card")

    h = df["h"].astype(np.int16)

    hg_now = ((goal_flag == 1) & (h == 1)).groupby(df["match_id"]).cumsum()
    ag_now = ((goal_flag == 1) & (h == 0)).groupby(df["match_id"]).cumsum()

    hy_now = ((yellow_flag == 1) & (h == 1)).groupby(df["match_id"]).cumsum()
    ay_now = ((yellow_flag == 1) & (h == 0)).groupby(df["match_id"]).cumsum()

    hr_now = ((red_flag == 1) & (h == 1)).groupby(df["match_id"]).cumsum()
    ar_now = ((red_flag == 1) & (h == 0)).groupby(df["match_id"]).cumsum()

    p_now = df["_period_order"].clip(0, 100).astype(int)

    out = pd.DataFrame(
        {
            "id": df["id"].astype(np.int64),
            "match_id": df["match_id"].astype(np.int64),
            "season_id": df["season_id"].astype(int),
            "season_name": df["season_name"].astype(str),
            "competition_id": df["competition_id"].astype(int),
            "competition_name": df["competition_name"].astype(str),
            "acting_team_id": df["acting_team_id"].astype("Int64"),
            "opposition_team_id": df["opposition_team_id"].astype("Int64"),
            "player_id": df["player_id"].astype("Int64"),
            "h": h,
            "e": e.astype(str),
            "x": df["x"].astype(np.int16),
            "y": df["y"].astype(np.int16),
            "t": t,
            "a": a,
            "p": p_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "m": df["minute"]
            .groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "s": df["second"]
            .groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "hg": hg_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "ag": ag_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "hr": hr_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "ar": ar_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "hy": hy_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
            "ay": ay_now.groupby(df["match_id"])
            .shift(1)
            .fillna(0)
            .astype(np.int16)
            .clip(0, 100),
        }
    )

    return out


# =========================================================
# LEM event table -> tabular rows
# =========================================================


def build_tabular_with_embeddings(
    df: pd.DataFrame,
    seq_len: int,
    emb_cols: List[str],
) -> pd.DataFrame:
    data = df.copy()

    data["e"] = TOKENIZER.encode_event_types(data["e"])
    data = data[data["e"].notna()].copy()

    embedding_cols = (
        [f"team_{c}" for c in emb_cols]
        + [f"opp_{c}" for c in emb_cols]
        + [f"player_{c}" for c in emb_cols]
    )

    for i in range(1, seq_len + 1):
        ctx = data.shift(i).fillna(TOKENIZER.UNK_TOKEN_ID)

        ctx.loc[
            ctx["match_id"] != data["match_id"],
            EVENT_VARS,
        ] = TOKENIZER.UNK_TOKEN_ID

        ctx = ctx[EVENT_VARS].add_prefix(f"c{i}_").astype(np.int16)

        data = pd.concat([data, ctx], axis=1)

    chunks = []

    id_cols_to_drop = [
        "id",
        "season_name",
        "competition_name",
    ]

    for i, target_var in enumerate(EVENT_VARS):
        edit = data.copy()

        edit["target"] = edit[target_var].clip(0, 100)

        # Same masking logic as the original LEM.
        edit[EVENT_VARS[i:]] = TOKENIZER.UNK_TOKEN_ID

        edit = edit.drop(columns=[c for c in id_cols_to_drop if c in edit.columns])

        chunks.append(edit)

    tab = pd.concat(chunks, axis=0, ignore_index=True)

    tab = tab.replace([np.inf, -np.inf], np.nan)
    tab = tab.dropna()

    feature_cols = [c for c in tab.columns if c not in ["match_id", "target"]]

    tab["match_id"] = (
        pd.to_numeric(tab["match_id"], errors="coerce").fillna(-1).astype(np.int64)
    )
    tab["target"] = (
        pd.to_numeric(tab["target"], errors="coerce").fillna(-1).astype(np.int64)
    )

    for c in feature_cols:
        tab[c] = pd.to_numeric(tab[c], errors="coerce")

    tab = tab.replace([np.inf, -np.inf], np.nan).dropna()

    tab[feature_cols] = tab[feature_cols].astype(np.float32)

    missing_embedding_cols = [c for c in embedding_cols if c not in tab.columns]
    if missing_embedding_cols:
        raise RuntimeError(
            f"Missing embedding columns in final tabular data: {missing_embedding_cols[:10]}"
        )

    tab = tab.sample(frac=1, random_state=42).reset_index(drop=True)

    return tab


def save_shards(
    tab: pd.DataFrame,
    output_dir: str,
    events_path: str,
    seq_len: int,
    n_files: int,
) -> None:
    ensure_dir(output_dir)

    stem = os.path.splitext(os.path.basename(events_path))[0]
    n = len(tab)

    if n == 0:
        raise RuntimeError(f"No rows generated for {events_path}")

    for i in range(n_files):
        shard = tab.iloc[i * n // n_files : (i + 1) * n // n_files].copy()

        out_path = os.path.join(
            output_dir,
            f"{stem}_sq{seq_len}_emb_rs42_{i}.feather",
        )

        shard.to_feather(out_path)

        print(f"Saved {out_path} | rows={len(shard)}")


# =========================================================
# Main processing
# =========================================================


def process_events_file(
    events_path: str,
    team_embeddings: pd.DataFrame,
    player_embeddings: pd.DataFrame,
    emb_cols: List[str],
    seasons: Optional[pd.DataFrame],
    competitions: Optional[pd.DataFrame],
    output_dir: str,
    seq_len: int,
    n_files: int,
) -> None:
    print(f"\nProcessing {events_path}")

    events = load_events_file(
        events_path=events_path,
        seasons=seasons,
        competitions=competitions,
    )

    print(
        f"Metadata: season_id={events['season_id'].iloc[0]} | "
        f"season_name={events['season_name'].iloc[0]} | "
        f"competition_id={events['competition_id'].iloc[0]} | "
        f"competition_name={events['competition_name'].iloc[0]}"
    )

    lem_events = build_lem_event_table(events)

    lem_events = add_embeddings(
        df=lem_events,
        team_embeddings=team_embeddings,
        player_embeddings=player_embeddings,
        emb_cols=emb_cols,
    )

    tab = build_tabular_with_embeddings(
        df=lem_events,
        seq_len=seq_len,
        emb_cols=emb_cols,
    )

    save_shards(
        tab=tab,
        output_dir=output_dir,
        events_path=events_path,
        seq_len=seq_len,
        n_files=n_files,
    )

    print(f"Finished {events_path}")
    print(f"Rows: {len(tab)}")
    print(
        f"Feature columns excluding target: {len([c for c in tab.columns if c != 'target'])}"
    )
    print(f"Embedding dimensions per entity: {len(emb_cols)}")
    print(f"Total embedding columns: {len(emb_cols) * 3}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--events-dir",
        type=str,
        default=None,
        help="Directory with event .feather files.",
    )

    parser.add_argument(
        "--events-files",
        nargs="+",
        default=None,
        help="Specific event .feather files to process.",
    )

    parser.add_argument(
        "--team-embeddings",
        type=str,
        required=True,
        help="CSV with combined team embeddings.",
    )

    parser.add_argument(
        "--player-embeddings",
        type=str,
        required=True,
        help="CSV with combined player embeddings.",
    )

    parser.add_argument(
        "--seasons-csv",
        type=str,
        default="seasons.csv",
        help="CSV with season metadata.",
    )

    parser.add_argument(
        "--competitions-csv",
        type=str,
        default="competitions.csv",
        help="CSV with competition metadata.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="tabular_lem_embeddings",
        help="Output directory.",
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
    )

    parser.add_argument(
        "--n-files",
        type=int,
        default=DEFAULT_N_FILES,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.events_files:
        events_files = args.events_files
    elif args.events_dir:
        events_files = sorted(glob.glob(os.path.join(args.events_dir, "*.feather")))
    else:
        raise ValueError("Provide either --events-files or --events-dir")

    if not events_files:
        raise RuntimeError("No event files found.")

    seasons, competitions = load_metadata(
        seasons_csv=args.seasons_csv if os.path.exists(args.seasons_csv) else None,
        competitions_csv=args.competitions_csv
        if os.path.exists(args.competitions_csv)
        else None,
    )

    team_embeddings, team_emb_cols = load_team_embeddings(args.team_embeddings)
    player_embeddings, player_emb_cols = load_player_embeddings(args.player_embeddings)

    if len(team_emb_cols) != len(player_emb_cols):
        raise ValueError(
            f"Team/player embedding dimensions differ: "
            f"{len(team_emb_cols)} vs {len(player_emb_cols)}"
        )

    emb_cols = team_emb_cols

    ensure_dir(args.output_dir)

    print(f"Found {len(events_files)} event files")
    print(f"Embedding dimensions: {len(emb_cols)}")
    print(f"Output directory: {args.output_dir}")

    for events_path in events_files:
        process_events_file(
            events_path=events_path,
            team_embeddings=team_embeddings,
            player_embeddings=player_embeddings,
            emb_cols=emb_cols,
            seasons=seasons,
            competitions=competitions,
            output_dir=args.output_dir,
            seq_len=args.seq_len,
            n_files=args.n_files,
        )

    print("\nAll embedding-enriched tabular files generated.")


if __name__ == "__main__":
    main()
