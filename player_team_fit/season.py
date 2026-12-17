# fine_tuning/evaluate_full_season_lora_with_embeddings_fixed.py

import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .model import DEVICE, LEMTokenizer, MLPWithEmbeddings
from .team_utils import get_teams_from_events_file, slugify_team_name

# =========================================================
# Defaults
# =========================================================

DEFAULT_EVENTS_FILE = "fine_tuning/train_lora_events/188146.feather"
DEFAULT_SEASON_ID = 188146
DEFAULT_COMPETITION_ID = 707

DEFAULT_BASE_MODEL = "models/base_lem_mlp_sq3_196_with_embeddings.pt"
DEFAULT_BASE_META = "models/base_lem_mlp_sq3_196_with_embeddings_meta.json"

DEFAULT_ADAPTER_ROOT = "adapters_with_embeddings/2022_2023"
DEFAULT_TEAM_EMBEDDINGS = "outputs/team_embeddings_portugal_2022_2023.csv"
DEFAULT_PLAYER_EMBEDDINGS = "outputs/player_embeddings_portugal_2022_2023.csv"

DEFAULT_OUTPUT_DIR = (
    "results_with_embeddings/2022_2023_full_season_actual_opponents_mirrored_stats"
)

SEQ_LEN = 3
N_SIMS = 1000
MAX_SIMS = 2500
SEED = 42

RESTRICTIONS = {
    0: 2,  # h
    1: 32,  # e
    2: 101,  # x
    3: 101,  # y
    4: 101,  # t
    5: 2,  # a
}

EVENT_VARS = ["h", "e", "x", "y", "t", "a"]
CONTEXT_VARS = ["p", "m", "s", "hg", "ag", "hr", "ar", "hy", "ay"]

STYLE_METRICS = [
    "pass_rate",
    "shot_rate",
    "long_pass_rate",
    "cross_rate",
    "carry_rate",
    "dribble_rate",
    "defensive_duel_rate",
    "offensive_duel_rate",
    "aerial_duel_rate",
    "duel_intensity",
    "controlled_action_rate",
    "shot_to_pass_ratio",
    "long_pass_share_of_passes",
    "cross_share_of_passes",
    "aerial_share_of_duels",
    "final_third_action_rate",
    "attacking_half_action_rate",
    "wide_action_rate",
    "central_action_rate",
    "mean_x",
    "mean_y",
]


# =========================================================
# LoRA
# =========================================================

from .lora import LoRALinear


def apply_lora(model, target_layers, r, alpha, dropout):
    for idx in target_layers:
        if not isinstance(model.model[idx], nn.Linear):
            raise TypeError(f"Layer {idx} is not nn.Linear")

        model.model[idx] = LoRALinear(
            model.model[idx],
            r=r,
            alpha=alpha,
            dropout=dropout,
        )

    return model


def load_lora_state(model, adapter_path):
    state = torch.load(adapter_path, weights_only=True, map_location="cpu")

    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            key_a = f"{name}.A"
            key_b = f"{name}.B"

            if key_a not in state or key_b not in state:
                raise RuntimeError(f"Missing LoRA keys for {name}")

            module.A.data.copy_(state[key_a].to(module.A.device))
            module.B.data.copy_(state[key_b].to(module.B.device))

    return model


# =========================================================
# Generic helpers
# =========================================================


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_div(a, b):
    return float(a) / float(b) if b not in [0, 0.0] else 0.0


def expected_points(p_win, p_draw, p_loss):
    return 3.0 * p_win + p_draw


def get_embedding_cols(df):
    return sorted(
        [c for c in df.columns if c.startswith("emb_")],
        key=lambda c: int(c.replace("emb_", "")),
    )


def safe_flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return pd.Series(0, index=df.index, dtype=int)


# =========================================================
# Event normalization for real data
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

    return pd.Series(e, index=df.index, name="event_name")


# =========================================================
# Model loading
# =========================================================


def build_base_model(base_model_path: str, base_meta: Dict):
    model = MLPWithEmbeddings(
        input_size=int(base_meta["input_size"]),
        hidden_size=base_meta["hidden"],
        output_size=int(base_meta["output_size"]),
        dropout_rate=float(base_meta["dropout"]),
    ).to(DEVICE)

    state = torch.load(base_model_path, weights_only=True, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    return model


def build_lora_model(base_model_path, base_meta, adapter_path, adapter_meta):
    model = build_base_model(base_model_path, base_meta)

    model = apply_lora(
        model=model,
        target_layers=adapter_meta["target_layers"],
        r=int(adapter_meta["lora_r"]),
        alpha=float(adapter_meta["lora_alpha"]),
        dropout=float(adapter_meta["lora_dropout"]),
    ).to(DEVICE)

    model = load_lora_state(model, adapter_path)
    model.eval()

    return model


# =========================================================
# Simulation input construction
# =========================================================


def make_event_feature_names(seq_len: int):
    return (
        EVENT_VARS
        + CONTEXT_VARS
        + [f"c{i}_{v}" for i in range(1, seq_len + 1) for v in EVENT_VARS]
    )


def build_start_event_context(
    tokenizer: LEMTokenizer, seq_len: int, kickoff_h: int = 1
):
    unk = tokenizer.UNK_TOKEN_ID

    base = [unk] * 6
    base += [0, 0, 0, 0, 0, 0, 0, 0, 0]
    base += [unk] * (6 * seq_len)

    prev_start = 15
    kickoff = [kickoff_h, tokenizer.vocab["pass"], 50, 50, 0, 1]
    base[prev_start : prev_start + 6] = kickoff

    return np.array(base, dtype=np.float32)


def build_static_full_input(n_rows, feature_cols, team_emb, opp_emb, player_emb):
    X_full = np.zeros((n_rows, len(feature_cols)), dtype=np.float32)
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}

    for i, value in enumerate(team_emb):
        col = f"team_emb_{i}"
        if col in col_to_idx:
            X_full[:, col_to_idx[col]] = value

    for i, value in enumerate(opp_emb):
        col = f"opp_emb_{i}"
        if col in col_to_idx:
            X_full[:, col_to_idx[col]] = value

    for i, value in enumerate(player_emb):
        col = f"player_emb_{i}"
        if col in col_to_idx:
            X_full[:, col_to_idx[col]] = value

    return X_full


def update_dynamic_embeddings(
    X_full,
    event_X,
    feature_cols,
    side1_team_emb,
    side0_team_emb,
    side1_player_emb,
    side0_player_emb,
):
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}

    h_values = event_X[:, 0]

    side1_mask = h_values == 1
    side0_mask = h_values == 0

    for i in range(len(side1_team_emb)):
        team_col = f"team_emb_{i}"
        opp_col = f"opp_emb_{i}"
        player_col = f"player_emb_{i}"

        if team_col in col_to_idx:
            idx = col_to_idx[team_col]
            X_full[side1_mask, idx] = side1_team_emb[i]
            X_full[side0_mask, idx] = side0_team_emb[i]

        if opp_col in col_to_idx:
            idx = col_to_idx[opp_col]
            X_full[side1_mask, idx] = side0_team_emb[i]
            X_full[side0_mask, idx] = side1_team_emb[i]

        if player_col in col_to_idx:
            idx = col_to_idx[player_col]
            X_full[side1_mask, idx] = side1_player_emb[i]
            X_full[side0_mask, idx] = side0_player_emb[i]

    return X_full


def update_event_features_in_full_input(
    X_full, event_X, feature_cols, event_feature_names
):
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}

    for j, name in enumerate(event_feature_names):
        if name in col_to_idx:
            X_full[:, col_to_idx[name]] = event_X[:, j]

    return X_full


def build_event_multipliers(tokenizer: LEMTokenizer):
    multipliers = torch.ones(32, dtype=torch.float32, device=DEVICE)

    multipliers[tokenizer.vocab["game_interruption"]] = 0.10
    multipliers[tokenizer.vocab["throw_in"]] = 0.15
    multipliers[tokenizer.vocab["pass"]] = 1.30

    multipliers[tokenizer.vocab["free_kick"]] = 3.00
    multipliers[tokenizer.vocab["long_pass"]] = 1.20
    multipliers[tokenizer.vocab["carry"]] = 1.20
    multipliers[tokenizer.vocab["interception"]] = 0.80

    multipliers[tokenizer.vocab["defensive_duel"]] = 0.65
    multipliers[tokenizer.vocab["offensive_duel"]] = 0.75
    multipliers[tokenizer.vocab["aerial_duel"]] = 0.75
    multipliers[tokenizer.vocab["loose_ball_duel"]] = 0.70

    multipliers[tokenizer.vocab["right_foot_shot"]] = 1.50
    multipliers[tokenizer.vocab["left_foot_shot"]] = 2.00
    multipliers[tokenizer.vocab["head_shot"]] = 1.00

    return multipliers


# =========================================================
# Style metrics
# =========================================================


def empty_side_stats():
    return {
        "event_counts": np.zeros(32, dtype=np.int64),
        "x_sum": 0.0,
        "y_sum": 0.0,
        "xy_count": 0,
        "final_third_count": 0,
        "attacking_half_count": 0,
        "wide_count": 0,
        "central_count": 0,
    }


def add_side_events(side_stats, event_ids, xs, ys):
    if len(event_ids) == 0:
        return

    event_ids = event_ids.astype(int)
    xs = xs.astype(float)
    ys = ys.astype(float)

    counts = np.bincount(event_ids, minlength=32)
    side_stats["event_counts"] += counts[:32]

    side_stats["x_sum"] += float(np.sum(xs))
    side_stats["y_sum"] += float(np.sum(ys))
    side_stats["xy_count"] += int(len(event_ids))

    side_stats["final_third_count"] += int((xs >= 66).sum())
    side_stats["attacking_half_count"] += int((xs >= 50).sum())
    side_stats["wide_count"] += int(((ys <= 20) | (ys >= 80)).sum())
    side_stats["central_count"] += int(((ys >= 35) & (ys <= 65)).sum())


def style_metrics_from_counts(side_stats, tokenizer):
    v = tokenizer.vocab
    event_counts = side_stats["event_counts"]
    total = int(event_counts.sum())

    shot_ids = [v["right_foot_shot"], v["left_foot_shot"], v["head_shot"]]
    duel_ids = [
        v["defensive_duel"],
        v["offensive_duel"],
        v["aerial_duel"],
        v["loose_ball_duel"],
    ]
    controlled_ids = [v["pass"], v["long_pass"], v["cross"], v["carry"], v["dribble"]]

    pass_count = int(event_counts[v["pass"]])
    long_pass_count = int(event_counts[v["long_pass"]])
    cross_count = int(event_counts[v["cross"]])
    shot_count = int(event_counts[shot_ids].sum())
    duel_count = int(event_counts[duel_ids].sum())
    aerial_count = int(event_counts[v["aerial_duel"]])
    controlled_count = int(event_counts[controlled_ids].sum())

    pass_family = pass_count + long_pass_count + cross_count

    return {
        "shots": float(shot_count),
        "pass_rate": safe_div(pass_count, total),
        "shot_rate": safe_div(shot_count, total),
        "long_pass_rate": safe_div(long_pass_count, total),
        "cross_rate": safe_div(cross_count, total),
        "carry_rate": safe_div(event_counts[v["carry"]], total),
        "dribble_rate": safe_div(event_counts[v["dribble"]], total),
        "defensive_duel_rate": safe_div(event_counts[v["defensive_duel"]], total),
        "offensive_duel_rate": safe_div(event_counts[v["offensive_duel"]], total),
        "aerial_duel_rate": safe_div(aerial_count, total),
        "duel_intensity": safe_div(duel_count, total),
        "controlled_action_rate": safe_div(controlled_count, total),
        "shot_to_pass_ratio": safe_div(shot_count, pass_family),
        "long_pass_share_of_passes": safe_div(long_pass_count, pass_family),
        "cross_share_of_passes": safe_div(cross_count, pass_family),
        "aerial_share_of_duels": safe_div(aerial_count, duel_count),
        "final_third_action_rate": safe_div(side_stats["final_third_count"], total),
        "attacking_half_action_rate": safe_div(
            side_stats["attacking_half_count"], total
        ),
        "wide_action_rate": safe_div(side_stats["wide_count"], total),
        "central_action_rate": safe_div(side_stats["central_count"], total),
        "mean_x": safe_div(side_stats["x_sum"], side_stats["xy_count"]),
        "mean_y": safe_div(side_stats["y_sum"], side_stats["xy_count"]),
    }


def style_metrics_from_real_events(events_team: pd.DataFrame):
    df = events_team.copy()

    if len(df) == 0:
        return {m: 0.0 for m in STYLE_METRICS} | {"shots": 0.0}

    df["event_name"] = normalize_event_type(df)
    df["x"] = pd.to_numeric(df.get("x", 50), errors="coerce").fillna(50)
    df["y"] = pd.to_numeric(df.get("y", 50), errors="coerce").fillna(50)

    total = len(df)
    counts = df["event_name"].value_counts().to_dict()

    shot_names = ["right_foot_shot", "left_foot_shot", "head_shot"]
    duel_names = ["defensive_duel", "offensive_duel", "aerial_duel", "loose_ball_duel"]

    pass_count = counts.get("pass", 0)
    long_pass_count = counts.get("long_pass", 0)
    cross_count = counts.get("cross", 0)
    shot_count = sum(counts.get(s, 0) for s in shot_names)
    duel_count = sum(counts.get(s, 0) for s in duel_names)
    aerial_count = counts.get("aerial_duel", 0)
    controlled_count = sum(
        counts.get(s, 0) for s in ["pass", "long_pass", "cross", "carry", "dribble"]
    )
    pass_family = pass_count + long_pass_count + cross_count

    x = df["x"]
    y = df["y"]

    return {
        "shots": float(shot_count),
        "pass_rate": safe_div(pass_count, total),
        "shot_rate": safe_div(shot_count, total),
        "long_pass_rate": safe_div(long_pass_count, total),
        "cross_rate": safe_div(cross_count, total),
        "carry_rate": safe_div(counts.get("carry", 0), total),
        "dribble_rate": safe_div(counts.get("dribble", 0), total),
        "defensive_duel_rate": safe_div(counts.get("defensive_duel", 0), total),
        "offensive_duel_rate": safe_div(counts.get("offensive_duel", 0), total),
        "aerial_duel_rate": safe_div(aerial_count, total),
        "duel_intensity": safe_div(duel_count, total),
        "controlled_action_rate": safe_div(controlled_count, total),
        "shot_to_pass_ratio": safe_div(shot_count, pass_family),
        "long_pass_share_of_passes": safe_div(long_pass_count, pass_family),
        "cross_share_of_passes": safe_div(cross_count, pass_family),
        "aerial_share_of_duels": safe_div(aerial_count, duel_count),
        "final_third_action_rate": safe_div((x >= 66).sum(), total),
        "attacking_half_action_rate": safe_div((x >= 50).sum(), total),
        "wide_action_rate": safe_div(((y <= 20) | (y >= 80)).sum(), total),
        "central_action_rate": safe_div(((y >= 35) & (y <= 65)).sum(), total),
        "mean_x": float(x.mean()) if total else 0.0,
        "mean_y": float(y.mean()) if total else 0.0,
    }


def load_transfer_embedding(transfer_csv: str):
    transfer = pd.read_csv(transfer_csv)
    transfer.columns = transfer.columns.str.strip()

    sim_cols = sorted(
        [c for c in transfer.columns if c.startswith("sim_emb_")],
        key=lambda c: int(c.replace("sim_emb_", "")),
    )

    if len(transfer) != 1 or sim_cols != [f"sim_emb_{i}" for i in range(20)]:
        raise ValueError("Expected one transfer with 20 dimensions")
    if not sim_cols:
        raise ValueError(f"No sim_emb_* columns found in {transfer_csv}")

    emb = transfer.iloc[0][sim_cols].astype(np.float32).values

    info = {
        "target_team_name": transfer.iloc[0].get("target_team_name", ""),
        "incoming_player_name": transfer.iloc[0].get("incoming_player_name", ""),
        "outgoing_player_name": transfer.iloc[0].get("outgoing_player_name", ""),
        "team_identity_similarity_before_after": transfer.iloc[0].get(
            "team_identity_similarity_before_after", np.nan
        ),
        "team_identity_shift_size": transfer.iloc[0].get(
            "team_identity_shift_size", np.nan
        ),
    }

    return emb, info


# =========================================================
# Simulation
# =========================================================


def simulate_fixture(
    model,
    tokenizer,
    feature_cols,
    side1_team_emb,
    side0_team_emb,
    side1_player_emb,
    side0_player_emb,
    n_sims,
    max_sims,
    seed,
    side1_action_prob=0.5,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    side1_action_prob = float(np.clip(side1_action_prob, 0.01, 0.99))

    model.eval()

    SHOT_IDS = np.array(
        [
            tokenizer.vocab["right_foot_shot"],
            tokenizer.vocab["left_foot_shot"],
            tokenizer.vocab["head_shot"],
        ]
    )

    FIRST_HALF_END_ID = tokenizer.vocab["first_half_end"]
    GAME_END_ID = tokenizer.vocab["game_end"]
    YELLOW_ID = tokenizer.vocab["yellow_card"]
    RED_ID = tokenizer.vocab["red_card"]

    event_multipliers = build_event_multipliers(tokenizer)
    event_feature_names = make_event_feature_names(SEQ_LEN)

    event_X = np.repeat(
        build_start_event_context(tokenizer, SEQ_LEN, kickoff_h=1).reshape(1, -1),
        n_sims,
        axis=0,
    ).astype(np.float32)

    X_full = build_static_full_input(
        n_rows=n_sims,
        feature_cols=feature_cols,
        team_emb=side1_team_emb,
        opp_emb=side0_team_emb,
        player_emb=side1_player_emb,
    )

    goals_delta = np.zeros(n_sims, dtype=np.float32)
    goals_for = np.zeros(n_sims, dtype=np.float32)
    goals_against = np.zeros(n_sims, dtype=np.float32)

    active_indexes = np.arange(n_sims)

    previous_events_start = 15
    size_previous_event = 6

    h, e, x, y, t, a = 0, 1, 2, 3, 4, 5
    p, m, s = 6, 7, 8

    context_for_goals = 9
    context_against_goals = 10
    context_for_reds = 11
    context_against_reds = 12
    context_for_yellows = 13
    context_against_yellows = 14

    shots_for = 0
    shots_against = 0
    events_for = 0
    events_against = 0

    side1_stats = empty_side_stats()
    side0_stats = empty_side_stats()

    finished_total = 0

    for step in range(max_sims):
        if len(active_indexes) == 0:
            break

        event_X[:, :6] = tokenizer.UNK_TOKEN_ID

        for stage_i in range(6):
            event_X[:, stage_i:6] = tokenizer.UNK_TOKEN_ID

            if stage_i == h:
                sampled_h = np.random.binomial(
                    1,
                    side1_action_prob,
                    size=len(event_X),
                ).astype(np.float32)

                event_X[:, h] = sampled_h
                continue

            X_full = update_event_features_in_full_input(
                X_full=X_full,
                event_X=event_X,
                feature_cols=feature_cols,
                event_feature_names=event_feature_names,
            )

            X_full = update_dynamic_embeddings(
                X_full=X_full,
                event_X=event_X,
                feature_cols=feature_cols,
                side1_team_emb=side1_team_emb,
                side0_team_emb=side0_team_emb,
                side1_player_emb=side1_player_emb,
                side0_player_emb=side0_player_emb,
            )

            X_t = torch.tensor(X_full, dtype=torch.float32).to(DEVICE)

            with torch.no_grad():
                logits = model(X_t)
                proba = logits[:, : RESTRICTIONS[stage_i]]
                proba = torch.softmax(proba, dim=1)

                if stage_i == a:
                    is_shot_t = torch.tensor(
                        np.isin(event_X[:, e], SHOT_IDS),
                        dtype=torch.bool,
                        device=DEVICE,
                    )

                    proba[is_shot_t, 1] *= 1.5
                    proba = torch.clamp(proba, min=1e-8)
                    proba = proba / proba.sum(dim=1, keepdim=True)

                if stage_i == e:
                    proba = proba * event_multipliers.unsqueeze(0)
                    proba = torch.clamp(proba, min=1e-8)
                    proba = proba / proba.sum(dim=1, keepdim=True)

                    m_t = torch.tensor(
                        event_X[:, m], dtype=torch.float32, device=DEVICE
                    )
                    p_t = torch.tensor(
                        event_X[:, p], dtype=torch.float32, device=DEVICE
                    )

                    proba[:, FIRST_HALF_END_ID] += ((m_t > 52) & (p_t == 0)).float()
                    proba[:, GAME_END_ID] += (m_t > 97).float()

                    proba[:, FIRST_HALF_END_ID] -= (
                        proba[:, FIRST_HALF_END_ID] * (m_t < 45).float()
                    )
                    proba[:, FIRST_HALF_END_ID] -= (
                        proba[:, FIRST_HALF_END_ID] * (p_t > 0).float()
                    )
                    proba[:, GAME_END_ID] -= proba[:, GAME_END_ID] * (m_t < 90).float()

                    force_half_end = (m_t >= 45) & (p_t == 0)
                    force_game_end = m_t >= 100

                    if force_half_end.any():
                        proba[force_half_end, :] = 1e-8
                        proba[force_half_end, FIRST_HALF_END_ID] = 1.0

                    if force_game_end.any():
                        proba[force_game_end, :] = 1e-8
                        proba[force_game_end, GAME_END_ID] = 1.0

                    proba = torch.clamp(proba, min=1e-8)
                    proba = proba / proba.sum(dim=1, keepdim=True)

                sampled = torch.multinomial(proba, 1).squeeze().cpu().numpy()

            event_X[:, stage_i] = sampled

        is_shot = np.isin(event_X[:, e], SHOT_IDS)

        side1_mask = event_X[:, h] == 1
        side0_mask = event_X[:, h] == 0

        shots_for += int((is_shot & side1_mask).sum())
        shots_against += int((is_shot & side0_mask).sum())

        events_for += int(side1_mask.sum())
        events_against += int(side0_mask.sum())

        add_side_events(
            side1_stats,
            event_X[side1_mask, e],
            event_X[side1_mask, x],
            event_X[side1_mask, y],
        )

        add_side_events(
            side0_stats,
            event_X[side0_mask, e],
            event_X[side0_mask, x],
            event_X[side0_mask, y],
        )

        tmp = event_X[
            :,
            previous_events_start : previous_events_start
            + size_previous_event * (SEQ_LEN - 1),
        ].copy()

        event_X[
            :,
            previous_events_start + size_previous_event : previous_events_start
            + size_previous_event * SEQ_LEN,
        ] = tmp

        event_X[:, previous_events_start + h] = event_X[:, h]
        event_X[:, previous_events_start + e] = event_X[:, e]
        event_X[:, previous_events_start + x] = event_X[:, x]
        event_X[:, previous_events_start + y] = event_X[:, y]
        event_X[:, previous_events_start + t] = event_X[:, t]
        event_X[:, previous_events_start + a] = event_X[:, a]

        event_X[:, p] += (
            (event_X[:, e] == FIRST_HALF_END_ID) | (event_X[:, e] == GAME_END_ID)
        ).astype(np.float32)

        event_X[:, m] += ((event_X[:, s] + event_X[:, t]) >= 60).astype(np.float32)
        event_X[:, s] = (event_X[:, s] + event_X[:, t]) % 60

        event_X[:, m] = event_X[:, m] * (event_X[:, e] != FIRST_HALF_END_ID) + 45 * (
            event_X[:, e] == FIRST_HALF_END_ID
        )

        event_X[:, s] = event_X[:, s] * (event_X[:, e] != FIRST_HALF_END_ID)

        event_X[:, context_for_goals] += (
            is_shot & (event_X[:, h] == 1) & (event_X[:, a] == 1)
        ).astype(np.float32)

        event_X[:, context_against_goals] += (
            is_shot & (event_X[:, h] == 0) & (event_X[:, a] == 1)
        ).astype(np.float32)

        event_X[:, context_for_yellows] += (
            (event_X[:, e] == YELLOW_ID) & (event_X[:, h] == 1)
        ).astype(np.float32)

        event_X[:, context_against_yellows] += (
            (event_X[:, e] == YELLOW_ID) & (event_X[:, h] == 0)
        ).astype(np.float32)

        event_X[:, context_for_reds] += (
            (event_X[:, e] == RED_ID) & (event_X[:, h] == 1)
        ).astype(np.float32)

        event_X[:, context_against_reds] += (
            (event_X[:, e] == RED_ID) & (event_X[:, h] == 0)
        ).astype(np.float32)

        finished_mask = event_X[:, e] == GAME_END_ID

        if finished_mask.any():
            idx = active_indexes[finished_mask]

            gf = event_X[finished_mask, context_for_goals]
            ga = event_X[finished_mask, context_against_goals]

            goals_for[idx] = gf
            goals_against[idx] = ga
            goals_delta[idx] = gf - ga

            finished_total += int(finished_mask.sum())

            active_indexes = active_indexes[~finished_mask]
            event_X = event_X[~finished_mask]
            X_full = X_full[~finished_mask]

    if len(active_indexes) > 0:
        goals_for[active_indexes] = event_X[:, context_for_goals]
        goals_against[active_indexes] = event_X[:, context_against_goals]
        goals_delta[active_indexes] = (
            event_X[:, context_for_goals] - event_X[:, context_against_goals]
        )

    p_win = float(np.mean(goals_delta > 0))
    p_draw = float(np.mean(goals_delta == 0))
    p_loss = float(np.mean(goals_delta < 0))

    return {
        "p_win": p_win,
        "p_draw": p_draw,
        "p_loss": p_loss,
        "xpts": expected_points(p_win, p_draw, p_loss),
        "mean_goals_for": float(np.mean(goals_for)),
        "mean_goals_against": float(np.mean(goals_against)),
        "p_0_0": float(np.mean((goals_for == 0) & (goals_against == 0))),
        "p_over_2_5": float(np.mean((goals_for + goals_against) > 2.5)),
        "mean_total_goals": float(np.mean(goals_for + goals_against)),
        "shots_for_per_match": float(shots_for / max(n_sims, 1)),
        "shots_against_per_match": float(shots_against / max(n_sims, 1)),
        "events_for_per_match": float(events_for / max(n_sims, 1)),
        "events_against_per_match": float(events_against / max(n_sims, 1)),
        "side1_style": style_metrics_from_counts(side1_stats, tokenizer),
        "side0_style": style_metrics_from_counts(side0_stats, tokenizer),
        "finished_total": int(finished_total),
        "n_sims": int(n_sims),
        "steps": int(step + 1),
    }


def mirror_average_sim(sim_a, sim_b):
    out = {}

    out["p_win"] = (sim_a["p_win"] + sim_b["p_loss"]) / 2.0
    out["p_draw"] = (sim_a["p_draw"] + sim_b["p_draw"]) / 2.0
    out["p_loss"] = (sim_a["p_loss"] + sim_b["p_win"]) / 2.0
    out["xpts"] = expected_points(out["p_win"], out["p_draw"], out["p_loss"])

    out["mean_goals_for"] = (
        sim_a["mean_goals_for"] + sim_b["mean_goals_against"]
    ) / 2.0
    out["mean_goals_against"] = (
        sim_a["mean_goals_against"] + sim_b["mean_goals_for"]
    ) / 2.0
    out["mean_total_goals"] = (
        sim_a["mean_total_goals"] + sim_b["mean_total_goals"]
    ) / 2.0

    out["p_0_0"] = (sim_a["p_0_0"] + sim_b["p_0_0"]) / 2.0
    out["p_over_2_5"] = (sim_a["p_over_2_5"] + sim_b["p_over_2_5"]) / 2.0

    out["shots_for_per_match"] = (
        sim_a["shots_for_per_match"] + sim_b["shots_against_per_match"]
    ) / 2.0
    out["shots_against_per_match"] = (
        sim_a["shots_against_per_match"] + sim_b["shots_for_per_match"]
    ) / 2.0

    out["events_for_per_match"] = (
        sim_a["events_for_per_match"] + sim_b["events_against_per_match"]
    ) / 2.0
    out["events_against_per_match"] = (
        sim_a["events_against_per_match"] + sim_b["events_for_per_match"]
    ) / 2.0

    style = {}
    for metric in STYLE_METRICS + ["shots"]:
        style[metric] = (
            sim_a["side1_style"].get(metric, 0.0)
            + sim_b["side0_style"].get(metric, 0.0)
        ) / 2.0

    out["style"] = style
    out["finished_total"] = int(min(sim_a["finished_total"], sim_b["finished_total"]))
    out["n_sims"] = int(sim_a["n_sims"])
    out["steps"] = int(max(sim_a["steps"], sim_b["steps"]))

    return out


# =========================================================
# Embeddings / fixtures / real results
# =========================================================


def load_team_embedding_table(path, season_id, competition_id):
    df = pd.read_csv(path)
    emb_cols = get_embedding_cols(df)

    df = df[
        (df["season_id"] == season_id) & (df["competition_id"] == competition_id)
    ].copy()

    if len(df) == 0:
        raise RuntimeError("No team embeddings found for season/competition")

    return df, emb_cols


def load_player_embedding_table(path, season_id, competition_id):
    df = pd.read_csv(path)
    emb_cols = get_embedding_cols(df)

    df = df[
        (df["season_id"] == season_id) & (df["competition_id"] == competition_id)
    ].copy()

    if len(df) == 0:
        raise RuntimeError("No player embeddings found for season/competition")

    return df, emb_cols


def get_team_emb(team_emb_df, emb_cols, team_id):
    row = team_emb_df[team_emb_df["team_id"] == team_id]

    if row.empty:
        raise RuntimeError(f"Missing team embedding for team_id={team_id}")

    return row.iloc[0][emb_cols].astype(np.float32).values


def get_team_player_avg(player_emb_df, emb_cols, team_id):
    rows = player_emb_df[player_emb_df["team_id"] == team_id]

    if rows.empty:
        return player_emb_df[emb_cols].mean().fillna(0).astype(np.float32).values

    weights = rows["n_events"].fillna(1).clip(lower=1).values.astype(np.float32)
    values = rows[emb_cols].astype(np.float32).values

    return np.average(values, axis=0, weights=weights).astype(np.float32)


def build_team_action_counts(events: pd.DataFrame) -> pd.Series:
    return events.groupby("team_id").size().astype(float)


def get_side1_action_probability(
    team_action_counts: pd.Series,
    side1_team_id: int,
    side0_team_id: int,
    min_prob: float = 0.35,
    max_prob: float = 0.65,
) -> float:
    side1_actions = float(team_action_counts.get(int(side1_team_id), 0.0))
    side0_actions = float(team_action_counts.get(int(side0_team_id), 0.0))

    if side1_actions <= 0 or side0_actions <= 0:
        return 0.5

    prob = side1_actions / (side1_actions + side0_actions)
    return float(np.clip(prob, min_prob, max_prob))


def get_fixtures_for_team(events, team_id):
    rows = events[
        (events["team_id"] == team_id) | (events["opponent_team_id"] == team_id)
    ].copy()

    fixtures = []

    for match_id, g in rows.groupby("match_id"):
        teams = sorted(set(g["team_id"].dropna().astype(int).tolist()))

        if team_id not in teams:
            continue

        opponent_candidates = [x for x in teams if x != team_id]

        if not opponent_candidates:
            continue

        fixtures.append(
            {
                "match_id": int(match_id),
                "target_team_id": int(team_id),
                "opponent_team_id": int(opponent_candidates[0]),
            }
        )

    return pd.DataFrame(fixtures).drop_duplicates()


def get_real_match_result(events, match_id, team_id, opponent_id):
    match = events[events["match_id"] == match_id].copy()

    goal_flag = (safe_flag(match, "goal") == 1) | (
        safe_flag(match, "shot_is_goal") == 1
    )

    team_goals = int(match[(match["team_id"] == team_id) & goal_flag].shape[0])
    opp_goals = int(match[(match["team_id"] == opponent_id) & goal_flag].shape[0])

    if team_goals > opp_goals:
        points = 3
    elif team_goals == opp_goals:
        points = 1
    else:
        points = 0

    return team_goals, opp_goals, points


def real_fixture_rates(team_df):
    if len(team_df) == 0:
        return {
            "real_0_0_rate": 0.0,
            "real_draw_rate": 0.0,
            "real_over_2_5_rate": 0.0,
            "real_mean_total_goals": 0.0,
        }

    total_goals = team_df["real_goals_for"] + team_df["real_goals_against"]

    return {
        "real_0_0_rate": float(
            (
                (team_df["real_goals_for"] == 0) & (team_df["real_goals_against"] == 0)
            ).mean()
        ),
        "real_draw_rate": float(
            (team_df["real_goals_for"] == team_df["real_goals_against"]).mean()
        ),
        "real_over_2_5_rate": float((total_goals > 2.5).mean()),
        "real_mean_total_goals": float(total_goals.mean()),
    }


# =========================================================
# Main
# =========================================================


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--events-file", type=str, default=DEFAULT_EVENTS_FILE)
    parser.add_argument("--season-id", type=int, default=DEFAULT_SEASON_ID)
    parser.add_argument("--competition-id", type=int, default=DEFAULT_COMPETITION_ID)

    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-meta", type=str, default=DEFAULT_BASE_META)
    parser.add_argument("--adapter-root", type=str, default=DEFAULT_ADAPTER_ROOT)

    parser.add_argument("--team-embeddings", type=str, default=DEFAULT_TEAM_EMBEDDINGS)
    parser.add_argument(
        "--player-embeddings", type=str, default=DEFAULT_PLAYER_EMBEDDINGS
    )

    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)

    parser.add_argument("--n-sims", type=int, default=N_SIMS)
    parser.add_argument("--max-sims", type=int, default=MAX_SIMS)
    parser.add_argument("--seed", type=int, default=SEED)

    parser.add_argument("--one-team-id", type=int, default=None)

    parser.add_argument(
        "--min-side-action-prob",
        type=float,
        default=0.35,
        help="Lower clip for fixture action-share prior used to sample h.",
    )
    parser.add_argument(
        "--max-side-action-prob",
        type=float,
        default=0.65,
        help="Upper clip for fixture action-share prior used to sample h.",
    )

    parser.add_argument(
        "--transfer-csv",
        type=str,
        default=None,
        help="Optional simulated transfer CSV containing sim_emb_* columns.",
    )

    parser.add_argument(
        "--transfer-team-id",
        type=int,
        default=None,
        help="Team ID whose embedding should be replaced by the simulated transfer embedding.",
    )

    parser.add_argument(
        "--use-transfer-as-player-emb",
        action="store_true",
        help="Use simulated team embedding also as the target squad/player embedding.",
    )

    parser.add_argument("--base-only", action="store_true")
    parser.add_argument(
        "--root", default=".", help="Checkpoint bundle or run directory"
    )
    args = parser.parse_args()
    for name in (
        "base_model",
        "base_meta",
        "adapter_root",
        "team_embeddings",
        "player_embeddings",
    ):
        setattr(args, name, os.path.join(args.root, getattr(args, name)))
    if args.n_sims < 1 or args.max_sims < 1:
        parser.error("Simulation counts must be positive")
    if args.transfer_csv:
        target = int(pd.read_csv(args.transfer_csv).iloc[0].target_team_id)
        if args.one_team_id != target or args.transfer_team_id != target:
            parser.error("Set --one-team-id and --transfer-team-id to the CSV target")
    return args


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    tokenizer = LEMTokenizer()
    base_meta = load_json(args.base_meta)
    feature_cols = base_meta["feature_cols"]

    events = pd.read_feather(args.events_file)

    events["team_id"] = pd.to_numeric(events["team_id"], errors="coerce")
    events["opponent_team_id"] = pd.to_numeric(
        events["opponent_team_id"], errors="coerce"
    )
    events["match_id"] = pd.to_numeric(events["match_id"], errors="coerce")

    events = events.dropna(subset=["team_id", "opponent_team_id", "match_id"])
    events["team_id"] = events["team_id"].astype(int)
    events["opponent_team_id"] = events["opponent_team_id"].astype(int)
    events["match_id"] = events["match_id"].astype(int)

    team_action_counts = build_team_action_counts(events)

    teams = get_teams_from_events_file(args.events_file)

    if args.one_team_id is not None:
        teams = teams[teams["team_id"].astype(int) == int(args.one_team_id)].copy()

        if teams.empty:
            raise RuntimeError(
                f"one-team-id={args.one_team_id} not found in events file"
            )

    team_emb_df, team_emb_cols = load_team_embedding_table(
        args.team_embeddings,
        args.season_id,
        args.competition_id,
    )

    player_emb_df, player_emb_cols = load_player_embedding_table(
        args.player_embeddings,
        args.season_id,
        args.competition_id,
    )

    if len(team_emb_cols) != len(player_emb_cols):
        raise RuntimeError("Team/player embedding dimensions do not match")

    transfer_emb = None
    transfer_info = None

    if args.transfer_csv is not None:
        if args.transfer_team_id is None:
            raise ValueError("--transfer-team-id is required when using --transfer-csv")

        transfer_emb, transfer_info = load_transfer_embedding(args.transfer_csv)

        print("\nLoaded simulated transfer embedding:")
        print(f"target_team_name: {transfer_info['target_team_name']}")
        print(f"incoming_player_name: {transfer_info['incoming_player_name']}")
        print(f"outgoing_player_name: {transfer_info['outgoing_player_name']}")
        print(
            f"team_identity_similarity_before_after: {transfer_info['team_identity_similarity_before_after']}"
        )
        print(f"team_identity_shift_size: {transfer_info['team_identity_shift_size']}")

    fixture_rows = []
    summary_rows = []
    failed_rows = []

    for _, team_row in teams.iterrows():
        team_id = int(team_row["team_id"])
        team_name = str(team_row["team_name"])
        team_slug = slugify_team_name(team_name)

        print(f"\n=== Full-season mirrored simulation: {team_name} ({team_id}) ===")

        adapter_path = os.path.join(
            args.adapter_root, f"{team_slug}_lora_embeddings.pt"
        )
        adapter_meta_path = os.path.join(
            args.adapter_root, f"{team_slug}_meta_embeddings.json"
        )

        if not args.base_only and not (
            os.path.exists(adapter_path) and os.path.exists(adapter_meta_path)
        ):
            print("Missing adapter, skipping.")
            failed_rows.append(
                {
                    "team_id": team_id,
                    "team_name": team_name,
                    "error": "missing adapter or adapter meta",
                }
            )
            continue

        try:
            if args.base_only:
                model = build_base_model(args.base_model, base_meta)
            else:
                model = build_lora_model(
                    args.base_model,
                    base_meta,
                    adapter_path,
                    load_json(adapter_meta_path),
                )

            team_emb = get_team_emb(team_emb_df, team_emb_cols, team_id)
            player_emb = get_team_player_avg(player_emb_df, player_emb_cols, team_id)

            if (
                transfer_emb is not None
                and args.transfer_team_id is not None
                and int(team_id) == int(args.transfer_team_id)
            ):
                print(
                    f"\nApplying transfer embedding to {team_name}: "
                    f"{transfer_info['incoming_player_name']} replacing "
                    f"{transfer_info['outgoing_player_name']}"
                )

                team_emb = transfer_emb.astype(np.float32)

                if args.use_transfer_as_player_emb:
                    player_emb = transfer_emb.astype(np.float32)

            fixtures = get_fixtures_for_team(events, team_id)

            if fixtures.empty:
                raise RuntimeError("No fixtures found")

            real_team_events = events[events["team_id"] == team_id].copy()
            real_style = style_metrics_from_real_events(real_team_events)

            team_fixture_results = []

            for local_i, fixture in enumerate(
                fixtures.reset_index(drop=True).itertuples(index=False)
            ):
                match_id = int(fixture.match_id)
                opponent_id = int(fixture.opponent_team_id)

                try:
                    opp_emb = get_team_emb(team_emb_df, team_emb_cols, opponent_id)

                    opp_player_emb = get_team_player_avg(
                        player_emb_df,
                        player_emb_cols,
                        opponent_id,
                    )

                    side1_action_prob_a = get_side1_action_probability(
                        team_action_counts=team_action_counts,
                        side1_team_id=team_id,
                        side0_team_id=opponent_id,
                        min_prob=args.min_side_action_prob,
                        max_prob=args.max_side_action_prob,
                    )

                    sim_a = simulate_fixture(
                        model=model,
                        tokenizer=tokenizer,
                        feature_cols=feature_cols,
                        side1_team_emb=team_emb,
                        side0_team_emb=opp_emb,
                        side1_player_emb=player_emb,
                        side0_player_emb=opp_player_emb,
                        n_sims=args.n_sims,
                        max_sims=args.max_sims,
                        seed=args.seed + 1000 * local_i,
                        side1_action_prob=side1_action_prob_a,
                    )

                    sim_b = simulate_fixture(
                        model=model,
                        tokenizer=tokenizer,
                        feature_cols=feature_cols,
                        side1_team_emb=opp_emb,
                        side0_team_emb=team_emb,
                        side1_player_emb=opp_player_emb,
                        side0_player_emb=player_emb,
                        n_sims=args.n_sims,
                        max_sims=args.max_sims,
                        seed=args.seed + 1000 * local_i + 1,
                        side1_action_prob=1.0 - side1_action_prob_a,
                    )

                    sim = mirror_average_sim(sim_a, sim_b)
                    if sim["finished_total"] != args.n_sims:
                        raise RuntimeError(
                            "Incomplete simulation. Increase --max-sims."
                        )

                    real_gf, real_ga, real_points = get_real_match_result(
                        events=events,
                        match_id=match_id,
                        team_id=team_id,
                        opponent_id=opponent_id,
                    )

                    row = {
                        "team_id": team_id,
                        "team_name": team_name,
                        "match_id": match_id,
                        "opponent_team_id": opponent_id,
                        "pred_xpts": sim["xpts"],
                        "p_win": sim["p_win"],
                        "p_draw": sim["p_draw"],
                        "p_loss": sim["p_loss"],
                        "pred_goals_for": sim["mean_goals_for"],
                        "pred_goals_against": sim["mean_goals_against"],
                        "pred_total_goals": sim["mean_total_goals"],
                        "sim_0_0_prob": sim["p_0_0"],
                        "sim_over_2_5_prob": sim["p_over_2_5"],
                        "pred_shots_for": sim["shots_for_per_match"],
                        "pred_shots_against": sim["shots_against_per_match"],
                        "pred_events_for": sim["events_for_per_match"],
                        "pred_events_against": sim["events_against_per_match"],
                        "side1_action_prob_a": side1_action_prob_a,
                        "real_goals_for": real_gf,
                        "real_goals_against": real_ga,
                        "real_points": real_points,
                        "finished_total_min_orientation": sim["finished_total"],
                        "n_sims": sim["n_sims"],
                    }

                    for k, v in sim["style"].items():
                        row[f"sim_{k}"] = v

                    fixture_rows.append(row)
                    team_fixture_results.append(row)

                    print(
                        f"match={match_id} vs {opponent_id} | "
                        f"xPts={sim['xpts']:.3f} | "
                        f"G={sim['mean_goals_for']:.2f}-{sim['mean_goals_against']:.2f} | "
                        f"p_h={side1_action_prob_a:.3f} | "
                        f"real={real_gf}-{real_ga}"
                    )

                except Exception as e:
                    raise RuntimeError(
                        f"Fixture failed: match={match_id}, opponent={opponent_id} | {e}"
                    )

            team_df = pd.DataFrame(team_fixture_results)

            if team_df.empty:
                raise RuntimeError("All fixtures failed")

            real_rates = real_fixture_rates(team_df)

            summary = {
                "team_id": team_id,
                "team_name": team_name,
                "n_matches": int(len(team_df)),
                "sum_pred_xpts": float(team_df["pred_xpts"].sum()),
                "sum_real_points": float(team_df["real_points"].sum()),
                "mean_pred_xpts": float(team_df["pred_xpts"].mean()),
                "mean_real_points": float(team_df["real_points"].mean()),
                "mae_points_per_match": float(
                    np.mean(np.abs(team_df["pred_xpts"] - team_df["real_points"]))
                ),
                "mean_pred_goals_for": float(team_df["pred_goals_for"].mean()),
                "mean_pred_goals_against": float(team_df["pred_goals_against"].mean()),
                "mean_real_goals_for": float(team_df["real_goals_for"].mean()),
                "mean_real_goals_against": float(team_df["real_goals_against"].mean()),
                "sum_pred_goals_for": float(team_df["pred_goals_for"].sum()),
                "sum_pred_goals_against": float(team_df["pred_goals_against"].sum()),
                "sum_real_goals_for": float(team_df["real_goals_for"].sum()),
                "sum_real_goals_against": float(team_df["real_goals_against"].sum()),
                "seed": int(args.seed),
                "n_sims": int(args.n_sims),
                "max_sims": int(args.max_sims),
                "season": str(args.season_id),
                "mode": "base" if args.base_only else "lora",
                "note": "Embedding full-season simulation with actual opponents, mirrored side orientation, and action-share prior for h. Simulated xG is a goals proxy.",
                **real_rates,
                "sim_0_0_rate": float(team_df["sim_0_0_prob"].mean()),
                "sim_draw_rate": float(team_df["p_draw"].mean()),
                "sim_over_2_5_rate": float(team_df["sim_over_2_5_prob"].mean()),
                "sim_mean_total_goals": float(team_df["pred_total_goals"].mean()),
                "real_shots": float(real_style["shots"]),
                "sim_shots": float(team_df["pred_shots_for"].sum()),
                "abs_diff_shots": float(
                    abs(real_style["shots"] - team_df["pred_shots_for"].sum())
                ),
                "real_shots_per_match": float(
                    real_style["shots"] / max(len(team_df), 1)
                ),
                "sim_shots_per_match": float(team_df["pred_shots_for"].mean()),
                "abs_diff_shots_per_match": float(
                    abs(
                        real_style["shots"] / max(len(team_df), 1)
                        - team_df["pred_shots_for"].mean()
                    )
                ),
                "real_xg": float(
                    pd.to_numeric(
                        real_team_events.get(
                            "shot_xg", pd.Series(0, index=real_team_events.index)
                        ),
                        errors="coerce",
                    )
                    .fillna(0)
                    .sum()
                ),
                "sim_xg": float(team_df["pred_goals_for"].sum()),
                "transfer_csv": args.transfer_csv if args.transfer_csv else "",
                "transfer_team_id": args.transfer_team_id
                if args.transfer_team_id
                else "",
                "transfer_incoming_player": transfer_info["incoming_player_name"]
                if transfer_info
                else "",
                "transfer_outgoing_player": transfer_info["outgoing_player_name"]
                if transfer_info
                else "",
                "transfer_team_identity_similarity": transfer_info[
                    "team_identity_similarity_before_after"
                ]
                if transfer_info
                else "",
                "transfer_team_identity_shift_size": transfer_info[
                    "team_identity_shift_size"
                ]
                if transfer_info
                else "",
            }

            summary["abs_diff_xg"] = float(abs(summary["real_xg"] - summary["sim_xg"]))
            summary["real_xg_per_shot"] = safe_div(
                summary["real_xg"], summary["real_shots"]
            )
            summary["sim_xg_per_shot"] = safe_div(
                summary["sim_xg"], summary["sim_shots"]
            )
            summary["abs_diff_xg_per_shot"] = float(
                abs(summary["real_xg_per_shot"] - summary["sim_xg_per_shot"])
            )

            style_diffs = []

            for metric in STYLE_METRICS:
                real_value = float(real_style.get(metric, 0.0))
                sim_col = f"sim_{metric}"
                sim_value = (
                    float(team_df[sim_col].mean())
                    if sim_col in team_df.columns
                    else 0.0
                )

                summary[f"real_{metric}"] = real_value
                summary[f"sim_{metric}"] = sim_value
                summary[f"abs_diff_{metric}"] = abs(real_value - sim_value)

                style_diffs.append(abs(real_value - sim_value))

            summary["style_profile_mae_mean"] = (
                float(np.mean(style_diffs)) if style_diffs else 0.0
            )
            summary["style_profile_mae_std"] = (
                float(np.std(style_diffs)) if style_diffs else 0.0
            )

            summary_rows.append(summary)

            pd.DataFrame(fixture_rows).to_csv(
                os.path.join(
                    args.output_dir, "full_season_fixture_results_partial.csv"
                ),
                index=False,
            )

            pd.DataFrame(summary_rows).to_csv(
                os.path.join(args.output_dir, "full_season_summary_partial.csv"),
                index=False,
            )

        except Exception as e:
            print(f"FAILED team {team_name}: {e}")

            failed_rows.append(
                {
                    "team_id": team_id,
                    "team_name": team_name,
                    "error": str(e),
                }
            )

    fixture_df = pd.DataFrame(fixture_rows)
    summary_df = pd.DataFrame(summary_rows)
    failed_df = pd.DataFrame(failed_rows)

    fixture_path = os.path.join(args.output_dir, "full_season_fixture_results.csv")
    summary_path = os.path.join(args.output_dir, "full_season_summary.csv")
    failed_path = os.path.join(args.output_dir, "failed_full_season.csv")

    fixture_df.to_csv(fixture_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    if len(failed_df) > 0:
        failed_df.to_csv(failed_path, index=False)

    print("\nDone.")
    print(f"Fixture results: {fixture_path}")
    print(f"Summary: {summary_path}")

    if len(failed_df) > 0:
        print(f"Failed: {failed_path}")
        raise RuntimeError("Incomplete simulation. Inspect failed_full_season.csv")


if __name__ == "__main__":
    main()
