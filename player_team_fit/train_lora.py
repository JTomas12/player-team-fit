# train_team_lora_adapter_with_embeddings.py

import argparse
import gc
import glob
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .model import DEVICE, MLPWithEmbeddings

# =========================================================
# Config
# =========================================================

TARGET_TEAM_ID = None
TARGET_TEAM_NAME = None

TABULAR_DIR = "tabular_lem_embeddings_lora"

BASE_MODEL_PATH = "models/base_lem_mlp_sq3_196_with_embeddings.pt"
BASE_META_PATH = "models/base_lem_mlp_sq3_196_with_embeddings_meta.json"

ADAPTER_DIR = "adapters_with_embeddings/2022_2023"

# Model / training
BATCH_SIZE = 1024
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
TRAIN_RATIO = 0.80
SEED = 42

# LoRA
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

# In MLPWithEmbeddings:
# model.model = [
#   0 Linear,
#   1 BatchNorm,
#   2 ReLU,
#   3 Dropout,
#   4 Linear,
#   5 BatchNorm,
#   6 ReLU,
#   7 Dropout,
#   8 Linear,
#   9 BatchNorm,
#   10 ReLU,
#   11 Dropout,
#   12 Linear output
# ]
DEFAULT_TARGET_LAYERS = [0, 4, 8]


# =========================================================
# Utility
# =========================================================


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_all_tabular_files(tabular_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(tabular_dir, "*.feather")))


# =========================================================
# LoRA
# =========================================================

from .lora import (
    LoRALinear,
    apply_lora_to_mlp_with_embeddings,
    freeze_backbone,
    freeze_batchnorm,
)
from .team_utils import slugify_team_name as team_slug


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    out = {}

    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            out[f"{name}.A"] = module.A.detach().cpu()
            out[f"{name}.B"] = module.B.detach().cpu()

    return out


# =========================================================
# Data loading
# =========================================================


def load_and_filter_tabular_files(
    files: List[str],
    target_team_id: int,
    feature_cols: List[str],
    output_size: int,
) -> pd.DataFrame:
    frames = []

    required_meta = [
        "match_id",
        "acting_team_id",
        "opposition_team_id",
        "target",
    ]

    for path in files:
        print(f"Loading {path}")

        df = pd.read_feather(path)
        df.columns = df.columns.astype(str).str.strip()

        missing_meta = [c for c in required_meta if c not in df.columns]
        if missing_meta:
            raise ValueError(
                f"{path} missing required metadata columns: {missing_meta}"
            )

        missing_features = [c for c in feature_cols if c not in df.columns]
        if missing_features:
            raise ValueError(
                f"{path} missing base model feature columns: {missing_features[:20]}"
            )

        # Matches involving the target team:
        # - target team actions
        # - opponent actions against target team
        team_rows = df[
            (df["acting_team_id"] == target_team_id)
            | (df["opposition_team_id"] == target_team_id)
        ].copy()

        if len(team_rows) == 0:
            print("  no rows for target team in this file")
            continue

        # Clean target
        team_rows["target"] = pd.to_numeric(team_rows["target"], errors="coerce")
        team_rows = team_rows.dropna(subset=["target"])
        team_rows["target"] = team_rows["target"].astype(np.int64)

        # Remove invalid target values
        team_rows = team_rows[
            (team_rows["target"] >= 0) & (team_rows["target"] < output_size)
        ].copy()

        if len(team_rows) == 0:
            print("  all rows removed after target cleaning")
            continue

        frames.append(team_rows)

        print(
            f"  kept rows={len(team_rows)} | matches={team_rows['match_id'].nunique()}"
        )

    if not frames:
        raise RuntimeError(
            f"No rows found for target_team_id={target_team_id}. "
            f"Check team ID and tabular files."
        )

    out = pd.concat(frames, ignore_index=True)

    print("\nFiltered LoRA dataframe:")
    print(f"rows: {len(out)}")
    print(f"matches: {out['match_id'].nunique()}")

    return out


def split_by_match(
    df: pd.DataFrame,
    train_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[int], List[int]]:
    matches = sorted(df["match_id"].dropna().astype(int).unique().tolist())

    if len(matches) < 2:
        raise RuntimeError("Need at least 2 matches to create train/validation split.")

    rng = np.random.default_rng(seed)
    matches = np.array(matches)
    rng.shuffle(matches)

    n_train = max(1, int(len(matches) * train_ratio))
    n_train = min(n_train, len(matches) - 1)

    train_matches = sorted(matches[:n_train].astype(int).tolist())
    val_matches = sorted(matches[n_train:].astype(int).tolist())

    train_df = df[df["match_id"].isin(train_matches)].copy()
    val_df = df[df["match_id"].isin(val_matches)].copy()

    if len(train_df) == 0 or len(val_df) == 0:
        raise RuntimeError("Empty train or validation split after match split.")

    return train_df, val_df, train_matches, val_matches


def make_loader(
    df: pd.DataFrame,
    feature_cols: List[str],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df["target"], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan).fillna(-1)
    y = y.replace([np.inf, -np.inf], np.nan)

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid].astype(np.int64)

    X = X.astype(np.float32)

    X_t = torch.tensor(X.values, dtype=torch.float32)
    y_t = torch.tensor(y.values, dtype=torch.long)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        TensorDataset(X_t, y_t),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator if shuffle else None,
    )


# =========================================================
# Training
# =========================================================


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
) -> float:
    model.eval()
    freeze_batchnorm(model)

    losses = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            logits = model(xb)
            loss = loss_fn(logits, yb)

            losses.append(loss.item())

    return float(np.mean(losses)) if losses else float("nan")


def train_lora(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Tuple[nn.Module, Dict]:
    loss_fn = nn.CrossEntropyLoss()

    params = [p for p in model.parameters() if p.requires_grad]

    if not params:
        raise RuntimeError(
            "No trainable parameters found. LoRA injection likely failed."
        )

    optimizer = optim.Adam(
        params,
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val = float("inf")
    best_state = None

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    print("\nTraining LoRA")
    print(f"trainable_params: {sum(p.numel() for p in params)}")

    for epoch in range(1, epochs + 1):
        model.train()
        freeze_batchnorm(model)

        batch_losses = []

        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
        val_loss = evaluate_loss(model, val_loader, loss_fn)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_val_loss"] = float(best_val)

    return model, history


def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--target-team-id", type=int, required=True)
    parser.add_argument("--target-team-name", type=str, required=True)

    parser.add_argument("--tabular-dir", type=str, default=TABULAR_DIR)
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_PATH)
    parser.add_argument("--base-meta", type=str, default=BASE_META_PATH)
    parser.add_argument("--adapter-dir", type=str, default=ADAPTER_DIR)

    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)

    return parser.parse_args(argv)


# =========================================================
# Main
# =========================================================


def main(argv=None):
    global TARGET_TEAM_ID, TARGET_TEAM_NAME
    global TABULAR_DIR, BASE_MODEL_PATH, BASE_META_PATH, ADAPTER_DIR
    global EPOCHS, BATCH_SIZE, LR

    args = parse_args(argv)

    TARGET_TEAM_ID = args.target_team_id
    TARGET_TEAM_NAME = args.target_team_name
    TABULAR_DIR = args.tabular_dir
    BASE_MODEL_PATH = args.base_model
    BASE_META_PATH = args.base_meta
    ADAPTER_DIR = args.adapter_dir
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    LR = args.lr

    set_seed(SEED)
    ensure_dir(ADAPTER_DIR)

    base_meta = load_json(BASE_META_PATH)

    feature_cols = base_meta["feature_cols"]
    input_size = int(base_meta["input_size"])
    output_size = int(base_meta["output_size"])
    hidden = base_meta["hidden"]
    dropout = float(base_meta["dropout"])

    tabular_files = get_all_tabular_files(TABULAR_DIR)

    if not tabular_files:
        raise RuntimeError(f"No .feather files found in {TABULAR_DIR}")

    print("LoRA configuration")
    print("------------------")
    print(f"target_team_id: {TARGET_TEAM_ID}")
    print(f"target_team_name: {TARGET_TEAM_NAME}")
    print(f"tabular_dir: {TABULAR_DIR}")
    print(f"base_model: {BASE_MODEL_PATH}")
    print(f"input_size: {input_size}")
    print(f"output_size: {output_size}")
    print(f"feature_cols: {len(feature_cols)}")
    print(f"tabular_files: {len(tabular_files)}")

    df = load_and_filter_tabular_files(
        files=tabular_files,
        target_team_id=TARGET_TEAM_ID,
        feature_cols=feature_cols,
        output_size=output_size,
    )

    train_df, val_df, train_matches, val_matches = split_by_match(
        df=df,
        train_ratio=TRAIN_RATIO,
        seed=SEED,
    )

    print("\nSplit")
    print("-----")
    print(f"train_matches: {len(train_matches)}")
    print(f"val_matches: {len(val_matches)}")
    print(f"train_rows: {len(train_df)}")
    print(f"val_rows: {len(val_df)}")

    train_loader = make_loader(
        df=train_df,
        feature_cols=feature_cols,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_loader = make_loader(
        df=val_df,
        feature_cols=feature_cols,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    model = MLPWithEmbeddings(
        input_size=input_size,
        hidden_size=hidden,
        output_size=output_size,
        dropout_rate=dropout,
    ).to(DEVICE)

    state = torch.load(BASE_MODEL_PATH, weights_only=True, map_location=DEVICE)
    model.load_state_dict(state)

    freeze_backbone(model)

    model = apply_lora_to_mlp_with_embeddings(
        model=model,
        target_layer_indices=DEFAULT_TARGET_LAYERS,
        r=LORA_R,
        alpha=LORA_ALPHA,
        dropout=LORA_DROPOUT,
    )

    freeze_batchnorm(model)

    print("\nParameters")
    print("----------")
    print(f"total_params: {count_total_params(model)}")
    print(f"trainable_params: {count_trainable_params(model)}")

    model, history = train_lora(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    slug = team_slug(TARGET_TEAM_NAME)

    adapter_path = os.path.join(ADAPTER_DIR, f"{slug}_lora_embeddings.pt")
    meta_path = os.path.join(ADAPTER_DIR, f"{slug}_meta_embeddings.json")
    split_path = os.path.join(ADAPTER_DIR, f"{slug}_match_split_embeddings.json")

    torch.save(get_lora_state_dict(model), adapter_path)

    meta = {
        "team_id": int(TARGET_TEAM_ID),
        "team_name": TARGET_TEAM_NAME,
        "tabular_dir": TABULAR_DIR,
        "base_model_path": BASE_MODEL_PATH,
        "base_meta_path": BASE_META_PATH,
        "model_type": "MLPWithEmbeddings",
        "input_size": input_size,
        "output_size": output_size,
        "hidden": hidden,
        "dropout": dropout,
        "feature_cols": feature_cols,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "train_ratio": TRAIN_RATIO,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_layers": DEFAULT_TARGET_LAYERS,
        "rows_filtered": int(len(df)),
        "n_matches_filtered": int(df["match_id"].nunique()),
        "n_train_matches": int(len(train_matches)),
        "n_val_matches": int(len(val_matches)),
        "n_train_rows": int(len(train_df)),
        "n_val_rows": int(len(val_df)),
        "total_params": int(count_total_params(model)),
        "trainable_params": int(count_trainable_params(model)),
        "history": history,
        "seed": int(SEED),
    }

    split_info = {
        "train_matches": [int(x) for x in train_matches],
        "val_matches": [int(x) for x in val_matches],
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print("\nSaved")
    print("-----")
    print(f"adapter: {adapter_path}")
    print(f"meta: {meta_path}")
    print(f"split: {split_path}")

    del df, train_df, val_df, train_loader, val_loader
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
