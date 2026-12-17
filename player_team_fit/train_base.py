# train_base_mlp_with_embeddings.py

import gc
import glob
import json
import os
import random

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

HIDDEN = [196, 196, 196]
BATCH_SIZE = 1024
EPOCHS = int(os.environ.get("BASE_EPOCHS", "5"))
LR = 1e-3
DROPOUT = 0.25
SEED = 42

TABULAR_DIR = "tabular_lem_embeddings"

OUT_PT = "models/base_lem_mlp_sq3_196_with_embeddings.pt"
OUT_META = "models/base_lem_mlp_sq3_196_with_embeddings_meta.json"

# Metadata columns that must not be used as model input
EXCLUDE_COLS = [
    "target",
    "match_id",
    "season_id",
    "competition_id",
    "acting_team_id",
    "opposition_team_id",
    "player_id",
]


# =========================================================
# Reproducibility
# =========================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# Data helpers
# =========================================================


def get_all_tabular_files(tabular_dir: str):
    return sorted(glob.glob(os.path.join(tabular_dir, "*.feather")))


def get_feature_cols(df):
    from .model import FEATURES

    missing = set(FEATURES + ["target"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    return FEATURES.copy()


def load_one_file(fname: str, expected_feature_cols=None):
    df = pd.read_feather(fname)

    if "target" not in df.columns:
        raise ValueError(f"'target' column missing in {fname}")

    if expected_feature_cols is None:
        feature_cols = get_feature_cols(df)
    else:
        missing = [c for c in expected_feature_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"{fname} missing expected feature columns: {missing[:10]}"
            )
        feature_cols = expected_feature_cols

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df["target"], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan).fillna(-1)
    y = y.replace([np.inf, -np.inf], np.nan)

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid].astype(np.int64)

    X = X.astype(np.float32)

    return X.values, y.values, feature_cols


def save_meta(path: str, meta: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


# =========================================================
# Training
# =========================================================


def main():
    set_seed(SEED)
    os.makedirs("models", exist_ok=True)

    train_files = get_all_tabular_files(TABULAR_DIR)

    if not train_files:
        raise RuntimeError(f"No tabular files found in {TABULAR_DIR}/")

    print(f"Found {len(train_files)} tabular files")

    # Shuffle files once, reproducibly.
    rng = np.random.default_rng(SEED)
    train_files = list(train_files)
    rng.shuffle(train_files)

    # Infer features from the first file.
    X0, y0, feature_cols = load_one_file(train_files[0])
    input_size = X0.shape[1]

    # Safer than using only first shard, because not all shards may contain all target values.
    output_size = 101  # Fixed event vocabulary, even for small samples

    print("\nModel/data configuration:")
    print("input_size:", input_size)
    print("output_size:", output_size)
    print("feature_count:", len(feature_cols))
    print("first 10 features:", feature_cols[:10])
    print("last 10 features:", feature_cols[-10:])

    team_emb_cols = [c for c in feature_cols if c.startswith("team_emb_")]
    opp_emb_cols = [c for c in feature_cols if c.startswith("opp_emb_")]
    player_emb_cols = [c for c in feature_cols if c.startswith("player_emb_")]

    print("\nEmbedding columns:")
    print("team embedding cols:", len(team_emb_cols))
    print("opponent embedding cols:", len(opp_emb_cols))
    print("player embedding cols:", len(player_emb_cols))

    if len(team_emb_cols) == 0 or len(opp_emb_cols) == 0 or len(player_emb_cols) == 0:
        raise RuntimeError(
            "Missing embedding columns. Check tabular_lem_embeddings files."
        )

    model = MLPWithEmbeddings(
        input_size=input_size,
        hidden_size=HIDDEN,
        output_size=output_size,
        dropout_rate=DROPOUT,
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    training_history = []

    for epoch in range(EPOCHS):
        model.train()
        epoch_losses = []

        for i, fname in enumerate(train_files, start=1):
            print(
                f"\nEpoch {epoch + 1}/{EPOCHS} | File {i}/{len(train_files)} | {fname}"
            )

            X, y, _ = load_one_file(fname, expected_feature_cols=feature_cols)

            if len(y) == 0:
                print("  skipped empty shard")
                continue

            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.long)

            generator = torch.Generator()
            generator.manual_seed(SEED + epoch)

            loader = DataLoader(
                TensorDataset(X_t, y_t),
                batch_size=BATCH_SIZE,
                shuffle=True,
                drop_last=len(y) % BATCH_SIZE == 1,
                generator=generator,
            )

            file_losses = []

            for xb, yb in loader:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)

                optimizer.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()

                file_losses.append(loss.item())

            mean_file_loss = (
                float(np.mean(file_losses)) if file_losses else float("nan")
            )
            epoch_losses.extend(file_losses)

            print(f"  file loss: {mean_file_loss:.6f}")

            del X, y, X_t, y_t, loader
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        training_history.append(
            {
                "epoch": epoch + 1,
                "mean_loss": mean_epoch_loss,
            }
        )

        print(f"\nEpoch {epoch + 1} mean loss: {mean_epoch_loss:.6f}")

    torch.save(model.state_dict(), OUT_PT)

    meta = {
        "model_type": "MLPWithEmbeddings",
        "tabular_dir": TABULAR_DIR,
        "model_path": OUT_PT,
        "input_size": input_size,
        "output_size": output_size,
        "hidden": HIDDEN,
        "dropout": DROPOUT,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "seed": SEED,
        "excluded_cols": EXCLUDE_COLS,
        "feature_cols": feature_cols,
        "team_embedding_dim": len(team_emb_cols),
        "opp_embedding_dim": len(opp_emb_cols),
        "player_embedding_dim": len(player_emb_cols),
        "n_train_files": len(train_files),
        "training_history": training_history,
    }

    save_meta(OUT_META, meta)

    print("\nSaved:")
    print(OUT_PT)
    print(OUT_META)


if __name__ == "__main__":
    main()
