"""Audit an external 2022/23 bundle without loading any raw event data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from player_team_fit import match as m


def check(root):
    ce = pd.read_csv(
        root
        / "results_with_embeddings/lora_ce_loss_visualizations/cross_entropy_team_comparison.csv"
    ).set_index("team_id")
    assert len(ce) == 18 and ce.index.is_unique
    epochs = []
    for team, row in ce.iterrows():
        model = m.load(root, team)
        with torch.no_grad():
            y = model(torch.zeros(2, 93, device=m.s.DEVICE))
            assert y.shape == (2, 101) and torch.isfinite(y).all()
        folder = root / m.s.DEFAULT_ADAPTER_ROOT
        [path] = [
            p
            for p in folder.glob("*_meta_embeddings.json")
            if m.s.load_json(p)["team_id"] == team
        ]
        d = m.s.load_json(path)
        split = m.s.load_json(
            path.with_name(path.name.replace("_meta_", "_match_split_"))
        )
        assert not set(split["train_matches"]).intersection(split["val_matches"])
        losses = d["history"]["val_loss"]
        assert d["epochs"] == len(losses)
        np.testing.assert_allclose(min(losses), row.lora_val_loss, atol=1e-8)
        epochs.append((len(losses), np.argmin(losses) + 1))
        print(
            row.team_name,
            len(losses),
            np.argmin(losses) + 1,
            min(losses),
            row.lora_val_loss,
        )
    print("Epochs / best epochs:", np.min(epochs, axis=0), np.max(epochs, axis=0))
    print(
        "Mean CE",
        ce.base_val_loss.mean(),
        ce.lora_val_loss.mean(),
        "Improved",
        sum(ce.base_val_loss > ce.lora_val_loss),
    )
    for club, case in [
        ("sporting", "gyokeres"),
        ("porto", "vinijr"),
        ("benfica", "ugarte"),
    ]:
        result = root / "results_with_embeddings"
        stats = ["sum_pred_xpts", "sum_pred_goals_for", "sum_pred_goals_against"]
        base = pd.read_csv(
            result / f"baseline_{club}_2022_2023/full_season_summary.csv"
        )
        transfer = pd.read_csv(
            result / f"transfer_{case}_to_{club}_2022_2023/full_season_summary.csv"
        )
        assert (
            len(base) == len(transfer) == 1
            and base.team_id.iloc[0] == transfer.team_id.iloc[0]
        )
        delta = transfer[stats].iloc[0] - base[stats].iloc[0]
        expected = pd.read_csv(
            result / f"compare_{case}_to_{club}_delta_extended.csv"
        ).set_index("metric")
        np.testing.assert_allclose(delta, expected.loc[stats, "delta"], atol=1e-6)
        print(club, delta.to_list())


if __name__ == "__main__":
    check(Path(sys.argv[1]))
