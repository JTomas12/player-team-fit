"""Simulate one pairing from a local checkpoint bundle, mirrored across sides."""

import json
from argparse import ArgumentParser
from pathlib import Path

import torch

from . import season as s
from .model import FEATURES, LEMTokenizer


def load(root, team, base_only=False):
    model_path = root / s.DEFAULT_BASE_MODEL
    meta = s.load_json(root / s.DEFAULT_BASE_META)
    if meta["feature_cols"] != FEATURES:
        raise ValueError("Unexpected checkpoint feature order")
    if base_only:
        return s.build_base_model(model_path, meta)
    folder = root / s.DEFAULT_ADAPTER_ROOT
    candidates = [(p, s.load_json(p)) for p in folder.glob("*_meta_embeddings.json")]
    [(p, info)] = [(p, d) for p, d in candidates if d["team_id"] == team]
    if info["feature_cols"] != FEATURES:
        raise ValueError("Adapter feature order mismatch")
    return s.build_lora_model(
        model_path,
        meta,
        p.with_name(p.name.replace("_meta_", "_lora_").replace(".json", ".pt")),
        info,
    )


def play(
    root, team, opponent, n=10, seed=42, base_only=False, transfer=None, limit=2500
):
    if team == opponent or n < 1 or limit < 1:
        raise ValueError("Use distinct teams and positive counts")
    model = load(root, team, base_only)
    teams, tc = s.load_team_embedding_table(
        root / s.DEFAULT_TEAM_EMBEDDINGS, 188146, 707
    )
    players, pc = s.load_player_embedding_table(
        root / s.DEFAULT_PLAYER_EMBEDDINGS, 188146, 707
    )
    a, b = [s.get_team_emb(teams, tc, t) for t in (team, opponent)]
    x, y = [s.get_team_player_avg(players, pc, t) for t in (team, opponent)]
    if transfer:
        if int(s.pd.read_csv(transfer).iloc[0]["target_team_id"]) != team:
            raise ValueError("Transfer target and selected team differ")
        a, _ = s.load_transfer_embedding(transfer)
    tok = LEMTokenizer()
    with torch.inference_mode():
        first = s.simulate_fixture(model, tok, FEATURES, a, b, x, y, n, limit, seed)
        second = s.simulate_fixture(
            model, tok, FEATURES, b, a, y, x, n, limit, seed + 1
        )
    result = s.mirror_average_sim(first, second)
    result["completed"] = first["finished_total"] + second["finished_total"]
    result["requested"] = 2 * n
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--team", type=int, required=True)
    parser.add_argument("--opponent", type=int, required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--base-only", action="store_true")
    result = play(**vars(parser.parse_args()))
    if result["completed"] != result["requested"]:
        raise SystemExit(
            f"Incomplete matches: {result['completed']} of {result['requested']} finished"
        )
    print(json.dumps(result, indent=2, default=float))
