"""Compare two matching single-club runs."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd


def compare(before, after):
    a, b = [pd.read_csv(Path(p) / "full_season_summary.csv") for p in (before, after)]
    if len(a) != 1 or len(b) != 1:
        raise ValueError("Run each scenario with --one-team-id.")
    keys = ["team_id", "season", "n_matches", "seed", "n_sims", "max_sims"]
    if not a[keys].equals(b[keys]):
        raise ValueError("Different teams, seasons or simulation settings")
    paths = [Path(p) / "full_season_fixture_results.csv" for p in (before, after)]
    if all(p.is_file() for p in paths):
        x, y = [pd.read_csv(p).match_id.tolist() for p in paths]
        if x != y:
            raise ValueError("Fixture order differs")
    metrics = ["sum_pred_xpts", "sum_pred_goals_for", "sum_pred_goals_against"]
    metrics += [
        c
        for c in a
        if c.startswith("sim_") and c in b and pd.api.types.is_numeric_dtype(a[c])
    ]
    result = pd.DataFrame(
        {"baseline": a[metrics].iloc[0], "scenario": b[metrics].iloc[0]}
    )
    result["delta"] = result.scenario - result.baseline
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("scenario")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = compare(args.baseline, args.scenario)
    print(table.to_string())
    if args.out:
        table.to_csv(args.out, index_label="metric")
