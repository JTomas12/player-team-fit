"""Build both training datasets, train the base, fit team adapters, compare CE."""

import argparse
import os
import random
from pathlib import Path

import pandas as pd
import torch

from player_team_fit import (
    match,
    players,
    profiles,
    tabular,
    teams,
    train_base,
    train_lora,
)
from player_team_fit.team_utils import slugify_team_name


def synthetic(root):
    rng = random.Random(42)
    names = ["Harbour FC", "Vale City"]
    for season in [188145, 188146]:
        events = []
        for game in range(5):
            for i in range(96):
                side = (i // 3) % 2
                who = side * 2 + rng.randrange(2)
                events.append(
                    dict(
                        id=game * 100 + i,
                        match_id=season * 100 + game,
                        team_id=side + 1,
                        team_name=names[side],
                        opponent_team_id=2 - side,
                        opponent_team_name=names[1 - side],
                        player_id=101 + who,
                        player_name=["Sam Reed", "Leo Hill", "Alex Vale", "Dani Lake"][
                            who
                        ],
                        match_period="1H" if i < 48 else "2H",
                        minute=i * 90 // 96,
                        second=i % 60,
                        match_timestamp=i * 55000,
                        type_primary=rng.choice(
                            [
                                "pass",
                                "pass",
                                "carry",
                                "touch",
                                "cross",
                                "right_foot_shot",
                            ]
                        ),
                        x=rng.randrange(101),
                        y=rng.randrange(101),
                        pass_accurate=i % 2,
                        season_name=str(season),
                        competition_name="Synthetic",
                    )
                )
        pd.DataFrame(events).to_feather(root / f"{season}.feather")


def prepare(path, adaptation, minimum):
    season = int(path.stem)
    seasons, competitions = tabular.load_metadata("seasons.csv", "competitions.csv")
    meta = seasons.loc[seasons.wy_id == season].iloc[0]
    comp = int(meta.competition_id)
    folder = Path("outputs") / str(season)
    folder.mkdir(parents=True, exist_ok=True)
    data = pd.read_feather(path)
    data["season_name"] = str(meta["name"])
    data["competition_name"] = str(
        competitions.loc[competitions.wy_id == comp, "name"].iloc[0]
    )
    # Profile extraction needs readable names, while the tabular converter uses numeric file stems.
    enriched = folder / "named.feather"
    data.to_feather(enriched)
    profiles.build_player_profiles(str(enriched), str(folder), minimum)
    enriched.unlink()
    p = folder / "players.csv"
    t = folder / "teams.csv"
    players.build_player_embeddings(folder / "player_profiles_summary.csv", p)
    teams.build_team_embeddings(p, t)
    for f in [p, t]:
        df = pd.read_csv(f)
        df["competition_id"] = comp
        df["season_id"] = season
        df.to_csv(f, index=False)
        if adaptation:
            df.to_csv(
                match.s.DEFAULT_PLAYER_EMBEDDINGS
                if f == p
                else match.s.DEFAULT_TEAM_EMBEDDINGS,
                index=False,
            )
    team, cols = tabular.load_team_embeddings(t)
    player, pc = tabular.load_player_embeddings(p)
    assert cols == pc and len(cols) == 20
    output = "tabular_lem_embeddings_lora" if adaptation else "tabular_lem_embeddings"
    tabular.process_events_file(
        str(path), team, player, cols, seasons, competitions, output, 3, 4
    )


def fit(team_id, name, epochs):
    train_lora.main(
        [
            "--target-team-id",
            str(team_id),
            "--target-team-name",
            name,
            "--epochs",
            str(epochs),
        ]
    )


def compare(team_id, name):
    folder = Path(match.s.DEFAULT_ADAPTER_ROOT)
    split = match.s.load_json(
        folder / (slugify_team_name(name) + "_match_split_embeddings.json")
    )
    rows = train_lora.load_and_filter_tabular_files(
        train_lora.get_all_tabular_files("tabular_lem_embeddings_lora"),
        team_id,
        match.FEATURES,
        101,
    )
    val = rows[rows.match_id.isin(split["val_matches"])]
    loader = train_lora.make_loader(val, match.FEATURES, 1024, False, 42)
    out = {"team_id": team_id, "team_name": name, "val_rows": len(val)}
    for base, key in [(True, "base_ce"), (False, "lora_ce")]:
        out[key] = train_lora.evaluate_loss(
            match.load(Path("."), team_id, base), loader, torch.nn.CrossEntropyLoss()
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="New directory for all outputs"
    )
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--data",
        type=Path,
        help="Private directory with train_events, seasons.csv, competitions.csv and fine_tuning/train_lora_events",
    )
    parser.add_argument("--base-epochs", type=int)
    parser.add_argument("--adapter-epochs", type=int)
    parser.add_argument(
        "--team", type=int, help="Fit one team by ID instead of all teams"
    )
    parser.add_argument("--min-events", type=int)
    args = parser.parse_args()
    if args.synthetic == bool(args.data):
        parser.error("Choose either --synthetic or --data PATH")
    if any(
        v is not None and v < 1
        for v in [args.base_epochs, args.adapter_epochs, args.min_events]
    ):
        parser.error("Epochs and event thresholds must be positive")
    source = args.data.resolve() if args.data else None
    args.run.mkdir(parents=True, exist_ok=False)
    os.chdir(args.run)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.synthetic:
        synthetic(Path("."))
        pd.DataFrame(
            dict(
                wy_id=[188145, 188146],
                name=["188145", "188146"],
                competition_id=[707, 707],
            )
        ).to_csv("seasons.csv", index=False)
        pd.DataFrame(dict(wy_id=[707], name=["Synthetic"])).to_csv(
            "competitions.csv", index=False
        )
        base = [Path("188145.feather")]
        target = Path("188146.feather")
    else:
        for f in ["seasons.csv", "competitions.csv"]:
            Path(f).write_bytes((source / f).read_bytes())
        base = sorted((source / "train_events").glob("*.feather"))
        target = source / "fine_tuning/train_lora_events/188146.feather"
    if not base or not target.exists() or any(p.stem == target.stem for p in base):
        raise ValueError(
            "Provide historical seasons and a separate 188146 adaptation file."
        )
    minimum = args.min_events or (5 if args.synthetic else 500)
    for path in base:
        prepare(path, False, minimum)
    prepare(target, True, minimum)
    train_base.EPOCHS = args.base_epochs or (1 if args.synthetic else 5)
    train_base.main()
    clubs = match.s.get_teams_from_events_file(target)
    if args.team is not None:
        clubs = clubs[clubs.team_id == args.team]
    if clubs.empty:
        raise ValueError("No matching team")
    report = []
    for row in clubs.itertuples():
        fit(
            row.team_id,
            row.team_name,
            args.adapter_epochs or (1 if args.synthetic else 40),
        )
        report.append(compare(row.team_id, row.team_name))
        pd.DataFrame(report).to_csv("validation.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))
    if args.synthetic:
        result = match.play(
            Path("."),
            int(clubs.team_id.iloc[0]),
            3 - int(clubs.team_id.iloc[0]),
            4,
            limit=2500,
        )
        print(
            "Synthetic simulation finished",
            result["completed"],
            "of",
            result["requested"],
        )
        if result["completed"] != result["requested"]:
            raise RuntimeError("Incomplete synthetic simulation")


if __name__ == "__main__":
    main()
