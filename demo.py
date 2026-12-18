"""Recompute a hypothetical signing from synthetic profiles."""

import csv
import random
from argparse import ArgumentParser
from pathlib import Path

from player_team_fit.players import EMBEDDING_COLS, ID_COLS, build_player_embeddings
from player_team_fit.ranking import compute_player_team_fit
from player_team_fit.teams import build_team_embeddings
from player_team_fit.transfer import simulate_transfer


def generate_profiles(path):
    """Generate fictional profiles locally with a fixed seed."""
    rng = random.Random(301)
    names = ["Sam Reed", "Leo Hill", "Alex Vale", "Dani Lake", "Jo Park", "Mika West"]
    clubs = ["Harbour FC", "Vale City", "East Town"]
    scales = [3, 1, 1, .4, .3, .2, 1, .4, .4, .3, .4, 1, 20, 1, 1, 1, 2, 18, .3, 80]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(ID_COLS + EMBEDDING_COLS)
        for i, name in enumerate(names):
            meta = [100+i, name, i//2+1, clubs[i//2], "Demo", "Synthetic", 600+90*i, 12]
            writer.writerow(meta + [round(rng.uniform(.02, .4)*k, 4) for k in scales])


def run(folder, incoming="Alex Vale"):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    sample = Path(__file__).parent / "examples" / "profiles.csv"
    if not sample.exists():
        sample = folder / "synthetic_profiles.csv"
        generate_profiles(sample)
    players, teams = folder / "players.csv", folder / "teams.csv"
    build_player_embeddings(sample, players)
    build_team_embeddings(players, teams)
    compute_player_team_fit(players, teams, folder / "ranking.csv", True)
    simulate_transfer(
        players, teams, "Harbour FC", incoming, "Sam Reed", folder / "transfer.csv"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--incoming",
        choices=["Alex Vale", "Dani Lake", "Jo Park", "Mika West"],
        default="Alex Vale",
    )
    run("outputs", parser.parse_args().incoming)
