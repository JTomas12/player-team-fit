"""Recompute a hypothetical signing from synthetic profiles."""

from argparse import ArgumentParser
from pathlib import Path

from player_team_fit.players import build_player_embeddings
from player_team_fit.ranking import compute_player_team_fit
from player_team_fit.teams import build_team_embeddings
from player_team_fit.transfer import simulate_transfer


def run(folder, incoming="Alex Vale"):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    sample = Path(__file__).parent / "examples" / "profiles.csv"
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
