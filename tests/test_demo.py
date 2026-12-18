import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from demo import generate_profiles, run
from player_team_fit.transfer import simulate_transfer, unique_match


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        with redirect_stdout(io.StringIO()):
            run(cls.folder)
        cls.players = pd.read_csv(cls.folder / "players.csv")
        cls.teams = pd.read_csv(cls.folder / "teams.csv")
        cls.result = pd.read_csv(cls.folder / "transfer.csv").iloc[0]

    def test_published_sample_matches_synthetic_generator(self):
        sample = Path(__file__).resolve().parents[1] / "examples" / "profiles.csv"
        generated = self.folder / "generated.csv"
        generate_profiles(generated)
        self.assertEqual(sample.read_text(encoding="utf-8"), generated.read_text(encoding="utf-8"))

    def test_features(self):
        matrix = self.players.filter(regex="^emb_")
        self.assertEqual(matrix.shape, (6, 20))
        np.testing.assert_allclose(matrix.mean(), 0, atol=1e-10)

    def test_replacement(self):
        p = self.players.filter(regex="^emb_").to_numpy()
        initial = (600 * p[0] + 690 * p[1]) / 1290
        np.testing.assert_allclose(self.teams.filter(regex="^emb_").iloc[0], initial)
        updated = (690 * p[1] + 780 * p[2]) / 1290
        np.testing.assert_allclose(
            self.result.filter(regex="^sim_emb_").astype(float), updated
        )
        cosine = initial @ updated / (np.linalg.norm(initial) * np.linalg.norm(updated))
        self.assertAlmostEqual(
            self.result.team_identity_similarity_before_after, cosine
        )

    def test_rankings(self):
        ranks = pd.read_csv(self.folder / "ranking.csv")
        self.assertEqual(len(ranks), 12)
        self.assertFalse(
            (ranks.player_current_team_id == ranks.candidate_team_id).any()
        )
        for _, group in ranks.groupby("player_id"):
            self.assertEqual(
                group.sort_values(
                    "cosine_similarity", ascending=False
                ).fit_rank_for_player.tolist(),
                [1, 2],
            )

    def test_ambiguity(self):
        with self.assertRaises(ValueError):
            unique_match(pd.concat([self.players] * 2), "player_name", "Alex Vale")

    def test_wrong_team(self):
        with self.assertRaisesRegex(ValueError, "Outgoing"):
            simulate_transfer(
                self.folder / "players.csv",
                self.folder / "teams.csv",
                "Harbour FC",
                "Alex Vale",
                "Mika West",
                self.folder / "bad.csv",
            )
