import unittest

import pandas as pd
import torch

from player_team_fit.lora import (
    apply_lora_to_mlp_with_embeddings,
    freeze_backbone,
    freeze_batchnorm,
)
from player_team_fit.model import FEATURES, MLPWithEmbeddings
from player_team_fit.season import expected_points
from player_team_fit.train_base import get_feature_cols
from player_team_fit.train_lora import get_lora_state_dict, split_by_match


class PipelineTests(unittest.TestCase):
    def test_feature_contract(self):
        df = pd.DataFrame(
            columns=[
                "match_id",
                "season_id",
                "team_id",
                "acting_team_id",
                "opposition_team_id",
                "competition_id",
                "player_id",
                "target",
            ]
            + FEATURES[::-1]
        )
        self.assertEqual(len(set(FEATURES)), 93)
        self.assertEqual(get_feature_cols(df), FEATURES)
        with self.assertRaises(ValueError):
            get_feature_cols(df.drop(columns="h"))

    def test_disjoint_matches(self):
        df = pd.DataFrame({"match_id": list(range(10)) * 3})
        train, val, a, b = split_by_match(df, 0.8, 42)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(train) + len(val), len(df))
        self.assertEqual(len(b), 2)

    def test_adapter(self):
        net = MLPWithEmbeddings(93, [196] * 3, 101).eval()
        x = torch.randn(5, 93)
        reference = net(x).detach()
        freeze_backbone(net)
        apply_lora_to_mlp_with_embeddings(net, [0, 4, 8], 32, 64, 0.05)
        net.eval()
        torch.testing.assert_close(net(x), reference)
        self.assertEqual(
            sum(p.numel() for p in net.parameters() if p.requires_grad), 34336
        )
        self.assertEqual(len(get_lora_state_dict(net)), 6)
        net.train()
        freeze_batchnorm(net)
        net(x).sum().backward()
        self.assertTrue(
            all(p.grad is None for p in net.parameters() if not p.requires_grad)
        )

    def test_points(self):
        self.assertAlmostEqual(expected_points(0.5, 0.2, 0.3), 1.7)
