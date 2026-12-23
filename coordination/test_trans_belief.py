"""CPU unit tests for Task 4 Transformer Belief Model (NOT RUN offline)."""

import unittest

import torch

from coordination.trans_model import Task4BeliefTransformer


class Task4BeliefModelTests(unittest.TestCase):
    def test_partial_observation_1_to_7_steps_and_empty_tracks(self):
        model = Task4BeliefTransformer(
            d_model=32, nhead=4, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=64, history_length=8, prediction_horizon=8,
            peer_capacity=3, station_count=12,
        )
        model.eval()
        b, h, p, k = 2, 8, 3, 12
        ego = torch.randn(b, h, 13)
        ego_valid = torch.ones(b, h, dtype=torch.bool)
        peer = torch.randn(b, p, h, 6)
        peer_valid = torch.zeros(b, p, h, dtype=torch.bool)
        # Slot 0: 3 steps observed (partial), Slot 1: 0 steps (completely unseen), Slot 2: 8 steps
        peer_valid[:, 0, -3:] = True
        peer_valid[:, 2, :] = True
        peer_visible = torch.tensor([[True, False, False], [False, False, True]])
        stations = torch.randn(b, k, 3)
        completed = torch.zeros(b, k, dtype=torch.bool)
        prior = torch.randn(b, p, 8)

        out = model(ego, ego_valid, peer, peer_valid, peer_visible, stations, completed, prior)
        self.assertEqual(out["position_delta"].shape, (b, p, 8, 3))
        self.assertEqual(out["log_std"].shape, (b, p, 8, 3))
        self.assertEqual(out["intent_logits"].shape, (b, p, k + 2))
        self.assertTrue(torch.isfinite(out["position_delta"]).all())
        self.assertTrue(torch.isfinite(out["log_std"]).all())
        self.assertTrue(torch.isfinite(out["intent_logits"]).all())


if __name__ == "__main__":
    unittest.main()
