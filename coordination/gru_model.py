"""Versioned GRU for anonymous peer trajectory prediction (Task 3 MVP)."""

import torch
from torch import nn


MODEL_FORMAT = "task3-world-model-gru-v1"
FEATURE_SIZE = 6
OUTPUT_SIZE = 3


class Task3TrajectoryGRU(nn.Module):
    """Encode each anonymous peer independently and predict 3D position deltas."""

    def __init__(
        self,
        hidden_size=64,
        history_length=8,
        prediction_horizon=8,
        peer_capacity=3,
        layout_conditioning=False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.peer_capacity = int(peer_capacity)
        self.layout_conditioning = bool(layout_conditioning)
        self.encoder = nn.GRU(
            input_size=FEATURE_SIZE,
            hidden_size=self.hidden_size,
            batch_first=True,
        )
        self.layout_embed = (
            nn.Embedding(2, self.hidden_size) if self.layout_conditioning else None
        )
        self.position_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(
                self.hidden_size,
                self.prediction_horizon * OUTPUT_SIZE,
            ),
        )

    def forward(self, peer_history, prediction_mask, layout_id=None):
        if peer_history.ndim != 4:
            raise ValueError("peer_history must have shape (B,P,H,6)")
        batch, peers, history, features = peer_history.shape
        if history != self.history_length or features != FEATURE_SIZE:
            raise ValueError(
                f"expected history shape (B,P,{self.history_length},{FEATURE_SIZE})"
            )
        if peers != self.peer_capacity:
            raise ValueError(f"expected {self.peer_capacity} peer slots, got {peers}")
        if prediction_mask.shape != (batch, peers):
            raise ValueError("prediction_mask must have shape (B,P)")

        flattened = peer_history.reshape(batch * peers, history, features)
        _, hidden = self.encoder(flattened)
        feat = hidden[-1]
        if self.layout_embed is not None:
            if layout_id is None:
                lid = torch.zeros(batch, dtype=torch.long, device=feat.device)
            else:
                lid = layout_id.to(dtype=torch.long, device=feat.device)
            feat = feat + self.layout_embed(lid).repeat_interleave(peers, dim=0)
        deltas = self.position_head(feat).reshape(
            batch, peers, self.prediction_horizon, OUTPUT_SIZE
        )
        mask = prediction_mask.to(dtype=torch.bool, device=deltas.device)
        return torch.where(mask[..., None, None], deltas, torch.zeros_like(deltas))


def load_task3_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != MODEL_FORMAT:
        raise ValueError(
            f"unsupported Task 3 checkpoint format: {checkpoint.get('format')!r}"
        )
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint is missing model_config")
    model = Task3TrajectoryGRU(**config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
