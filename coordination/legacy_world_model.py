"""Lightweight teammate trajectory world model: history -> future positions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


HIST = 8
HORIZON = 8
FEAT = 4  # dx, dy, vx, vy in ego frame (meters, m/s)
DT = 0.25


class TrajectoryWorldModel(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.encoder = nn.GRU(FEAT, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, HORIZON * 2),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # history: (B, HIST, FEAT) -> future relative positions (B, HORIZON, 2)
        _, h = self.encoder(history)
        out = self.head(h.squeeze(0))
        return out.view(-1, HORIZON, 2)


def history_features(positions: np.ndarray, times: np.ndarray) -> np.ndarray:
    """positions (T,2) absolute peer positions; return (HIST, FEAT) padded."""
    t = len(positions)
    feats = np.zeros((HIST, FEAT), np.float32)
    if t == 0:
        return feats
    # Use last HIST samples; velocity from adjacent samples.
    start = max(0, t - HIST)
    window = positions[start:]
    tw = times[start:]
    # Relative to last observed peer position (local frame origin at last peer pos).
    origin = window[-1]
    rel = window - origin
    for i in range(len(window)):
        idx = HIST - len(window) + i
        vx = vy = 0.0
        if i > 0:
            dt = max(DT, float(tw[i] - tw[i - 1]))
            vx = float((window[i, 0] - window[i - 1, 0]) / dt)
            vy = float((window[i, 1] - window[i - 1, 1]) / dt)
        feats[idx] = [rel[i, 0], rel[i, 1], vx, vy]
    return feats


def future_relative(positions: np.ndarray, t0: int) -> np.ndarray | None:
    """Future HORIZON absolute deltas relative to positions[t0]."""
    if t0 + HORIZON >= len(positions):
        return None
    origin = positions[t0]
    fut = positions[t0 + 1 : t0 + 1 + HORIZON] - origin
    return fut.astype(np.float32)


def predict_absolute(
    model: TrajectoryWorldModel,
    peer_hist_pos: np.ndarray,
    peer_hist_t: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Return (HORIZON, 2) absolute predicted positions."""
    model.eval()
    feats = history_features(peer_hist_pos, peer_hist_t)
    origin = peer_hist_pos[-1] if len(peer_hist_pos) else np.zeros(2)
    with torch.no_grad():
        pred = model(torch.tensor(feats[None], device=device)).cpu().numpy()[0]
    return origin + pred


def ade_fde(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    err = np.linalg.norm(pred - gt, axis=-1)
    return float(err.mean()), float(err[-1])


def save_checkpoint(model: nn.Module, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def load_checkpoint(path: Path, device: torch.device) -> tuple[TrajectoryWorldModel, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    model = TrajectoryWorldModel(hidden=int(blob.get("meta", {}).get("hidden", 64)))
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    model.eval()
    return model, blob.get("meta", {})
