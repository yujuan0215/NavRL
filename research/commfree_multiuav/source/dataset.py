"""Build supervised trajectory windows from CPU or Isaac traces."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from world_model import HORIZON, HIST, future_relative, history_features


def windows_from_trace(trace: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each agent observes each peer; sample (history_feat, future_rel)."""
    if len(trace) < HIST + HORIZON + 1:
        return []
    n = len(trace[0]["positions"])
    times = np.array([row["t"] for row in trace], float)
    pos = np.array([row["positions"] for row in trace], float)  # (T, N, 3)
    samples = []
    for peer in range(n):
        peer_xy = pos[:, peer, :2]
        for t0 in range(HIST - 1, len(trace) - HORIZON - 1):
            fut = future_relative(peer_xy, t0)
            if fut is None:
                continue
            hist_pos = peer_xy[t0 - HIST + 1 : t0 + 1]
            hist_t = times[t0 - HIST + 1 : t0 + 1]
            if len(hist_pos) < 2:
                continue
            # Skip near-stationary windows (hover/service) lightly: keep 50%.
            move = float(np.linalg.norm(peer_xy[t0] - peer_xy[max(0, t0 - HIST + 1)]))
            if move < 0.15 and (t0 % 2):
                continue
            samples.append((history_features(hist_pos, hist_t), fut))
    return samples


def load_isaac_trace(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data["trace"]


def collect_from_isaac_dir(root: Path, scene_prefix: str = "pilot_open_4_") -> list:
    samples = []
    for folder in sorted(root.glob(f"{scene_prefix}*")):
        for path in folder.glob("trace_*.json"):
            # Prefer methods that move with intent diversity.
            name = path.name
            if any(x in name for x in ("nearest", "position", "trajectory", "velocity")):
                try:
                    samples.extend(windows_from_trace(load_isaac_trace(path)))
                except Exception:
                    continue
    return samples


def collect_from_cpu(seeds: range, methods: list[str], conditions: list[str]) -> list:
    from cpu_sim import run_episode

    samples = []
    for seed in seeds:
        for method in methods:
            for condition in conditions:
                ep = run_episode(seed, method, condition, record_trace=True)
                samples.extend(windows_from_trace(ep["trace"]))
    return samples


def save_arrays(samples: list, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if not samples:
        raise RuntimeError("no trajectory windows collected")
    x = np.stack([s[0] for s in samples]).astype(np.float32)
    y = np.stack([s[1] for s in samples]).astype(np.float32)
    np.savez_compressed(out / "traj_windows.npz", x=x, y=y)
    meta = dict(n=len(samples), hist=HIST, horizon=HORIZON, x_shape=list(x.shape), y_shape=list(y.shape))
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
