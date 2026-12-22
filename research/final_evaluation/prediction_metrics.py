"""Paired prediction accuracy and coverage on aligned held-out trajectories.

The NPZ input contains one common set of peer/time samples for both methods:
  target: [samples, peers, horizon, 3], absolute world positions in meters
  target_valid: [samples, peers, horizon], scoring-only label validity
  peer_visible: [samples, peers], visibility at the prediction origin
  gru, transformer: same shape as target, absolute world positions in meters
  gru_valid, transformer_valid: [samples, peers] or [samples, peers, horizon],
      the predictions actually available to the allocator
  seed: [samples], held-out evaluation seed

The exporter must align both methods to the same observed peer and timestamp.
Simulator identities and future positions are permitted for offline scoring only.
Do not match predictions to truth by minimizing their prediction errors.
"""

import argparse
import json
from pathlib import Path

import numpy as np


METHODS = ("gru", "transformer")


def _prediction_mask(mask, shape, name):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == shape[:2]:
        mask = np.broadcast_to(mask[..., None], shape)
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {shape[:2]} or {shape}")
    return mask


def _metrics(errors, available, eligible):
    scored = available & eligible
    n_points = int(scored.sum())
    n_eligible = int(eligible.sum())
    n_tracks = int(scored.any(axis=-1).sum())
    n_eligible_tracks = int(eligible.any(axis=-1).sum())
    n_final = int(scored[..., -1].sum())
    return {
        "ade_m": float(errors[scored].mean()) if n_points else None,
        "fde_m": float(errors[..., -1][scored[..., -1]].mean()) if n_final else None,
        "predicted_points": n_points,
        "eligible_points": n_eligible,
        "point_coverage": n_points / n_eligible if n_eligible else None,
        "predicted_tracks": n_tracks,
        "eligible_tracks": n_eligible_tracks,
        "track_coverage": n_tracks / n_eligible_tracks if n_eligible_tracks else None,
        "final_points": n_final,
    }


def compare(target, target_valid, peer_visible, predictions, prediction_valid):
    target = np.asarray(target, dtype=np.float64)
    target_valid = np.asarray(target_valid, dtype=bool)
    peer_visible = np.asarray(peer_visible, dtype=bool)
    if target.ndim != 4 or target.shape[-1] != 3 or target.shape[2] == 0:
        raise ValueError("target must have shape (samples, peers, horizon, 3)")
    if target_valid.shape != target.shape[:-1]:
        raise ValueError("target_valid must match the target time and peer axes")
    if peer_visible.shape != target.shape[:2]:
        raise ValueError("peer_visible must match the target sample and peer axes")
    if not np.isfinite(target[target_valid]).all():
        raise ValueError("valid scoring labels must be finite")

    masks = {}
    errors = {}
    for method in METHODS:
        pred = np.asarray(predictions[method], dtype=np.float64)
        if pred.shape != target.shape:
            raise ValueError(f"{method} predictions must match target shape")
        mask = _prediction_mask(prediction_valid[method], target_valid.shape, method)
        if not np.isfinite(pred[mask]).all():
            raise ValueError(f"{method} contains non-finite available predictions")
        masks[method] = mask
        # Ignore unavailable predictions and invalid truth before subtracting.
        valid = target_valid & mask
        errors[method] = np.zeros(target_valid.shape, dtype=np.float64)
        errors[method][valid] = np.linalg.norm(pred[valid] - target[valid], axis=-1)

    paired = masks["gru"] & masks["transformer"]
    cohorts = {
        "all": target_valid,
        "visible": target_valid & peer_visible[..., None],
        "invisible": target_valid & ~peer_visible[..., None],
    }
    return {
        name: {
            "available": {
                method: _metrics(errors[method], masks[method], eligible)
                for method in METHODS
            },
            "paired": {
                method: _metrics(errors[method], paired, eligible)
                for method in METHODS
            },
        }
        for name, eligible in cohorts.items()
    }


def evaluate_file(path):
    with np.load(path, allow_pickle=False) as archive:
        target = archive["target"]
        target_valid = archive["target_valid"]
        visible = archive["peer_visible"]
        seeds = archive["seed"]
        predictions = {method: archive[method] for method in METHODS}
        masks = {method: archive[f"{method}_valid"] for method in METHODS}
    if seeds.ndim != 1 or len(seeds) != len(target) or not len(seeds):
        raise ValueError("seed must contain one held-out seed per sample")
    if not np.issubdtype(seeds.dtype, np.integer):
        raise ValueError("seed must contain integers")
    if not target_valid.any():
        raise ValueError("no valid trajectory labels to score")
    overall = compare(target, target_valid, visible, predictions, masks)
    per_seed = {}
    for seed in sorted(np.unique(seeds)):
        selection = seeds == seed
        per_seed[str(seed)] = compare(
            target[selection], target_valid[selection], visible[selection],
            {method: predictions[method][selection] for method in METHODS},
            {method: masks[method][selection] for method in METHODS},
        )
    return {"predictions_file": str(Path(path).resolve()), "overall": overall, "per_seed": per_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate_file(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
