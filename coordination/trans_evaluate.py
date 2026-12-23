"""Open-loop held-out evaluation for Task 4 Belief Model vs baselines (NOT RUN offline)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .gru_dataset import _split_for
from .trans_dataset import TASK4_SCHEMA_VERSION
from .trans_model import load_task4_checkpoint


def _ade_fde(pred, target, mask):
    if not mask.any():
        return None, None, 0
    err = np.linalg.norm(pred - target, axis=-1)
    ade = float(err[mask].mean())
    final_mask = mask[..., -1]
    fde = float(err[..., -1][final_mask].mean()) if final_mask.any() else None
    return ade, fde, int(mask.sum())


def _schedule_prior_rollout(prior_raw, horizon, dt):
    # prior_raw: (W, P, 8) -> [x, y, z, vx, vy, ...]
    offsets = np.arange(1, horizon + 1, dtype=np.float32) * dt
    pos0 = prior_raw[:, :, None, :3]
    vel_xy = prior_raw[:, :, None, 3:5]
    vel = np.concatenate([vel_xy, np.zeros_like(vel_xy[..., :1])], axis=-1)
    return pos0 + vel * offsets[None, None, :, None]


def _read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def evaluate(dataset_root, belief_checkpoint, output_json, device="auto", batch_size=256, env="all"):
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    if env not in ("open", "warehouse", "all"):
        raise ValueError(f"Unsupported env: {env}")
    dataset_root = Path(dataset_root).expanduser().resolve()
    output_json = Path(output_json).expanduser().resolve()
    if output_json.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output_json}")

    normalization = _read_json(dataset_root / "normalization.json")
    split_config = _read_json(dataset_root / "split_config.json")
    if normalization.get("schema_version") != TASK4_SCHEMA_VERSION:
        raise ValueError("Task 4 dataset schema version is not supported")
    root = Path(dataset_root) / "test"
    with np.load(root / "inputs.npz", allow_pickle=False) as f:
        inputs = {k: f[k].copy() for k in f.files}
    with np.load(root / "labels.npz", allow_pickle=False) as f:
        labels = {k: f[k].copy() for k in f.files}
    with np.load(root / "masks.npz", allow_pickle=False) as f:
        masks = {k: f[k].copy() for k in f.files}
    with np.load(root / "metadata.npz", allow_pickle=False) as f:
        metadata = {k: f[k].copy() for k in f.files}

    if "meta__seed" not in metadata:
        raise ValueError("test split is missing seed metadata")
    seeds = metadata["meta__seed"].astype(np.int64)
    held_out = set(map(int, split_config["held_out_test_seeds"]))
    actual_seeds = set(map(int, seeds))
    unexpected = actual_seeds - held_out
    if unexpected:
        raise ValueError(f"test dataset contains non-held-out seeds: {sorted(unexpected)}")
    for seed in actual_seeds:
        if _split_for(seed, split_config) != "test":
            raise ValueError(f"seed {seed} is not configured for held-out test")
    if not actual_seeds:
        raise ValueError("test split contains no windows")

    required_inputs = (
        "input__ego_state", "input__ego_history_valid_mask",
        "input__peer_observation", "input__peer_history_valid_mask",
        "input__peer_visible_mask", "input__station_positions",
        "input__station_completed", "input__schedule_prior",
        "input__schedule_prior_raw", "input__station_positions_raw",
    )
    missing = [key for key in required_inputs if key not in inputs]
    if missing:
        raise ValueError(f"Task 4 test inputs are missing fields: {missing}")
    required_labels = ("label__future_peer_position", "label__intent_class")
    missing = [key for key in required_labels if key not in labels]
    if missing:
        raise ValueError(f"Task 4 test labels are missing fields: {missing}")
    required_masks = (
        "mask__visible_peer_label_valid", "mask__invisible_peer_label_valid",
        "mask__intent_class_valid",
    )
    missing = [key for key in required_masks if key not in masks]
    if missing:
        raise ValueError(f"Task 4 test masks are missing fields: {missing}")

    if env in ("open", "warehouse"):
        if "input__layout_id" not in inputs:
            raise ValueError("Task 4 dataset does not contain input__layout_id")
        target_id = 1 if env == "warehouse" else 0
        sel = inputs["input__layout_id"] == target_id
        inputs = {k: v[sel] for k, v in inputs.items()}
        labels = {k: v[sel] for k, v in labels.items()}
        masks = {k: v[sel] for k, v in masks.items()}
        metadata = {k: v[sel] for k, v in metadata.items()}
        seeds = seeds[sel]
        if not sel.any():
            raise ValueError(f"No Task 4 test samples found for env={env}")

    target = labels["label__future_peer_position"]
    vis_mask = masks["mask__visible_peer_label_valid"].astype(bool)
    inv_mask = masks["mask__invisible_peer_label_valid"].astype(bool)
    intent_gt = labels["label__intent_class"]
    intent_mask = masks["mask__intent_class_valid"].astype(bool)
    n_windows = len(target)
    if n_windows == 0:
        raise ValueError("Task 4 test split contains no windows for the requested environment")
    if target.ndim != 4 or target.shape[-1] != 3:
        raise ValueError("Task 4 future position labels must have shape (W,P,F,3)")
    horizon = target.shape[2]
    if any(len(group[key]) != n_windows for group in (inputs, labels, masks, metadata)
           for key in group):
        raise ValueError("Task 4 test arrays have inconsistent window counts")
    for name, mask in (("visible", vis_mask), ("invisible", inv_mask)):
        if mask.shape != target.shape[:-1]:
            raise ValueError(f"Task 4 {name} label mask shape does not match targets")
    if intent_gt.shape != target.shape[:2] or intent_mask.shape != intent_gt.shape:
        raise ValueError("Task 4 intent label or mask shape does not match peer slots")

    # 1. Schedule Prior Only baseline
    dt = float(split_config["dt_s"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Task 4 split_config dt_s must be positive and finite")
    prior_pred = _schedule_prior_rollout(
        inputs["input__schedule_prior_raw"], horizon, dt
    )
    prior_vis = _ade_fde(prior_pred, target, vis_mask)
    prior_inv = _ade_fde(prior_pred, target, inv_mask)
    k_stations = inputs["input__station_positions_raw"].shape[1]
    prior_station_idx = np.rint(
        inputs["input__schedule_prior_raw"][..., 5] * max(1, k_stations - 1)
    ).astype(np.int64)
    prior_station_idx = np.where(
        inputs["input__schedule_prior_raw"][..., 5] < 0, k_stations, prior_station_idx
    )
    prior_intent_acc = (
        float((prior_station_idx[intent_mask] == intent_gt[intent_mask]).mean())
        if intent_mask.any()
        else None
    )

    # 2. Transformer Belief Model
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    model, checkpoint = load_task4_checkpoint(belief_checkpoint, dev)
    if checkpoint.get("schema_version") != TASK4_SCHEMA_VERSION:
        raise ValueError("Task 4 checkpoint and dataset schema versions differ")
    model_config = checkpoint["model_config"]
    expected_dims = {
        "history_length": inputs["input__ego_state"].shape[1],
        "prediction_horizon": horizon,
        "peer_capacity": target.shape[1],
        "station_count": inputs["input__station_positions"].shape[1],
    }
    for key, expected in expected_dims.items():
        if int(model_config.get(key, -1)) != int(expected):
            raise ValueError(f"Task 4 checkpoint {key} does not match dataset")
    pred_list, logits_list = [], []
    layout_ids = inputs.get("input__layout_id", np.zeros(n_windows, dtype=np.int64))
    with torch.no_grad():
        for start in range(0, n_windows, batch_size):
            end = min(start + batch_size, n_windows)
            out = model(
                torch.from_numpy(inputs["input__ego_state"][start:end]).to(dev),
                torch.from_numpy(inputs["input__ego_history_valid_mask"][start:end]).to(dev),
                torch.from_numpy(inputs["input__peer_observation"][start:end]).to(dev),
                torch.from_numpy(inputs["input__peer_history_valid_mask"][start:end]).to(dev),
                torch.from_numpy(inputs["input__peer_visible_mask"][start:end]).to(dev),
                torch.from_numpy(inputs["input__station_positions"][start:end]).to(dev),
                torch.from_numpy(inputs["input__station_completed"][start:end]).to(dev),
                torch.from_numpy(inputs["input__schedule_prior"][start:end]).to(dev),
                layout_id=torch.from_numpy(layout_ids[start:end]).to(dev),
            )
            p_pos = (
                inputs["input__schedule_prior_raw"][start:end, :, None, :3]
                + out["position_delta"].cpu().numpy()
            )
            pred_list.append(p_pos)
            logits_list.append(out["intent_logits"].cpu().numpy())

    tf_pred = np.concatenate(pred_list, axis=0)
    tf_logits = np.concatenate(logits_list, axis=0)
    tf_vis = _ade_fde(tf_pred, target, vis_mask)
    tf_inv = _ade_fde(tf_pred, target, inv_mask)
    tf_intent_acc = (
        float((tf_logits.argmax(axis=-1)[intent_mask] == intent_gt[intent_mask]).mean())
        if intent_mask.any()
        else None
    )

    report = {
        "dataset_root": str(dataset_root),
        "checkpoint": str(Path(belief_checkpoint).expanduser().resolve()),
        "split": "test",
        "env": env,
        "dt_s": dt,
        "held_out_seeds": sorted(set(map(int, seeds))),
        "missing_configured_held_out_seeds": sorted(held_out - set(map(int, seeds))),
        "prediction_horizon": int(horizon),
        "methods": {
            "schedule_prior_only": {
                "visible_ade": prior_vis[0], "visible_fde": prior_vis[1], "visible_points": prior_vis[2],
                "invisible_ade": prior_inv[0], "invisible_fde": prior_inv[1], "invisible_points": prior_inv[2],
                "intent_top1_acc": prior_intent_acc, "intent_samples": int(intent_mask.sum()),
            },
            "transformer_belief": {
                "visible_ade": tf_vis[0], "visible_fde": tf_vis[1], "visible_points": tf_vis[2],
                "invisible_ade": tf_inv[0], "invisible_fde": tf_inv[1], "invisible_points": tf_inv[2],
                "intent_top1_acc": tf_intent_acc, "intent_samples": int(intent_mask.sum()),
            },
        },
        "note": "Use gru_evaluate.py outputs on the same held-out test seeds for CV / GRU-v1 / GRU-retrained comparison.",
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--env", choices=("open", "warehouse", "all"), default="all")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(args.dataset, args.checkpoint, args.output_json, args.device, env=args.env), indent=2))


if __name__ == "__main__":
    main()
