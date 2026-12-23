"""Held-out-seed ADE/FDE evaluation for Task 3 and two motion baselines."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .gru_dataset import _split_for
from .gru_inference import Task3InferenceAdapter
from .gru_schema import SCHEMA_VERSION


METHODS = ("current_position", "constant_velocity", "gru_world_model")


def _read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _add_metrics(store, method, seed, prediction, target, valid):
    errors = np.linalg.norm(prediction - target, axis=-1)
    final_valid = valid[..., -1]
    key = (method, int(seed))
    totals = store.setdefault(key, dict(
        ade_sum=0.0,
        valid_target_points=0,
        fde_sum=0.0,
        valid_final_points=0,
        valid_prediction_samples=0,
    ))
    totals["ade_sum"] += float(errors[valid].sum())
    totals["valid_target_points"] += int(valid.sum())
    totals["fde_sum"] += float(errors[..., -1][final_valid].sum())
    totals["valid_final_points"] += int(final_valid.sum())
    totals["valid_prediction_samples"] += int(valid.any(axis=-1).sum())


def _render_metrics(totals):
    return dict(
        ade=(totals["ade_sum"] / totals["valid_target_points"]
             if totals["valid_target_points"] else None),
        fde=(totals["fde_sum"] / totals["valid_final_points"]
             if totals["valid_final_points"] else None),
        valid_prediction_samples=totals["valid_prediction_samples"],
        valid_target_points=totals["valid_target_points"],
        valid_final_points=totals["valid_final_points"],
        velocity_mae=None,
    )


def evaluate(dataset_root, checkpoint_path, output_dir, device="auto", batch_size=256, env="all"):
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    dataset_root = Path(dataset_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output_dir}")
    feature_schema = _read_json(dataset_root / "feature_schema.json")
    split_config = _read_json(dataset_root / "split_config.json")
    if feature_schema.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("dataset schema version is not supported by this evaluator")
    inputs = _load_npz(dataset_root / "test" / "inputs.npz")
    labels = _load_npz(dataset_root / "test" / "labels.npz")
    masks = _load_npz(dataset_root / "test" / "masks.npz")
    metadata = _load_npz(dataset_root / "test" / "metadata.npz")
    if env not in ("open", "warehouse", "all"):
        raise ValueError(f"Unsupported env: {env}")

    if env != "all":
        if "input__layout_id" not in inputs:
            raise ValueError(
                "Task 3 dataset does not contain input__layout_id"
            )

        target_id = 0 if env == "open" else 1
        selected = inputs["input__layout_id"] == target_id

        inputs = {k: v[selected] for k, v in inputs.items()}
        labels = {k: v[selected] for k, v in labels.items()}
        masks = {k: v[selected] for k, v in masks.items()}
        metadata = {k: v[selected] for k, v in metadata.items()}

        if not selected.any():
            raise ValueError(
                f"No test samples found for env={env}"
            )
    required = (
        "input__peer_observation_raw",
        "input__peer_visible_mask",
        "input__peer_history_valid_mask",
        "input__peer_prediction_mask",
    )
    missing = [key for key in required if key not in inputs]
    if missing:
        raise ValueError(f"test inputs are missing fields: {missing}")
    for key in ("label__future_peer_position",):
        if key not in labels:
            raise ValueError(f"test labels are missing {key}")
    if "mask__future_peer_label_valid" not in masks:
        raise ValueError("test labels are missing future target masks")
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

    adapter = Task3InferenceAdapter(checkpoint_path, device)
    if adapter.checkpoint.get("feature_schema_version") != SCHEMA_VERSION:
        raise ValueError("checkpoint and dataset feature schema versions differ")
    dt = adapter.dt
    horizon = adapter.horizon
    if dt != float(feature_schema["time"]["dt_s"]):
        raise ValueError("checkpoint dt does not match dataset schema")
    raw_history = inputs["input__peer_observation_raw"]
    target = labels["label__future_peer_position"]
    target_mask = masks["mask__future_peer_label_valid"].astype(bool)
    recorded_prediction_mask = inputs["input__peer_prediction_mask"].astype(bool)
    if len(raw_history) != len(seeds) or target.shape[2:] != (horizon, 3):
        raise ValueError("test trajectory dimensions do not match model horizon")
    if target_mask.shape != target.shape[:-1]:
        raise ValueError("future target mask has an unexpected shape")

    totals = {}
    peer_capacity = raw_history.shape[1]
    offsets = (
        torch.arange(1, horizon + 1, dtype=torch.float32, device=adapter.device)
        * dt
    )
    for start in range(0, len(seeds), int(batch_size)):
        end = min(start + int(batch_size), len(seeds))
        history = raw_history[start:end]
        visible = inputs["input__peer_visible_mask"][start:end]
        history_valid = inputs["input__peer_history_valid_mask"][start:end]
        model_result = adapter.predict(history, visible, history_valid)
        model_mask = model_result["prediction_mask"].cpu().numpy()
        if not np.array_equal(model_mask, recorded_prediction_mask[start:end]):
            raise ValueError("recorded and inference-computed prediction masks differ")
        current_position = history[:, :, -1, :3]
        current_velocity = history[:, :, -1, 3:]
        current = np.broadcast_to(
            current_position[:, :, None, :],
            (end - start, peer_capacity, horizon, 3),
        ).copy()
        velocity = np.broadcast_to(
            current_position[:, :, None, :]
            + current_velocity[:, :, None, :] * offsets.cpu().numpy()[None, None, :, None],
            (end - start, peer_capacity, horizon, 3),
        ).copy()
        predictions = {
            "current_position": current,
            "constant_velocity": velocity,
            "gru_world_model": model_result["predicted_peer_positions"].cpu().numpy(),
        }
        valid = target_mask[start:end] & model_mask[:, :, None]
        for batch_index, seed in enumerate(seeds[start:end]):
            for method in METHODS:
                _add_metrics(
                    totals,
                    method,
                    int(seed),
                    predictions[method][batch_index],
                    target[start + batch_index],
                    valid[batch_index],
                )

    if not any(value["valid_target_points"] for value in totals.values()):
        raise ValueError("held-out test data contains no valid prediction targets")
    per_seed = []
    for method in METHODS:
        for seed in sorted(actual_seeds):
            per_seed.append(dict(
                method=method,
                seed=seed,
                **_render_metrics(totals.get((method, seed), dict(
                    ade_sum=0.0, valid_target_points=0, fde_sum=0.0,
                    valid_final_points=0, valid_prediction_samples=0,
                ))),
            ))
    summary = dict(
        dataset_root=str(dataset_root),
        env=env,
        checkpoint=str(Path(checkpoint_path).expanduser().resolve()),
        split="test",
        held_out_seeds=sorted(actual_seeds),
        missing_configured_held_out_seeds=sorted(held_out - actual_seeds),
        dt_s=dt,
        prediction_horizon=horizon,
        metrics={
            method: _render_metrics({
                key: sum(value[key] for (name, _), value in totals.items() if name == method)
                for key in (
                    "ade_sum", "valid_target_points", "fde_sum",
                    "valid_final_points", "valid_prediction_samples",
                )
            })
            for method in METHODS
        },
        per_seed=per_seed,
        velocity_mae_note="Not available: MVP checkpoint has no velocity prediction head.",
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "evaluation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    csv_path = output_dir / "per_seed_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "method", "seed", "ade", "fde", "valid_prediction_samples",
            "valid_target_points", "valid_final_points", "velocity_mae",
        ))
        writer.writeheader()
        writer.writerows(per_seed)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--env", choices=("open", "warehouse", "all"), default="all")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    print(json.dumps(
        evaluate(args.dataset, args.checkpoint, args.output, args.device, args.batch_size),
        indent=2,
    ))


if __name__ == "__main__":
    main()
