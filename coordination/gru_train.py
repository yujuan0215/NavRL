"""Supervised training entry point for the Task 3 trajectory-only GRU."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .gru_dataset import _split_for
from .gru_model import MODEL_FORMAT, Task3TrajectoryGRU
from .gru_schema import SCHEMA_VERSION


DEFAULT_CONFIG = Path(__file__).with_name("gru_training.json")


def _read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_group(root, split, group):
    path = Path(root) / split / f"{group}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


class TrajectoryWindows(Dataset):
    def __init__(self, dataset_root, split, env="all"):
        self.inputs = _load_group(dataset_root, split, "inputs")
        self.labels = _load_group(dataset_root, split, "labels")
        self.masks = _load_group(dataset_root, split, "masks")
        self.metadata = _load_group(dataset_root, split, "metadata")
        required = (
            "input__peer_observation",
            "input__peer_observation_raw",
            "input__peer_prediction_mask",
            "label__future_peer_position",
            "mask__future_peer_label_valid",
            "meta__seed",
        )
        all_arrays = {
            **self.inputs,
            **self.labels,
            **self.masks,
            **self.metadata,
        }
        missing = [key for key in required if key not in all_arrays]
        if missing:
            raise ValueError(f"{split} dataset is missing fields: {missing}")
        total = len(all_arrays["meta__seed"])
        if any(len(value) != total for value in all_arrays.values()):
            raise ValueError(f"{split} arrays have inconsistent window counts")
        if env in ("open", "warehouse") and "input__layout_id" in self.inputs:
            target_id = 1 if env == "warehouse" else 0
            self.indices = np.flatnonzero(self.inputs["input__layout_id"] == target_id)
        else:
            self.indices = np.arange(total, dtype=np.int64)
        self.length = len(self.indices)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        index = int(self.indices[idx])
        layout_id = (
            int(self.inputs["input__layout_id"][index])
            if "input__layout_id" in self.inputs
            else 0
        )
        return {
            "peer_history": torch.from_numpy(
                self.inputs["input__peer_observation"][index].astype(
                    np.float32, copy=False
                )
            ),
            "last_peer_position": torch.from_numpy(
                self.inputs["input__peer_observation_raw"][index, :, -1, :3].astype(
                    np.float32, copy=False
                )
            ),
            "prediction_mask": torch.from_numpy(
                self.inputs["input__peer_prediction_mask"][index].astype(
                    np.bool_, copy=False
                )
            ),
            "layout_id": torch.tensor(layout_id, dtype=torch.long),
            "future_position": torch.from_numpy(
                self.labels["label__future_peer_position"][index].astype(
                    np.float32, copy=False
                )
            ),
            "target_mask": torch.from_numpy(
                self.masks["mask__future_peer_label_valid"][index].astype(
                    np.bool_, copy=False
                )
            ),
        }


def _device_from_config(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _masked_statistics(prediction, batch):
    target_delta = (
        batch["future_position"]
        - batch["last_peer_position"][:, :, None, :]
    )
    target_delta = torch.nan_to_num(target_delta, nan=0.0, posinf=0.0, neginf=0.0)
    mask = (
        batch["target_mask"]
        & batch["prediction_mask"][:, :, None]
    )
    squared = (prediction - target_delta).square()
    coordinate_mask = mask[..., None].expand_as(squared)
    squared_sum = squared.masked_select(coordinate_mask).sum()
    coordinate_count = coordinate_mask.sum()
    distance = torch.linalg.vector_norm(prediction - target_delta, dim=-1)
    ade_sum = distance.masked_select(mask).sum()
    point_count = mask.sum()
    final_mask = mask[..., -1]
    fde_sum = distance[..., -1].masked_select(final_mask).sum()
    fde_count = final_mask.sum()
    peer_count = mask.any(dim=-1).sum()
    return (
        squared_sum,
        coordinate_count,
        ade_sum,
        point_count,
        fde_sum,
        fde_count,
        peer_count,
    )


def _run_validation(model, loader, device):
    model.eval()
    totals = np.zeros(7, dtype=np.float64)
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            prediction = model(batch["peer_history"], batch["prediction_mask"], batch.get("layout_id"))
            statistics = _masked_statistics(prediction, batch)
            totals += np.asarray([float(value.item()) for value in statistics])
    if totals[1] == 0 or totals[3] == 0:
        raise ValueError("validation split has no valid masked trajectory targets")
    return dict(
        loss=float(totals[0] / totals[1]),
        ade=float(totals[2] / totals[3]),
        fde=float(totals[4] / totals[5]) if totals[5] else None,
        valid_prediction_samples=int(totals[6]),
        valid_target_points=int(totals[3]),
    )


def _validate_splits(dataset_root, train, validation, split_config):
    train_seeds = set(map(int, train.metadata["meta__seed"]))
    validation_seeds = set(map(int, validation.metadata["meta__seed"]))
    if train_seeds & validation_seeds:
        raise ValueError("train/validation seed overlap")
    held_out = set(map(int, split_config["held_out_test_seeds"]))
    if (train_seeds | validation_seeds) & held_out:
        raise ValueError("held-out evaluation seed appears in training data")
    for seed in train_seeds | validation_seeds:
        expected = _split_for(seed, split_config)
        actual = "train" if seed in train_seeds else "validation"
        if expected != actual:
            raise ValueError(f"seed {seed} is assigned to {actual}, expected {expected}")
    if not train_seeds or not validation_seeds:
        raise ValueError("both train and validation splits must contain seeds")


def train(
    dataset_root,
    output_dir,
    config_path=DEFAULT_CONFIG,
    device_override=None,
    env="all",
    layout_conditioning=False,
):
    config = _read_json(config_path)
    dataset_root = Path(dataset_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite training output: {output_dir}")
    feature_schema = _read_json(dataset_root / "feature_schema.json")
    split_config = _read_json(dataset_root / "split_config.json")
    normalization = _read_json(dataset_root / "normalization.json")
    if feature_schema.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("dataset schema version is not supported by this model")
    if normalization.get("statistics_source_split") != "train":
        raise ValueError("dataset normalization must come from training split")
    peer_normalization = normalization["statistics"].get("input__peer_observation")
    if peer_normalization is None or len(peer_normalization.get("mean", [])) != 6:
        raise ValueError("peer observation normalization must contain six values")
    train_data = TrajectoryWindows(dataset_root, "train", env=env)
    validation_data = TrajectoryWindows(dataset_root, "validation", env=env)
    _validate_splits(dataset_root, train_data, validation_data, split_config)

    device = _device_from_config(device_override or config.get("device", "auto"))
    seed = int(config["seed"])
    _seed_everything(seed)
    workers = int(config.get("num_workers", 0))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=workers,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=workers,
    )

    sample = train_data[0]
    peer_capacity = int(sample["peer_history"].shape[0])
    history_length = int(feature_schema["time"]["history_length"])
    prediction_horizon = int(feature_schema["time"]["prediction_horizon"])
    dt = float(feature_schema["time"]["dt_s"])
    model_config = dict(
        hidden_size=int(config["hidden_size"]),
        history_length=history_length,
        prediction_horizon=prediction_horizon,
        peer_capacity=peer_capacity,
        layout_conditioning=bool(layout_conditioning),
    )
    model = Task3TrajectoryGRU(**model_config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    resolved_config = dict(config)
    resolved_config.update(
        device=str(device),
        dataset_root=str(dataset_root),
        model_config=model_config,
        feature_schema_version=SCHEMA_VERSION,
        dt_s=dt,
    )
    (output_dir / "config_resolved.json").write_text(
        json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8"
    )

    best_ade = float("inf")
    best_epoch = 0
    log_path = output_dir / "training_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, int(config["epochs"]) + 1):
            model.train()
            train_squared_sum = 0.0
            train_coordinate_count = 0.0
            for batch in train_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                prediction = model(batch["peer_history"], batch["prediction_mask"], batch.get("layout_id"))
                statistics = _masked_statistics(prediction, batch)
                if statistics[1].item() == 0:
                    continue
                loss = statistics[0] / statistics[1]
                loss.backward()
                clip_norm = float(config.get("gradient_clip_norm", 0.0))
                if clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
                train_squared_sum += float(statistics[0].detach().item())
                train_coordinate_count += float(statistics[1].item())
            if train_coordinate_count == 0:
                raise ValueError("training split has no valid masked trajectory targets")
            validation_metrics = _run_validation(model, validation_loader, device)
            record = dict(
                epoch=epoch,
                train_loss=train_squared_sum / train_coordinate_count,
                validation_loss=validation_metrics["loss"],
                validation_ade=validation_metrics["ade"],
                validation_fde=validation_metrics["fde"],
                validation_valid_prediction_samples=validation_metrics[
                    "valid_prediction_samples"
                ],
                validation_valid_target_points=validation_metrics[
                    "valid_target_points"
                ],
            )
            log.write(json.dumps(record) + "\n")
            log.flush()
            checkpoint = dict(
                format=MODEL_FORMAT,
                state_dict=model.state_dict(),
                model_config=model_config,
                feature_schema_version=SCHEMA_VERSION,
                dt_s=dt,
                normalization=dict(
                    mean=peer_normalization["mean"],
                    scale=peer_normalization["scale"],
                    source_split="train",
                ),
                training=dict(
                    epoch=epoch,
                    seed=seed,
                    config=resolved_config,
                    validation_ade=validation_metrics["ade"],
                ),
            )
            torch.save(checkpoint, output_dir / "last.pt")
            if validation_metrics["ade"] < best_ade:
                best_ade = validation_metrics["ade"]
                best_epoch = epoch
                torch.save(checkpoint, output_dir / "best.pt")

    summary = dict(
        best_checkpoint=str(output_dir / "best.pt"),
        last_checkpoint=str(output_dir / "last.pt"),
        best_epoch=best_epoch,
        best_validation_ade=best_ade,
        training_log=str(log_path),
    )
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--env", choices=("open", "warehouse", "all"), default="all",
                        help="filter dataset windows by layout (open, warehouse, or all)")
    parser.add_argument("--layout-conditioning", action="store_true",
                        help="condition GRU on scenario layout (recommended when --env all)")
    args = parser.parse_args(argv)
    print(json.dumps(
        train(
            args.dataset,
            args.output,
            args.config,
            args.device,
            env=args.env,
            layout_conditioning=args.layout_conditioning,
        ),
        indent=2,
    ))


if __name__ == "__main__":
    main()
