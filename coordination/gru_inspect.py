"""Inspect Task 3 dataset structure, split integrity, masks, and leakage signals."""

import argparse
import json
from pathlib import Path

import numpy as np

from .gru_dataset import (
    SOURCE_CONDITIONS,
    SOURCE_STRATEGIES,
    _split_for,
)
from .gru_schema import ASSIGNMENT_REASON_NAMES, ObjectType


SPLITS = ("train", "validation", "test")


def _read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _ratio(values):
    values = np.asarray(values, dtype=bool)
    return float(values.mean()) if values.size else 0.0


def _load_split(root, split):
    arrays = {}
    for group, prefix in (
        ("inputs", "input__"),
        ("labels", "label__"),
        ("masks", "mask__"),
        ("metadata", "meta__"),
    ):
        path = root / split / f"{group}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"missing split {group}: {path}")
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                if not key.startswith(prefix):
                    raise ValueError(f"{path}: array {key} has wrong namespace")
                if key in arrays:
                    raise ValueError(f"{path}: duplicate dataset array {key}")
                arrays[key] = archive[key].copy()
    return arrays


def inspect_dataset(dataset_root):
    root = Path(dataset_root).expanduser().resolve()
    schema = _read_json(root / "feature_schema.json")
    manifest = _read_json(root / "manifest.json")
    normalization = _read_json(root / "normalization.json")
    split_config = _read_json(root / "split_config.json")
    errors, warnings = [], []
    data = {split: _load_split(root, split) for split in SPLITS}

    seed_sets, episode_sets = {}, {}
    window_counts, split_summary = {}, {}
    source_episodes = {}
    source_unknown_splits = []
    expected_history = int(schema["time"]["history_length"])
    expected_future = int(schema["time"]["prediction_horizon"])
    dt = float(schema["time"]["dt_s"])
    station_count = None
    for split, arrays in data.items():
        keys = set(arrays)
        if not keys:
            window_counts[split] = 0
            seed_sets[split], episode_sets[split] = set(), set()
            split_summary[split] = dict(windows=0, seeds=[], episodes=[])
            continue
        if "meta__seed" not in arrays or "meta__episode_id" not in arrays:
            errors.append(f"{split}: missing seed/episode metadata")
            continue
        count = len(arrays["meta__seed"])
        window_counts[split] = count
        seed_sets[split] = set(map(int, arrays["meta__seed"]))
        episode_sets[split] = set(map(str, arrays["meta__episode_id"]))
        split_summary[split] = dict(
            windows=count, seeds=sorted(seed_sets[split]),
            episodes=sorted(episode_sets[split]),
        )
        if any(len(value) != count for value in arrays.values()):
            errors.append(f"{split}: arrays have inconsistent window dimensions")
        for key in (
            "input__peer_visible_mask", "input__peer_history_valid_mask",
            "input__peer_prediction_mask", "input__station_completed_valid_mask",
            "label__future_peer_position", "label__future_peer_velocity",
            "mask__future_peer_label_valid",
        ):
            if key not in arrays:
                errors.append(f"{split}: missing required array {key}")
        for key in keys:
            if key.startswith("input__") and any(
                marker in key.lower() for marker in ("truth", "future", "label")
            ):
                errors.append(f"{split}: prohibited truth/future/label input field {key}")
            if key.startswith("input__") and any(
                marker in key.lower()
                for marker in ("internal_intent", "outer_assignment", "selection")
            ):
                errors.append(f"{split}: future/assignment label leaked into input field {key}")
            if not key.startswith(("input__", "label__", "mask__", "meta__")):
                errors.append(f"{split}: unclassified dataset array {key}")
        if any(seed < int(split_config["training_seed_min"])
               for seed in seed_sets[split] if split != "test"):
            errors.append(f"{split}: seed is below configured training seed minimum")
        for seed in seed_sets[split]:
            expected_split = _split_for(seed, split_config)
            if expected_split != split:
                errors.append(f"seed {seed} is in {split}, expected {expected_split}")

        source_keys = (
            "meta__source_condition",
            "meta__source_strategy",
            "meta__source_collection_split",
        )
        if all(key in arrays for key in source_keys):
            source_condition = arrays["meta__source_condition"].astype(str)
            source_strategy = arrays["meta__source_strategy"].astype(str)
            collection_split = arrays["meta__source_collection_split"].astype(str)
            recognized = np.isin(source_condition, SOURCE_CONDITIONS) & np.isin(
                source_strategy, SOURCE_STRATEGIES
            )
            if not recognized.all():
                source_unknown_splits.append(split)
            for index in np.flatnonzero(recognized):
                seed = int(arrays["meta__seed"][index])
                episode_id = str(arrays["meta__episode_id"][index])
                source_split = collection_split[index]
                record = (
                    seed,
                    source_condition[index],
                    source_strategy[index],
                    source_split,
                    split,
                )
                previous = source_episodes.setdefault(episode_id, record)
                if previous != record:
                    errors.append(
                        f"{split}: inconsistent source tags for episode {episode_id}"
                    )
                if (source_split == "test" and split != "test"
                        or source_split == "train_candidates"
                        and split not in ("train", "validation")):
                    errors.append(
                        f"{split}: source collection split {source_split!r} "
                        f"does not match dataset split"
                    )
        elif count:
            source_unknown_splits.append(split)

        if "input__ego_state_raw" in arrays:
            if arrays["input__ego_state_raw"].shape[1:] != (expected_history, 13):
                errors.append(f"{split}: ego history has wrong shape")
        if "input__peer_observation_raw" in arrays:
            if arrays["input__peer_observation_raw"].shape[2:] != (expected_history, 6):
                errors.append(f"{split}: peer history has wrong shape")
            peer_shape = arrays["input__peer_observation_raw"].shape[:2]
            for key, shape in (
                ("input__peer_visible_mask", peer_shape),
                ("input__peer_prediction_mask", peer_shape),
                ("input__peer_history_valid_mask", peer_shape + (expected_history,)),
            ):
                if key not in arrays or arrays[key].shape != shape:
                    errors.append(f"{split}: {key} has wrong shape")
        if "input__station_positions_raw" in arrays:
            if (arrays["input__station_positions_raw"].ndim != 3
                    or arrays["input__station_positions_raw"].shape[-1] != 3):
                errors.append(f"{split}: station positions have wrong shape")
        if "label__future_peer_position" in arrays:
            if arrays["label__future_peer_position"].shape[2:] != (expected_future, 3):
                errors.append(f"{split}: future position labels have wrong shape")
        if "label__future_peer_velocity" in arrays:
            if arrays["label__future_peer_velocity"].shape[2:] != (expected_future, 3):
                errors.append(f"{split}: future velocity labels have wrong shape")

        for key in ("meta__history_times_s", "meta__future_times_s"):
            if key in arrays:
                actual_steps = np.diff(arrays[key], axis=1)
                if actual_steps.size and not np.allclose(actual_steps, dt, atol=1e-5, rtol=0):
                    errors.append(f"{split}: {key} does not use configured dt")
        if ("meta__history_frame_indices" in arrays
                and "meta__anchor_frame_index" in arrays
                and np.any(arrays["meta__history_frame_indices"] >
                           arrays["meta__anchor_frame_index"][:, None])):
            errors.append(f"{split}: history frame index occurs after anchor")
        if ("meta__future_left_frame_indices" in arrays
                and "meta__anchor_frame_index" in arrays
                and np.any(arrays["meta__future_left_frame_indices"] <
                           arrays["meta__anchor_frame_index"][:, None])):
            errors.append(f"{split}: future frame bracket occurs before anchor")
        if "meta__history_times_s" in arrays and "meta__anchor_time_s" in arrays:
            if not np.allclose(arrays["meta__history_times_s"][:, -1],
                               arrays["meta__anchor_time_s"], atol=1e-6, rtol=0):
                errors.append(f"{split}: history endpoint is not anchor time")
        if "meta__future_times_s" in arrays and "meta__anchor_time_s" in arrays:
            if not np.all(arrays["meta__future_times_s"] > arrays["meta__anchor_time_s"][:, None]):
                errors.append(f"{split}: future labels are not after the anchor")

        if "input__peer_visible_mask" in arrays:
            peer_required = (
                "input__peer_history_valid_mask", "input__peer_prediction_mask",
                "meta__peer_object_type", "mask__future_peer_label_valid",
                "meta__peer_identity_alignment_valid", "meta__peer_roster_index",
                "meta__observer_index", "input__station_completed_valid_mask",
            )
            if any(key not in arrays for key in peer_required):
                continue
            visible = arrays["input__peer_visible_mask"].astype(bool)
            history = arrays["input__peer_history_valid_mask"].astype(bool)
            prediction = arrays["input__peer_prediction_mask"].astype(bool)
            if np.any(prediction & ~visible):
                errors.append(f"{split}: prediction mask includes an invisible peer")
            history_complete = history.all(axis=-1)
            if np.any(prediction & ~history_complete):
                errors.append(f"{split}: prediction mask includes incomplete peer history")
            if np.any(~visible & history.any(axis=-1)):
                errors.append(f"{split}: invisible retained track was emitted as peer history")
            if np.any(visible & (arrays["meta__peer_object_type"] != int(ObjectType.PEER_UAV))):
                errors.append(f"{split}: visible object is not explicitly typed as peer UAV")
            if np.any(~visible & (arrays["meta__peer_object_type"] == int(ObjectType.PEER_UAV))):
                errors.append(f"{split}: invisible slot is marked as a peer UAV")
            if not np.isin(
                arrays["meta__peer_object_type"], [int(value) for value in ObjectType]
            ).all():
                errors.append(f"{split}: peer object type has an unknown schema code")
            if np.any(arrays["meta__peer_object_type"] == int(ObjectType.SCRIPTED_OBSTACLE)):
                errors.append(f"{split}: scripted obstacle appears on the peer axis")
            alignment = arrays["meta__peer_identity_alignment_valid"].astype(bool)
            roster = arrays["meta__peer_roster_index"]
            uav_count = arrays["input__peer_observation_raw"].shape[1] + 1
            observer = arrays["meta__observer_index"][:, None]
            if np.any(alignment & ((roster < 0) | (roster >= uav_count))):
                errors.append(f"{split}: reliable identity alignment has an invalid roster index")
            if np.any(alignment & (roster == observer)):
                errors.append(f"{split}: peer identity alignment points to the observer UAV")
            if np.any(alignment & ~visible):
                errors.append(f"{split}: invisible track has a valid identity alignment")
            if np.any(arrays["mask__future_peer_label_valid"].any(axis=-1) & ~alignment):
                errors.append(f"{split}: future labels are enabled for identity-ambiguous tracks")
            split_summary[split]["mask_valid_ratio"] = {
                "peer_visible": _ratio(visible),
                "peer_history_valid": _ratio(history),
                "peer_prediction": _ratio(prediction),
                "future_peer_label": _ratio(arrays["mask__future_peer_label_valid"]),
                "offline_identity_alignment": _ratio(alignment),
                "station_completed_available": _ratio(
                    arrays["input__station_completed_valid_mask"]
                ),
            }
            if count and not prediction.any():
                warnings.append(f"{split}: no peer prediction-eligible windows")
            if count and not arrays["input__station_completed_valid_mask"].all():
                warnings.append(f"{split}: some station completion inputs are unavailable")
        elif window_counts[split]:
            errors.append(f"{split}: missing peer visibility masks")

        if "input__station_completed" in arrays:
            flags = arrays["input__station_completed"]
            if "input__station_completed_valid_mask" not in arrays:
                errors.append(f"{split}: missing station completion validity mask")
            else:
                valid = arrays["input__station_completed_valid_mask"]
                if flags.ndim != 2 or valid.shape != flags.shape:
                    errors.append(f"{split}: station completion input/mask shape mismatch")
                if station_count is None:
                    station_count = flags.shape[-1]
                elif station_count != flags.shape[-1]:
                    errors.append(f"{split}: inconsistent station count across splits")
        for station_field, mask_field in (
            ("label__internal_intent_station", "mask__internal_intent_valid"),
            ("label__outer_assignment_station", "mask__outer_assignment_valid"),
        ):
            if station_field not in arrays or mask_field not in arrays:
                if window_counts[split]:
                    errors.append(f"{split}: missing distinct {station_field} / {mask_field}")
                continue
            station_values = arrays[station_field]
            mask = arrays[mask_field].astype(bool)
            if station_values.shape != mask.shape:
                errors.append(f"{split}: {station_field} and validity mask shape mismatch")
            if station_count is not None and np.any(
                mask & ((station_values < 0) | (station_values >= station_count))
            ):
                errors.append(f"{split}: valid assignment label is not a legal station index")
            if np.any(~mask & (station_values >= 0)):
                errors.append(f"{split}: invalid assignment mask has a station-class label")

        if "mask__future_peer_label_valid" in arrays:
            label_mask = arrays["mask__future_peer_label_valid"].astype(bool)
            for label_key in ("label__future_peer_position", "label__future_peer_velocity"):
                if label_key not in arrays or arrays[label_key].shape[:-1] != label_mask.shape:
                    errors.append(f"{split}: {label_key} shape/mask mismatch")
                elif not np.isfinite(arrays[label_key][label_mask]).all():
                    errors.append(f"{split}: valid future label contains non-finite values")
            if "input__peer_prediction_mask" in arrays:
                if np.any(label_mask.any(axis=-1) &
                          ~arrays["input__peer_prediction_mask"].astype(bool)):
                    errors.append(f"{split}: future labels exist where prediction mask is false")

        if "label__assignment_suppression_reason" in arrays:
            reason = arrays["label__assignment_suppression_reason"]
            if "mask__assignment_reason_valid" not in arrays:
                errors.append(f"{split}: missing assignment reason validity mask")
            else:
                valid = arrays["mask__assignment_reason_valid"].astype(bool)
                if reason.shape != valid.shape:
                    errors.append(f"{split}: assignment reason/mask shape mismatch")
                elif np.any(valid & ~np.isin(reason, list(ASSIGNMENT_REASON_NAMES))):
                    errors.append(f"{split}: valid assignment reason uses unknown enum code")
                split_summary[split]["assignment_reason_counts"] = {
                    ASSIGNMENT_REASON_NAMES[int(code)]: int(
                        np.count_nonzero(valid & (reason == code))
                    )
                    for code in ASSIGNMENT_REASON_NAMES
                }
        if ("label__internal_intent_state" in arrays
                and "mask__internal_intent_state_valid" in arrays
                and arrays["label__internal_intent_state"].shape
                != arrays["mask__internal_intent_state_valid"].shape):
            errors.append(f"{split}: internal intent state/mask shape mismatch")
        if window_counts[split]:
            expected_labels = (
                "mask__internal_intent_state_valid",
                "mask__assignment_reason_valid",
                "meta__peer_roster_index",
                "meta__observer_index",
                "meta__anchor_time_s",
            )
            for key in expected_labels:
                if key not in arrays:
                    errors.append(f"{split}: missing required array {key}")
            if all(key in arrays for key in (
                "meta__episode_id", "meta__observer_index", "meta__anchor_time_s"
            )):
                unique_windows = set(zip(
                    map(str, arrays["meta__episode_id"]),
                    map(int, arrays["meta__observer_index"]),
                    map(float, arrays["meta__anchor_time_s"]),
                ))
                if len(unique_windows) != count:
                    errors.append(f"{split}: duplicate episode/observer/anchor windows")

    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1:]:
            if seed_sets.get(left, set()) & seed_sets.get(right, set()):
                errors.append(f"seed overlap between {left} and {right}")
            if episode_sets.get(left, set()) & episode_sets.get(right, set()):
                errors.append(f"episode overlap between {left} and {right}")
    held_out = set(map(int, split_config["held_out_test_seeds"]))
    if seed_sets.get("train", set()) & held_out:
        errors.append("held-out evaluation seed appears in train")
    if seed_sets.get("validation", set()) & held_out:
        errors.append("held-out evaluation seed appears in validation")
    if not held_out.issubset(seed_sets.get("test", set())):
        warnings.append("one or more configured held-out seeds are absent from this dataset")
    if window_counts.get("validation", 0) == 0:
        warnings.append("validation split has no windows")
    if source_unknown_splits:
        warnings.append(
            "source condition/strategy tags unavailable for: "
            + ", ".join(sorted(set(source_unknown_splits)))
        )
    if source_episodes:
        expected_sources = {
            (condition, strategy)
            for condition in SOURCE_CONDITIONS
            for strategy in SOURCE_STRATEGIES
        }
        source_by_seed = {}
        source_episode_counts = {}
        source_combo_counts = {}
        for episode_id, (seed, condition, strategy, _, split) in source_episodes.items():
            source_by_seed.setdefault(seed, set()).add((condition, strategy))
            combo = (seed, condition, strategy)
            source_combo_counts[combo] = source_combo_counts.get(combo, 0) + 1
            key = f"{condition}/{strategy}"
            split_counts = source_episode_counts.setdefault(split, {})
            split_counts[key] = split_counts.get(key, 0) + 1
        for (seed, condition, strategy), count in source_combo_counts.items():
            if count > 1:
                errors.append(
                    f"seed {seed}: duplicate trace episodes for {condition}/{strategy}"
                )
        for seed, observed_sources in sorted(source_by_seed.items()):
            missing = expected_sources - observed_sources
            if missing:
                errors.append(
                    f"seed {seed}: missing paired condition/strategy traces: "
                    f"{sorted(missing)}"
                )
        for split, counts in source_episode_counts.items():
            split_summary.setdefault(split, {})["source_episode_counts"] = counts
        summary_source_counts = source_episode_counts
    else:
        summary_source_counts = manifest.get("source_episode_counts", {})
    if schema.get("peer_axis", {}).get("limitation"):
        warnings.append("peer inputs use anonymous local tracks, not fixed roster order")
    if normalization.get("statistics_source_split") != "train":
        errors.append("normalization statistics are not declared train-only")
    if any(item.get("source_split") != "train"
           for item in normalization.get("statistics", {}).values()):
        errors.append("one or more feature normalization statistics are not train-only")
    if normalization.get("applied_to_all_splits") is not True:
        errors.append("training normalization is not declared as applied to all splits")
    for raw_field, expected_norm in normalization.get("statistics", {}).items():
        raw_key = raw_field + "_raw"
        if raw_key not in data["train"]:
            errors.append(f"train: missing raw feature for normalization check: {raw_key}")
            continue
        values = data["train"][raw_key].astype(np.float64)
        if raw_field == "input__peer_observation":
            if "input__peer_history_valid_mask" not in data["train"]:
                errors.append("train: missing peer history mask for normalization check")
                continue
            mask = data["train"]["input__peer_history_valid_mask"].astype(bool)
            selected = values[mask]
        elif raw_field == "input__ego_state":
            if "input__ego_history_valid_mask" not in data["train"]:
                errors.append("train: missing ego history mask for normalization check")
                continue
            mask = data["train"]["input__ego_history_valid_mask"].astype(bool)
            selected = values[mask]
        else:
            selected = values.reshape(-1, values.shape[-1])
        selected = selected[np.isfinite(selected).all(axis=1)]
        if len(selected):
            expected_mean = selected.mean(axis=0)
            expected_scale = selected.std(axis=0)
            expected_scale[expected_scale < 1e-8] = 1.0
            if (not np.allclose(expected_mean, expected_norm["mean"], atol=1e-6, rtol=1e-6)
                    or not np.allclose(expected_scale, expected_norm["scale"],
                                       atol=1e-6, rtol=1e-6)):
                errors.append(f"normalization for {raw_field} is not computed from train raw values")
        for split, arrays in data.items():
            if raw_key not in arrays or raw_field not in arrays:
                if window_counts.get(split, 0):
                    errors.append(f"{split}: missing raw or normalized feature {raw_field}")
                continue
            normalized = (arrays[raw_key] - np.asarray(expected_norm["mean"])) / np.asarray(
                expected_norm["scale"]
            )
            if not np.allclose(normalized, arrays[raw_field], atol=1e-5, rtol=1e-5):
                errors.append(f"{split}: {raw_field} does not use train normalization")
    if manifest.get("schema_version") != schema.get("schema_version"):
        errors.append("manifest and feature schema versions differ")

    summary = dict(
        dataset_root=str(root),
        schema_version=schema.get("schema_version"),
        total_windows=sum(window_counts.values()),
        split_window_counts=window_counts,
        splits=split_summary,
        source_episode_counts=summary_source_counts,
        dropped_or_warning_counts=manifest.get("dropped_or_warning_counts", {}),
        invalid_episode_count=manifest.get("invalid_episode_count", 0),
        dropped_window_count=manifest.get("dropped_window_count", 0),
        no_window_episode_count=manifest.get("no_window_episode_count", 0),
        feature_shapes={
            split: {key: list(value.shape) for key, value in arrays.items()}
            for split, arrays in data.items()
        },
        normalization_source=normalization.get("statistics_source_split"),
        warnings=warnings,
        errors=errors,
        status="invalid" if errors else ("warning" if warnings else "valid"),
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Builder output directory")
    parser.add_argument("--output-json", help="optional path for a JSON report")
    args = parser.parse_args(argv)
    report = inspect_dataset(args.dataset)
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
