"""Offline Task 3 recorder-to-dataset builder. Never imports Isaac Sim."""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np

from .gru_schema import (
    ASSIGNMENT_REASON_NAMES, INTENT_STATE_CODES, NO_DECISION,
    OBJECT_TYPE_NAMES, AssignmentReason, ObjectType, SCHEMA_VERSION,
)
from .tracking import LocalTracker


DEFAULT_SPLIT_CONFIG = Path(__file__).with_name("gru_split.json")
RAW_REQUIRED = ("t", "ego", "dynamic", "valid", "truth")
SOURCE_CONDITIONS = ("D", "D+S")
SOURCE_STRATEGIES = (
    "coordination_open_multi_greedy",
    "coordination_open_multi_occupancy",
    "coordination_open_multi_occupancy_local",
    "coordination_warehouse_multi",
    "coordination_warehouse_multi_occupancy",
    "coordination_warehouse_multi_occupancy_local",
)


def _episode_layout_name(metadata):
    scenario_cfg = metadata.get("scenario_config") or {}
    coord_cfg = (metadata.get("method_config") or {}).get("coordination") or {}
    if (
        scenario_cfg.get("layout") == "warehouse"
        or coord_cfg.get("distance") == "nominal_astar"
        or "warehouse" in str(metadata.get("_source_strategy", ""))
    ):
        return "warehouse"
    return "open"
SOURCE_COLLECTION_SPLITS = ("train_candidates", "test")


def _read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _episode_files(inputs):
    found = set()
    for source in inputs:
        path = Path(source).expanduser().resolve()
        if path.is_file() and path.suffix == ".npz":
            found.add(path)
        elif path.is_dir():
            found.update(path.rglob("seed*.npz"))
        else:
            raise FileNotFoundError(f"input path is not a trace NPZ or directory: {path}")
    return sorted(found)


def _split_for(seed, config):
    if seed in set(map(int, config["held_out_test_seeds"])):
        return "test"
    if seed < int(config["training_seed_min"]):
        return None
    digest = hashlib.sha256(
        f"{config['validation_hash_salt']}:{seed}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10000
    return ("validation" if bucket <
            int(float(config["validation_fraction_of_training_pool"]) * 10000)
            else "train")


def _source_tags(npz_path):
    """Read condition, raw split, and strategy from the recorder folder layout."""
    parts = Path(npz_path).parts
    for index, part in enumerate(parts):
        if part != "raw" or index + 3 >= len(parts):
            continue
        condition, collection_split, strategy = parts[index + 1:index + 4]
        if (condition in SOURCE_CONDITIONS
                and collection_split in SOURCE_COLLECTION_SPLITS
                and strategy in SOURCE_STRATEGIES):
            return condition, strategy, collection_split
    return "unknown", "unknown", "unknown"


def _recorded_start_delays(metadata, condition, uavs):
    if condition == "D":
        stats = metadata.get("allocator_stats") or []
        if not isinstance(stats, list):
            raise ValueError("allocator_stats must be a list")
        if any(isinstance(row, dict) and "start_delay_s" in row for row in stats):
            raise ValueError("D episode unexpectedly contains start_delay_s")
        return np.zeros(uavs, dtype=np.float32), np.ones(uavs, dtype=bool)

    stats = metadata.get("allocator_stats")
    has_delays = isinstance(stats, list) and any(
        isinstance(row, dict) and "start_delay_s" in row for row in stats
    )
    if condition != "D+S" and not has_delays:
        return np.full(uavs, -1.0, dtype=np.float32), np.zeros(uavs, dtype=bool)
    if not isinstance(stats, list) or len(stats) != uavs:
        raise ValueError(f"expected {uavs} allocator stats rows containing start_delay_s")

    method_config = metadata.get("method_config") or {}
    perturbation = method_config.get("perturbation") or {}
    maximum = float(perturbation.get("start_delay_max_s", 8.0))
    if not np.isfinite(maximum) or not 0 <= maximum <= 8.0:
        raise ValueError("start_delay_max_s must be within 0..8 seconds")

    delays = np.full(uavs, np.nan, dtype=np.float32)
    for row in stats:
        if not isinstance(row, dict):
            raise ValueError("allocator stats row must be an object")
        uav_id, delay = row.get("uav_id"), row.get("start_delay_s")
        if type(uav_id) is not int or not 1 <= uav_id <= uavs or np.isfinite(delays[uav_id - 1]):
            raise ValueError("allocator stats have an invalid or duplicate UAV ID")
        if (isinstance(delay, bool) or not isinstance(delay, (int, float))
                or not np.isfinite(delay) or not 0 <= delay <= maximum):
            raise ValueError(f"invalid start_delay_s for UAV {uav_id}")
        delays[uav_id - 1] = delay
    if not np.isfinite(delays).all():
        raise ValueError("allocator stats do not contain a delay for every UAV")
    return delays, np.ones(uavs, dtype=bool)


def _validate_source_pairs(npz_paths):
    pairs = {}
    for path in npz_paths:
        parts = Path(path).parts
        for index, part in enumerate(parts):
            if part != "raw" or index + 3 >= len(parts):
                continue
            condition, collection_split, strategy = parts[index + 1:index + 4]
            if (condition not in SOURCE_CONDITIONS
                    or collection_split not in SOURCE_COLLECTION_SPLITS
                    or strategy not in SOURCE_STRATEGIES):
                continue
            seed_text = Path(path).stem.removeprefix("seed")
            if not seed_text.isdecimal():
                raise ValueError(f"invalid seed trace name in D/D+S source: {path}")
            seed = int(seed_text)
            metadata_path = Path(path).with_suffix(".json")
            if not metadata_path.is_file():
                raise ValueError(f"missing episode metadata for D/D+S source: {metadata_path}")
            episode_metadata = _read_json(metadata_path)
            if not isinstance(episode_metadata, dict):
                raise ValueError(f"episode metadata must be an object: {metadata_path}")
            if int(episode_metadata.get("seed", seed)) != seed:
                raise ValueError(f"episode JSON seed does not match trace filename: {path}")
            source_root = str(Path(*parts[:index]))
            key = (source_root, seed, strategy, collection_split)
            conditions = pairs.setdefault(key, {})
            conditions[condition] = conditions.get(condition, 0) + 1
            break
    problems = []
    for (_, seed, strategy, collection_split), counts in sorted(pairs.items()):
        invalid_counts = [f"{condition}={counts.get(condition, 0)}"
                          for condition in SOURCE_CONDITIONS if counts.get(condition, 0) != 1]
        if invalid_counts:
            problems.append(
                f"seed={seed}, strategy={strategy}, collection_split={collection_split} "
                f"({', '.join(invalid_counts)})"
            )
    if problems:
        raise ValueError(
            "D/D+S source episodes must exist exactly once per pair: " + "; ".join(problems)
        )


def _load_episode(npz_path):
    meta_path = npz_path.with_suffix(".json")
    if not meta_path.is_file():
        raise ValueError(f"missing episode metadata: {meta_path}")
    metadata = _read_json(meta_path)
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    missing = [key for key in RAW_REQUIRED if key not in arrays]
    if missing:
        raise ValueError(f"missing required legacy trace arrays: {missing}")
    times = np.asarray(arrays["t"], dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("t must be a finite one-dimensional episode timestamp array")
    if np.any(np.diff(times) <= 0):
        raise ValueError("t must be strictly increasing within each episode")
    raw_dt = float(metadata.get("dt_s", np.nan))
    if not np.isfinite(raw_dt) or raw_dt <= 0:
        raise ValueError("episode metadata must provide a positive dt_s")
    timestamp_steps = np.diff(times)
    if not np.allclose(timestamp_steps, raw_dt, atol=max(1e-6, raw_dt * 0.01), rtol=0):
        raise ValueError("recorded timestamps do not match episode metadata dt_s")
    length = len(times)
    for key in RAW_REQUIRED[1:]:
        if len(arrays[key]) != length:
            raise ValueError(f"trace array {key} has a different time dimension")
    n = arrays["ego"].shape[1]
    if arrays["ego"].shape != (length, n, 13):
        raise ValueError("ego must have shape (T,N,13)")
    if arrays["truth"].shape != (length, n, 13):
        raise ValueError("truth must have shape (T,N,13)")
    if arrays["dynamic"].ndim != 4 or arrays["dynamic"].shape[:2] != (length, n):
        raise ValueError("dynamic must have shape (T,N,S,10)")
    if arrays["dynamic"].shape[-1] != 10 or arrays["valid"].shape != arrays["dynamic"].shape[:-1]:
        raise ValueError("dynamic/valid shapes do not match (T,N,S,10)/(T,N,S)")
    seed = int(metadata.get("seed", npz_path.stem.removeprefix("seed")))
    selection_was_present = "selection" in arrays
    if "selection" not in arrays:
        arrays["selection"] = np.full((length, n), -2, dtype=np.int16)
    if arrays["selection"].shape != (length, n):
        raise ValueError("selection must have shape (T,N)")
    outer_assignment_was_present = "outer_assignment_station" in arrays
    internal_intent_was_present = "internal_intent_station" in arrays
    assignment_reason_was_present = "assignment_suppression_reason" in arrays
    arrays["object_type_available"] = np.asarray(
        arrays.get("object_type_available", np.zeros((length, n), dtype=bool)), dtype=bool
    )
    if "object_type" not in arrays:
        arrays["object_type"] = np.zeros(arrays["valid"].shape, dtype=np.int8)
    if arrays["object_type"].shape != arrays["valid"].shape:
        raise ValueError("object_type must have shape (T,N,S)")
    if not np.isin(arrays["object_type"], [int(value) for value in ObjectType]).all():
        raise ValueError("object_type contains a code not defined by Task 3 schema")
    if arrays["object_type_available"].shape != (length, n):
        raise ValueError("object_type_available must have shape (T,N)")
    arrays["sensor_origin_world"] = np.asarray(
        arrays.get("sensor_origin_world", np.full((length, n, 3), np.nan)),
        dtype=np.float32,
    )
    if arrays["sensor_origin_world"].shape != (length, n, 3):
        raise ValueError("sensor_origin_world must have shape (T,N,3)")
    arrays["slot_uav"] = np.asarray(
        arrays.get("slot_uav", np.full(arrays["valid"].shape, -1)),
        dtype=np.int16,
    )
    if arrays["slot_uav"].shape != arrays["valid"].shape:
        raise ValueError("slot_uav must have shape (T,N,S)")
    station_positions = metadata.get("stations")
    station_ids = metadata.get("station_ids")
    if station_positions is not None:
        station_count = len(station_positions)
    elif station_ids is not None:
        station_count = len(station_ids)
    else:
        raise ValueError("metadata needs station positions or station_ids to define K")
    for key, shape in (
        ("internal_intent_station", (length, n)),
        ("internal_intent_valid", (length, n)),
        ("internal_decision_made", (length, n)),
        ("internal_intent_state", (length, n)),
        ("outer_assignment_station", (length, n)),
        ("outer_assignment_valid", (length, n)),
        ("assignment_suppression_reason", (length, n)),
    ):
        if key not in arrays:
            if key == "assignment_suppression_reason":
                arrays[key] = np.full(shape, 8, dtype=np.uint8)
            elif key.endswith("_station"):
                arrays[key] = np.full(shape, -2, dtype=np.int16)
            else:
                arrays[key] = np.zeros(shape, dtype=bool)
    if not outer_assignment_was_present:
        arrays["outer_assignment_station"] = arrays["selection"].astype(np.int16)
        arrays["outer_assignment_valid"] = (
            (arrays["selection"] >= 0) &
            (arrays["selection"] < station_count)
        )
    station_completed_available = "station_completed" in arrays
    if station_completed_available:
        station_completed = np.asarray(arrays["station_completed"])
        if station_completed.ndim != 2 or station_completed.shape != (length, station_count):
            raise ValueError("station_completed must have shape (T,K) matching station metadata")
        if not np.isfinite(station_completed).all():
            raise ValueError("station_completed contains non-finite values")
        if not np.isin(station_completed, [0, 1, False, True]).all():
            raise ValueError("station_completed values must be boolean")
    else:
        arrays["station_completed"] = np.zeros((length, station_count), dtype=bool)
    if arrays["internal_intent_station"].shape != (length, n):
        raise ValueError("internal_intent_station must have shape (T,N)")
    if arrays["outer_assignment_station"].shape != (length, n):
        raise ValueError("outer_assignment_station must have shape (T,N)")
    if arrays["assignment_suppression_reason"].shape != (length, n):
        raise ValueError("assignment_suppression_reason must have shape (T,N)")
    if arrays["internal_intent_valid"].shape != (length, n):
        raise ValueError("internal_intent_valid must have shape (T,N)")
    if arrays["outer_assignment_valid"].shape != (length, n):
        raise ValueError("outer_assignment_valid must have shape (T,N)")
    if arrays["internal_intent_state"].shape != (length, n):
        raise ValueError("internal_intent_state must have shape (T,N)")
    if arrays["internal_decision_made"].shape != (length, n):
        raise ValueError("internal_decision_made must have shape (T,N)")
    if arrays["station_completed"].shape != (length, station_count):
        raise ValueError("station_completed must have shape (T,K)")
    source_condition, source_strategy, source_collection_split = _source_tags(npz_path)
    start_delay_s, start_delay_valid = _recorded_start_delays(metadata, source_condition, n)
    episode_id = str(npz_path.parent) + "/" + npz_path.stem
    metadata["_episode_id"] = episode_id
    metadata["_npz_path"] = str(npz_path)
    metadata["_seed"] = seed
    metadata["_source_condition"] = source_condition
    metadata["_source_strategy"] = source_strategy
    metadata["_source_collection_split"] = source_collection_split
    metadata["_start_delay_s"] = start_delay_s
    metadata["_start_delay_valid"] = start_delay_valid
    metadata["_uavs"] = n
    metadata["_station_count"] = station_count
    metadata["_station_completed_available"] = station_completed_available
    metadata["_internal_intent_available"] = internal_intent_was_present
    metadata["_assignment_reason_available"] = assignment_reason_was_present
    metadata["_outer_assignment_available"] = (
        outer_assignment_was_present or selection_was_present
    )
    return arrays, metadata


def _interpolate(times, values, query_times):
    """Linear interpolation only inside this episode; no extrapolation."""
    values = np.asarray(values)
    query = np.asarray(query_times, dtype=np.float64)
    if (query.min(initial=times[0]) < times[0] - 1e-8
            or query.max(initial=times[-1]) > times[-1] + 1e-8):
        raise ValueError("interpolation query lies outside the episode")
    right = np.searchsorted(times, query, side="left")
    right = np.clip(right, 0, len(times) - 1)
    exact = np.isclose(times[right], query, atol=1e-9, rtol=0)
    left = np.where(exact, right, np.maximum(0, right - 1))
    right = np.where(exact, right, right)
    span = times[right] - times[left]
    fraction = np.divide(query - times[left], span, out=np.zeros_like(query), where=span > 0)
    reshape = (len(query),) + (1,) * (values.ndim - 1)
    return values[left] + (values[right] - values[left]) * fraction.reshape(reshape)


def _anchor_rows(times, dt, history_length, horizon):
    first = times[0] + (history_length - 1) * dt
    last = times[-1] - horizon * dt
    if first > last:
        return []
    targets = np.arange(first, last + 1e-9, dt)
    rows = []
    previous = -1
    for target in targets:
        index = int(np.searchsorted(times, target, side="left"))
        index = min(index, len(times) - 1)
        if index != previous:
            rows.append(index)
            previous = index
    return rows


def _config_value(metadata, path, default=None):
    value = metadata.get("method_config", {})
    for component in path.split("."):
        if not isinstance(value, dict) or component not in value:
            return default
        value = value[component]
    return value


def _replay_trackers(arrays, metadata, dt):
    times = arrays["t"].astype(np.float64)
    length, n = arrays["ego"].shape[:2]
    method_config = metadata.get("method_config") or {}
    cfg = method_config.get("coordination") or {}
    max_age = float(cfg.get("track_max_age_s", 3.0))
    gate = float(cfg.get("association_gate_m", 0.8))
    growth = float(cfg.get("gate_growth_mps", 0.5))
    history_len = max(int(cfg.get("history_len", 12)), 1)
    sample_period = float(cfg.get("sample_period_s", dt))
    if not np.isfinite(sample_period) or sample_period <= 0:
        raise ValueError("coordination.sample_period_s must be positive and finite")
    trackers = [LocalTracker(max_age, gate, growth, history_len) for _ in range(n)]
    roster_history = [dict() for _ in range(n)]
    next_sample = [0.0] * n
    snapshots = [[None for _ in range(n)] for _ in range(length)]
    for frame in range(length):
        for observer in range(n):
            if arrays["selection"][frame, observer] == -2:
                continue
            if (not arrays["object_type_available"][frame, observer]
                    or not np.isfinite(arrays["sensor_origin_world"][frame, observer]).all()):
                trackers[observer].visible = ()
                trackers[observer].visible_slots = {}
                continue
            t = float(times[frame])
            tracker = trackers[observer]
            tracker.update(
                t, arrays["ego"][frame, observer], arrays["dynamic"][frame, observer],
                arrays["valid"][frame, observer], arrays["object_type"][frame, observer],
                arrays["sensor_origin_world"][frame, observer],
            )
            if t + 1e-9 >= next_sample[observer]:
                while next_sample[observer] <= t + 1e-9:
                    next_sample[observer] += sample_period
                tracker.sample(t)
                slots_by_track = {}
                for slot, identity in tracker.visible_slots.items():
                    mapped = int(arrays["slot_uav"][frame, observer, slot])
                    roster_values = slots_by_track.setdefault(identity, set())
                    roster_values.add(mapped if 0 <= mapped < n and mapped != observer else -1)
                for identity in tracker.visible:
                    values = slots_by_track.get(identity, {-1})
                    valid_values = {value for value in values if value >= 0}
                    mapped = next(iter(valid_values)) if len(valid_values) == 1 and -1 not in values else -1
                    history = roster_history[observer].setdefault(
                        identity, deque(maxlen=history_len)
                    )
                    history.append((t, mapped))
            snapshot = {
                identity: [
                    (float(st), np.asarray(pos).copy(), np.asarray(vel).copy())
                    for st, pos, vel in tracker.tracks[identity].input_history
                ]
                for identity in tracker.visible
            }
            roster_snapshot = {
                identity: list(roster_history[observer].get(identity, ()))
                for identity in tracker.visible
            }
            snapshots[frame][observer] = (
                dict(tracker.visible_slots), snapshot, roster_snapshot
            )
    return snapshots


def _empty_windows(n, k, history_length, horizon):
    peers = max(0, n - 1)
    return {
        "input__ego_state_raw": [],
        "input__ego_history_valid_mask": [],
        "input__peer_observation_raw": [],
        "input__peer_visible_mask": [],
        "input__peer_history_valid_mask": [],
        "input__peer_prediction_mask": [],
        "input__station_positions_raw": [],
        "input__station_completed": [],
        "input__station_completed_valid_mask": [],
        "input__layout_id": [],
        "label__future_peer_position": [],
        "label__future_peer_velocity": [],
        "label__internal_intent_station": [],
        "label__outer_assignment_station": [],
        "label__assignment_suppression_reason": [],
        "label__internal_intent_state": [],
        "mask__future_peer_label_valid": [],
        "mask__internal_intent_valid": [],
        "mask__internal_intent_state_valid": [],
        "mask__outer_assignment_valid": [],
        "mask__assignment_reason_valid": [],
        "meta__peer_object_type": [],
        "meta__peer_roster_index": [],
        "meta__peer_identity_alignment_valid": [],
        "meta__seed": [],
        "meta__episode_id": [],
        "meta__source_condition": [],
        "meta__source_strategy": [],
        "meta__source_collection_split": [],
        "meta__start_delay_s": [],
        "meta__start_delay_valid": [],
        "meta__observer_index": [],
        "meta__anchor_time_s": [],
        "meta__anchor_frame_index": [],
        "meta__history_times_s": [],
        "meta__future_times_s": [],
        "meta__history_frame_indices": [],
        "meta__history_left_frame_indices": [],
        "meta__history_right_frame_indices": [],
        "meta__future_left_frame_indices": [],
        "meta__future_right_frame_indices": [],
        "meta__station_count": [],
    }


def _episode_windows(arrays, metadata, config):
    times = arrays["t"].astype(np.float64)
    dt = float(config["dt_s"])
    history_tolerance = float(config["peer_history_alignment_tolerance_s"])
    h, f = int(config["history_length"]), int(config["prediction_horizon"])
    n, k = arrays["ego"].shape[1], metadata["_station_count"]
    p = max(0, n - 1)
    rows = _empty_windows(n, k, h, f)
    reasons = {}
    if "object_type" not in arrays or not arrays["object_type_available"].any():
        reasons["peer_type_or_sensor_origin_unavailable"] = 1
    stations = np.asarray(metadata.get("stations", []), dtype=np.float32)
    if stations.shape != (k, 3):
        raise ValueError("episode metadata stations must have shape (K,3)")
    if not np.isfinite(stations).all():
        raise ValueError("station metadata contains non-finite positions")
    snapshots = _replay_trackers(arrays, metadata, dt)
    anchor_indices = _anchor_rows(times, dt, h, f)
    if not anchor_indices:
        return rows, {"insufficient_episode_duration": 1}
    episode_id, seed = metadata["_episode_id"], metadata["_seed"]
    n_rows = len(times)
    for observer in range(n):
        ego_values = arrays["ego"][:, observer].astype(np.float64)
        truth = arrays["truth"].astype(np.float64)
        for anchor in anchor_indices:
            anchor_time = float(times[anchor])
            history_times = anchor_time - np.arange(h - 1, -1, -1) * dt
            future_times = anchor_time + np.arange(1, f + 1) * dt
            try:
                ego_history = _interpolate(times, ego_values, history_times)
                future_truth = _interpolate(times, truth, future_times)
            except ValueError:
                reasons["incomplete_temporal_window"] = reasons.get(
                    "incomplete_temporal_window", 0
                ) + 1
                continue
            if not np.isfinite(ego_history).all():
                reasons["nonfinite_ego_input"] = reasons.get("nonfinite_ego_input", 0) + 1
                continue
            history_frames = np.searchsorted(times, history_times, side="left")
            history_right = np.clip(history_frames, 0, n_rows - 1)
            history_exact = np.isclose(times[history_right], history_times, atol=1e-9, rtol=0)
            history_left = np.where(history_exact, history_right, np.maximum(history_right - 1, 0))
            future_right = np.searchsorted(times, future_times, side="left")
            future_right = np.clip(future_right, 0, n_rows - 1)
            future_exact = np.isclose(times[future_right], future_times, atol=1e-9, rtol=0)
            future_left = np.where(future_exact, future_right, np.maximum(future_right - 1, 0))
            peer_features = np.zeros((p, h, 6), dtype=np.float32)
            visible_mask = np.zeros(p, dtype=bool)
            history_mask = np.zeros((p, h), dtype=bool)
            prediction_mask = np.zeros(p, dtype=bool)
            roster_index = np.full(p, -1, dtype=np.int16)
            future_position = np.full((p, f, 3), np.nan, dtype=np.float32)
            future_velocity = np.full((p, f, 3), np.nan, dtype=np.float32)
            future_valid = np.zeros((p, f), dtype=bool)
            internal_station = np.full(p, NO_DECISION, dtype=np.int16)
            internal_valid = np.zeros(p, dtype=bool)
            outer_station = np.full(p, -2, dtype=np.int16)
            outer_valid = np.zeros(p, dtype=bool)
            assignment_reason = np.full(p, 8, dtype=np.uint8)
            intent_state = np.zeros(p, dtype=np.int8)
            intent_state_valid = np.zeros(p, dtype=bool)
            reason_valid = np.zeros(p, dtype=bool)
            peer_object_type = np.zeros(p, dtype=np.int8)
            identity_alignment_valid = np.zeros(p, dtype=bool)
            snapshot = snapshots[anchor][observer]
            if snapshot is not None:
                slot_tracks, tracks, roster_tracks = snapshot
                identities = sorted(set(slot_tracks.values()))[:p]
                for peer_slot, local_id in enumerate(identities):
                    history = tracks.get(local_id, [])
                    roster_history = roster_tracks.get(local_id, [])
                    visible_slots = [slot for slot, identity in slot_tracks.items()
                                     if identity == local_id]
                    visible_mask[peer_slot] = bool(visible_slots)
                    if visible_mask[peer_slot]:
                        peer_object_type[peer_slot] = int(ObjectType.PEER_UAV)
                    history = [sample for sample in history
                               if sample[0] <= anchor_time + 1e-8]
                    history_times_seen = np.asarray([sample[0] for sample in history])
                    selected_history_indices = np.full(h, -1, dtype=np.int64)
                    for history_index, requested_time in enumerate(history_times):
                        if not len(history_times_seen):
                            continue
                        nearest = int(np.argmin(np.abs(history_times_seen - requested_time)))
                        if abs(history_times_seen[nearest] - requested_time) <= history_tolerance:
                            _, position, velocity = history[nearest]
                            peer_features[peer_slot, history_index, :3] = position
                            peer_features[peer_slot, history_index, 3:] = velocity
                            history_mask[peer_slot, history_index] = True
                            selected_history_indices[history_index] = nearest
                    history_sufficient = bool(history_mask[peer_slot].all())
                    prediction_mask[peer_slot] = visible_mask[peer_slot] and history_sufficient
                    if not visible_slots:
                        continue
                    sensor_slot = min(visible_slots)
                    mapped = int(arrays["slot_uav"][anchor, observer, sensor_slot])
                    if mapped < 0 or mapped >= n or mapped == observer:
                        reasons["visible_peer_truth_alignment_unavailable"] = reasons.get(
                            "visible_peer_truth_alignment_unavailable", 0
                        ) + 1
                        continue
                    roster_index[peer_slot] = mapped
                    alignment_matches = (
                        len(roster_history) == len(history)
                        and len(history) > 0
                        and history_sufficient
                        and all(
                            0 <= int(roster_history[index][1]) < n
                            and int(roster_history[index][1]) == mapped
                            for index in selected_history_indices
                        )
                    )
                    identity_alignment_valid[peer_slot] = alignment_matches
                    peer_future = future_truth[:, mapped]
                    finite = (np.isfinite(peer_future[:, :3]).all(axis=1)
                              & np.isfinite(peer_future[:, 7:10]).all(axis=1))
                    if alignment_matches:
                        future_valid[peer_slot] = finite & prediction_mask[peer_slot]
                        future_position[peer_slot] = peer_future[:, :3].astype(np.float32)
                        future_velocity[peer_slot] = peer_future[:, 7:10].astype(np.float32)
                    raw_internal = arrays["internal_intent_station"][anchor, mapped]
                    raw_outer = arrays["outer_assignment_station"][anchor, mapped]
                    internal_station[peer_slot] = int(raw_internal)
                    outer_station[peer_slot] = int(raw_outer)
                    internal_valid[peer_slot] = bool(
                        metadata["_internal_intent_available"]
                        and
                        arrays["internal_intent_valid"][anchor, mapped]
                        and 0 <= raw_internal < k
                    )
                    outer_valid[peer_slot] = bool(
                        metadata["_outer_assignment_available"]
                        and
                        arrays["outer_assignment_valid"][anchor, mapped]
                        and 0 <= raw_outer < k
                    )
                    assignment_reason[peer_slot] = arrays[
                        "assignment_suppression_reason"
                    ][anchor, mapped]
                    reason_valid[peer_slot] = (
                        metadata["_assignment_reason_available"]
                        and
                        arrays["assignment_suppression_reason"][anchor, mapped] in
                        ASSIGNMENT_REASON_NAMES
                    )
                    intent_state[peer_slot] = arrays["internal_intent_state"][anchor, mapped]
                    intent_state_valid[peer_slot] = (
                        metadata["_internal_intent_available"]
                        and arrays["assignment_suppression_reason"][anchor, mapped]
                        != int(AssignmentReason.NOT_CALLED)
                    )
            rows["input__ego_state_raw"].append(ego_history.astype(np.float32))
            rows["input__ego_history_valid_mask"].append(np.ones(h, dtype=bool))
            rows["input__peer_observation_raw"].append(peer_features)
            rows["input__peer_visible_mask"].append(visible_mask)
            rows["input__peer_history_valid_mask"].append(history_mask)
            rows["input__peer_prediction_mask"].append(prediction_mask)
            rows["input__station_positions_raw"].append(stations.copy())
            rows["input__station_completed"].append(
                arrays["station_completed"][anchor].astype(bool)
            )
            rows["input__station_completed_valid_mask"].append(
                np.full(k, metadata["_station_completed_available"], dtype=bool)
            )
            rows["input__layout_id"].append(
                np.int64(1 if _episode_layout_name(metadata) == "warehouse" else 0)
            )
            rows["label__future_peer_position"].append(future_position)
            rows["label__future_peer_velocity"].append(future_velocity)
            rows["label__internal_intent_station"].append(internal_station)
            rows["label__outer_assignment_station"].append(outer_station)
            rows["label__assignment_suppression_reason"].append(assignment_reason)
            rows["label__internal_intent_state"].append(intent_state)
            rows["mask__future_peer_label_valid"].append(future_valid)
            rows["mask__internal_intent_valid"].append(internal_valid)
            rows["mask__internal_intent_state_valid"].append(intent_state_valid)
            rows["mask__outer_assignment_valid"].append(outer_valid)
            rows["mask__assignment_reason_valid"].append(reason_valid)
            rows["meta__peer_object_type"].append(peer_object_type)
            rows["meta__peer_roster_index"].append(roster_index)
            rows["meta__peer_identity_alignment_valid"].append(identity_alignment_valid)
            rows["meta__seed"].append(seed)
            rows["meta__episode_id"].append(episode_id)
            rows["meta__source_condition"].append(metadata["_source_condition"])
            rows["meta__source_strategy"].append(metadata["_source_strategy"])
            rows["meta__source_collection_split"].append(
                metadata["_source_collection_split"]
            )
            rows["meta__start_delay_s"].append(metadata["_start_delay_s"][observer])
            rows["meta__start_delay_valid"].append(metadata["_start_delay_valid"][observer])
            rows["meta__observer_index"].append(observer)
            rows["meta__anchor_time_s"].append(anchor_time)
            rows["meta__anchor_frame_index"].append(anchor)
            rows["meta__history_times_s"].append(history_times)
            rows["meta__future_times_s"].append(future_times)
            rows["meta__history_frame_indices"].append(history_frames)
            rows["meta__history_left_frame_indices"].append(history_left)
            rows["meta__history_right_frame_indices"].append(history_right)
            rows["meta__future_left_frame_indices"].append(future_left)
            rows["meta__future_right_frame_indices"].append(future_right)
            rows["meta__station_count"].append(k)
    return rows, reasons


def _stack_rows(rows):
    result = {}
    for key, values in rows.items():
        if not values:
            continue
        if key == "meta__episode_id":
            result[key] = np.asarray(values, dtype="U512")
        else:
            result[key] = np.asarray(values)
    return result


def _normalization_stats(train):
    stats = {}
    fields = (
        ("input__ego_state_raw", "input__ego_history_valid_mask", None),
        ("input__peer_observation_raw", "input__peer_history_valid_mask", None),
        ("input__station_positions_raw", None, None),
    )
    for field, mask_field, _ in fields:
        if field not in train or len(train[field]) == 0:
            stats[field.removesuffix("_raw")] = dict(mean=[], scale=[], source_split="train")
            continue
        values = train[field].astype(np.float64)
        if mask_field:
            selected = values[train[mask_field].astype(bool)]
        else:
            selected = values.reshape(-1, values.shape[-1])
        finite = selected[np.isfinite(selected).all(axis=1)]
        if not len(finite):
            mean = np.zeros(values.shape[-1], dtype=np.float64)
            scale = np.ones(values.shape[-1], dtype=np.float64)
        else:
            mean = finite.mean(axis=0)
            scale = finite.std(axis=0)
            scale[scale < 1e-8] = 1.0
        stats[field.removesuffix("_raw")] = dict(
            mean=mean.tolist(), scale=scale.tolist(), source_split="train",
            count=int(len(finite)),
        )
    return stats


def _add_normalized_inputs(split, stats):
    for field, norm in stats.items():
        key = field + "_raw"
        if key not in split or not norm.get("mean") or not norm.get("scale"):
            continue
        values = split[key].astype(np.float32)
        mean = np.asarray(norm["mean"], dtype=np.float32)
        scale = np.asarray(norm["scale"], dtype=np.float32)
        split[field] = (values - mean) / scale


def _write_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _write_split(output, split, arrays):
    for group, prefix in (
        ("inputs", "input__"),
        ("labels", "label__"),
        ("masks", "mask__"),
        ("metadata", "meta__"),
    ):
        grouped = {key: value for key, value in arrays.items() if key.startswith(prefix)}
        _write_npz(output / split / f"{group}.npz", grouped)


def _source_episode_counts(arrays):
    required = (
        "meta__episode_id",
        "meta__source_condition",
        "meta__source_strategy",
    )
    if any(key not in arrays for key in required):
        return {}
    episodes = {}
    for episode_id, condition, strategy in zip(
        arrays["meta__episode_id"],
        arrays["meta__source_condition"],
        arrays["meta__source_strategy"],
    ):
        episodes.setdefault((str(condition), str(strategy)), set()).add(
            str(episode_id)
        )
    return {
        f"{condition}/{strategy}": len(episode_ids)
        for (condition, strategy), episode_ids in sorted(episodes.items())
    }


def build_dataset(inputs, output, split_config=DEFAULT_SPLIT_CONFIG, env="all"):
    if env not in ("open", "warehouse", "all"):
        raise ValueError("env must be one of 'open', 'warehouse', 'all'")
    config = _read_json(Path(split_config))
    if int(config["history_length"]) < 1 or int(config["prediction_horizon"]) < 1:
        raise ValueError("history_length and prediction_horizon must be positive")
    if not np.isfinite(float(config["dt_s"])) or float(config["dt_s"]) <= 0:
        raise ValueError("dt_s must be positive and finite")
    history_tolerance = float(config["peer_history_alignment_tolerance_s"])
    if not np.isfinite(history_tolerance) or history_tolerance < 0:
        raise ValueError("peer history alignment tolerance must be finite and nonnegative")
    validation_fraction = float(config["validation_fraction_of_training_pool"])
    if not 0.0 <= validation_fraction <= 1.0:
        raise ValueError("validation_fraction_of_training_pool must be in [0,1]")
    held_out = list(map(int, config["held_out_test_seeds"]))
    if len(held_out) != len(set(held_out)):
        raise ValueError("held_out_test_seeds must not contain duplicates")
    if any(seed >= int(config["training_seed_min"]) for seed in held_out):
        raise ValueError("held-out seeds must be below training_seed_min")
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output}")
    split_rows = {"train": {}, "validation": {}, "test": {}}
    split_seeds = {name: set() for name in split_rows}
    split_episodes = {name: set() for name in split_rows}
    dropped = {}
    eligible_episode_count = 0
    dataset_signature = None
    episode_files = _episode_files(inputs)
    _validate_source_pairs(episode_files)
    for path in episode_files:
        try:
            arrays, metadata = _load_episode(path)
            if env != "all" and _episode_layout_name(metadata) != env:
                dropped[f"filtered_env_{_episode_layout_name(metadata)}"] = (
                    dropped.get(f"filtered_env_{_episode_layout_name(metadata)}", 0) + 1
                )
                continue
            signature = (
                arrays["ego"].shape[1],
                metadata["_station_count"],
                arrays["dynamic"].shape[2],
            )
            if dataset_signature is None:
                dataset_signature = signature
            elif signature != dataset_signature:
                raise ValueError(
                    f"inconsistent dataset dimensions: {signature} != {dataset_signature}"
                )
            seed = metadata["_seed"]
            split = _split_for(seed, config)
            if split is None:
                dropped["seed_outside_configured_splits"] = dropped.get(
                    "seed_outside_configured_splits", 0
                ) + 1
                continue
            windows, reasons = _episode_windows(arrays, metadata, config)
            packed = _stack_rows(windows)
            for name, count in reasons.items():
                dropped[name] = dropped.get(name, 0) + int(count)
            if not packed:
                dropped["episode_produced_no_windows"] = dropped.get(
                    "episode_produced_no_windows", 0
                ) + 1
                continue
            target = split_rows[split]
            for key, value in packed.items():
                target.setdefault(key, []).append(value)
            split_seeds[split].add(seed)
            split_episodes[split].add(metadata["_episode_id"])
            eligible_episode_count += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = "invalid_episode:" + type(exc).__name__ + ":" + str(exc)
            dropped[reason] = dropped.get(reason, 0) + 1

    merged = {}
    for split, groups in split_rows.items():
        merged[split] = {
            key: np.concatenate(chunks, axis=0)
            for key, chunks in groups.items()
        }
    if not merged["train"].get("meta__seed", np.empty(0)).size:
        raise ValueError(
            "no training windows were built; held-out seeds are not reassigned. "
            "Provide eligible seeds >= training_seed_min that hash to train. "
            f"Skipped/dropped counts: {json.dumps(dropped, sort_keys=True)}"
        )
    stats = _normalization_stats(merged["train"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "split_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    for split in merged:
        _add_normalized_inputs(merged[split], stats)
        _write_split(output, split, merged[split])
    norm_doc = dict(schema_version=SCHEMA_VERSION, statistics=stats,
                    statistics_source_split="train", applied_to_all_splits=True,
                    raw_feature_units_preserved=True)
    (output / "normalization.json").write_text(
        json.dumps(norm_doc, indent=2) + "\n", encoding="utf-8"
    )
    manifest = dict(
        schema_version=SCHEMA_VERSION,
        split_seeds={key: sorted(value) for key, value in split_seeds.items()},
        split_episode_ids={key: sorted(value) for key, value in split_episodes.items()},
        window_counts={key: sum(len(v) for k, v in data.items()
                                if k.startswith("meta__seed"))
                       for key, data in merged.items()},
        source_episode_count=eligible_episode_count,
        split_seed_count={key: len(value) for key, value in split_seeds.items()},
        source_episode_counts={
            split: _source_episode_counts(data)
            for split, data in merged.items()
        },
        invalid_episode_count=sum(
            value for key, value in dropped.items() if key.startswith("invalid_episode:")
        ),
        dropped_window_count=sum(
            dropped.get(key, 0)
            for key in ("incomplete_temporal_window", "nonfinite_ego_input")
        ),
        no_window_episode_count=dropped.get("episode_produced_no_windows", 0),
        dropped_or_warning_counts=dropped,
        held_out_test_seeds=list(map(int, config["held_out_test_seeds"])),
        input_fields=sorted(key for key in next(iter(merged.values()), {})
                            if key.startswith("input__")),
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output / "feature_schema.json").write_text(
        json.dumps(schema_document(config), indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def schema_document(config):
    return dict(
        schema_version=SCHEMA_VERSION,
        time=dict(dt_s=config["dt_s"], history_length=config["history_length"],
                  prediction_horizon=config["prediction_horizon"],
                  peer_history_alignment_tolerance_s=config[
                      "peer_history_alignment_tolerance_s"
                  ],
                  future_offsets_s=[(i + 1) * config["dt_s"]
                                    for i in range(config["prediction_horizon"])]),
        peer_axis=dict(
            capacity="N-1 anonymous observer-local tracks, sorted by local track id at anchor",
            roster_mapping="meta__peer_roster_index is label-only and never an input",
            limitation="Anonymous sensor observations cannot be assigned to fixed simulator roster indices without an identity signal.",
        ),
        fields={
            "input__ego_state_raw": dict(shape=["W", "H", 13], dtype="float32",
                                         units="m, unit quaternion, m/s, rad/s",
                                         source="ego[:, observer_index, :]"),
            "input__ego_state": dict(shape=["W", "H", 13], dtype="float32",
                                     units="training-split normalized",
                                     source="input__ego_state_raw + train-only normalization"),
            "input__ego_history_valid_mask": dict(shape=["W", "H"], dtype="bool",
                                                   units="boolean", source="episode timestamps"),
            "input__peer_observation_raw": dict(shape=["W", "N-1", "H", 6], dtype="float32",
                                                 units="world XYZ m, observed world XYZ velocity m/s",
                                                 source="typed visible detections replayed through LocalTracker"),
            "input__peer_observation": dict(shape=["W", "N-1", "H", 6], dtype="float32",
                                            units="training-split normalized",
                                            source="input__peer_observation_raw"),
            "input__peer_visible_mask": dict(shape=["W", "N-1"], dtype="bool",
                                             units="boolean", source="peer detections at anchor"),
            "input__peer_history_valid_mask": dict(shape=["W", "N-1", "H"], dtype="bool",
                                                   units="boolean", source="visible tracker history"),
            "input__peer_prediction_mask": dict(shape=["W", "N-1"], dtype="bool",
                                                units="boolean", source="visible and H valid history"),
            "input__station_positions_raw": dict(shape=["W", "K", 3], dtype="float32",
                                                  units="m world XYZ", source="episode metadata stations"),
            "input__station_positions": dict(shape=["W", "K", 3], dtype="float32",
                                             units="training-split normalized",
                                             source="input__station_positions_raw"),
            "input__station_completed": dict(shape=["W", "K"], dtype="bool",
                                             units="boolean", source="current pre-step shared state"),
            "input__station_completed_valid_mask": dict(shape=["W", "K"], dtype="bool",
                                                        units="boolean", source="field presence in raw recorder"),
            "label__future_peer_position": dict(shape=["W", "N-1", "F", 3], dtype="float32",
                                                units="m world XYZ", source="truth[..., :3]"),
            "label__future_peer_velocity": dict(shape=["W", "N-1", "F", 3], dtype="float32",
                                                units="m/s world XYZ", source="truth[..., 7:10]"),
            "label__internal_intent_station": dict(shape=["W", "N-1"], dtype="int16",
                                                   units="station index or sentinel",
                                                   source="new DecisionCore decision at anchor"),
            "label__outer_assignment_station": dict(shape=["W", "N-1"], dtype="int16",
                                                    units="station index or sentinel",
                                                    source="final Runner-facing command at anchor"),
            "label__assignment_suppression_reason": dict(shape=["W", "N-1"], dtype="uint8",
                                                         units="enum code",
                                                         source="recorder assignment reason"),
            "label__internal_intent_state": dict(shape=["W", "N-1"], dtype="int8",
                                                 units="intent-state enum code",
                                                 source="recorder DecisionCore state"),
            "mask__future_peer_label_valid": dict(shape=["W", "N-1", "F"], dtype="bool",
                                                  units="boolean", source="finite future truth and prediction mask"),
            "mask__internal_intent_valid": dict(shape=["W", "N-1"], dtype="bool",
                                                units="boolean", source="recorder + valid station range"),
            "mask__internal_intent_state_valid": dict(shape=["W", "N-1"], dtype="bool",
                                                      units="boolean", source="recorded state and allocator call"),
            "mask__outer_assignment_valid": dict(shape=["W", "N-1"], dtype="bool",
                                                 units="boolean", source="non-sentinel station command"),
            "mask__assignment_reason_valid": dict(shape=["W", "N-1"], dtype="bool",
                                                  units="boolean", source="known suppression reason code"),
            "meta__peer_object_type": dict(shape=["W", "N-1"], dtype="int8",
                                           units="object-type enum, peer only",
                                           source="runtime object type; zero for no visible peer"),
            "meta__peer_roster_index": dict(shape=["W", "N-1"], dtype="int16",
                                            units="zero-based roster index or -1",
                                            source="truth-aligned slot_uav; label metadata only"),
            "meta__peer_identity_alignment_valid": dict(
                shape=["W", "N-1"], dtype="bool", units="boolean",
                source="offline consistency check of slot_uav over selected history samples; label metadata only",
            ),
            "meta__seed": dict(shape=["W"], dtype="int64", units="integer seed",
                               source="episode JSON"),
            "meta__episode_id": dict(shape=["W"], dtype="unicode", units="string",
                                     source="resolved raw trace path"),
            "meta__source_condition": dict(
                shape=["W"], dtype="unicode", units="D, D+S, or unknown",
                source="raw/<condition>/<collection_split>/<strategy>/ path tags"),
            "meta__source_strategy": dict(
                shape=["W"], dtype="unicode", units="allocator profile or unknown",
                source="raw/<condition>/<collection_split>/<strategy>/ path tags"),
            "meta__source_collection_split": dict(
                shape=["W"], dtype="unicode",
                units="train_candidates, test, or unknown",
                source="raw/<condition>/<collection_split>/<strategy>/ path tags"),
            "meta__start_delay_s": dict(
                shape=["W"], dtype="float32", units="s, or -1 when unknown",
                source="episode JSON allocator_stats; D is zero"),
            "meta__start_delay_valid": dict(
                shape=["W"], dtype="bool", units="boolean",
                source="true for D zero-delay or validated recorded delay"),
            "meta__observer_index": dict(shape=["W"], dtype="int16", units="zero-based UAV index",
                                         source="window construction"),
            "meta__anchor_time_s": dict(shape=["W"], dtype="float64", units="s",
                                        source="recorded t"),
            "meta__anchor_frame_index": dict(shape=["W"], dtype="int64", units="frame index",
                                             source="recorded t"),
            "meta__history_times_s": dict(shape=["W", "H"], dtype="float64", units="s",
                                          source="requested past timestamps"),
            "meta__history_frame_indices": dict(shape=["W", "H"], dtype="int64",
                                                units="frame index",
                                                source="first frame at/after history timestamp"),
            "meta__history_left_frame_indices": dict(shape=["W", "H"], dtype="int64",
                                                     units="frame index",
                                                     source="left bracket used for history interpolation"),
            "meta__history_right_frame_indices": dict(shape=["W", "H"], dtype="int64",
                                                      units="frame index",
                                                      source="right bracket used for history interpolation"),
            "meta__future_times_s": dict(shape=["W", "F"], dtype="float64", units="s",
                                         source="anchor + future offsets"),
            "meta__future_left_frame_indices": dict(shape=["W", "F"], dtype="int64",
                                                    units="frame index",
                                                    source="left bracket used for future truth"),
            "meta__future_right_frame_indices": dict(shape=["W", "F"], dtype="int64",
                                                     units="frame index",
                                                     source="right bracket used for future truth"),
            "meta__station_count": dict(shape=["W"], dtype="int64", units="count",
                                        source="episode station metadata"),
        },
        sentinels=dict(internal_station={"-1": "no station decision",
                                         "-2": "no new decision/not called"},
                       outer_station={"-1": "allocator returned None",
                                      "-2": "allocator not called"},
                       station_class_range="[0,K-1] only when corresponding validity mask is true"),
        enums=dict(object_type=OBJECT_TYPE_NAMES,
                   assignment_suppression_reason=ASSIGNMENT_REASON_NAMES,
                   internal_intent_state=INTENT_STATE_CODES),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        help="raw trace directory or one seed*.npz; may be repeated")
    parser.add_argument("--output", required=True,
                        help="new output directory; an existing directory is never overwritten")
    parser.add_argument("--split-config", default=str(DEFAULT_SPLIT_CONFIG))
    parser.add_argument("--env", choices=("open", "warehouse", "all"), default="all",
                        help="filter raw traces by scenario layout")
    args = parser.parse_args(argv)
    report = build_dataset(args.input, args.output, args.split_config, env=args.env)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
