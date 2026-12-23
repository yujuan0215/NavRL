"""Offline Task 4 dataset builder with schedule prior and visible/invisible peer labels.

Never imports Isaac Sim. Reuses Task 3 raw trace loading and seed-level splitting
without modifying ``gru_dataset.py`` or raw traces.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .perturb import seed_durations
from .rules import (
    NominalAStarRouter,
    grid_distance,
    team_schedule,
    team_schedule_occupancy,
)
from .gru_dataset import (
    DEFAULT_SPLIT_CONFIG,
    _anchor_rows,
    _episode_files,
    _interpolate,
    _load_episode,
    _normalization_stats,
    _read_json,
    _source_episode_counts,
    _split_for,
    _stack_rows,
    _write_split,
)
from .gru_schema import NO_DECISION, NO_STATION, ObjectType
from .tracking import LocalTracker

TASK4_SCHEMA_VERSION = "task4-belief-model-v1"
SCHEDULE_PRIOR_DIM = 8
TASK4_STRATEGIES = (
    "coordination_open_multi_greedy",
    "coordination_open_multi_occupancy",
    "coordination_open_multi_occupancy_local",
    "coordination_warehouse_multi",
    "coordination_warehouse_multi_occupancy",
    "coordination_warehouse_multi_occupancy_local",
)

def _warehouse_nominal_map():
    from pathlib import Path
    from omegaconf import OmegaConf
    from benchmark.layout import shelves_for
    from benchmark.planner import NominalMap

    reference_path = (
        Path(__file__).resolve().parent.parent
        / 'benchmark/config/scenario/reference.yaml'
    )

    ref = OmegaConf.load(reference_path)

    return NominalMap(
        shelves_for(ref),
        tuple(ref.bounds)
    )

# def _warehouse_nominal_map():
#     from omegaconf import OmegaConf
#     from benchmark.layout import shelves_for
#     from benchmark.planner import NominalMap
#     from benchmark.scenario import REFERENCE_PATH

#     ref = OmegaConf.load(REFERENCE_PATH)
#     return NominalMap(shelves_for(ref), tuple(ref.bounds))


def _public_schedule_for_episode(metadata, n_uavs, stations_xy, seed):
    """Compute the zero-communication t=0 team schedule from public metadata only."""
    method_cfg = metadata.get("method_config") or {}
    coord_cfg = method_cfg.get("coordination") or {}
    scenario_cfg = metadata.get("scenario_config") or {}
    durations = (
        metadata.get("station_service_durations_s")
        or scenario_cfg.get("station_service_durations_s")
    )
    if durations is None or len(durations) != len(stations_xy):
        durations = seed_durations(seed, count=len(stations_xy))
    durations = [float(d) for d in durations]

    bases = metadata.get("bases")
    if bases is None or len(bases) != n_uavs:
        from placements import BASE_POSITIONS
        bases = [tuple(b[:2]) for b in BASE_POSITIONS[:n_uavs]]
    else:
        bases = [tuple(map(float, b[:2])) for b in bases]

    stations_2d = [tuple(map(float, s[:2])) for s in stations_xy]
    speed = float(coord_cfg.get("plan_speed_mps") or coord_cfg.get("cost_speed_mps") or 0.6)
    opening = coord_cfg.get("opening", "partition")
    occupancy_mode = coord_cfg.get("occupancy_mode", "off")
    is_warehouse = (
        scenario_cfg.get("layout") == "warehouse"
        or coord_cfg.get("distance") == "nominal_astar"
        or "warehouse" in str(metadata.get("_source_strategy", ""))
    )
    router = NominalAStarRouter(_warehouse_nominal_map()) if is_warehouse else None
    dist_fn = router.distance if router is not None else grid_distance
    path_fn = router.polyline if router is not None else None

    if opening == "none":
        routes, arrive, finish = team_schedule(
            bases, stations_2d, durations, dist_fn, speed
        )
    elif occupancy_mode == "plan":
        routes, arrive, finish, _ = team_schedule_occupancy(
            bases,
            stations_2d,
            durations,
            dist_fn,
            speed,
            float(coord_cfg.get("clearance_m", 0.8)),
            float(coord_cfg.get("pre_arrival_s", 1.0)),
            float(coord_cfg.get("linger_s", 2.0)),
            float(coord_cfg.get("occupancy_penalty_s", 10.0)),
            local_improvement=coord_cfg.get("local_improvement", "off"),
            local_improvement_lambda_s=float(
                coord_cfg.get("local_improvement_lambda_s", 10.0)
            ),
            local_improvement_max_iterations=int(
                coord_cfg.get("local_improvement_max_iterations", 20)
            ),
            path_fn=path_fn,
        )
    else:
        routes, arrive, finish = team_schedule(
            bases, stations_2d, durations, dist_fn, speed
        )
    return bases, routes, arrive, finish, speed, router


def _schedule_prior_at_time(
    uav_index,
    anchor_time,
    bases,
    stations_xyz,
    routes,
    arrive,
    finish,
    speed,
):
    """Return 8D public prior state for one UAV at ``anchor_time``."""
    route = routes[uav_index]
    pos_prev = np.asarray([bases[uav_index][0], bases[uav_index][1], 1.2], dtype=np.float32)
    t_prev = 0.0
    for station_idx in route:
        pos_next = np.asarray(stations_xyz[station_idx], dtype=np.float32)
        t_arr = float(arrive[station_idx])
        t_fin = float(finish[station_idx])
        if anchor_time <= t_arr:
            travel = max(1e-6, t_arr - t_prev)
            alpha = float(np.clip((anchor_time - t_prev) / travel, 0.0, 1.0))
            expected_pos = pos_prev + alpha * (pos_next - pos_prev)
            direction = pos_next[:2] - pos_prev[:2]
            norm = float(np.linalg.norm(direction))
            vel_xy = (direction / norm * speed) if norm > 1e-6 else np.zeros(2, dtype=np.float32)
            return np.array(
                [
                    expected_pos[0],
                    expected_pos[1],
                    expected_pos[2],
                    vel_xy[0],
                    vel_xy[1],
                    float(station_idx) / max(1, len(stations_xyz) - 1),
                    max(0.0, t_arr - anchor_time),
                    max(0.0, t_fin - t_arr),
                ],
                dtype=np.float32,
            )
        if anchor_time <= t_fin:
            return np.array(
                [
                    pos_next[0],
                    pos_next[1],
                    pos_next[2],
                    0.0,
                    0.0,
                    float(station_idx) / max(1, len(stations_xyz) - 1),
                    0.0,
                    max(0.0, t_fin - anchor_time),
                ],
                dtype=np.float32,
            )
        pos_prev = pos_next
        t_prev = t_fin

    last_pos = (
        np.asarray(stations_xyz[route[-1]], dtype=np.float32)
        if route
        else pos_prev
    )
    return np.array(
        [last_pos[0], last_pos[1], last_pos[2], 0.0, 0.0, -1.0, 0.0, 0.0],
        dtype=np.float32,
    )


def _replay_task4_trackers(arrays, metadata, dt):
    """Replay LocalTracker keeping both visible and temporarily occluded tracks."""
    times = arrays["t"].astype(np.float64)
    n_frames, n_uavs = arrays["ego"].shape[:2]
    coord_cfg = (metadata.get("method_config") or {}).get("coordination") or {}
    has_object_type = "object_type" in arrays and "sensor_origin_world" in arrays
    snapshots = [[None] * n_uavs for _ in range(n_frames)]
    for observer in range(n_uavs):
        tracker = LocalTracker(
            float(coord_cfg.get("track_max_age_s", 3.0)),
            float(coord_cfg.get("association_gate_m", 0.8)),
            float(coord_cfg.get("gate_growth_mps", 0.5)),
            int(coord_cfg.get("history_len", 12)),
        )
        next_sample = 0.0
        for frame in range(n_frames):
            t = float(times[frame])
            object_type = arrays["object_type"][frame, observer] if has_object_type else None
            sensor_origin = (
                arrays["sensor_origin_world"][frame, observer] if has_object_type else None
            )
            tracker.update(
                t,
                arrays["ego"][frame, observer],
                arrays["dynamic"][frame, observer],
                arrays["valid"][frame, observer],
                object_type=object_type,
                sensor_origin=sensor_origin,
            )
            if t + 1e-9 < next_sample:
                continue
            while next_sample <= t + 1e-9:
                next_sample += dt
            tracker.sample(t)
            active = {
                identity: [
                    (float(st), pos.copy(), vel.copy())
                    for st, pos, vel in track.input_history
                ]
                for identity, track in tracker.tracks.items()
                if track.input_history and (t - track.last_seen <= tracker.max_age + 1e-9)
            }
            snapshots[frame][observer] = (
                set(tracker.visible),
                dict(tracker.visible_slots),
                active,
            )
    return snapshots


def _empty_task4_windows():
    return {
        "input__ego_state_raw": [],
        "input__ego_history_valid_mask": [],
        "input__peer_observation_raw": [],
        "input__peer_visible_mask": [],
        "input__peer_history_valid_mask": [],
        "input__station_positions_raw": [],
        "input__station_completed": [],
        "input__station_completed_valid_mask": [],
        "input__schedule_prior_raw": [],
        "input__layout_id": [],
        "label__future_peer_position": [],
        "label__future_peer_velocity": [],
        "label__internal_intent_station": [],
        "label__outer_assignment_station": [],
        "label__intent_class": [],
        "mask__visible_peer_label_valid": [],
        "mask__invisible_peer_label_valid": [],
        "mask__intent_class_valid": [],
        "meta__seed": [],
        "meta__episode_id": [],
        "meta__source_condition": [],
        "meta__source_strategy": [],
        "meta__observer_index": [],
        "meta__anchor_time_s": [],
        "meta__station_count": [],
    }


def _intent_class_from_row(internal_station, reason_code, k):
    """Map raw internal intent & suppression reason to [0..K-1, K=idle, K+1=returning]."""
    if 0 <= int(internal_station) < k:
        return int(internal_station), True
    # AssignmentReason.RETURNING == 2, RUNNER_RETURN_TO_BASE == 6
    if int(reason_code) in (2, 6):
        return k + 1, True
    # NO_TARGET == 3, TARGET_ALREADY_COMPLETED == 4, DELAYED_START == 1
    if int(reason_code) in (1, 3, 4):
        return k, True
    return k, False


def _episode_task4_windows(arrays, metadata, config):
    times = arrays["t"].astype(np.float64)
    dt = float(config["dt_s"])
    history_tolerance = float(config["peer_history_alignment_tolerance_s"])
    h, f = int(config["history_length"]), int(config["prediction_horizon"])
    n, k = arrays["ego"].shape[1], metadata["_station_count"]
    p = max(0, n - 1)
    rows = _empty_task4_windows()
    reasons = {}

    stations = np.asarray(metadata.get("stations", []), dtype=np.float32)
    if stations.shape != (k, 3):
        raise ValueError("episode metadata stations must have shape (K,3)")
    anchor_indices = _anchor_rows(times, dt, h, f)
    if not anchor_indices:
        return rows, {"insufficient_episode_duration": 1}

    seed = metadata["_seed"]
    episode_id = metadata["_episode_id"]
    bases, routes, arrive, finish, speed, router = _public_schedule_for_episode(
        metadata, n, stations, seed
    )
    layout_id = 1 if router is not None else 0
    snapshots = _replay_task4_trackers(arrays, metadata, dt)

    for observer in range(n):
        other_uavs = [u for u in range(n) if u != observer]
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
                reasons["incomplete_temporal_window"] = (
                    reasons.get("incomplete_temporal_window", 0) + 1
                )
                continue
            if not np.isfinite(ego_history).all():
                reasons["nonfinite_ego_input"] = reasons.get("nonfinite_ego_input", 0) + 1
                continue

            peer_features = np.zeros((p, h, 6), dtype=np.float32)
            visible_mask = np.zeros(p, dtype=bool)
            history_mask = np.zeros((p, h), dtype=bool)
            snapshot = snapshots[anchor][observer]
            if snapshot is not None:
                visible_ids, _, active_tracks = snapshot
                # Order by recency of observation so active visible/occluded tracks fit capacity p.
                ordered_ids = sorted(
                    active_tracks.keys(),
                    key=lambda tid: (tid not in visible_ids, -active_tracks[tid][-1][0], tid),
                )[:p]
                for slot_idx, local_id in enumerate(ordered_ids):
                    visible_mask[slot_idx] = local_id in visible_ids
                    hist = [s for s in active_tracks[local_id] if s[0] <= anchor_time + 1e-8]
                    if not hist:
                        continue
                    hist_t = np.asarray([s[0] for s in hist], dtype=np.float64)
                    for hi, req_t in enumerate(history_times):
                        nearest = int(np.argmin(np.abs(hist_t - req_t)))
                        if abs(hist_t[nearest] - req_t) <= history_tolerance:
                            _, pos, vel = hist[nearest]
                            peer_features[slot_idx, hi, :3] = pos
                            peer_features[slot_idx, hi, 3:] = vel
                            history_mask[slot_idx, hi] = True

            schedule_prior = np.stack(
                [
                    _schedule_prior_at_time(
                        u, anchor_time, bases, stations, routes, arrive, finish, speed
                    )
                    for u in other_uavs
                ],
                axis=0,
            )

            visible_uavs_now = set()
            for slot_val in arrays["slot_uav"][anchor, observer]:
                u_id = int(slot_val)
                if 0 <= u_id < n and u_id != observer:
                    visible_uavs_now.add(u_id)

            future_pos = np.full((p, f, 3), np.nan, dtype=np.float32)
            future_vel = np.full((p, f, 3), np.nan, dtype=np.float32)
            vis_valid = np.zeros((p, f), dtype=bool)
            inv_valid = np.zeros((p, f), dtype=bool)
            internal_st = np.full(p, NO_DECISION, dtype=np.int16)
            outer_st = np.full(p, NO_DECISION, dtype=np.int16)
            intent_cls = np.full(p, k, dtype=np.int64)
            intent_cls_valid = np.zeros(p, dtype=bool)

            for role_idx, u in enumerate(other_uavs):
                pf = future_truth[:, u]
                finite = (
                    np.isfinite(pf[:, :3]).all(axis=1)
                    & np.isfinite(pf[:, 7:10]).all(axis=1)
                )
                future_pos[role_idx] = pf[:, :3].astype(np.float32)
                future_vel[role_idx] = pf[:, 7:10].astype(np.float32)
                if u in visible_uavs_now:
                    vis_valid[role_idx] = finite
                else:
                    inv_valid[role_idx] = finite
                raw_int = int(arrays["internal_intent_station"][anchor, u])
                raw_out = int(arrays["outer_assignment_station"][anchor, u])
                raw_reason = int(arrays["assignment_suppression_reason"][anchor, u])
                internal_st[role_idx] = raw_int
                outer_st[role_idx] = raw_out
                cls_id, cls_ok = _intent_class_from_row(raw_int, raw_reason, k)
                intent_cls[role_idx] = cls_id
                intent_cls_valid[role_idx] = cls_ok and bool(
                    metadata.get("_internal_intent_available", True)
                )

            rows["input__ego_state_raw"].append(ego_history.astype(np.float32))
            rows["input__ego_history_valid_mask"].append(np.ones(h, dtype=bool))
            rows["input__peer_observation_raw"].append(peer_features)
            rows["input__peer_visible_mask"].append(visible_mask)
            rows["input__peer_history_valid_mask"].append(history_mask)
            rows["input__station_positions_raw"].append(stations.copy())
            rows["input__station_completed"].append(arrays["station_completed"][anchor].astype(bool))
            rows["input__station_completed_valid_mask"].append(
                np.full(k, metadata["_station_completed_available"], dtype=bool)
            )
            rows["input__schedule_prior_raw"].append(schedule_prior)
            rows["input__layout_id"].append(np.int64(layout_id))
            rows["label__future_peer_position"].append(future_pos)
            rows["label__future_peer_velocity"].append(future_vel)
            rows["label__internal_intent_station"].append(internal_st)
            rows["label__outer_assignment_station"].append(outer_st)
            rows["label__intent_class"].append(intent_cls)
            rows["mask__visible_peer_label_valid"].append(vis_valid)
            rows["mask__invisible_peer_label_valid"].append(inv_valid)
            rows["mask__intent_class_valid"].append(intent_cls_valid)
            rows["meta__seed"].append(seed)
            rows["meta__episode_id"].append(episode_id)
            rows["meta__source_condition"].append(metadata["_source_condition"])
            rows["meta__source_strategy"].append(metadata["_source_strategy"])
            rows["meta__observer_index"].append(observer)
            rows["meta__anchor_time_s"].append(anchor_time)
            rows["meta__station_count"].append(k)
    return rows, reasons


def _add_task4_normalized_inputs(split, stats):
    for field, norm in stats.items():
        key = field + "_raw"
        if key not in split or not norm.get("mean") or not norm.get("scale"):
            continue
        values = split[key].astype(np.float32)
        mean = np.asarray(norm["mean"], dtype=np.float32)
        scale = np.asarray(norm["scale"], dtype=np.float32)
        split[field] = (values - mean) / scale


def _task4_normalization_stats(train):
    stats = _normalization_stats(train)
    field = "input__schedule_prior_raw"
    if field in train and len(train[field]):
        values = train[field].astype(np.float64).reshape(-1, SCHEDULE_PRIOR_DIM)
        finite = values[np.isfinite(values).all(axis=1)]
        if len(finite):
            mean = finite.mean(axis=0)
            scale = finite.std(axis=0)
            scale[scale < 1e-8] = 1.0
        else:
            mean = np.zeros(SCHEDULE_PRIOR_DIM, dtype=np.float64)
            scale = np.ones(SCHEDULE_PRIOR_DIM, dtype=np.float64)
        stats["input__schedule_prior"] = dict(
            mean=mean.tolist(),
            scale=scale.tolist(),
            source_split="train",
            count=int(len(finite)),
        )
    return stats


def build_task4_dataset(inputs, output, split_config=DEFAULT_SPLIT_CONFIG, env="all"):
    if env not in ("open", "warehouse", "all"):
        raise ValueError("env must be one of 'open', 'warehouse', 'all'")
    config = _read_json(Path(split_config))
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output}")
    split_rows = {"train": {}, "validation": {}, "test": {}}
    split_seeds = {name: set() for name in split_rows}
    split_episodes = {name: set() for name in split_rows}
    dropped = {}
    eligible_episode_count = 0
    episode_files = _episode_files(inputs)

    for path in episode_files:
        try:
            arrays, metadata = _load_episode(path)
            scenario_cfg = metadata.get("scenario_config") or {}
            coord_cfg = (metadata.get("method_config") or {}).get("coordination") or {}
            ep_layout = (
                "warehouse"
                if (
                    scenario_cfg.get("layout") == "warehouse"
                    or coord_cfg.get("distance") == "nominal_astar"
                    or "warehouse" in str(metadata.get("_source_strategy", ""))
                )
                else "open"
            )
            if env != "all" and ep_layout != env:
                dropped[f"filtered_env_{ep_layout}"] = dropped.get(f"filtered_env_{ep_layout}", 0) + 1
                continue
            seed = metadata["_seed"]
            split = _split_for(seed, config)
            if split is None:
                continue
            windows, reasons = _episode_task4_windows(arrays, metadata, config)
            packed = _stack_rows(windows)
            for name, count in reasons.items():
                dropped[name] = dropped.get(name, 0) + int(count)
            if not packed:
                continue
            target = split_rows[split]
            for key, value in packed.items():
                target.setdefault(key, []).append(value)
            split_seeds[split].add(seed)
            split_episodes[split].add(metadata["_episode_id"])
            eligible_episode_count += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = f"invalid_episode:{type(exc).__name__}:{exc}"
            dropped[reason] = dropped.get(reason, 0) + 1

    merged = {
        split: {key: np.concatenate(chunks, axis=0) for key, chunks in groups.items()}
        for split, groups in split_rows.items()
        if groups
    }
    if not merged.get("train", {}).get("meta__seed", np.empty(0)).size:
        raise ValueError("no training windows were built for Task 4 dataset")
    stats = _task4_normalization_stats(merged["train"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "split_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    for split, arrays in merged.items():
        _add_task4_normalized_inputs(arrays, stats)
        _write_split(output, split, arrays)
    norm_doc = dict(
        schema_version=TASK4_SCHEMA_VERSION,
        statistics=stats,
        statistics_source_split="train",
        applied_to_all_splits=True,
        raw_feature_units_preserved=True,
    )
    (output / "normalization.json").write_text(
        json.dumps(norm_doc, indent=2) + "\n", encoding="utf-8"
    )
    manifest = dict(
        schema_version=TASK4_SCHEMA_VERSION,
        split_seeds={k: sorted(v) for k, v in split_seeds.items()},
        split_episode_ids={k: sorted(v) for k, v in split_episodes.items()},
        window_counts={
            k: int(len(data["meta__seed"])) for k, data in merged.items()
        },
        source_episode_count=eligible_episode_count,
        source_episode_counts={
            split: _source_episode_counts(data) for split, data in merged.items()
        },
        dropped_or_warning_counts=dropped,
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split-config", default=str(DEFAULT_SPLIT_CONFIG))
    parser.add_argument("--env", choices=("open", "warehouse", "all"), default="all",
                        help="include open, warehouse, or both environments")
    args = parser.parse_args(argv)
    report = build_task4_dataset(args.input, args.output, args.split_config, env=args.env)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
