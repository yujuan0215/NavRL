"""Per-tick truth / observation recorder for the shared mission runner.

Research-side only. ``install()`` wraps three functions of the shared
``mission_runner`` module at runtime (no file is edited):

* ``_episode``  start a recording with the initial observation; save it after.
* ``_factory``  wrap allocator instances to record each returned station ID.
* ``_step``     before each physics step, record the observation the policies
                just received, the simulator truth it was computed from, the
                commanded velocities and the selections.

The simulation loop itself is the shared one, unchanged. Saved per episode:
``traces/seed<seed>.npz`` plus ``traces/seed<seed>.json`` (outcome, allocator
statistics, and first post-step station completion timestamps).

Truth fields and ``slot_uav`` (the controlled UAV behind each valid slot,
matched from truth) are labels for evaluation, visualization and supervised
prediction. They never reach an actor.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .observation import install_shared_env_annotations, observation_annotations
from .gru_schema import (
    ASSIGNMENT_REASON_NAMES, INTENT_STATE_CODES, AssignmentReason, ObjectType,
    SCHEMA_VERSION,
)

SHARED_SOURCES = ('mission_runner.py', 'shared_env.py', 'sensor.py', 'mission.py', 'navigation.py', 'planner.py')
OWN_SOURCES = (
    'allocator.py', 'rules.py', 'tracking.py', 'checkpoint.py', 'legacy_world_model.py',
    'trace.py', 'observation.py', 'gru_schema.py', 'gru_dataset.py',
)


def _np(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _hashes(folder, names):
    return {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names if (folder / n).is_file()}


class RecordingAllocator:
    def __init__(self, inner, recorder):
        self.inner, self.recorder = inner, recorder

    def reset(self, **kw):
        return self.inner.reset(**kw)

    def __call__(self, view, observation):
        observer = int(view.uav_id) - 1
        object_type, sensor_origin, annotation_available = observation_annotations(
            self.recorder.env, observer, len(_np(observation['dynamic_valid']))
        )
        station_completed = np.asarray([s.completed for s in view.stations], dtype=bool)
        enriched = dict(observation)
        enriched['object_valid_mask'] = _np(observation['dynamic_valid']).astype(bool)
        enriched['station_completed'] = station_completed
        enriched.update(object_type=object_type, sensor_origin_world=sensor_origin)
        selection = self.inner(view, enriched)
        self.recorder.allocator_call(
            view.uav_id, selection, getattr(self.inner, 'last_tick_record', None),
            object_type, annotation_available, station_completed,
        )
        return selection

    def __getattr__(self, name):
        return getattr(self.inner, name)


class Recorder:
    def __init__(self, directory, match_tolerance_m=0.05):
        # Created at the first save: run.py requires a fresh --output-dir.
        self.directory = Path(directory)
        self.tolerance = float(match_tolerance_m)
        self.rows = None

    # ------------------------------------------------------------- episode
    def start(self, env, episode, td, allocator_spec):
        n = len(env.scenario.bases)
        self.env, self.seed, self.n = env, int(episode['seed']), n
        self.allocator_spec = allocator_spec
        self.station_ids = None
        self.rows = []
        self.station_completion_timestamps_s = {}
        self.td = td
        self.pending = [-2] * n          # -2: allocator not called this tick
        k = len(self._stations())
        self.pending_intent = np.full(n, -2, dtype=np.int16)
        self.pending_intent_valid = np.zeros(n, dtype=bool)
        self.pending_decision = np.zeros(n, dtype=bool)
        self.pending_intent_state = np.zeros(n, dtype=np.int8)
        self.pending_reason = np.full(n, int(AssignmentReason.NOT_CALLED), dtype=np.uint8)
        self.pending_history_valid = np.zeros((n, 5), dtype=bool)
        self.pending_object_type = np.zeros((n, 5), dtype=np.int8)
        self.pending_annotation_available = np.zeros(n, dtype=bool)
        self.station_count = k
        self.pending_station_completed = np.zeros((n, k), dtype=bool)
        self.pending_station_completed_available = np.zeros(n, dtype=bool)
        self.allocators = []
        for station in self._stations():
            if station.completed:
                self.station_completion_timestamps_s[station.station_id] = 0.0

    def selection(self, uav_id, selection):
        if self.station_ids is None:
            self.station_ids = [s.station_id for s in self._stations()]
        if selection is None or isinstance(selection, dict):
            self.pending[uav_id - 1] = -1
        else:
            self.pending[uav_id - 1] = self.station_ids.index(selection)

    def allocator_call(
        self, uav_id, selection, tick, object_type, annotation_available,
        station_completed,
    ):
        i = int(uav_id) - 1
        self.selection(uav_id, selection)
        self.pending_object_type[i] = object_type
        self.pending_annotation_available[i] = annotation_available
        self.pending_station_completed[i] = station_completed
        self.pending_station_completed_available[i] = True
        if tick is None:
            self.pending_reason[i] = int(AssignmentReason.UNKNOWN)
            return
        self.pending_intent[i] = int(tick.get('internal_intent_station', -2))
        self.pending_intent_valid[i] = bool(tick.get('internal_intent_valid', False))
        self.pending_decision[i] = bool(tick.get('decision_made', False))
        self.pending_intent_state[i] = INTENT_STATE_CODES.get(
            tick.get('internal_intent_state', 'not_decided'), 0
        )
        self.pending_reason[i] = int(tick.get('reason', AssignmentReason.UNKNOWN))
        tracker = getattr(self.allocators[i].inner, 'tracker', None) if i < len(self.allocators) else None
        if tracker is not None:
            visible_slots = tick.get('track_visible_slots', {})
            history_lengths = tick.get('track_history_lengths', {})
            for slot, identity in visible_slots.items():
                self.pending_history_valid[i, int(slot)] = (
                    int(history_lengths.get(identity, history_lengths.get(str(identity), 0))) >= 8
                )

    def _stations(self):
        from mission import stations_for
        env = self.env
        return env.mission.stations if env.mission else stations_for(env.scenario)

    def _truth(self):
        state = getattr(self.env, 'root_state', None)
        if state is None:
            pose = _np(self.env.previous_pose).reshape(self.n, 3)
            return np.concatenate([pose, np.tile([1., 0, 0, 0], (self.n, 1)), np.zeros((self.n, 6))], 1)
        return _np(state)[0, :, :13]

    def before_step(self, velocities, target_yaw=None):
        if self.rows is None or 'agents' not in self.td.keys():
            return
        obs = self.td['agents', 'observation']
        ego = _np(obs['ego'])[0]
        rows, valid = _np(obs['dynamic'])[0], _np(obs['dynamic_valid'])[0].astype(bool)
        truth = self._truth()
        completed_rows = self.pending_station_completed[
            self.pending_station_completed_available
        ]
        if len(completed_rows):
            if not np.all(completed_rows == completed_rows[0]):
                raise RuntimeError("MissionView station completion differs across UAVs in one tick")
            station_completed = completed_rows[0].copy()
        else:
            station_completed = np.asarray(
                [s.completed for s in self._stations()], dtype=bool
            )
        object_type = np.zeros(valid.shape, dtype=np.int8)
        sensor_origin = np.full((self.n, 3), np.nan, dtype=np.float32)
        annotation_available = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            slot_type, origin, available = observation_annotations(self.env, i, valid.shape[1])
            object_type[i] = slot_type
            sensor_origin[i] = origin
            annotation_available[i] = available
        slot_uav = np.full(valid.shape, -1, np.int8)
        slot_err = np.full(valid.shape, np.nan, np.float32)
        for i in range(self.n):
            if not annotation_available[i]:
                continue
            for j in np.flatnonzero(valid[i]):
                world = sensor_origin[i] + rows[i, j, :3]
                gaps = np.linalg.norm(truth[:, :3] - world, axis=1)
                gaps[i] = np.inf
                k = int(np.argmin(gaps))
                slot_err[i, j] = gaps[k]
                if gaps[k] <= self.tolerance:
                    slot_uav[i, j] = k
        self.rows.append(dict(
            ego=ego.astype(np.float32), truth=truth.astype(np.float32),
            dynamic=rows.astype(np.float32), valid=valid, slot_uav=slot_uav, slot_err=slot_err,
            object_valid_mask=valid.copy(), object_type=object_type,
            object_type_available=annotation_available,
            peer_visible_mask=valid & (object_type == int(ObjectType.PEER_UAV)),
            peer_history_valid_mask=self.pending_history_valid.copy(),
            peer_prediction_mask=(valid & (object_type == int(ObjectType.PEER_UAV))
                                  & self.pending_history_valid),
            sensor_origin_world=sensor_origin,
            command=_np(velocities).reshape(self.n, 3).astype(np.float32),
            target_yaw_rad=(np.full(self.n, np.nan, dtype=np.float32) if target_yaw is None
                            else _np(target_yaw).reshape(self.n).astype(np.float32)),
            selection=np.asarray(self.pending, np.int8),
            outer_assignment_station=np.asarray(self.pending, np.int16),
            outer_assignment_valid=np.asarray(self.pending) >= 0,
            internal_intent_station=self.pending_intent.copy(),
            internal_intent_valid=self.pending_intent_valid.copy(),
            internal_decision_made=self.pending_decision.copy(),
            internal_intent_state=self.pending_intent_state.copy(),
            assignment_suppression_reason=self.pending_reason.copy(),
            station_completed=station_completed,
            completed=np.asarray([s.completed for s in self._stations()], bool)))
        self.pending = [-2] * self.n
        self.pending_intent.fill(-2)
        self.pending_intent_valid.fill(False)
        self.pending_decision.fill(False)
        self.pending_intent_state.fill(0)
        self.pending_reason.fill(int(AssignmentReason.NOT_CALLED))
        self.pending_history_valid.fill(False)
        self.pending_object_type.fill(0)
        self.pending_annotation_available.fill(False)
        self.pending_station_completed.fill(False)
        self.pending_station_completed_available.fill(False)
        if self.env.mission is not None and self.env.scenario.return_to_base:
            if all(s.completed for s in self._stations()):
                self.rows[-1]['assignment_suppression_reason'][self.rows[-1]['selection'] == -2] = int(
                    AssignmentReason.RUNNER_RETURN_TO_BASE
                )

    def after_step(self, td):
        self.td = td
        if self.rows is None or self.env.mission is None:
            return
        elapsed_s = len(self.rows) * float(self.env.dt)
        for station in self.env.mission.stations:
            if station.completed:
                self.station_completion_timestamps_s.setdefault(station.station_id, elapsed_s)

    def finish(self, outcome, config):
        if self.rows is None:
            return
        dt = float(self.env.dt)
        self.directory.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]} if self.rows else {}
        arrays['t'] = np.arange(len(self.rows)) * dt
        arrays['frame_index'] = np.arange(len(self.rows), dtype=np.int64)
        stats = [a.stats() for a in self.allocators if hasattr(a, 'stats')]
        if self.allocator_spec == 'coordination.perturb:create':
            from .perturb import start_delays

            perturbation = config.get('perturbation') or {}
            maximum = float(perturbation.get('start_delay_max_s', 8.0))
            which = perturbation.get('start_delay_uavs', 'all')
            if not np.isfinite(maximum) or not 0 <= maximum <= 8.0:
                raise RuntimeError('recorded start_delay_max_s must be within 0..8 seconds')
            expected = start_delays(self.seed, self.n, maximum, which)
            if expected != start_delays(self.seed, self.n, maximum, which):
                raise RuntimeError(f'start delays are not reproducible for seed {self.seed}')
            if len(stats) != self.n:
                raise RuntimeError(
                    f'expected {self.n} allocator stats rows for seed {self.seed}, got {len(stats)}'
                )
            delays_by_uav = {}
            for row in stats:
                if not isinstance(row, dict):
                    raise RuntimeError(f'missing allocator stats for seed {self.seed}')
                uav_id, delay = row.get('uav_id'), row.get('start_delay_s')
                if type(uav_id) is not int or not 1 <= uav_id <= self.n or uav_id in delays_by_uav:
                    raise RuntimeError(f'invalid or duplicate UAV ID in delay metadata for seed {self.seed}')
                if (isinstance(delay, bool) or not isinstance(delay, (int, float))
                        or not np.isfinite(delay) or not 0 <= delay <= maximum):
                    raise RuntimeError(f'invalid start_delay_s for UAV {uav_id}, seed {self.seed}')
                delays_by_uav[uav_id] = float(delay)
            if set(delays_by_uav) != set(range(1, self.n + 1)):
                raise RuntimeError(f'incomplete UAV delay metadata for seed {self.seed}')
            if any(delays_by_uav[uav_id] != expected[uav_id - 1]
                   for uav_id in range(1, self.n + 1)):
                raise RuntimeError(f'recorded delays do not match seed {self.seed}')
        np.savez_compressed(self.directory / f'seed{self.seed}.npz', **arrays)
        root = Path(__file__).resolve().parents[1]
        meta = dict(seed=self.seed, dt_s=dt, ticks=len(self.rows), uavs=self.n,
                    station_ids=self.station_ids or [s.station_id for s in self._stations()],
                    stations=[list(s.position) for s in self._stations()],
                    station_completion_timestamps_s=self.station_completion_timestamps_s,
                    bases=[list(b) for b in self.env.scenario.bases],
                    station_service_durations_s=[
                        s.service_duration for s in self._stations()
                    ],
                    allocator=self.allocator_spec, outcome=outcome, allocator_stats=stats,
                    task3_schema_version=SCHEMA_VERSION,
                    object_type_codes={str(k): v for k, v in {
                        int(ObjectType.INVALID_OR_UNKNOWN): 'invalid_or_unknown',
                        int(ObjectType.PEER_UAV): 'peer_uav',
                        int(ObjectType.SCRIPTED_OBSTACLE): 'scripted_obstacle',
                    }.items()},
                    assignment_reason_codes={str(k): v for k, v in ASSIGNMENT_REASON_NAMES.items()},
                    intent_state_codes={str(v): k for k, v in INTENT_STATE_CODES.items()},
                    sensor_origin_available=bool(arrays.get('object_type_available', np.zeros(0)).any()),
                    peer_identity_alignment='slot_uav is label-only; no truth identity in model inputs',
                    slot_match_tolerance_m=self.tolerance,
                    unmatched_valid_slots=int(((arrays.get('slot_uav', np.zeros(0)) < 0)
                                               & arrays.get('valid', np.zeros(0, bool))).sum()),
                    fields=dict(ego='policy packet ego (13)', truth='simulator root state (13), label only',
                                dynamic='policy packet rows (5,10)', valid='slot validity',
                                object_valid_mask='valid dynamic-object slot',
                                object_type='0 unknown/invalid, 1 peer UAV, 2 scripted obstacle',
                                peer_visible_mask='currently visible peer by anonymous sensor slot',
                                peer_history_valid_mask='visible peer slot has at least 8 tracker samples',
                                peer_prediction_mask='peer visible and at least 8 history samples',
                                sensor_origin_world='LiDAR origin world XYZ, from RayCaster data.pos_w',
                                slot_uav='0-based controlled UAV behind each valid slot, label only; -1 none',
                                command='commanded world velocity after shared clamp',
                                target_yaw_rad='per-UAV heading target in radians, NaN for velocity-only ticks',
                                selection='allocator return: station index, -1 None, -2 not called',
                                outer_assignment_station='Runner-facing station index; -1 None, -2 not called',
                                internal_intent_station='new DecisionCore decision only; -1 no station, -2 no new decision/not called',
                                internal_intent_valid='true only for a newly chosen station',
                                assignment_suppression_reason='enum; see assignment_reason_codes',
                                station_completed='current pre-step shared task state, one flag per station',
                                completed='legacy alias for current global station completion flags',
                                station_completion_timestamps_s='first post-step time each station is complete'),
                    method_config=config,
                    shared_source_sha256=_hashes(root / 'benchmark', SHARED_SOURCES),
                    coordination_source_sha256=_hashes(root / 'coordination', OWN_SOURCES))
        (self.directory / f'seed{self.seed}.json').write_text(json.dumps(meta, indent=2, allow_nan=False, default=float))
        self.rows = None


def install(directory):
    """Wrap the shared runner's episode, factory and step functions."""
    import mission_runner as mr
    from omegaconf import OmegaConf

    recorder = Recorder(directory)
    original_episode, original_factory, original_step = mr._episode, mr._factory, mr._step
    original_run_missions = mr.run_missions
    state = {}

    def _factory(specification, config):
        instance = original_factory(specification, config)
        if specification == state.get('allocator'):
            instance = RecordingAllocator(instance, recorder)
            recorder.allocators.append(instance)
        return instance

    def _step(env, flight, ego, velocities, target_yaw=None):
        recorder.before_step(velocities, target_yaw)
        td = (original_step(env, flight, ego, velocities) if target_yaw is None
              else original_step(env, flight, ego, velocities, target_yaw=target_yaw))
        recorder.after_step(td)
        return td

    def _episode(args, config, env, flight, policy, episode, td, *, axes=None):
        state['allocator'] = args.allocator
        recorder.start(env, episode, td, args.allocator)
        outcome = original_episode(args, config, env, flight, policy, episode, td, axes=axes)
        recorder.finish(outcome, OmegaConf.to_container(config.method, resolve=True))
        return outcome

    def _run_missions(*args, **kwargs):
        import shared_env

        uninstall_annotations = install_shared_env_annotations(shared_env)
        try:
            return original_run_missions(*args, **kwargs)
        finally:
            uninstall_annotations()

    mr._episode, mr._factory, mr._step = _episode, _factory, _step
    mr.run_missions = _run_missions

    def uninstall():
        mr._episode, mr._factory, mr._step = original_episode, original_factory, original_step
        mr.run_missions = original_run_missions

    recorder.uninstall = uninstall
    return recorder
