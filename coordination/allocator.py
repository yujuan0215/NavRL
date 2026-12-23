"""Shared-benchmark station allocator for the world-model-coord-v1 method.

Use with ``--allocator coordination.allocator:create``. The runner creates one
instance per UAV from the ``method`` config dictionary and calls it on every
physics tick until all stations are complete. Settings live under
``method.coordination``.

Per tick: associate this UAV's valid dynamic slots into private tracks.
Per 0.25 s observer sample: append visible tracks to history and run the legacy
decision rule (which itself re-decides at most once per second).

Inputs used: own ``ego``, ``dynamic``/``dynamic_valid`` (valid rows only),
station positions, service durations and global completion flags from
``MissionView``, and the episode seed. Nothing reads simulator state,
teammate goals, or ground truth.
"""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from .rules import (DT, MODES, OPENINGS, TAKEOVERS, DecisionCore, NominalAStarRouter,
                    team_schedule, team_schedule_occupancy)
from .gru_schema import AssignmentReason, NO_DECISION, NO_STATION, ObjectType
from .tracking import LocalTracker

DEFAULTS = dict(
    mode='gru',
    frequency_hz=62.0,            # shared simulation.frequency; MissionView carries no clock
    sample_period_s=DT,           # legacy control/observation tick
    decision_interval_s=1.0,
    hold_s=5.0, margin=3.5, conflict_cost=7.0, strong_threshold=1.2,
    wait_s=1.0, conflict_radius=1.0, cost_speed_mps=0.8,
    distance='legacy_grid_manhattan',   # or 'euclidean'
    stale_forecast='truncate',          # or 'legacy'
    early_return='log_only',            # or 'hold'; shared allocator cannot send a UAV home
    deadline_s=120.0, return_speed_mps=0.45, return_margin_s=10.0,
    track_max_age_s=3.0, association_gate_m=0.8, gate_growth_mps=0.5, history_len=12,
    peers='all_valid_slots',            # valid only for scenes without scripted obstacles
    opening='none',                     # or 'assignment' / 'partition' (zero-communication convention)
    partition_penalty_s=20.0,           # 'partition': extra cost of a station on another UAV's route
    team_size=None,                     # needed by an opening: ${scenario.num_controlled_uavs}
    plan_speed_mps=None,                # team plan speed; None means cost_speed_mps
    takeover='schedule',                # 'partition' only: 'schedule' or 'any'
    takeover_margin_s=5.0, overdue_s=15.0,
    occupancy_mode='off',               # off | plan; plan applies to common opening schedule
    clearance_m=0.8, pre_arrival_s=1.0, linger_s=2.0, occupancy_penalty_s=10.0,
    local_improvement='off',            # off | task_reassignment; requires occupancy plan
    local_improvement_lambda_s=10.0,    # allowed values: 0, 5, 10, 20
    local_improvement_max_iterations=20,
    checkpoint=None, checkpoint_sha256=None, device='cpu', use_intent=True,
    log_dir=None,
)
CHOICES = dict(distance=('legacy_grid_manhattan', 'euclidean', 'nominal_astar'),
               stale_forecast=('truncate', 'legacy'),
               early_return=('log_only', 'hold', 'return_to_base'),
               peers=('all_valid_slots', 'typed_peer_uav'), opening=OPENINGS,
               takeover=TAKEOVERS, occupancy_mode=('off', 'plan'),
               local_improvement=('off', 'task_reassignment'))


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _settings(config):
    given = dict((config or {}).get('coordination') or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'unknown method.coordination keys: {sorted(unknown)}')
    p = {**DEFAULTS, **given}
    if p['mode'] not in MODES:
        raise ValueError(f'coordination.mode must be one of {MODES}')
    if type(p['use_intent']) is not bool:
        raise ValueError('coordination.use_intent must be boolean')
    for key, allowed in CHOICES.items():
        if p[key] not in allowed:
            raise ValueError(f'coordination.{key} must be one of {allowed}')
    for key in ('frequency_hz', 'sample_period_s', 'decision_interval_s', 'cost_speed_mps',
                'deadline_s', 'return_speed_mps', 'track_max_age_s', 'association_gate_m'):
        p[key] = float(p[key])
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f'coordination.{key} must be finite and positive')
    if p['mode'] in ('trajectory_gru', 'belief_transformer') and p['sample_period_s'] != DT:
        raise ValueError('trained prediction models use a 0.25 s observation interval')
    for key in ('hold_s', 'margin', 'conflict_cost', 'strong_threshold', 'wait_s',
                'conflict_radius', 'return_margin_s', 'gate_growth_mps', 'partition_penalty_s',
                'takeover_margin_s', 'overdue_s', 'pre_arrival_s', 'linger_s',
                'occupancy_penalty_s'):
        p[key] = float(p[key])
        if not math.isfinite(p[key]) or p[key] < 0:
            raise ValueError(f'coordination.{key} must be finite and nonnegative')
    p['clearance_m'] = float(p['clearance_m'])
    if not math.isfinite(p['clearance_m']) or p['clearance_m'] <= 0:
        raise ValueError('coordination.clearance_m must be finite and positive')
    p['local_improvement_lambda_s'] = float(p['local_improvement_lambda_s'])
    if p['local_improvement_lambda_s'] not in (0.0, 5.0, 10.0, 20.0):
        raise ValueError('coordination.local_improvement_lambda_s must be one of 0, 5, 10, 20')
    if isinstance(p['local_improvement_max_iterations'], bool) or not isinstance(
            p['local_improvement_max_iterations'], int) or p['local_improvement_max_iterations'] < 1:
        raise ValueError('coordination.local_improvement_max_iterations must be a positive integer')
    if p['local_improvement'] != 'off':
        if p['occupancy_mode'] != 'plan':
            raise ValueError('task reassignment requires coordination.occupancy_mode=plan')
        if p['opening'] == 'none':
            raise ValueError('task reassignment requires a common opening schedule')
    if p['opening'] != 'none':
        if p['team_size'] is None or int(p['team_size']) < 1:
            raise ValueError('an opening convention requires coordination.team_size')
        p['team_size'] = int(p['team_size'])
    if p['plan_speed_mps'] is not None:
        p['plan_speed_mps'] = float(p['plan_speed_mps'])
        if not math.isfinite(p['plan_speed_mps']) or p['plan_speed_mps'] <= 0:
            raise ValueError('coordination.plan_speed_mps must be finite and positive')
    return p


def published_bases(team_size):
    """Base positions of the whole team from the published benchmark layout."""
    from placements import BASE_POSITIONS
    if team_size > len(BASE_POSITIONS):
        raise ValueError(f'team_size {team_size} exceeds the published bases')
    return [tuple(b) for b in BASE_POSITIONS[:team_size]]


class GRUPredictor:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def __call__(self, positions, times):
        from .legacy_world_model import predict_absolute
        return predict_absolute(self.model, positions, times, self.device)


def _track_history(tracks, t, h, p):
    """Build the 0.25 s observation grid used by both trained predictors."""
    history = np.zeros((1, p, h, 6), dtype=np.float32)
    valid = np.zeros((1, p, h), dtype=bool)
    visible = np.zeros((1, p), dtype=bool)
    active = [tr for tr in (tracks or {}).values() if tr.input_history]
    active.sort(key=lambda tr: (abs(t - tr.last_seen) > 1e-8,
                               -tr.input_history[-1][0], tr.identity))
    requested = t - np.arange(h - 1, -1, -1) * DT
    ids = []
    for slot, tr in enumerate(active[:p]):
        ids.append(tr.identity)
        visible[0, slot] = abs(t - tr.last_seen) <= 1e-8
        samples = list(tr.input_history)
        times = np.asarray([sample[0] for sample in samples])
        for j, time in enumerate(requested):
            nearest = int(np.argmin(np.abs(times - time)))
            if abs(times[nearest] - time) <= 0.03:
                _, pos, vel = samples[nearest]
                history[0, slot, j] = np.concatenate((pos, vel))
                valid[0, slot, j] = True
    return history, visible, valid, ids


class TrajectoryGRUPredictor:
    """Task 3 GRU with the same forecast interface as the belief Transformer."""

    def __init__(self, checkpoint_path, device):
        from .gru_inference import Task3InferenceAdapter
        self.adapter = Task3InferenceAdapter(checkpoint_path, device)
        if self.adapter.dt != DT or self.adapter.horizon != 8:
            raise ValueError('the GRU checkpoint must use eight 0.25 s predictions')

    def __call__(self, t, position, histories, done, tracks=None):
        model = self.adapter.model
        history, visible, valid, ids = _track_history(
            tracks, t, model.history_length, model.peer_capacity)
        result = self.adapter.predict(history, visible, valid)
        mask = result['prediction_mask'][0].cpu().numpy()
        xyz = result['predicted_peer_positions'][0].cpu().numpy()
        forecasts = {identity: xyz[slot, :, :2] for slot, identity in enumerate(ids) if mask[slot]}
        return {'forecasts': forecasts, 'intent_probs': None}


class BeliefTransformerPredictor:
    """Truth-free closed-loop adapter for Task4BeliefTransformer."""

    def __init__(self, checkpoint_path, device):
        import torch
        from .trans_model import load_task4_checkpoint
        self.device = torch.device(device)
        self.model, self.checkpoint = load_task4_checkpoint(checkpoint_path, self.device)
        self.norm = self.checkpoint.get('normalization', {})
        self.ego_history = deque(maxlen=self.model.history_length)
        self.bases = None
        self.stations_xyz = None
        self.routes = None
        self.arrive = None
        self.finish = None
        self.speed = 0.6
        self.own_index = 0

    def configure_mission(self, bases, stations_xyz, routes, arrive, finish, speed, own_index, layout_id=0):
        self.bases = bases
        self.stations_xyz = np.asarray(stations_xyz, dtype=np.float32)
        self.routes = routes
        self.arrive = arrive
        self.finish = finish
        self.speed = float(speed)
        self.own_index = int(own_index)
        self.layout_id = int(layout_id)

    def push_ego(self, ego_13):
        self.ego_history.append(np.asarray(ego_13, dtype=np.float32).copy())

    def _norm_tensor(self, arr, key):
        import torch
        stat = self.norm.get(key)
        t = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        if stat and stat.get('mean') and stat.get('scale'):
            mean = torch.as_tensor(stat['mean'], dtype=torch.float32, device=self.device)
            scale = torch.as_tensor(stat['scale'], dtype=torch.float32, device=self.device)
            t = (t - mean) / scale
        return t

    def __call__(self, t, position, histories, done, tracks=None):
        import torch
        from .trans_dataset import _schedule_prior_at_time
        h = self.model.history_length
        p = self.model.peer_capacity
        k = self.model.station_count
        if not self.ego_history or self.routes is None:
            return {'forecasts': {}, 'intent_probs': None}

        ego_arr = np.zeros((1, h, 13), dtype=np.float32)
        ego_valid = np.zeros((1, h), dtype=bool)
        n_ego = len(self.ego_history)
        ego_arr[0, h - n_ego:] = np.stack(list(self.ego_history), axis=0)
        ego_valid[0, h - n_ego:] = True

        peer_arr = np.zeros((1, p, h, 6), dtype=np.float32)
        peer_valid = np.zeros((1, p, h), dtype=bool)
        peer_vis = np.zeros((1, p), dtype=bool)
        if tracks is not None:
            peer_arr, peer_vis, peer_valid, _ = _track_history(tracks, t, h, p)
        else:
            for slot_idx, (_, hist) in enumerate(list(histories.items())[:p]):
                if not hist:
                    continue
                pts = list(hist)[-h:]
                peer_vis[0, slot_idx] = abs(t - pts[-1][0]) <= 0.3
                for idx, (_, xy) in enumerate(pts):
                    pos_idx = h - len(pts) + idx
                    peer_arr[0, slot_idx, pos_idx, :2] = xy
                    peer_arr[0, slot_idx, pos_idx, 2] = 1.2
                    peer_valid[0, slot_idx, pos_idx] = True

        other_uavs = [u for u in range(len(self.routes)) if u != self.own_index][:p]
        prior_raw = np.zeros((1, p, 8), dtype=np.float32)
        for r_idx, u in enumerate(other_uavs):
            prior_raw[0, r_idx] = _schedule_prior_at_time(
                u, t, self.bases, self.stations_xyz, self.routes, self.arrive, self.finish, self.speed
            )

        stations_arr = self.stations_xyz[None, :k, :]
        done_arr = np.asarray(done, dtype=bool)[None, :k]

        with torch.no_grad():
            out = self.model(
                self._norm_tensor(ego_arr, 'input__ego_state'),
                torch.as_tensor(ego_valid, device=self.device),
                self._norm_tensor(peer_arr, 'input__peer_observation'),
                torch.as_tensor(peer_valid, device=self.device),
                torch.as_tensor(peer_vis, device=self.device),
                self._norm_tensor(stations_arr, 'input__station_positions'),
                torch.as_tensor(done_arr, device=self.device),
                self._norm_tensor(prior_raw, 'input__schedule_prior'),
                layout_id=torch.tensor([getattr(self, 'layout_id', 0)], dtype=torch.long, device=self.device),
            )
            pred_xy = (
                prior_raw[0, :, None, :2]
                + out['position_delta'][0, :, :, :2].cpu().numpy()
            )
            intent_probs = torch.softmax(out['intent_logits'][0], dim=-1).cpu().numpy()
        forecasts = {i: pred_xy[i] for i in range(len(other_uavs))}
        return {'forecasts': forecasts, 'intent_probs': intent_probs}


class CoordinationAllocator:
    def __init__(self, config):
        self.p = _settings(config)
        self.predictor = None
        self.checkpoint_sha256 = None
        if self.p['mode'] == 'gru':
            if not self.p['checkpoint']:
                raise ValueError('gru mode requires coordination.checkpoint; there is no silent fallback')
            import torch
            from .checkpoint import load_trusted
            model, self.model_meta, self.checkpoint_sha256 = load_trusted(
                self.p['checkpoint'], self.p['checkpoint_sha256'], self.p['device'])
            self.predictor = GRUPredictor(model, torch.device(self.p['device']))
        elif self.p['mode'] == 'belief_transformer':
            if not self.p['checkpoint']:
                raise ValueError('belief_transformer mode requires coordination.checkpoint')
            self.predictor = BeliefTransformerPredictor(self.p['checkpoint'], self.p['device'])
        elif self.p['mode'] == 'trajectory_gru':
            if not self.p['checkpoint']:
                raise ValueError('trajectory_gru mode requires coordination.checkpoint')
            self.predictor = TrajectoryGRUPredictor(self.p['checkpoint'], self.p['device'])
        if self.p['mode'] in ('trajectory_gru', 'belief_transformer'):
            from .checkpoint import sha256
            self.checkpoint_sha256 = sha256(Path(self.p['checkpoint']))
            if self.p['checkpoint_sha256'] and self.checkpoint_sha256 != self.p['checkpoint_sha256']:
                raise ValueError('coordination checkpoint SHA256 differs from the requested hash')
        self.reset(seed=0, map_prior=None)

    def reset(self, *, seed, map_prior=None):
        if isinstance(self.predictor, BeliefTransformerPredictor):
            self.predictor.ego_history.clear()
        self.map_prior = map_prior
        self.seed = int(seed)
        self.calls = 0
        self.next_sample = 0.0
        self.identity = None
        self.core = None
        self.station_ids = None
        self.tracker = LocalTracker(self.p['track_max_age_s'], self.p['association_gate_m'],
                                    self.p['gate_growth_mps'], self.p['history_len'])
        self._log = None
        self._logged_return = False
        self.schedule_meta = None
        self.last_tick_record = None

    # --------------------------------------------------------------- logging
    def _event(self, **row):
        if self.p['log_dir'] is None:
            return
        if self._log is None:
            directory = Path(self.p['log_dir'])
            directory.mkdir(parents=True, exist_ok=True)
            self._log = directory / f'seed{self.seed}_uav{self.identity:02d}.jsonl'
            self._log.write_text('')
        with self._log.open('a') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')

    def stats(self):
        c = self.core
        if c is None:
            return None
        result = dict(
            uav_id=self.identity, mode=self.p['mode'], switches=c.switches, replans=c.replans,
            maintains=c.maintains, waits=c.waits, predicted_conflicts=c.predicted_conflicts,
            forecast_calls=c.forecast_calls, forecast_tracks=c.forecast_tracks,
            checkpoint_sha256=self.checkpoint_sha256,
            selections=[(t, self.station_ids[k]) for t, k in c.selections],
            early_return_due_s=c.return_triggered_at, tracks_created=self.tracker.next_id,
            opening=self.p['opening'],
            route=None if self.plan is None else [self.station_ids[k] for k in self.plan[self.identity - 1]],
            opening_target=None if c.opening_target is None else self.station_ids[c.opening_target],
            takeover=self.p['takeover'], takeovers=c.takeovers, idle_decisions=c.idle)
        if self.schedule_meta is not None:
            result.update(occupancy_schedule=self.schedule_meta)
        return result

    # ------------------------------------------------------------------ call
    def _start(self, view):
        stations = list(view.stations)
        if any(s.service_duration is None for s in stations):
            raise ValueError('coordination allocator requires scenario.station_service_durations_s')
        self.identity = int(view.uav_id)
        self.station_ids = [s.station_id for s in stations]
        xy, durations = [s.position[:2] for s in stations], [s.service_duration for s in stations]
        self.plan = schedule = None
        router = None
        if self.p['distance'] == 'nominal_astar':
            if self.map_prior is None:
                raise ValueError('coordination.distance=nominal_astar requires map_prior from the runner')
            router = NominalAStarRouter(self.map_prior)
        if self.p['opening'] != 'none':
            bases = published_bases(self.p['team_size'])
            if self.identity > len(bases) or max(abs(a - b) for a, b in zip(bases[self.identity - 1], view.base)) > 1e-6:
                raise ValueError('own base differs from the published base for this uav_id')
            core_distance = (
                router.distance if router is not None else
                DecisionCore(self.p['mode'], xy, durations, view.base[:2], self.seed, 0,
                             {**self.p, 'opening': 'none'}, self.predictor,
                             map_prior=self.map_prior).distance
            )
            speed = self.p['plan_speed_mps'] or self.p['cost_speed_mps']
            if self.p['occupancy_mode'] == 'plan':
                routes, arrive, finish, self.schedule_meta = team_schedule_occupancy(
                    bases, xy, durations, core_distance, speed, self.p['clearance_m'],
                    self.p['pre_arrival_s'], self.p['linger_s'], self.p['occupancy_penalty_s'],
                    local_improvement=self.p['local_improvement'],
                    local_improvement_lambda_s=self.p['local_improvement_lambda_s'],
                    local_improvement_max_iterations=self.p['local_improvement_max_iterations'],
                    path_fn=None if router is None else router.polyline)
            else:
                routes, arrive, finish = team_schedule(bases, xy, durations, core_distance, speed)
            self.plan, schedule = routes, (arrive, finish)
        self.core = DecisionCore(
            self.p['mode'], xy, durations, view.base[:2], self.seed, self.identity - 1, self.p,
            self.predictor, plan=self.plan, schedule=schedule, map_prior=self.map_prior)
        if self.p['mode'] == 'belief_transformer' and self.predictor is not None:
            bases = published_bases(self.p['team_size'])
            stations_xyz = [s.position for s in stations]
            routes = self.plan if self.plan is not None else [[] for _ in bases]
            arrive, finish = schedule if schedule is not None else ({}, {})
            speed = self.p['plan_speed_mps'] or self.p['cost_speed_mps']
            self.predictor.configure_mission(
                bases, stations_xyz, routes, arrive, finish, speed, self.identity - 1,
                layout_id=1 if (self.map_prior is not None and getattr(self.map_prior, 'shelves', ())) else 0,
            )

    def __call__(self, view, observation):
        t = self.calls / self.p['frequency_hz']
        call_index = self.calls
        self.calls += 1
        if self.core is None:
            self._start(view)
        if int(view.uav_id) != self.identity:
            raise ValueError('an allocator instance belongs to exactly one UAV')
        if [s.station_id for s in view.stations] != self.station_ids:
            raise ValueError('station list changed within an episode')
        ego = _array(observation['ego']).astype(float)
        if ego.shape != (13,) or not np.isfinite(ego).all():
            raise ValueError('expected finite ego (13,)')
        object_type = observation.get('object_type')
        sensor_origin = observation.get('sensor_origin_world')
        if self.p['peers'] == 'typed_peer_uav' and (object_type is None or sensor_origin is None):
            raise ValueError('coordination.peers=typed_peer_uav requires object_type and sensor_origin_world')
        self.tracker.update(
            t, ego, _array(observation['dynamic']), _array(observation['dynamic_valid']),
            None if object_type is None else _array(object_type),
            None if sensor_origin is None else _array(sensor_origin),
        )
        decision_made = False
        sampled = False
        intent_station = NO_DECISION
        intent_valid = False
        intent_state = 'not_decided'
        if t + 1e-9 >= self.next_sample:
            sampled = True
            while self.next_sample <= t + 1e-9:
                self.next_sample += self.p['sample_period_s']
            if self.p['mode'] == 'belief_transformer' and self.predictor is not None:
                self.predictor.push_ego(ego)
            if self.p['mode'] in ('trajectory_gru', 'belief_transformer'):
                self.predictor.latest_tracks = self.tracker.tracks
            histories = self.tracker.sample(t)
            done = [s.completed for s in view.stations]
            previous = self.core.target
            switches, waits = self.core.switches, self.core.waits
            previous_select_time = self.core.last_select
            previous_opening_pending = self.core.opening_pending
            self.core.choose(t, ego[:3], histories, done)
            c = self.core
            decision_made = (
                c.last_select != previous_select_time
                or c.opening_pending != previous_opening_pending
                or c.target != previous
            )
            if c.returning:
                intent_state = 'returning'
                intent_station = NO_STATION if decision_made else NO_DECISION
            elif c.target is None:
                intent_state = 'no_target'
                intent_station = NO_STATION if decision_made else NO_DECISION
            elif decision_made:
                intent_state = 'station'
                intent_station = int(c.target)
                intent_valid = True
            else:
                intent_state = 'retained_target'
            if c.target != previous or c.waits != waits:
                self._event(t=t, previous=None if previous is None else self.station_ids[previous],
                            target=None if c.target is None else self.station_ids[c.target],
                            switch=c.switches != switches, wait=c.waits != waits,
                            visible=len(self.tracker.visible), tracks=len(histories),
                            position=ego[:3].tolist())
            if c.return_triggered_at is not None and not self._logged_return:
                self._logged_return = True
                self._event(t=t, early_return_due=True, handling=self.p['early_return'])
        c = self.core
        if not sampled:
            intent_state = 'retained_target' if c.target is not None else 'not_decided'
        if c.returning or c.target is None:
            reason = (AssignmentReason.RETURNING if c.returning
                      else AssignmentReason.NO_TARGET)
            self.last_tick_record = dict(
                call_index=call_index, t_s=t, decision_made=decision_made,
                internal_intent_station=intent_station,
                internal_intent_valid=intent_valid, internal_intent_state=intent_state,
                reason=int(reason), track_visible_slots=dict(self.tracker.visible_slots),
                track_history_lengths={k: len(v.input_history)
                                       for k, v in self.tracker.tracks.items()},
            )
            if c.returning and self.p['early_return'] == 'return_to_base':
                from .task2_return_to_base import AllocatorCommand, AllocatorCommandKind
                return AllocatorCommand(AllocatorCommandKind.RETURN_TO_BASE).to_legacy_or_wire()
            return None
        if view.stations[c.target].completed:
            # Completed between 0.25 s samples. v1 cleared such a target and
            # hovered until its next decision; never return a completed station.
            c.target = None
            self.last_tick_record = dict(
                call_index=call_index, t_s=t, decision_made=decision_made,
                internal_intent_station=NO_STATION if decision_made else NO_DECISION,
                internal_intent_valid=False, internal_intent_state='target_completed',
                reason=int(AssignmentReason.TARGET_ALREADY_COMPLETED),
                track_visible_slots=dict(self.tracker.visible_slots),
                track_history_lengths={k: len(v.input_history)
                                       for k, v in self.tracker.tracks.items()},
            )
            return None
        selection = self.station_ids[c.target]
        reason = (AssignmentReason.NO_NEW_DECISION if not decision_made
                  else AssignmentReason.NO_SUPPRESSION)
        self.last_tick_record = dict(
            call_index=call_index, t_s=t, decision_made=decision_made,
            internal_intent_station=intent_station,
            internal_intent_valid=intent_valid, internal_intent_state=intent_state,
            reason=int(reason), track_visible_slots=dict(self.tracker.visible_slots),
            track_history_lengths={k: len(v.input_history)
                                   for k, v in self.tracker.tracks.items()},
        )
        return selection


def create(config):
    return CoordinationAllocator(config)
