"""Station-selection rules ported from world-model-coord-v1.

Two rule families are kept apart because the legacy results come from
different tables:

* same-rule family (``wm_policy.WorldModelAllocator``, the information-source
  ablation and the GRU row of the main table): ``none``, ``position``,
  ``trajectory``, ``gru``, plus the new ``cv`` baseline that feeds a
  constant-velocity forecast through the GRU conflict scoring.
* legacy allocator family (``allocation.Allocator``, the nearest / position /
  trajectory rows of the main table): ``legacy_nearest``, ``legacy_position``,
  ``legacy_trajectory``.

``DecisionCore.choose`` is called once per 0.25 s observer sample with the
own position, the observer's peer histories {label: deque[(t, xy)]} and the
completion flags. It reproduces the legacy decision logic. Inputs come only
from the caller; nothing here reads simulator state.
"""
import math

import numpy as np

SAME_RULE = ('none', 'position', 'trajectory', 'gru', 'cv', 'belief_transformer',
             'belief_v3', 'privileged')  # E5 (xinti 2026-12-23): v3 belief / privileged reference
LEGACY = ('legacy_nearest', 'legacy_position', 'legacy_trajectory')
MODES = SAME_RULE + LEGACY

# Legacy 0.25 m grid (explore.py). In an obstacle-free arena the 4-connected
# BFS cost used by the legacy allocator equals Manhattan distance in cells.
CELL, X0, Y0 = 0.25, -8.0, -5.75
DT, HORIZON = 0.25, 8


def grid_cell(p):
    return (int(math.floor((p[0] - X0) / CELL)), int(math.floor((p[1] - Y0) / CELL)))


def grid_distance(a, b):
    ca, cb = grid_cell(a), grid_cell(b)
    return (abs(ca[0] - cb[0]) + abs(ca[1] - cb[1])) * CELL


def euclidean(a, b):
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


OPENINGS = ('none', 'assignment', 'partition')
TAKEOVERS = ('schedule', 'any', 'expected_conflict', 'expected_conflict_filter', 'expected_conflict_mem', 'expected_conflict_pubfilt', 'expected_conflict_pubmem', 'expected_conflict_mv', 'expected_conflict_schedpub', 'expected_conflict_pubselfpriv', 'expected_conflict_pubveto', 'expected_conflict_filter_selfpub', 'expected_conflict_mem_selfpub')  # xinti 2026-12-24/25


def team_plan(bases_xy, stations_xy, durations, distance, speed):
    return team_schedule(bases_xy, stations_xy, durations, distance, speed)[0]


def team_schedule(bases_xy, stations_xy, durations, distance, speed):
    """Deterministic team schedule that every UAV computes on its own.

    Inputs are prior knowledge common to the whole team (published base
    positions, station positions, service durations) and the algorithm has no
    randomness, so all UAVs obtain the same routes with no communication.
    List scheduling: repeatedly give the (UAV, station) pair with the earliest
    nominal finish time; ties go to the lower UAV index, then station index.
    Returns (routes, arrive, finish): one station-index route per UAV (0-based
    UAV order) and each station's nominal arrival / completion time.
    """
    n, m = len(bases_xy), len(stations_xy)
    free, where = [0.0] * n, [tuple(map(float, b[:2])) for b in bases_xy]
    routes, left = [[] for _ in range(n)], set(range(m))
    arrive, finish_at = [0.0] * m, [0.0] * m
    while left:
        finish, u, k = min((free[u] + distance(where[u], stations_xy[k]) / speed + float(durations[k]), u, k)
                           for u in range(n) for k in sorted(left))
        routes[u].append(k)
        arrive[k], finish_at[k] = finish - float(durations[k]), finish
        free[u], where[u] = finish, tuple(map(float, stations_xy[k][:2]))
        left.remove(k)
    return routes, arrive, finish_at


def _segment_disk_interval(start, end, center, radius):
    """Return the segment parameter interval inside a station clearance disk."""
    ax, ay = float(start[0]), float(start[1])
    dx, dy = float(end[0]) - ax, float(end[1]) - ay
    wx, wy = ax - float(center[0]), ay - float(center[1])
    a = dx * dx + dy * dy
    c = wx * wx + wy * wy - float(radius) ** 2
    eps = 1e-12
    if a <= eps:
        return (0.0, 1.0) if c <= eps else None
    b = 2.0 * (wx * dx + wy * dy)
    disc = b * b - 4.0 * a * c
    if disc < -eps:
        return None
    root = math.sqrt(max(0.0, disc))
    lo = max(0.0, (-b - root) / (2.0 * a))
    hi = min(1.0, (-b + root) / (2.0 * a))
    return (lo, hi) if lo <= hi + eps else None


class NominalAStarRouter:
    """Cached 2D A* polyline router reusing benchmark.planner.GlobalPlanner."""

    def __init__(self, map_prior):
        if map_prior is None:
            raise ValueError('NominalAStarRouter requires a non-None map_prior')
        from planner import GlobalPlanner
        self.planner = GlobalPlanner(map_prior)
        self._cache = {}

    def _compute(self, start, end):
        a = (round(float(start[0]), 6), round(float(start[1]), 6))
        b = (round(float(end[0]), 6), round(float(end[1]), 6))
        key = (a, b)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if math.hypot(b[0] - a[0], b[1] - a[1]) <= 1e-9:
            result = ((a, b), 0.0)
            self._cache[key] = result
            return result
        ## DEBUG
        if not self.planner.allows(a) or not self.planner.allows(b):
            # print("\n========== ASTAR INVALID ENDPOINT ==========")
            # print("start:", a)
            # print("goal:", b)
            # print("start_allowed:", self.planner.allows(a))
            # print("goal_allowed:", self.planner.allows(b))
            # print("x_limit:", self.planner.x_limit)
            # print("y_limit:", self.planner.y_limit)

            # for rect in self.planner.rectangles:
            #     x0, y0, x1, y1 = rect
            #     if x0 <= a[0] <= x1 and y0 <= a[1] <= y1:
            #         print("START INSIDE SHELF:", rect)
            #     if x0 <= b[0] <= x1 and y0 <= b[1] <= y1:
            #         print("GOAL INSIDE SHELF:", rect)
            # print("============================================\n")
            import traceback
            print("\n========== ASTAR INVALID ENDPOINT ==========")
            print("start:", a)
            print("goal:", b)
            print("start_allowed:", self.planner.allows(a))
            print("goal_allowed:", self.planner.allows(b))
            print("CALL STACK:")
            traceback.print_stack()
            print("============================================\n")
        waypoints = self.planner.plan(a, b)
        polyline = (a,) + tuple((float(wp[0]), float(wp[1])) for wp in waypoints)
        if polyline[-1] != b:
            polyline = polyline + (b,)
        length = sum(
            math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            for p0, p1 in zip(polyline[:-1], polyline[1:])
        )
        result = (polyline, float(length))
        self._cache[key] = result
        self._cache[(b, a)] = (polyline[::-1], float(length))
        return result

    def polyline(self, start, end):
        return self._compute(start, end)[0]

    def _distance_with_reentry(self, start, end):
        a = (float(start[0]), float(start[1]))
        b = (float(end[0]), float(end[1]))

        # 目的地必須在 nominal map 的合法區域內
        if not self.planner.allows(b):
            raise ValueError(
                f'A* destination outside nominal clearance: {b}'
            )

        # 起點合法，直接使用原本 A*
        if self.planner.allows(a):
            return self._compute(a, b)[1]

        # 起點非法，尋找 re-entry waypoint
        z = float(start[2]) if len(start) > 2 else 1.2

        reentry = self.planner.reentry_waypoint(
            (a[0], a[1], z)
        )

        reentry_xy = (
            float(reentry[0]),
            float(reentry[1]),
        )

        # 確認 re-entry waypoint 合法
        if not self.planner.allows(reentry_xy):
            raise ValueError(
                f'Reentry waypoint outside nominal clearance: '
                f'{reentry_xy}'
            )

        # 估算從非法起點到 re-entry waypoint 的直線距離
        prefix_distance = math.hypot(
            reentry_xy[0] - a[0],
            reentry_xy[1] - a[1],
        )

        # 從合法 waypoint 使用 A* 計算到目的地
        astar_distance = self._compute(
            reentry_xy,
            b,
        )[1]

        return prefix_distance + astar_distance


    def distance(self, start, end):
        return self._distance_with_reentry(start, end)


    def return_distance(self, position, base):
        return self._distance_with_reentry(position, base)

    # def distance(self, start, end):
    #     return self._compute(start, end)[1]

    # def return_distance(self, position, base):
    #     a = (float(position[0]), float(position[1]))
    #     b = (float(base[0]), float(base[1]))
    #     z = float(position[2]) if len(position) > 2 else 1.2
    #     print("\n========== RETURN DISTANCE DEBUG ==========")
    #     print("original position:", a)
    #     print("base:", b)
    #     print("original allowed:", self.planner.allows(a))
    #     # 目的地必須合法
    #     if not self.planner.allows(b):
    #         raise ValueError(
    #             f'Return destination outside nominal clearance: {b}'
    #         )
    #     # 起點合法，直接使用原本 A*
    #     if self.planner.allows(a):
    #         distance = self.distance(a, b)
    #         print("direct A* distance:", distance)
    #         print("===========================================\n")
    #         return distance
    #     # 起點非法，尋找 re-entry waypoint
    #     reentry = self.planner.reentry_waypoint(
    #         (a[0], a[1], z)
    #     )
    #     reentry_xy = (
    #         float(reentry[0]),
    #         float(reentry[1])
    #     )
    #     print("reentry waypoint:", reentry)
    #     print(
    #         "reentry allowed:",
    #         self.planner.allows(reentry_xy)
    #     )
    #     prefix_distance = math.hypot(
    #         reentry_xy[0] - a[0],
    #         reentry_xy[1] - a[1]
    #     )
    #     astar_distance = self.distance(reentry_xy, b)
    #     total_distance = prefix_distance + astar_distance
    #     print("prefix distance:", prefix_distance)
    #     print("A* distance:", astar_distance)
    #     print("total return distance:", total_distance)
    #     print("===========================================\n")
    #     return total_distance


def _leg_occupancy_conflicts(start, end, departure, travel_s, events, owner, clearance_m,
                             path_fn=None):
    """Return unique event IDs intersected in space and time by one leg.

    Each event is (event_id, owner_uav, station_xy, occupied_from, occupied_to).
    The endpoint at +infinity is supported for a route's fixed terminal.
    """
    polyline = (
        path_fn(start, end)
        if path_fn is not None
        else ((float(start[0]), float(start[1])), (float(end[0]), float(end[1])))
    )
    segments = list(zip(polyline[:-1], polyline[1:]))
    seg_lengths = [math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in segments]
    total_len = sum(seg_lengths)
    conflicts = set()
    for event_id, event_owner, center, occupied_from, occupied_to in events:
        if event_owner == owner:
            continue
        if total_len <= 1e-12:
            interval = _segment_disk_interval(polyline[0], polyline[-1], center, clearance_m)
            if interval is not None:
                enter = departure + interval[0] * travel_s
                leave = departure + interval[1] * travel_s
                if max(enter, occupied_from) <= min(leave, occupied_to) + 1e-9:
                    conflicts.add(event_id)
            continue
        cum_len = 0.0
        for (p0, p1), seg_len in zip(segments, seg_lengths):
            seg_dep = departure + (cum_len / total_len) * travel_s
            seg_dur = (seg_len / total_len) * travel_s
            cum_len += seg_len
            interval = _segment_disk_interval(p0, p1, center, clearance_m)
            if interval is None:
                continue
            enter = seg_dep + interval[0] * seg_dur
            leave = seg_dep + interval[1] * seg_dur
            if max(enter, occupied_from) <= min(leave, occupied_to) + 1e-9:
                conflicts.add(event_id)
                break
    return conflicts


def _evaluate_occupancy_candidate(owner, start, candidate, terminal, free_time,
                                  candidate_duration, terminal_duration, events,
                                  distance, speed, clearance_m, path_fn=None):
    """Score both candidate legs using this iteration's route state and events."""
    to_candidate_s = distance(start, candidate) / speed
    candidate_arrival = free_time + to_candidate_s
    candidate_finish = candidate_arrival + float(candidate_duration)
    to_terminal_s = distance(candidate, terminal) / speed
    terminal_arrival = candidate_finish + to_terminal_s
    terminal_finish = terminal_arrival + float(terminal_duration)
    conflicts = _leg_occupancy_conflicts(
        start, candidate, free_time, to_candidate_s, events, owner, clearance_m,
        path_fn=path_fn)
    conflicts.update(_leg_occupancy_conflicts(
        candidate, terminal, candidate_finish, to_terminal_s, events, owner, clearance_m,
        path_fn=path_fn))
    return terminal_finish, candidate_arrival, candidate_finish, conflicts


def _evaluate_complete_schedule(routes, bases_xy, stations_xy, durations, distance, speed,
                                terminals, baseline_terminal_arrival, clearance_m,
                                pre_arrival_s, linger_s, path_fn=None):
    """Recompute a complete candidate schedule and its occupancy metrics.

    Terminal identity is fixed, but its arrival and occupancy interval are
    recomputed from the candidate routes. Conflicts are unique
    (travelling-UAV, occupied-station-event) pairs across all route legs.
    """
    routes = [list(route) for route in routes]
    n, m = len(bases_xy), len(stations_xy)
    assigned = [k for route in routes for k in route]
    if sorted(assigned) != list(range(m)):
        raise ValueError('candidate schedule must assign every station exactly once')
    if len(terminals) != n or len(set(terminals)) != n:
        raise ValueError('candidate schedule requires one unique terminal per UAV')
    if any(not route or route[-1] != terminals[u] or terminals[u] in route[:-1]
           for u, route in enumerate(routes)):
        raise ValueError('each fixed terminal must appear once, at the end of its route')

    arrive, finish_at = [0.0] * m, [0.0] * m
    route_distances, completions = [], []
    for u, route in enumerate(routes):
        time = 0.0
        position = tuple(map(float, bases_xy[u][:2]))
        route_distance = 0.0
        for k in route:
            leg_distance = distance(position, stations_xy[k])
            route_distance += leg_distance
            time += leg_distance / speed
            arrive[k] = time
            time += float(durations[k])
            finish_at[k] = time
            position = tuple(map(float, stations_xy[k][:2]))
        route_distances.append(route_distance)
        completions.append(time)

    terminal_set = set(terminals)
    events = []
    for u, route in enumerate(routes):
        for k in route:
            occupied_from = arrive[k] - pre_arrival_s
            occupied_to = math.inf if k in terminal_set else finish_at[k] + linger_s
            events.append((('station', u, k), u, stations_xy[k], occupied_from, occupied_to))

    conflict_pairs = set()
    for u, route in enumerate(routes):
        position = tuple(map(float, bases_xy[u][:2]))
        departure = 0.0
        for k in route:
            travel_s = distance(position, stations_xy[k]) / speed
            conflict_pairs.update((u, event_id) for event_id in _leg_occupancy_conflicts(
                position, stations_xy[k], departure, travel_s, events, u, clearance_m,
                path_fn=path_fn))
            departure = arrive[k] + float(durations[k])
            position = tuple(map(float, stations_xy[k][:2]))

    candidate_terminal_arrival = [float(arrive[k]) for k in terminals]
    deltas = [current - baseline for current, baseline in
              zip(candidate_terminal_arrival, baseline_terminal_arrival)]
    metrics = dict(
        makespan=max(completions) if completions else 0.0,
        total_route_distance=sum(route_distances),
        predicted_conflict_count=len(conflict_pairs),
        route_distances=route_distances,
        workload_completion_s=completions,
        workload_balance_s=(max(completions) - min(completions) if completions else 0.0),
        baseline_terminal_arrival=list(map(float, baseline_terminal_arrival)),
        candidate_terminal_arrival=candidate_terminal_arrival,
        terminal_arrival_delta=deltas,
        terminal_arrival_mean_abs_delta=(sum(map(abs, deltas)) / n if n else 0.0),
        terminal_arrival_max_abs_delta=(max(map(abs, deltas)) if deltas else 0.0),
        arrive=arrive,
        finish=finish_at,
    )
    return routes, metrics


def _route_signature(routes):
    return tuple(tuple(route) for route in routes)


def _reassignment_neighbors(routes, terminals):
    """Yield every one-station move to another UAV and pre-terminal position."""
    owner = {k: u for u, route in enumerate(routes) for k in route}
    terminal_set = set(terminals)
    for station in sorted(owner):
        if station in terminal_set:
            continue
        source = owner[station]
        for destination in range(len(routes)):
            if destination == source:
                continue
            source_routes = [list(route) for route in routes]
            source_routes[source].remove(station)
            # Insertion indices range only over positions before the terminal.
            for position in range(len(source_routes[destination])):
                candidate = [list(route) for route in source_routes]
                candidate[destination].insert(position, station)
                operation = dict(station=station, from_uav=source, to_uav=destination,
                                 insert_position=position)
                yield candidate, operation


def _local_improvement_rank(metrics, routes, conflict_penalty_s):
    objective = metrics['makespan'] + conflict_penalty_s * metrics['predicted_conflict_count']
    return objective, metrics['total_route_distance'], _route_signature(routes)


def _improve_task_reassignments(routes, bases_xy, stations_xy, durations, distance, speed,
                                terminals, baseline_terminal_arrival, clearance_m,
                                pre_arrival_s, linger_s, conflict_penalty_s, max_iterations,
                                path_fn=None):
    """Deterministic best-improvement descent over single-station reassignments."""
    current_routes, current_metrics = _evaluate_complete_schedule(
        routes, bases_xy, stations_xy, durations, distance, speed, terminals,
        baseline_terminal_arrival, clearance_m, pre_arrival_s, linger_s, path_fn=path_fn)
    initial_rank = _local_improvement_rank(current_metrics, current_routes, conflict_penalty_s)
    operations, scans, stop_reason = [], 0, 'max_iterations'

    while scans < max_iterations:
        scans += 1
        current_rank = _local_improvement_rank(current_metrics, current_routes, conflict_penalty_s)
        best_rank, best_routes, best_metrics, best_operation = current_rank, None, None, None
        for candidate_routes, operation in _reassignment_neighbors(current_routes, terminals):
            _, candidate_metrics = _evaluate_complete_schedule(
                candidate_routes, bases_xy, stations_xy, durations, distance, speed,
                terminals, baseline_terminal_arrival, clearance_m, pre_arrival_s, linger_s,
                path_fn=path_fn)
            rank = _local_improvement_rank(candidate_metrics, candidate_routes, conflict_penalty_s)
            if rank < best_rank:
                best_rank, best_routes, best_metrics, best_operation = (
                    rank, candidate_routes, candidate_metrics, operation)
        if best_routes is None:
            stop_reason = 'no_improvement'
            break

        operation = dict(best_operation)
        operation.update(
            iteration=scans,
            objective_before=current_rank[0],
            objective_after=best_rank[0],
            conflicts_before=current_metrics['predicted_conflict_count'],
            conflicts_after=best_metrics['predicted_conflict_count'],
            makespan_before=current_metrics['makespan'],
            makespan_after=best_metrics['makespan'],
        )
        operations.append(operation)
        current_routes, current_metrics = best_routes, best_metrics

    metadata = dict(
        mode='task_reassignment',
        lambda_s=conflict_penalty_s,
        max_iterations=max_iterations,
        iterations=scans,
        stop_reason=stop_reason,
        initial_objective=initial_rank[0],
        final_objective=_local_improvement_rank(
            current_metrics, current_routes, conflict_penalty_s)[0],
        operations=operations,
        makespan=current_metrics['makespan'],
        total_route_distance=current_metrics['total_route_distance'],
        predicted_conflict_count=current_metrics['predicted_conflict_count'],
        route_distances=current_metrics['route_distances'],
        workload_completion_s=current_metrics['workload_completion_s'],
        workload_balance_s=current_metrics['workload_balance_s'],
    )
    return current_routes, current_metrics, metadata


def team_schedule_occupancy(bases_xy, stations_xy, durations, distance, speed,
                             clearance_m, pre_arrival_s, linger_s, occupancy_penalty_s,
                             *, local_improvement='off', local_improvement_lambda_s=10.0,
                             local_improvement_max_iterations=20, path_fn=None):
    """Two-pass schedule retaining baseline terminal stations and costing both legs.

    Pass 1 is the unchanged baseline scheduler. Pass 2 reserves its per-UAV
    terminal stations, then greedily assigns every other station. Its initial
    terminal reservations use Pass 1 arrival times. Local improvement, when
    enabled, fully reevaluates each candidate and uses its current terminal
    arrival for terminal occupancy.
    """
    baseline_routes, baseline_arrive, _ = team_schedule(
        bases_xy, stations_xy, durations, distance, speed)
    n, m = len(bases_xy), len(stations_xy)
    if any(not route for route in baseline_routes):
        raise ValueError('occupancy scheduling requires at least one baseline station per UAV')
    terminal = [route[-1] for route in baseline_routes]
    routes = [[] for _ in range(n)]
    free = [0.0] * n
    where = [tuple(map(float, base[:2])) for base in bases_xy]
    left = set(range(m)) - set(terminal)
    events = []
    for u, k in enumerate(terminal):
        events.append((('terminal', u, k), u, stations_xy[k],
                       float(baseline_arrive[k]) - pre_arrival_s, math.inf))

    while left:
        best = None
        for u in range(n):
            for k in sorted(left):
                cost, arrival, finish, conflicts = _evaluate_occupancy_candidate(
                    u, where[u], stations_xy[k], stations_xy[terminal[u]], free[u],
                    durations[k], durations[terminal[u]], events, distance, speed, clearance_m,
                    path_fn=path_fn)
                cost += occupancy_penalty_s * len(conflicts)
                candidate = (cost, u, k, arrival, finish)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        _, u, k, arrival, finish = best
        routes[u].append(k)
        events.append((('station', u, k), u, stations_xy[k],
                       arrival - pre_arrival_s, finish + linger_s))
        free[u] = finish
        where[u] = tuple(map(float, stations_xy[k][:2]))
        left.remove(k)

    for u in range(n):
        routes[u].append(terminal[u])
    terminal_baseline = [float(baseline_arrive[k]) for k in terminal]
    pass2_terminal_arrival = []
    for u, route in enumerate(routes):
        time, position = 0.0, tuple(map(float, bases_xy[u][:2]))
        for k in route:
            time += distance(position, stations_xy[k]) / speed
            if k == terminal[u]:
                pass2_terminal_arrival.append(float(time))
            time += float(durations[k])
            position = tuple(map(float, stations_xy[k][:2]))
    improvement_meta = None
    if local_improvement == 'task_reassignment':
        routes, candidate_metrics, improvement_meta = _improve_task_reassignments(
            routes, bases_xy, stations_xy, durations, distance, speed, terminal,
            terminal_baseline, clearance_m, pre_arrival_s, linger_s,
            local_improvement_lambda_s, local_improvement_max_iterations,
            path_fn=path_fn)
        arrive, finish_at = candidate_metrics['arrive'], candidate_metrics['finish']
        terminal_candidate = candidate_metrics['candidate_terminal_arrival']
        deltas = candidate_metrics['terminal_arrival_delta']
    elif local_improvement == 'off':
        arrive, finish_at = [0.0] * m, [0.0] * m
        for u, route in enumerate(routes):
            time, position = 0.0, tuple(map(float, bases_xy[u][:2]))
            for k in route:
                time += distance(position, stations_xy[k]) / speed
                arrive[k] = time
                time += float(durations[k])
                finish_at[k] = time
                position = tuple(map(float, stations_xy[k][:2]))
        terminal_candidate = [float(arrive[k]) for k in terminal]
        deltas = [candidate - baseline for candidate, baseline in
                  zip(terminal_candidate, terminal_baseline)]
    else:
        raise ValueError("local_improvement must be 'off' or 'task_reassignment'")
    metadata = dict(
        terminal_stations=list(terminal),
        baseline_terminal_arrival=terminal_baseline,
        candidate_terminal_arrival=terminal_candidate,
        pass2_terminal_arrival=pass2_terminal_arrival,
        terminal_arrival_delta=deltas,
        terminal_arrival_mean_abs_delta=(sum(map(abs, deltas)) / n if n else 0.0),
        terminal_arrival_max_abs_delta=(max(map(abs, deltas)) if deltas else 0.0),
        terminal_arrival_mean_delta=(sum(deltas) / n if n else 0.0),
    )
    if improvement_meta is not None:
        metadata['local_improvement'] = improvement_meta
    return routes, arrive, finish_at, metadata


class DecisionCore:
    def __init__(self, mode, stations_xy, durations, base_xy, seed, identity, params,
                 predictor=None, plan=None, schedule=None, map_prior=None):
        if mode not in MODES:
            raise ValueError(f'coordination.mode must be one of {MODES}')
        if mode in ('gru', 'belief_transformer', 'belief_v3', 'privileged') and predictor is None:
            raise ValueError(f'{mode} mode requires a loaded predictor')
        self.mode = mode
        self.jobs = np.asarray(stations_xy, float)
        self.durations = np.asarray(durations, float)
        self.base = np.asarray(base_xy, float)
        self.p = params
        self.predictor = predictor
        if params['distance'] == 'nominal_astar':
            self.router = NominalAStarRouter(map_prior)
            self.distance = self.router.distance
        elif params['distance'] == 'legacy_grid_manhattan':
            self.router = None
            self.distance = grid_distance
        else:
            self.router = None
            self.distance = euclidean
        # Same private tie-break as the legacy allocators (identity is 0-based).
        self.bias = np.random.default_rng(seed + identity * 100003).uniform(0, .015, len(self.jobs))
        self.target = None
        self.last_select = -100.0
        self.selected_at = 0.0
        self.wait_until = -1.0
        self.returning = False
        self.return_triggered_at = None
        self.switches = self.replans = self.maintains = self.waits = self.predicted_conflicts = 0
        self.selections = []
        self.forecasts = {}
        self.belief_intent_probs = None
        self.last_belief_decision_note = None
        self.belief_v3 = None
        self.priv = {}
        self.hold = False
        self.blocked_until = np.full(len(self.jobs), -1.0)
        self.gate_hold_since = None
        self.gate_cooldown_until = -1.0
        self.gate_yields = self.gate_holds = 0
        # Zero-communication opening convention (see team_plan). 'none' keeps
        # the legacy behavior exactly: no route, no penalty.
        self.opening = params.get('opening', 'none')
        if self.opening not in OPENINGS:
            raise ValueError(f'coordination.opening must be one of {OPENINGS}')
        if self.opening != 'none' and plan is None:
            raise ValueError('an opening convention requires the common team plan')
        self.plan = plan
        self.route = list(plan[identity]) if plan is not None else []
        self.foreign = np.ones(len(self.jobs)) if plan is not None else np.zeros(len(self.jobs))
        self.foreign[self.route] = 0.0
        self.penalty = float(params.get('partition_penalty_s', 0.0)) if self.opening == 'partition' else 0.0
        self.opening_pending = self.opening != 'none'
        self.opening_target = None
        # 'partition' takeover of a station on another UAV's route:
        #   'any'      only the partition penalty discourages it;
        #   'schedule' allowed only if this UAV would arrive takeover_margin_s
        #              before the owner's nominal arrival, or the station is
        #              overdue_s past its nominal completion. Otherwise hold.
        self.takeover = params.get('takeover', 'schedule')
        self.ec_selfpub = self.takeover in ('expected_conflict_filter_selfpub', 'expected_conflict_mem_selfpub')
        if self.ec_selfpub:
            self.takeover = self.takeover.replace('_selfpub', '')
        self.lfilt_self = None
        self.ec_filter = self.takeover == 'expected_conflict_filter'
        if self.ec_filter:
            self.takeover = 'expected_conflict'
        self.ec_mem = self.takeover == 'expected_conflict_mem'
        if self.ec_mem:
            self.takeover = 'expected_conflict'
        self.ec_public = self.takeover in ('expected_conflict_pubfilt', 'expected_conflict_pubmem')
        # xinti 2026-12-25: public filter + mutual-visibility evidence (pairwise common knowledge)
        self.ec_mv = self.takeover == 'expected_conflict_mv'
        if self.ec_mv:
            self.ec_public, self.takeover = True, 'expected_conflict_pubfilt'
        self.mv_events = 0
        self.ec_schedpub = self.takeover == 'expected_conflict_schedpub'
        if self.ec_schedpub:
            self.takeover = 'expected_conflict'
        self.ec_veto = self.takeover == 'expected_conflict_pubveto'
        if self.ec_veto:
            self.ec_public, self.takeover = True, 'expected_conflict_pubfilt'
        self.lfilt_priv = None
        self.veto_count = 0
        self.ec_selfpriv = self.takeover == 'expected_conflict_pubselfpriv'
        if self.ec_selfpriv:
            self.ec_public, self.takeover = True, 'expected_conflict_pubfilt'
        if self.takeover == 'expected_conflict_pubfilt':
            self.ec_filter, self.takeover = True, 'expected_conflict'
        if self.takeover == 'expected_conflict_pubmem':
            self.ec_mem, self.takeover = True, 'expected_conflict'
        self.mem = None
        self.lfilt = None
        self.obs_ego = None
        self.obs_dets = []
        self.obs_tracker = None
        if self.takeover not in TAKEOVERS:
            raise ValueError(f'coordination.takeover must be one of {TAKEOVERS}')
        if self.opening == 'partition' and self.takeover in ('schedule', 'expected_conflict') and schedule is None:
            raise ValueError("takeover 'schedule' requires the common schedule times")
        self.arrive, self.finish = (np.asarray(schedule[0]), np.asarray(schedule[1])) if schedule else (None, None)
        self.plan_speed = float(params.get('plan_speed_mps') or params['cost_speed_mps'])
        self.idle = self.takeovers = 0
        # expected_conflict takeover state (set by the allocator: published bases)
        self.team_bases = None
        self.owner = {}
        if plan is not None:
            for u, route in enumerate(plan):
                for k in route:
                    self.owner[int(k)] = u
        self.identity = identity
        self.ec_keep = None
        self.ec_last = -100.0
        self.ec_log = []          # (t, owner, lateness_s, sigma_s, source)
        self.ec_takeover_checks = 0

    # ---------------------------------------------------------------- helpers
    def _own(self, position):
        return np.array([self.distance(position, j) for j in self.jobs])

    def _return_check(self, t, position, done):
        # print("\n========== RETURN CHECK ==========")
        # print("time:", t)
        # print("UAV position:", position)
        # print("Base position:", self.base)
        # print("done:", done)
        # print("==================================\n")
        # xinti 2026-12-23: open layouts have no router (legacy grid / euclidean distance)
        home = (self.router.return_distance(position, self.base) if self.router is not None
                else self.distance(position, self.base))
        due = t + home / self.p['return_speed_mps'] + self.p['return_margin_s'] >= self.p['deadline_s']
        if (due or done.all()) and self.return_triggered_at is None:
            self.return_triggered_at = t
        if due and self.p['early_return'] == 'hold':
            self.returning = True
        if done.all():
            # Legacy order: returning is set before a completed target is cleared.
            # The shared runner stops calling allocators at this point.
            self.returning = True
        return self.returning

    ## DEBUG
    # def _return_check(self, t, position, done):
    #     if done.all():
    #         self.returning = True
    #         if self.return_triggered_at is None:
    #             self.return_triggered_at = t
    #         return self.returning
    #     if self.p['early_return'] == 'log_only':
    #         return self.returning
    #     home = self.distance(position, self.base)
    #     due = (
    #         t
    #         + home / self.p['return_speed_mps']
    #         + self.p['return_margin_s']
    #         >= self.p['deadline_s']
    #     )
    #     if due and self.return_triggered_at is None:
    #         self.return_triggered_at = t
    #     if due and self.p['early_return'] == 'hold':
    #         self.returning = True
    #     return self.returning

    def _forecast(self, t, histories):
        out = {}
        for label, hist in histories.items():
            if len(hist) < 2:
                continue
            times = np.array([h[0] for h in hist], float)
            pos = np.array([h[1] for h in hist], float)
            if self.mode == 'gru':
                try:
                    fut = self.predictor(pos, times)
                except Exception:  # legacy behavior: skip a failed forecast
                    continue
            else:  # cv: last observed displacement, same horizon and spacing
                dt = max(DT, times[-1] - times[-2])
                v = (pos[-1] - pos[-2]) / dt
                fut = pos[-1] + v * DT * np.arange(1, HORIZON + 1)[:, None]
            if self.p['stale_forecast'] == 'truncate':
                # A forecast made from an old sample is not a new forecast: keep
                # only the steps that are still in the future.
                when = times[-1] + DT * np.arange(1, len(fut) + 1)
                fut = fut[when > t + 1e-9]
                if not len(fut):
                    continue
            out[label] = np.asarray(fut, float)
        return out

    def _scores(self, position, available, histories, forecasts):
        scores = np.zeros(len(self.jobs))
        own = np.asarray(position[:2])
        if self.mode == 'none':
            return scores
        if self.mode == 'position':
            for hist in histories.values():
                if not hist:
                    continue
                latest = hist[-1][1]
                for k in available:
                    d = np.linalg.norm(latest - self.jobs[k])
                    if d < 1.2:
                        scores[k] += 1.0
                    if d + 0.25 < np.linalg.norm(own - self.jobs[k]):
                        scores[k] += 0.5
            return scores
        if self.mode == 'trajectory':
            for hist in histories.values():
                if len(hist) < 2:
                    continue
                latest, old = hist[-1][1], hist[0][1]
                elapsed = max(0.25, hist[-1][0] - hist[0][0])
                for k in available:
                    job = self.jobs[k]
                    progress = (np.linalg.norm(old - job) - np.linalg.norm(latest - job)) / elapsed
                    if progress > 0.15 and np.linalg.norm(latest - job) < 3.0:
                        scores[k] += 0.8 + 0.4 * min(1.0, progress)
                    if np.linalg.norm(latest - job) < 1.0:
                        scores[k] += 0.5
            return scores
        radius = self.p['conflict_radius']
        for fut in forecasts.values():
            for k in available:
                job = self.jobs[k]
                if np.linalg.norm(fut[-1] - job) < 1.0:
                    scores[k] += 1.0
                near_job = np.min(np.linalg.norm(fut - job, axis=1))
                if near_job < radius * 0.7:
                    scores[k] += 0.3
                if self.target is not None and k == self.target:
                    if np.min(np.linalg.norm(fut - own, axis=1)) < radius and near_job < 1.2:
                        scores[k] += 0.45
        return scores

    def _belief_forecast(self, t, position, histories, done):
        tracks = getattr(self.predictor, 'latest_tracks', None)
        result = self.predictor(t, position, histories, done, tracks=tracks)
        self.belief_intent_probs = result.get('intent_probs')
        return result.get('forecasts', {})

    def _eligible(self, t, position, available):
        own = set(self.route)
        keep = []
        for k in available:
            if k in own or k == self.target:
                keep.append(k)
                continue
            eta = t + self.distance(position, self.jobs[k]) / self.plan_speed
            early = eta + self.p['takeover_margin_s'] <= self.arrive[k]
            overdue = t >= self.finish[k] + self.p['overdue_s']
            belief_abandoned = False
            if (self.mode == 'belief_transformer' and self.belief_intent_probs is not None
                    and k < self.belief_intent_probs.shape[1]):
                max_prob = float(self.belief_intent_probs[:, k].max())
                if t >= self.arrive[k] - self.p['takeover_margin_s'] and max_prob < 0.25:
                    belief_abandoned = True
                    self.last_belief_decision_note = f'belief_takeover_station_{k}'
            if early or overdue or belief_abandoned:
                keep.append(k)
        return keep

    # ------------------------------------------- expected-conflict takeover
    def _prior_xy(self, u, when):
        """Nominal xy of teammate u at schedule time `when` (public plan only)."""
        route = self.plan[u]
        prev = np.asarray(self.team_bases[u][:2], float)
        t_prev = 0.0
        for k in route:
            nxt = self.jobs[k]
            a, f = float(self.arrive[k]), float(self.finish[k])
            if when <= a:
                alpha = min(1.0, max(0.0, (when - t_prev) / max(1e-6, a - t_prev)))
                return prev + alpha * (nxt - prev)
            if when <= f:
                return nxt.copy()
            prev, t_prev = nxt, f
        return prev.copy()

    def _phase_lateness(self, u, xy, t):
        """Smallest schedule lag d >= 0 whose nominal position matches xy."""
        lags = np.arange(0.0, t + 1e-6, 0.5)
        if not len(lags):
            return 0.0, np.inf
        pts = np.array([self._prior_xy(u, t - d) for d in lags])
        err = np.linalg.norm(pts - np.asarray(xy, float)[None], axis=1)
        score = err + 0.02 * lags
        i = int(np.argmin(score))
        return float(lags[i]), float(err[i])

    def _filter_init(self):
        from .lateness_filter import LatenessFilter
        knots, routes = {}, {}
        for u, route in enumerate(self.plan):
            if u == self.identity and not self.ec_public:
                continue
            base = np.asarray(self.team_bases[u][:2], float)
            ts, xy = [0.0], [base]
            for k in route:
                ts += [float(self.arrive[k]), float(self.finish[k])]
                xy += [self.jobs[k][:2], self.jobs[k][:2]]
            if route:
                ts.append(ts[-1] + float(np.abs(xy[-1] - base).sum()) / 0.45)
                xy.append(base)
            knots[u] = (np.array(ts), np.array(xy, float))
            routes[u] = [(k, float(self.finish[k])) for k in route]
        if getattr(self, 'ec_selfpub', False) and self.lfilt_self is None:
            me = self.identity
            base = np.asarray(self.team_bases[me][:2], float)
            ts, xy = [0.0], [base]
            for k in self.plan[me]:
                ts += [float(self.arrive[k]), float(self.finish[k])]
                xy += [self.jobs[k][:2], self.jobs[k][:2]]
            if self.plan[me]:
                ts.append(ts[-1] + float(np.abs(xy[-1] - base).sum()) / 0.45)
                xy.append(base)
            self.lfilt_self = LatenessFilter({me: (np.array(ts), np.array(xy, float))},
                                             dt=float(self.p['sample_period_s']),
                                             routes={me: [(k, float(self.finish[k])) for k in self.plan[me]]},
                                             overdue_s=float(self.p['overdue_s']), use_vision=0.0)
        self.lfilt = LatenessFilter(knots, dt=float(self.p['sample_period_s']), routes=routes,
                                    overdue_s=float(self.p['overdue_s']),
                                    use_vision=0.0 if self.ec_public else 1.0)

    def _filter_step(self, t, done):
        if self.lfilt is None:
            self._filter_init()
        ego = self.obs_ego
        if ego is None:
            return
        q = ego[3:7]
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        assigned = None
        if self.mode == 'belief_v3' and self.obs_dets and self.obs_tracker is not None:
            res = self.belief_v3 = self.predictor.predict(t, done)
            if res is not None:
                assigned = {}
                vis = set(self.obs_tracker.visible)
                ids = res['track_ids']
                for r, u in enumerate(res['others']):
                    j = int(np.argmax(res['pointer'][r]))
                    if j < len(ids) and res['pointer'][r][j] > 0.5 and ids[j] in vis:
                        tr = self.obs_tracker.tracks.get(ids[j])
                        if tr is not None:
                            assigned[u] = np.asarray(tr.position[:2], float)
        self.lfilt.step(t, ego[:2], yaw, self.obs_dets, done, assigned)
        if self.ec_mv:
            self._mv_step(t, np.asarray(ego[:2], float), yaw)
        if getattr(self, 'ec_veto', False):
            if self.lfilt_priv is None:
                from .lateness_filter import LatenessFilter
                kn = {u: v for u, v in self.lfilt.knots.items() if u != self.identity}
                rt = {u: v for u, v in self.lfilt.routes.items() if u != self.identity}
                self.lfilt_priv = LatenessFilter(kn, dt=float(self.p['sample_period_s']), routes=rt,
                                                 overdue_s=float(self.p['overdue_s']), use_vision=1.0)
            self.lfilt_priv.step(t, ego[:2], yaw, self.obs_dets, done, None)

    def _mv_step(self, t, ego_xy, yaw):
        """Mutual visibility -> pairwise common knowledge (xinti 2026-12-25).

        If this UAV sees teammate u at close range (r < R) while itself standing inside
        u's view cone (u's yaw taken as the shared nominal heading +X), then u almost
        surely saw it too, and both know it. Both then fold the SAME encounter into
        their public filter: u's position (here: the detection; at u: its own pose) and
        this UAV's position (here: own pose; at u: its detection). Nothing else private
        enters, so the two remain consistent with each other."""
        import os
        rmax = float(os.environ.get('NAVRL_MV_R', '1.5'))
        half = np.radians(float(os.environ.get("NAVRL_MV_HALF_FOV", "80")))
        lf = self.lfilt
        sig = lf.sigma_m
        me = self.identity
        for z in self.obs_dets:
            z = np.asarray(z, float)[:2]
            rel = ego_xy - z
            r = float(np.linalg.norm(rel))
            if r >= rmax or abs(np.arctan2(rel[1], rel[0])) > half:
                continue
            best, bu = 0.0, None
            for u in lf.move:
                if u == me:
                    continue
                w = lf.move[u] + lf.stall[u]
                lk = float(w @ np.exp(-0.5 * (np.linalg.norm(lf.positions(u, t) - z, axis=1) / sig) ** 2))
                if lk > best:
                    best, bu = lk, u
            if bu is None or best < 1e-3:
                continue
            lf._update(bu, np.exp(-0.5 * (np.linalg.norm(lf.positions(bu, t) - z, axis=1) / sig) ** 2) + 1e-6)
            lf._update(me, np.exp(-0.5 * (np.linalg.norm(lf.positions(me, t) - ego_xy, axis=1) / sig) ** 2) + 1e-6)
            self.mv_events += 1

    def _mem_step(self, t, done):
        if self.mem is None:
            from .mem_online import MemEstimator
            self._filter_init()
            owner = np.full(len(self.jobs), -1)
            for u, r in enumerate(self.plan):
                for k in r:
                    owner[k] = u
            self.mem = MemEstimator(self.lfilt.knots, owner, [float(self.finish[k]) for k in range(len(self.jobs))],
                                    self.identity, public=self.ec_public)
        if self.obs_ego is not None:
            self.mem.push(t, self.obs_ego, self.obs_dets, done)

    def _team_state(self, t, position, histories, done):
        """{uav: (xy, lateness_s, sigma_s, source)} for every UAV, self included.

        The estimate is the only thing that differs between arms; the claim rule
        that consumes it is identical."""
        p = self.p
        out = {}
        others = [u for u in range(len(self.plan)) if u != self.identity]
        if getattr(self, 'ec_schedpub', False):
            return {u: (self._prior_xy(u, t), 0.0, float(p.get('ec_sigma_schedule_s', 6.0)), 'schedule_all')
                    for u in range(len(self.plan))}
        if self.ec_mem and self.mem is not None:
            est = self.mem.estimate(t)
            for u in others:
                d = max(0.0, est[u])
                out[u] = (self.lfilt.lag_xy(u, t, d), d, 2.0, 'mem')
        elif self.ec_filter and self.lfilt is not None:
            for u in others:
                med, sd, _, _ = self.lfilt.estimate(u)
                out[u] = (self.lfilt.lag_xy(u, t, med), med, sd, 'filter')
        elif self.mode == 'privileged':
            self.priv = self.predictor.teammates()
            for u in others:
                e = self.priv.get(u)
                if e and e['hist']:
                    xy = np.asarray(e['hist'][-1][1], float)
                    d, _ = self._phase_lateness(u, xy, t)
                    out[u] = (xy, d, float(p.get('ec_sigma_priv_s', 1.0)), 'truth')
        elif self.mode == 'belief_v3':
            res = self.belief_v3 = self.predictor.predict(t, done)
            if res is not None:
                for r, u in enumerate(res['others']):
                    xy = np.asarray(res['mean'][r, 0, :2], float)
                    d, err = self._phase_lateness(u, xy, t)
                    out[u] = (xy, d, float(p.get('ec_sigma_belief_s', 3.0)) + err / self.plan_speed, 'belief')
        elif self.mode == 'cv':
            fits = []
            for label, hist in histories.items():
                if not hist:
                    continue
                age = t - hist[-1][0]
                for u in others:
                    d, err = self._phase_lateness(u, hist[-1][1], t)
                    fits.append((err, u, label, d, age, np.asarray(hist[-1][1], float)))
            used_u, used_l = set(), set()
            for err, u, label, d, age, xy in sorted(fits, key=lambda x: x[:2]):
                if u in used_u or label in used_l or err > 1.0:
                    continue
                used_u.add(u); used_l.add(label)
                out[u] = (xy, d, float(p.get('ec_sigma_cv_s', 2.0)) + 0.5 * age, 'track')
        for u in others:
            if u not in out:
                out[u] = (self._prior_xy(u, t), 0.0, float(p.get('ec_sigma_schedule_s', 6.0)), 'schedule')
        if self.ec_public and not getattr(self, 'ec_selfpriv', False) and (self.mem is not None or self.lfilt is not None):
            u = self.identity
            if self.mem is not None and self.ec_mem:
                d = max(0.0, self.mem.estimate(t)[u])
            else:
                d = self.lfilt.estimate(u)[0]
            out[u] = (self.lfilt.lag_xy(u, t, d), d, 0.0, 'public_self')
            return out
        if getattr(self, 'ec_selfpub', False) and self.lfilt_self is not None:
            u = self.identity
            d = self.lfilt_self.estimate(u)[0]
            out[u] = (self.lfilt_self.lag_xy(u, t, d), d, 0.0, 'public_self')
            return out
        own = np.asarray(position[:2], float)
        d_own, _ = self._phase_lateness(self.identity, own, t)
        out[self.identity] = (own, d_own, 0.0, 'self')
        return out

    def _claims(self, t, state, done):
        """Greedy, identical on every UAV: station -> claimant.

        Owners bid their (lateness-shifted) schedule ETA for each remaining own
        station; a UAV whose own route is finished bids travel time + ec_gain_s
        for any open station and may hold one claim. Lowest bid wins; ties by UAV
        index. Overdue stations drop the owner's bid."""
        gain = float(self.p.get('ec_gain_s', 5.0))
        speed = self.plan_speed
        open_k = [k for k in range(len(self.jobs)) if not done[k]]
        bids = []
        free = []
        for u, route in enumerate(self.plan):
            xy, d, _, _ = state[u]
            rem = [k for k in route if not done[k]]
            if not rem:
                free.append(u)
            for k in rem:
                if t >= self.finish[k] + self.p['overdue_s']:  # symmetric: owners drop it too
                    continue
                travel = t + self.distance(xy, self.jobs[k]) / speed
                bids.append((max(travel, float(self.arrive[k]) + d), u, k, True))
        for u in free:
            xy = state[u][0]
            for k in open_k:
                # no private stickiness: every UAV must be able to reproduce every bid
                bids.append((t + self.distance(xy, self.jobs[k]) / speed + gain, u, k, False))
        claim, busy = {}, set()
        for eta, u, k, owner in sorted(bids, key=lambda b: (b[0], b[1], b[2])):
            if k in claim or (not owner and u in busy):
                continue
            claim[k] = u
            if not owner:
                busy.add(u)
        return claim

    def _eligible_ec(self, t, position, histories, done, available):
        """Stations this UAV claims under the shared greedy rule."""
        if self.ec_keep is not None and t - self.ec_last < self.p['decision_interval_s']:
            return [k for k in self.ec_keep if k in available]
        self.ec_last = t
        state = self._team_state(t, position, histories, np.asarray(done, bool))
        for u, (xy, d, s, src) in state.items():
            if u != self.identity:
                self.ec_log.append((round(t, 2), u, round(d, 2), round(s, 2), src))
        claim = self._claims(t, state, np.asarray(done, bool))
        self.ec_takeover_checks += 1
        keep = [k for k in available if claim.get(k) == self.identity]
        if getattr(self, 'ec_veto', False) and self.lfilt_priv is not None:
            priv = {}
            for u in state:
                if u == self.identity:
                    own = np.asarray(position[:2], float)
                    priv[u] = (own, self._phase_lateness(u, own, t)[0], 0.0, 'self')
                else:
                    med = self.lfilt_priv.estimate(u)[0]
                    priv[u] = (self.lfilt_priv.lag_xy(u, t, med), med, 0.0, 'private')
            pclaim = self._claims(t, priv, np.asarray(done, bool))
            vetoed = [k for k in keep if pclaim.get(k) != self.identity]
            self.veto_count += len(vetoed)
            keep = [k for k in keep if k not in vetoed]
        self.ec_keep = list(keep)
        return keep

    def _commit(self, t, best):
        if best != self.target:
            if self.foreign[best] > 0:
                self.takeovers += 1
            if self.target is not None:
                self.switches += 1
            self.target = best
            self.selected_at = t
            self.selections.append((t, best))
        return self.target

    # ----------------------------------------------------------------- choose
    def choose(self, t, position, histories, done):
        done = np.asarray(done, bool)
        if self.ec_filter:
            self._filter_step(t, done)
        if self.ec_mem:
            self._mem_step(t, done)
        if getattr(self, 'ec_selfpub', False) and self.lfilt_self is not None:
            self.lfilt_self.step(t, position[:2], 0.0, [], done, None)
        if self._return_check(t, position, done):
            return None
        if self.target is not None and done[self.target]:
            self.target = None
        available = [k for k in range(len(self.jobs)) if not done[k]]
        if not available:
            return self.target
        self.hold = False
        if self.p.get('yield_gate', 'off') == 'on':
            blocked = [k for k in available if self.blocked_until[k] > t]
            if blocked and len(blocked) < len(available):
                available = [k for k in available if k not in blocked]
            if self.target in blocked and self.target not in available:
                self.target = None
        if self.opening_pending:
            self.opening_pending = False
            first = next((k for k in self.route if k in available), None)
            if first is not None:
                self.opening_target = first
                self.last_select = t
                return self._commit(t, first)
        if self.opening == 'partition' and self.takeover == 'expected_conflict':
            available = self._eligible_ec(t, position, histories, done, available)
            if not available:
                self.idle += 1
                if self.target is not None:
                    self.target = None
                return None
        if self.opening == 'partition' and self.takeover == 'schedule':
            available = self._eligible(t, position, available)
            if not available:
                self.idle += 1
                if self.target is not None:
                    self.target = None
                return None
        if self.mode in LEGACY:
            return self._choose_legacy(t, position, histories, available)
        target = self._choose_same_rule(t, position, histories, available, done)
        if self._gate(t, position, histories, done):
            self.hold = True
        elif self.target is None and self.p.get('yield_gate', 'off') == 'on':
            # yielded: decide again now among the stations that are not blocked
            avail = [k for k in available if self.blocked_until[k] <= t]
            if avail:
                target = self._choose_same_rule(t, position, histories, avail, done)
            else:
                self.hold = True
        return self.target

    def _predict_peers(self, t, position, histories, done):
        if self.mode in ('gru', 'cv'):
            return self._forecast(t, histories)
        if self.mode == 'belief_transformer':
            return self._belief_forecast(t, position, histories, done)
        if self.mode == 'belief_v3':
            res = self.belief_v3 = self.predictor.predict(t, done)
            if res is None:
                return {}
            return {f'track{s}': res['track_traj'][s, :, :2].astype(float)
                    for s, ok in enumerate(res['track_ok']) if ok}
        if self.mode == 'privileged':
            self.priv = self.predictor.teammates()
            out = {}
            for u, e in self.priv.items():
                h = list(e['hist'])
                if len(h) < 2:
                    continue
                (t0, p0), (t1, p1) = h[-2], h[-1]
                v = (p1 - p0) / max(DT, t1 - t0)
                out[f'uav{u}'] = p1 + v * DT * np.arange(1, HORIZON + 1)[:, None]
            return out
        return {}

    # ------------------------------------------------------------ E5 gate
    def _peer_picture(self, t, position, histories, done):
        """[(traj (F,2), station_probs or None, eta_scale)] for the gate."""
        peers = []
        if self.mode == 'cv':
            for fut in self._forecast(t, histories).values():
                peers.append((np.asarray(fut, float), None))
        elif self.mode == 'belief_v3':
            res = self.belief_v3 = self.predictor.predict(t, done)
            if res is None:
                return peers
            P, K = res['track_traj'].shape[0], len(self.jobs)
            for r in range(len(res['others'])):
                w = res['pointer'][r]
                if w[:P].max() >= 0.5:           # it is one of my tracks: use that track's path
                    j = int(w[:P].argmax())
                    traj = res['track_traj'][j, :, :2]
                else:                             # unseen: identity-level mean path
                    traj = res['mean'][r, :, :2]
                peers.append((np.asarray(traj, float), res['intent'][r, :K]))
        elif self.mode == 'privileged':
            self.priv = self.predictor.teammates()
            for u, e in self.priv.items():
                h = list(e['hist'])
                if len(h) < 2:
                    continue
                (t0, p0), (t1, p1) = h[-2], h[-1]
                v = (p1 - p0) / max(DT, t1 - t0)
                probs = np.zeros(len(self.jobs))
                if e.get('target') is not None:
                    probs[e['target']] = 1.0
                peers.append((p1 + v * DT * np.arange(1, HORIZON + 1)[:, None], probs))
        return peers

    def _gate(self, t, position, histories, done):
        """Returns True when this UAV should hover for this sample."""
        if self.p.get('yield_gate', 'off') != 'on' or self.target is None or self.returning:
            return False
        own = np.asarray(position[:2], float)
        peers = self._peer_picture(t, position, histories, done)
        if not peers:
            self.gate_hold_since = None
            return False
        speed = self.p.get('cost_speed_mps', 0.6)
        k = self.target
        job = self.jobs[k]
        d_me = float(self.distance(own, job)) if self.router is not None else float(np.linalg.norm(own - job))
        # 1. duplicate yield - only when there is somewhere else to go; yielding the last
        #    open station makes both UAVs back off forever (after-you deadlock)
        alts = [j for j in range(len(self.jobs)) if not done[j] and j != k and self.blocked_until[j] <= t]
        if d_me > 0.6 and alts:
            claim = 0.0
            for traj, probs in peers:
                d_r = float(np.linalg.norm(traj[0] - job))
                heading = probs[k] if probs is not None else float(
                    np.linalg.norm(traj[-1] - job) < 1.0 or d_r < 0.6)
                if heading > 0.05 and d_r / speed + self.p.get('yield_margin_s', 1.0) < d_me / speed:
                    claim += heading
            if claim >= self.p.get('yield_threshold', 0.5):
                self.blocked_until[k] = t + self.p.get('yield_block_s', 4.0)
                self.gate_yields += 1
                self.target = None
                self.last_select = -100.0
                return False
        # 2. path hold
        if t < self.gate_cooldown_until or d_me < 0.6:
            return False
        steps = np.arange(1, HORIZON + 1) * DT
        if self.router is not None:   # warehouse: walk the nominal A* polyline
            line = np.asarray(self.router.polyline(own, job), float)[:, :2]
            if len(line) < 2:
                line = np.stack([own, job])
            seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            s_ = np.minimum(steps * speed, cum[-1])
            mine = np.stack([np.interp(s_, cum, line[:, 0]), np.interp(s_, cum, line[:, 1])], axis=1)
        else:
            direction = (job - own) / max(d_me, 1e-6)
            mine = own + direction * np.minimum(steps * speed, d_me)[:, None]
        clear = self.p.get('gate_clearance_m', 0.9)
        conflict = False
        for traj, _ in peers:
            traj = traj[:HORIZON]
            n = min(len(traj), len(mine))
            gap = np.linalg.norm(mine[:n] - traj[:n], axis=1)
            i = int(gap.argmin())
            if gap[i] >= clear:
                continue
            slow = np.linalg.norm(traj[-1] - traj[0]) / max(DT, DT * (len(traj) - 1)) < 0.15
            meet = mine[i]
            if slow or np.linalg.norm(traj[0] - meet) <= np.linalg.norm(own - meet):
                conflict = True
                break
        if not conflict:
            self.gate_hold_since = None
            return False
        if self.gate_hold_since is None:
            self.gate_hold_since = t
        if t - self.gate_hold_since > self.p.get('gate_max_hold_s', 6.0):
            self.gate_cooldown_until = t + self.p.get('gate_cooldown_s', 3.0)
            self.gate_hold_since = None
            return False
        self.gate_holds += 1
        return True

    def _contention(self, position, available):
        """Expected number of teammates that will reach station k before me."""
        c = np.zeros(len(self.jobs))
        own = np.asarray(position[:2], float)
        sig = lambda x: 1.0 / (1.0 + math.exp(-x / 0.75))
        if self.mode == 'belief_v3' and self.belief_v3 is not None:
            res, K = self.belief_v3, len(self.jobs)
            for r in range(len(res['others'])):
                probs, later = res['intent'][r, :K], res['mean'][r, -1, :2]
                for k in available:
                    if probs[k] >= 0.05:
                        c[k] += probs[k] * sig(np.linalg.norm(own - self.jobs[k]) - np.linalg.norm(later - self.jobs[k]))
        elif self.mode == 'privileged':
            for e in self.priv.values():
                k = e.get('target')
                if k is None or k not in available or not e['hist']:
                    continue
                c[k] += sig(np.linalg.norm(own - self.jobs[k]) - np.linalg.norm(e['hist'][-1][1] - self.jobs[k]))
        return c

    def _choose_same_rule(self, t, position, histories, available, done=None):
        if t < self.wait_until:
            self.waits += 1
            return self.target  # legacy wait keeps flying to the current target
        if t - self.last_select < self.p['decision_interval_s']:
            return self.target
        self.last_select = t
        own = self._own(position)
        cost = own / self.p['cost_speed_mps'] + self.durations + self.bias + self.penalty * self.foreign
        forecasts = self._predict_peers(t, position, histories, done)
        self.forecasts = forecasts
        conflict = self._scores(position, available, histories, forecasts)
        if self.mode == 'belief_transformer' and self.belief_intent_probs is not None:
            k_count = len(self.jobs)
            peer_station_probs = self.belief_intent_probs[:, :k_count]
            max_peer_prob = peer_station_probs.max(axis=0)
            for k in available:
                if max_peer_prob[k] >= 0.5:
                    conflict[k] += float(max_peer_prob[k])
                    self.last_belief_decision_note = f'intent_contention_station_{k}'
        if self.mode in ('belief_v3', 'privileged'):
            conflict = conflict + self.p.get('contention_gain', 2.0) * self._contention(position, available)
        if conflict.sum() > 0:
            self.predicted_conflicts += 1
        cost = cost + self.p['conflict_cost'] * conflict
        best = min(available, key=lambda k: cost[k])
        if self.target in available:
            strong = conflict[self.target] >= self.p['strong_threshold']
            clearly_better = cost[best] + self.p['margin'] < cost[self.target]
            in_hold = (t - self.selected_at) < self.p['hold_s']
            if own[self.target] < 0.45:
                best = self.target
                self.maintains += 1
            elif in_hold and not (strong and clearly_better):
                best = self.target
                self.maintains += 1
            elif strong and clearly_better:
                job = self.jobs[self.target]
                my_d = float(np.linalg.norm(np.asarray(position[:2]) - job))
                if self.mode in ('gru', 'cv'):
                    closer = any(np.linalg.norm(f[min(2, len(f) - 1)] - job) + 0.5 < my_d
                                 for f in forecasts.values())
                else:
                    closer = any(np.linalg.norm(h[-1][1] - job) + 0.5 < my_d
                                 for h in histories.values() if h)
                if closer and my_d > 1.5:
                    if t - self.selected_at < self.p['hold_s'] * 0.5:
                        self.wait_until = t + self.p['wait_s']
                        self.waits += 1
                        best = self.target
                        self.maintains += 1
                    else:
                        self.replans += 1
                else:
                    self.replans += 1
            else:
                best = self.target
                self.maintains += 1
        return self._commit(t, best)

    def _choose_legacy(self, t, position, histories, available):
        if self.target is not None and self.mode == 'legacy_nearest':
            return self.target
        if t - self.last_select < self.p['decision_interval_s']:
            return self.target
        self.last_select = t
        own = self._own(position)
        cost = own / self.p['cost_speed_mps'] + self.durations + self.bias + self.penalty * self.foreign
        unavailable = [k for k in range(len(self.jobs)) if k not in available]
        for hist in histories.values():
            latest = hist[-1][1]
            pd = self._own(latest)
            logits = -.08 * pd
            if self.mode == 'legacy_trajectory' and len(hist) >= 2:
                old = hist[0]
                elapsed = max(.25, t - old[0])
                progress = (self._own(old[1]) - pd) / elapsed
                logits = 5 * progress - .08 * pd
            logits[unavailable] = -1e6
            if self.mode == 'legacy_position':
                cost += 8 * (pd < own - .25).astype(float)
            elif self.mode == 'legacy_trajectory':
                weights = np.exp(logits - np.max(logits))
                weights /= max(1e-9, weights.sum())
                cost += 12 * weights * np.where(pd < own - .25, 1., .25)
        best = min(available, key=lambda k: cost[k])
        return self._commit(t, best)
