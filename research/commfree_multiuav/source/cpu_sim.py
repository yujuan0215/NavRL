"""CPU kinematic multi-UAV allocation episode (shared rules, no Isaac)."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from allocation import Allocator, scene
from explore import cell, xy, bfs, path_to, W, H
from world_model import DT, HIST

SPEED = 0.8
YAW_RATE = math.pi / 2
SERVICE_RADIUS = 0.3
HEADING_TOL = math.radians(30)
SAFE_GAP = 0.50  # soft separation preference
PEER_CLEAR = 0.35
Z = 1.2
# CPU kinematics are not Isaac contact physics. Do not hard-terminate on proximity;
# report collision_seconds / min_gap and reserve hard safety claims for Isaac.


def service_ok(pos, yaw, job_xy, assigned: bool) -> bool:
    """Docking: once inside the service radius, heading lock is not required."""
    if not assigned:
        return False
    d = float(np.linalg.norm(np.asarray(pos)[:2] - job_xy))
    if d >= SERVICE_RADIUS:
        return False
    if d < 0.15:
        return True
    desired = math.atan2(job_xy[1] - pos[1], job_xy[0] - pos[0])
    err = abs((yaw - desired + math.pi) % (2 * math.pi) - math.pi)
    return err <= HEADING_TOL


class CpuAllocator(Allocator):
    """Same task selection; softer peer inflation so open-field CPU kinematics do not deadlock."""

    def navigate(self, t, position, peers):
        target = (
            self.base
            if self.returning
            else (
                np.asarray(self.jobs[self.target]["position"])
                if self.target is not None
                else np.asarray(position)[:2]
            )
        )
        here = cell(position[:2])
        dest = cell(target)
        if np.linalg.norm(np.asarray(position)[:2] - target) < 0.15:
            if self.returning:
                self.done = True
            return target, math.pi / 2
        nav = self.free.copy()
        for p in peers:
            q = np.asarray(p["position"])[:2]
            c = cell(q)
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    z = (c[0] + dx, c[1] + dy)
                    if 0 <= z[0] < W and 0 <= z[1] < H and np.linalg.norm(xy(z) - q) < PEER_CLEAR:
                        nav[z] = False
        nav[here] = True
        if self.dest != dest or not self.path or t - self.path_at >= 1.0 or any(not nav[q] for q in self.path):
            _, parent = bfs(nav, here)
            self.path = path_to(parent, here, dest)
            self.dest = dest
            self.path_at = t
        if not self.path:
            # Direct fallback prevents permanent peer-block deadlocks.
            delta = np.asarray(target) - np.asarray(position)[:2]
            return target, (math.atan2(delta[1], delta[0]) if np.linalg.norm(delta) > 1e-6 else math.pi / 2)
        dd = [np.linalg.norm(np.asarray(position)[:2] - xy(q)) for q in self.path]
        nearest = int(np.argmin(dd))
        if dd[nearest] < 0.18:
            self.path = self.path[nearest + 1 :]
        if not self.path:
            delta = np.asarray(target) - np.asarray(position)[:2]
            return target, (math.atan2(delta[1], delta[0]) if np.linalg.norm(delta) > 1e-6 else math.pi / 2)
        wp = xy(self.path[0])
        delta = wp - np.asarray(position)[:2]
        heading = (
            math.pi / 2
            if np.linalg.norm(np.asarray(position)[:2] - target) < 0.8
            else math.atan2(delta[1], delta[0])
        )
        return wp, heading


def _step_pose(pos, yaw, waypoint, heading_cmd, dt=DT):
    pos = np.asarray(pos, dtype=float).copy()
    target_yaw = heading_cmd
    err = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
    yaw = yaw + float(np.clip(err, -YAW_RATE * dt, YAW_RATE * dt))
    delta = np.asarray(waypoint[:2], dtype=float) - pos[:2]
    dist = float(np.linalg.norm(delta))
    if dist > 1e-6:
        step = min(SPEED * dt, dist)
        pos[:2] = pos[:2] + delta / dist * step
    pos[2] = Z
    return pos, yaw


def count_aba(selections: list[tuple[float, int]], window: float = 6.0) -> int:
    """Count A-B-A target cycles within a time window (stability definition)."""
    cycles = 0
    for i in range(len(selections) - 2):
        for k in range(i + 2, len(selections)):
            a, b, c = selections[i], selections[i + 1], selections[k]
            if c[0] - a[0] > window:
                break
            if a[1] == c[1] and a[1] != b[1]:
                cycles += 1
                break
    return cycles


def run_episode(
    seed: int,
    method: str,
    condition: str = "normal",
    deadline: float = 120.0,
    agents: int = 4,
    allocator_factory: Callable | None = None,
    record_trace: bool = True,
) -> dict:
    dynamic = condition == "dynamic"
    free, rects, bases, jobs = scene("open", agents, seed, dynamic=dynamic)
    n, k = agents, len(jobs)
    if allocator_factory is None:
        actors = [CpuAllocator(i, free, jobs, bases[i], method, seed) for i in range(n)]
    else:
        # factory(free, jobs, bases, seed) -> list[Allocator]
        actors = allocator_factory(free, jobs, bases, seed)
        assert len(actors) == n
    positions = np.array([[*bases[i], Z] for i in range(n)], float)
    yaws = np.full(n, math.pi / 2)
    dwell = np.zeros((n, k))
    interruptions = np.zeros(n, int)
    done = np.zeros(k, bool)
    finished = np.full(k, np.nan)
    duplicate_seconds = 0.0
    collision_seconds = 0.0
    travel = np.zeros(n)
    prev = positions.copy()
    min_gap = 100.0
    safety = None
    trace = []
    ticks = int(deadline / DT)

    for tick in range(ticks):
        t = tick * DT
        # Visibility: open field, 20 m, treat all peers visible.
        packets = []
        observations = []
        for i in range(n):
            peers = [
                dict(track=j, position=positions[j].tolist())
                for j in range(n)
                if j != i and np.linalg.norm(positions[j] - positions[i]) <= 20
            ]
            taskobs = {
                kk: bool(done[kk])
                for kk in range(k)
                if t >= jobs[kk]["release"]
                and np.linalg.norm(np.asarray(jobs[kk]["position"]) - positions[i, :2]) <= 20
            }
            packets.append(peers)
            observations.append(taskobs)

        targets = []
        goals = []
        headings = []
        for i, a in enumerate(actors):
            a.choose(t, positions[i], packets[i], observations[i], deadline)
            targets.append(a.target)
            goal, heading = a.navigate(t, positions[i], packets[i])
            goals.append(goal)
            headings.append(heading)

        counts = {}
        for tgt in targets:
            if tgt is not None:
                counts[tgt] = counts.get(tgt, 0) + 1
        duplicate_seconds += DT * sum(max(0, v - 1) for v in counts.values())

        soft = False
        for i in range(n):
            for j in range(i + 1, n):
                gap = float(np.linalg.norm(positions[i, :2] - positions[j, :2]))
                min_gap = min(min_gap, gap)
                if gap < SAFE_GAP:
                    soft = True
        if soft:
            collision_seconds += DT

        for i, a in enumerate(actors):
            for kk, job in enumerate(jobs):
                if done[kk] or t < job["release"]:
                    continue
                good = service_ok(positions[i], yaws[i], job["position"], a.target == kk)
                if dwell[i, kk] > 0 and not good:
                    interruptions[i] += 1
                dwell[i, kk] = dwell[i, kk] + DT if good else 0.0
                if dwell[i, kk] >= job["duration"]:
                    done[kk] = True
                    finished[kk] = t
                    dwell[i, kk] = 0.0

        if record_trace:
            trace.append(
                dict(
                    t=t,
                    positions=positions.tolist(),
                    yaw=yaws.tolist(),
                    targets=targets,
                    visible=[[p["track"] for p in q] for q in packets],
                    observed_done=[dict(o) for o in observations],
                    done=done.tolist(),
                    returning=[a.returning for a in actors],
                    switches=[a.switches for a in actors],
                )
            )

        if done.all() and all(a.done for a in actors):
            break

        for i in range(n):
            # Soft repulsive nudge from close peers (CPU stand-in for local avoidance).
            rep = np.zeros(2)
            for j in range(n):
                if i == j:
                    continue
                delta = positions[i, :2] - positions[j, :2]
                dist = float(np.linalg.norm(delta))
                if 1e-6 < dist < SAFE_GAP:
                    rep += delta / dist * (SAFE_GAP - dist) * 1.5
            goal_i = np.asarray(goals[i][:2], float) + rep
            positions[i], yaws[i] = _step_pose(positions[i], yaws[i], goal_i, headings[i])
            travel[i] += float(np.linalg.norm(positions[i, :2] - prev[i, :2]))
            prev[i] = positions[i]

    returned = [bool(a.done) for a in actors]
    selections = [sel for a in actors for sel in a.selections]
    aba = sum(count_aba(a.selections) for a in actors)
    result = dict(
        seed=seed,
        scene="open",
        agents=n,
        method=method,
        condition=condition,
        jobs=k,
        completed=int(done.sum()),
        completion_fraction=float(done.mean()),
        returned=returned,
        safety_failure=safety,
        success=bool(done.all() and all(returned) and safety is None),
        seconds=float(tick * DT),
        deadline=deadline,
        makespan=float(np.nanmax(finished)) if done.all() else None,
        duplicate_assignment_seconds=float(duplicate_seconds),
        service_interruptions=int(interruptions.sum()),
        switches=int(sum(a.switches for a in actors)),
        aba_cycles_6s=int(aba),
        travel_distance=float(travel.sum()),
        min_center_distance=float(min_gap),
        collision_seconds=float(collision_seconds),
        physics="cpu_kinematic",
        hist=HIST,
    )
    wm_stats = {}
    if actors and hasattr(actors[0], "predicted_conflicts"):
        wm_stats = dict(
            wm_predicted_conflicts=int(sum(a.predicted_conflicts for a in actors)),
            wm_replans=int(sum(a.replans for a in actors)),
            wm_maintains=int(sum(a.maintains for a in actors)),
            wm_waits=int(sum(a.waits for a in actors)),
        )
    return dict(
        result=result,
        trace=trace,
        jobs=jobs,
        bases=bases.tolist(),
        rects=rects,
        wm_stats=wm_stats,
    )
