"""Decision policy: forecasts / peer cues -> conflict -> maintain/replan/wait."""
from __future__ import annotations

import collections

import numpy as np

from cpu_sim import CpuAllocator
from world_model import predict_absolute


class WorldModelAllocator(CpuAllocator):
    """Shared Maintain/Replan/Wait rule; conflict signal depends on `mode`.

    Modes for ablation:
      - none: ignore peers (own distance only)
      - position: current peer position near stations
      - trajectory: heuristic history progress toward stations
      - gru: learned World Model forecasts (default)
    """

    def __init__(
        self,
        identity,
        free,
        jobs,
        base,
        seed,
        model=None,
        device=None,
        mode: str = "gru",
        conflict_radius=1.0,
        # Between MVP (4/3/10/1.0) and over-committed followup (8/5/4/1.5)
        hold=5.0,
        margin=3.5,
        conflict_cost=7.0,
        strong_threshold=1.2,
        wait_seconds=1.0,
    ):
        label = "world_model" if mode == "gru" else f"ablation_{mode}"
        super().__init__(identity, free, jobs, base, f"{label}@{hold}@{margin}", seed)
        self.model = model
        self.device = device
        self.mode = mode
        self.conflict_radius = conflict_radius
        self.conflict_cost = conflict_cost
        self.strong_threshold = strong_threshold
        self.wait_seconds = wait_seconds
        self.wait_until = -1.0
        self.predicted_conflicts = 0
        self.maintains = 0
        self.replans = 0
        self.waits = 0
        self.forecast_cache = {}

    def _peer_arrays(self, label):
        hist = self.history.get(label)
        if not hist or len(hist) < 2:
            return None, None
        times = np.array([h[0] for h in hist], float)
        pos = np.array([h[1] for h in hist], float)
        return pos, times

    def forecast_peers(self, t):
        forecasts = {}
        if self.mode != "gru" or self.model is None:
            return forecasts
        for label in list(self.history):
            pos, times = self._peer_arrays(label)
            if pos is None:
                continue
            try:
                fut = predict_absolute(self.model, pos, times, self.device)
            except Exception:
                continue
            forecasts[label] = fut
        self.forecast_cache = forecasts
        return forecasts

    def conflict_scores(self, position, available, forecasts):
        scores = np.zeros(len(self.jobs), float)
        if self.mode == "none":
            return scores
        own = np.asarray(position)[:2]

        if self.mode == "position":
            for hist in self.history.values():
                if not hist:
                    continue
                latest = hist[-1][1]
                for k in available:
                    job = np.asarray(self.jobs[k]["position"])
                    if np.linalg.norm(latest - job) < 1.2:
                        scores[k] += 1.0
                    # peer closer to job than me
                    if np.linalg.norm(latest - job) + 0.25 < np.linalg.norm(own - job):
                        scores[k] += 0.5
            return scores

        if self.mode == "trajectory":
            for hist in self.history.values():
                if len(hist) < 2:
                    continue
                latest = hist[-1][1]
                old = hist[0][1]
                elapsed = max(0.25, hist[-1][0] - hist[0][0])
                for k in available:
                    job = np.asarray(self.jobs[k]["position"])
                    progress = (np.linalg.norm(old - job) - np.linalg.norm(latest - job)) / elapsed
                    if progress > 0.15 and np.linalg.norm(latest - job) < 3.0:
                        scores[k] += 0.8 + 0.4 * min(1.0, progress)
                    if np.linalg.norm(latest - job) < 1.0:
                        scores[k] += 0.5
            return scores

        # gru
        for fut in forecasts.values():
            terminal = fut[-1]
            for k in available:
                job = np.asarray(self.jobs[k]["position"])
                if np.linalg.norm(terminal - job) < 1.0:
                    scores[k] += 1.0
                if np.min(np.linalg.norm(fut - job, axis=1)) < self.conflict_radius * 0.7:
                    scores[k] += 0.3
                if self.target is not None and k == self.target:
                    near_me = np.min(np.linalg.norm(fut - own, axis=1))
                    near_job = np.min(np.linalg.norm(fut - job, axis=1))
                    if near_me < self.conflict_radius and near_job < 1.2:
                        scores[k] += 0.45
        return scores

    def choose(self, t, position, peers, task_observations, deadline):
        for k, value in task_observations.items():
            self.known_done[int(k)] = bool(value)
        for peer in peers:
            label = peer["track"]
            q = np.asarray(peer["position"])[:2]
            history = self.history.setdefault(label, collections.deque(maxlen=12))
            history.append((t, q.copy()))
        self.history = {k: v for k, v in self.history.items() if t - v[-1][0] <= 3.0}

        available = [
            k
            for k, j in enumerate(self.jobs)
            if t >= j["release"] and not self.known_done[k]
        ]
        home_path = self.home_field[__import__("explore").cell(position[:2])] * 0.25
        if t + home_path / 0.45 + 10 >= deadline or self.known_done.all():
            self.returning = True
        if self.returning:
            return None
        if self.target is not None and self.known_done[self.target]:
            self.target = None
        if not available:
            return self.target
        if t < self.wait_until:
            self.waits += 1
            return self.target
        if t - self.last_select < 1:
            return self.target
        self.last_select = t

        own = np.array([self.distance(k, position) for k in range(len(self.jobs))])
        cost = own / 0.8 + np.array([j["duration"] for j in self.jobs]) + self.bias
        forecasts = self.forecast_peers(t)
        conflict = self.conflict_scores(position, available, forecasts)
        if conflict.sum() > 0:
            self.predicted_conflicts += 1
        cost = cost + self.conflict_cost * conflict

        best = min(available, key=lambda k: cost[k])

        if self.target in available:
            strong = conflict[self.target] >= self.strong_threshold
            clearly_better = cost[best] + self.margin < cost[self.target]
            in_hold = (t - self.selected_at) < self.hold
            # Only lock when nearly docking — not the whole approach
            near_service = self.distance(self.target, position) < 0.45

            if near_service:
                best = self.target
                self.maintains += 1
            elif in_hold and not (strong and clearly_better):
                best = self.target
                self.maintains += 1
            elif strong and clearly_better:
                job = np.asarray(self.jobs[self.target]["position"])
                my_d = float(np.linalg.norm(np.asarray(position)[:2] - job))
                peer_closer = False
                if self.mode == "gru":
                    for fut in forecasts.values():
                        idx = min(2, len(fut) - 1)
                        if np.linalg.norm(fut[idx] - job) + 0.5 < my_d:
                            peer_closer = True
                            break
                elif self.mode in ("position", "trajectory"):
                    for hist in self.history.values():
                        if not hist:
                            continue
                        if np.linalg.norm(hist[-1][1] - job) + 0.5 < my_d:
                            peer_closer = True
                            break
                if peer_closer and my_d > 1.5:
                    # Far away and peer closer: short wait then allow replan next cycle
                    if t - self.selected_at < self.hold * 0.5:
                        self.wait_until = t + self.wait_seconds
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

        if best != self.target:
            if self.target is not None:
                self.switches += 1
            self.target = best
            self.selected_at = t
            self.selections.append((t, best))
            self.path = []
        return self.target
