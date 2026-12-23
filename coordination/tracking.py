"""Observer-local association of anonymous dynamic slots into teammate tracks.

The shared packet ranks up to five visible objects by hit distance. Slots carry
no identity, so slot index is never used as one. Invalid rows are skipped
without reading their contents. Track identities are private to one observer
and may differ from the simulator's UAV IDs.
"""
from collections import deque

import numpy as np

from .gru_schema import ObjectType


class Track:
    __slots__ = ('identity', 'position', 'velocity', 'last_seen', 'history', 'input_history')

    def __init__(self, identity, position, velocity, t, history_len):
        self.identity = identity
        self.position = position
        self.velocity = velocity
        self.last_seen = t
        # (time, xy) samples on the 0.25 s observer clock, only while visible.
        self.history = deque(maxlen=history_len)
        # Input observations retain only sensor-derived position and available velocity.
        self.input_history = deque(maxlen=history_len)


class LocalTracker:
    def __init__(self, max_age_s=3.0, gate_m=0.8, gate_growth_mps=0.5, history_len=12):
        self.max_age = float(max_age_s)
        self.gate = float(gate_m)
        self.growth = float(gate_growth_mps)
        self.history_len = int(history_len)
        self.tracks = {}
        self.visible = ()
        self.visible_slots = {}
        self.next_id = 0

    def update(self, t, ego, rows, valid, object_type=None, sensor_origin=None):
        """Associate this tick's valid rows. Returns the visible track IDs."""
        rows = np.asarray(rows)
        valid = np.asarray(valid).astype(bool)
        if rows.ndim != 2 or rows.shape[1] != 10 or valid.shape != (rows.shape[0],):
            raise ValueError('expected dynamic (slots, 10) and dynamic_valid (slots,)')
        self.visible_slots = {}
        self.tracks = {k: v for k, v in self.tracks.items() if t - v.last_seen <= self.max_age + 1e-9}
        detections = []
        if object_type is not None:
            object_type = np.asarray(object_type)
            if object_type.shape != valid.shape:
                raise ValueError('object_type must have one value per dynamic slot')
            peer_slots = np.flatnonzero(
                valid & (object_type == int(ObjectType.PEER_UAV))
            )
            if sensor_origin is None:
                raise ValueError('sensor_origin is required with typed dynamic observations')
            origin = np.asarray(sensor_origin, dtype=float)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError('sensor_origin must be finite world XYZ')
        else:
            # Compatibility for non-recorded legacy callers; not safe with scripted objects.
            peer_slots = np.flatnonzero(valid)
            origin = np.asarray(ego[:3], dtype=float)
        for slot in peer_slots:
            row = rows[slot].astype(float)
            if not np.isfinite(row).all():
                raise ValueError('non-finite visible dynamic measurement')
            # Relative center is world-aligned; sensor_origin is its actual origin.
            detections.append((origin + row[:3], row[3:6].copy(), int(slot)))
        pairs = []
        for k, track in self.tracks.items():
            age = t - track.last_seen
            predicted = track.position + track.velocity * age
            gate = self.gate + self.growth * age
            for j, (p, _, _) in enumerate(detections):
                gap = float(np.linalg.norm(p - predicted))
                if gap <= gate:
                    pairs.append((gap, k, j))
        matched, used, owner = set(), set(), {}
        for _, k, j in sorted(pairs):
            if k not in matched and j not in used:
                owner[j] = k
                matched.add(k)
                used.add(j)
        visible = []
        for j, (p, v, slot) in enumerate(detections):
            k = owner.get(j)
            if k is None:
                k = self.next_id
                self.next_id += 1
                self.tracks[k] = Track(k, p, v, t, self.history_len)
            track = self.tracks[k]
            track.position, track.velocity, track.last_seen = p, v, t
            visible.append(k)
            self.visible_slots[slot] = k
        self.visible = tuple(visible)
        return self.visible

    def sample(self, t):
        """Append the current visible tracks to history and expire old ones.

        Mirrors the legacy allocator, which appended visible peers on every
        0.25 s tick and dropped a history 3 s after its last sample.
        """
        for k in self.visible:
            track = self.tracks[k]
            track.history.append((t, track.position[:2].copy()))
            track.input_history.append(
                (t, track.position.copy(), track.velocity.copy())
            )
        return {k: tr.history for k, tr in self.tracks.items()
                if tr.history and t - tr.history[-1][0] <= self.max_age + 1e-9}
