"""Offline track-to-identity association for Task 4 windows (labels/evaluation only).

Task 4 inputs hold anonymous LocalTracker tracks (slot order = recency), while
labels and the public schedule prior are ordered by teammate identity.  This
module recovers which track belongs to which identity using the *future label*
(t + dt).  The result may only be used as a training target or for evaluation
bookkeeping -- never as a model input.
"""

import numpy as np

MATCH_GATE_M = 0.25


def track_anchor(peer_raw, hist_mask):
    """Last valid (pos, vel, age_steps) of every track slot.

    peer_raw: (N,P,H,6) raw world features; hist_mask: (N,P,H) bool.
    age_steps counts history steps since the last valid sample (0 = at anchor).
    """
    n, p, h, _ = peer_raw.shape
    any_valid = hist_mask.any(-1)
    rev = hist_mask[..., ::-1]
    last_from_end = np.argmax(rev, axis=-1)
    last_idx = h - 1 - last_from_end
    gather = np.take_along_axis(peer_raw, last_idx[..., None, None].repeat(6, -1), axis=2)[:, :, 0]
    age = np.where(any_valid, last_from_end, h).astype(np.int64)
    return gather[..., :3], gather[..., 3:6], age, any_valid


def associate(peer_raw, hist_mask, future_pos, dt, gate=MATCH_GATE_M):
    """Return (N,R) int array: track slot index for each identity row, -1 if none.

    Uses the track's constant-velocity extrapolation to t+dt against the label
    position at t+dt; greedy minimum-distance one-to-one matching within gate.
    """
    pos, vel, age, ok = track_anchor(peer_raw, hist_mask)
    lead = (age + 1).astype(np.float64)[..., None] * dt
    guess = pos + vel * lead                              # (N,P,3) at t+dt
    target = np.nan_to_num(future_pos[:, :, 0, :], nan=1e6)  # (N,R,3)
    d = np.linalg.norm(guess[:, :, None, :2] - target[:, None, :, :2], axis=-1)  # (N,P,R)
    gate_n = gate + 0.15 * age[..., None]                 # stale tracks drift more
    d = np.where(ok[..., None] & (d <= gate_n), d, np.inf)
    n, p, r = d.shape
    out = np.full((n, r), -1, dtype=np.int64)
    d = d.copy()
    for _ in range(min(p, r)):
        flat = d.reshape(n, -1)
        best = flat.argmin(1)
        val = flat[np.arange(n), best]
        hit = np.isfinite(val)
        bp, br = np.divmod(best, r)
        out[hit, br[hit]] = bp[hit]
        d[hit, bp[hit], :] = np.inf
        d[hit, :, br[hit]] = np.inf
    return out


def extrapolate_prior(prior_raw, horizon, dt):
    """Schedule prior rolled forward: pos + vel * min(t, time_to_arrival)."""
    t = dt * np.arange(1, horizon + 1, dtype=np.float64)
    pos = prior_raw[..., :3]
    vel = np.zeros_like(pos)
    vel[..., :2] = prior_raw[..., 3:5]
    tta = prior_raw[..., 6]
    tau = np.minimum(t[None, None, :], tta[..., None])
    return pos[..., None, :] + vel[..., None, :] * tau[..., None]
