"""RQ1 7.21 action variant rq1_action/planar_yaw: act_dim 3 = (vx, vy, yaw rate), altitude held by a research-side lock.

Shared by the training env (s1_env.RQ1S1Env), eval_s1.py (same env) and the runner adapter (s1_adapter.S1Controller),
so every path uses the same functions:

* `expand_planar(a)`: (..., 3) -> (..., 4) = [a0, a1, 0, a2]; the 4-dim layout of rq1_yaw (vx, vy, vz, yaw rate), the
  vz slot then replaced every physics tick by
* `altitude_lock_vz(z, lock)`: vz = clamp(gain * (z0 - z), -vmax, vmax) on the measured z (default z0 1.2 m, gain 1.5,
  vmax 0.45 m/s), sent to Lee with the horizontal command (limit_velocity clamps z separately, so xy is unaffected).
"""
import torch

PLANAR = ('planar_yaw', 'planar_yaw_g4')      # lock gain 1.5 | 4.0 (the gain itself is always read from the config / cfg)
# Altitudes at which a padded h044 box always blocks the drone centre, whatever its vertical phase:
# (1.2 + 0.1) - 0.42 .. (1.2 - 0.1) + 0.42. Evaluation only: a planar episode with any tick outside is an
# altitude_violation and does not count as an official success.
LOCK_BAND = (0.88, 1.52)

# Evaluation-only flags of planar models (never in observation or reward; scoring is unchanged):
CONTACT_M = 0.27        # contact_suspect: drone centre once closer than the collider radius to an unpadded surface
TUMBLE_RAD_S = 10.0     # tumble: angular speed once above this


def flight_flags(zmin, zmax, min_static, min_dynamic, max_ang_vel):
    return dict(altitude_violation=altitude_violation(zmin, zmax),
                contact_suspect=bool(min(min_static, min_dynamic) < CONTACT_M), tumble=bool(max_ang_vel > TUMBLE_RAD_S))


def official(rows, success):
    """Raw / official success and flag counts. rows: dicts with the flight_flags; success(row) -> bool."""
    n = len(rows)
    raw = [r for r in rows if success(r)]
    ok = [r for r in raw if not r['altitude_violation']]
    frac = lambda f: sum(map(f, ok)) / len(ok) if ok else None
    return dict(success_raw=len(raw) / n, success_official=len(ok) / n,
                altitude_violations=sum(r['altitude_violation'] for r in rows),
                altitude_violation_successes=len(raw) - len(ok),
                official_contact_suspect_frac=frac(lambda r: r['contact_suspect']),
                official_tumble_frac=frac(lambda r: r['tumble']),
                official_contact_or_tumble_frac=frac(lambda r: r['contact_suspect'] or r['tumble']),
                contact_suspect_episodes=sum(r['contact_suspect'] for r in rows), tumble_episodes=sum(r['tumble'] for r in rows))


def altitude_violation(zmin, zmax):
    return bool(zmin < LOCK_BAND[0] or zmax > LOCK_BAND[1])


def lock_params(action_cfg):
    """(z, gain, vmax) from rq1_action.altitude_lock, or None (no lock: every other action variant)."""
    lk = action_cfg.get('altitude_lock') if hasattr(action_cfg, 'get') else None
    if lk is None:
        return None
    return dict(z=float(lk['z']), gain=float(lk['gain']), vmax=float(lk['vmax']))


def expand_planar(a):
    """(..., 3) planar action -> (..., 4) rq1_yaw layout with a zero vz slot."""
    return torch.cat([a[..., :2], torch.zeros_like(a[..., :1]), a[..., 2:3]], -1)


def altitude_lock_vz(z, lock):
    """Vertical velocity command (m/s) that holds lock['z']; z: measured altitude (tensor, any shape)."""
    return (lock['gain'] * (lock['z'] - z)).clamp(-lock['vmax'], lock['vmax'])
