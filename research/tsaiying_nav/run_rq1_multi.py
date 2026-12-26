"""Shared runner (benchmark/run.py) with per-UAV heading targets for rq1_multi.MultiController (research-side patch of
mission_runner._step, in memory; same device as run_s1_shared.py, extended to the 4-UAV scenes)."""
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(os.environ['NAVRL_SHARED_ROOT'])
sys.path[:0] = [str(ROOT / 'benchmark'), os.environ['RQ1_FLAT']]
import mission_runner  # noqa: E402
import rq1_multi  # noqa: E402
from tensordict import TensorDict  # noqa: E402


def _step(env, flight, ego, velocities):
    # One controller per UAV is built every episode, so only the newest n belong to the running episode. (Until 2026-12-26
    # the whole list was used: in the single-UAV scenes the yaw target was dropped from the second episode on.)
    n_uav = ego.shape[1]
    live = rq1_multi.INSTANCES[-n_uav:]
    assert len(live) == n_uav, (len(live), n_uav)
    tick = live[0].tick
    if os.environ.get('DIAG_LOG') and tick % 31 == 0:
        with open(os.environ['DIAG_LOG'], 'a') as f:
            f.write(json.dumps(dict(t=tick, pos=[[round(x, 2) for x in p] for p in ego[0, :, :3].tolist()],
                                    goal=[[round(x, 2) for x in c.last_goal] if hasattr(c, 'last_goal') else None for c in live])) + '\n')
    if os.environ.get('HEAD_LOG') and tick % 6 == 1:      # right after a decision (controller tick is already advanced)
        r = lambda v: [round(float(x), 3) for x in v]
        boxes = env.dyn_obs_state[:, :3]
        with open(os.environ['HEAD_LOG'], 'a') as f:
            f.write(json.dumps(dict(t=tick, pos=[r(p) for p in ego[0, :, :3]], vel=[r(p) for p in ego[0, :, 7:10]],
                                    yaw=r(rq1_multi.yaw_of(ego[0, :, 3:7])), cmd=[r(v) for v in velocities[0]],
                                    w=[round(c.w, 3) for c in live], goal=[r(c.last_goal) for c in live],
                                    box=[r(p) for p in boxes], bvel=[r(p) for p in env.dyn_obs_vel],
                                    seen=[c.last_seen for c in live])) + '\n')
    yaw = torch.stack([c.target_yaw.reshape(()) for c in live]).to(ego.device).float().reshape(1, -1, 1)
    motors = flight(ego, target_vel=velocities, target_yaw=yaw)
    return env.step(TensorDict({'agents': {'action': motors}}, env.batch_size))['next']


import torch  # noqa: E402
mission_runner._step = _step
# ---- optional generalization probes (evaluation only; in-memory, shared files untouched) ----
#   MIRROR=y|x|xy : flip y / x of every base and station (x flip = start/goal swap in the single-UAV scenes)
#   SHELF_MOD=shift|remove|wide : actual shelves differ from the nominal map the A* planner uses
#       shift  = every shelf +0.5 m in x     remove = drop shelf R3C2 (0, 1.3)
#       wide   = rows 2,3 moved outward (y +-1.3 -> +-1.5): central aisle half-width 0.8 -> 1.0 m
import dataclasses  # noqa: E402
import scenario as _scn  # noqa: E402
from planner import NominalMap as _NM  # noqa: E402
_MIR, _MOD = os.environ.get('MIRROR', ''), os.environ.get('SHELF_MOD', '')


class _ActualMap(_NM):
    """Actual (simulated) shelves differ; the A* planner keeps seeing the nominal blueprint."""
    nominal = None

    @property
    def expanded_shelves(self):
        return self.nominal.expanded_shelves


def _modify(shelves):
    out = []
    for name, x, y, sx, sy, h in shelves:
        if _MOD == 'remove' and name == 'R3C2':
            continue
        if _MOD == 'shift':
            x += 0.5
        if _MOD == 'wide' and abs(y) < 2:
            y += 0.2 if y > 0 else -0.2
        out.append((name, x, y, sx, sy, h))
    return tuple(out)


if _MIR or _MOD:
    _orig_resolve = _scn.resolve

    def _flip(p):
        return (-p[0] if 'x' in _MIR else p[0], -p[1] if 'y' in _MIR else p[1], p[2])

    def _resolve(config):
        r = _orig_resolve(config)
        ch = {}
        if _MIR:
            ch.update(bases=tuple(_flip(b) for b in r.bases), stations=tuple(_flip(t) for t in r.stations))
        if _MOD and r.nominal_map.shelves:
            m = _ActualMap(_modify(r.nominal_map.shelves), r.nominal_map.bounds)
            object.__setattr__(m, 'nominal', r.nominal_map)
            ch['nominal_map'] = m
        return dataclasses.replace(r, **ch)
    _scn.resolve = _resolve

# NO_MID=1 : S0/S1 without the cube that moves along the middle aisle (index 2; parked at y = 40 m). Not the official S1.
if os.environ.get('NO_MID') == '1':
    import layout as _layout
    _motion = _layout.motion_state

    def _no_mid(center, amplitude, *rest):
        pos, vel = _motion(center, amplitude, *rest)
        assert len(pos) == 5, pos.shape
        pos, vel = pos.clone(), vel.clone()
        pos[2], vel[2] = pos.new_tensor([0., 40., 1.2]), 0.
        return pos, vel
    _layout.motion_state = _no_mid

# LAYOUT=mirror : S0/S1 with every cube centre mirrored in y (MIRROR=y above does not change S1: base and station are at y = 0)
# LAYOUT=h0..h3 | t0..t7 : S1 in another warehouse of shelf_layouts.py (h = never trained on). The planner gets the true shelves.
#   The middle cube is 0.1 m off the aisle centre as in S1: to +y for even, to -y for odd layouts.
if os.environ.get('LAYOUT'):
    import layout as _layout
    import shelf_layouts
    _name, _state = os.environ['LAYOUT'], _layout.motion_state
    _lay = None if _name == 'mirror' else shelf_layouts.named(_name)

    def _cubes(center, amplitude, *rest):
        assert len(center) == 5, center.shape
        if _lay is None:
            center = center * center.new_tensor([1., -1., 1.])
        else:
            center, amplitude = center.new_tensor(_lay.center), amplitude.new_tensor(_lay.amplitude)
            center[shelf_layouts.MID, 1] += .1 if int(_name[1:]) % 2 == 0 else -.1
        return _state(center, amplitude, *rest)
    _layout.motion_state = _cubes
    if _lay is not None:
        _resolve_base = _scn.resolve

        def _resolve_layout(config):
            r = _resolve_base(config)
            assert r.layout == 'warehouse' and len(r.bases) == 1, 'LAYOUT: warehouse_single only'
            ends = [((p[0], _lay.aisle_y, p[2]),) for p in (r.bases[0], r.stations[0])]
            return dataclasses.replace(r, bases=ends[0], stations=ends[1], nominal_map=_NM(_lay.shelves, r.nominal_map.bounds))
        _scn.resolve = _resolve_layout

sys.argv[0] = str(ROOT / 'benchmark' / 'run.py')
runpy.run_path(str(ROOT / 'benchmark' / 'run.py'), run_name='__main__')
