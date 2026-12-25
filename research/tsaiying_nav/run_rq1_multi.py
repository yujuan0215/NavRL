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
    if os.environ.get('DIAG_LOG'):
        n = rq1_multi.INSTANCES[0].tick if rq1_multi.INSTANCES else 0
        if n % 31 == 0:
            with open(os.environ['DIAG_LOG'], 'a') as f:
                f.write(json.dumps(dict(t=n, pos=[[round(x, 2) for x in p] for p in ego[0, :, :3].tolist()],
                                        goal=[[round(x, 2) for x in c.last_goal] if hasattr(c, 'last_goal') else None for c in rq1_multi.INSTANCES])) + '\n')
    ys = [c.target_yaw for c in rq1_multi.INSTANCES]
    if len(ys) == ego.shape[1]:
        yaw = torch.stack([y.reshape(()) for y in ys]).to(ego.device).float().reshape(1, -1, 1)
        motors = flight(ego, target_vel=velocities, target_yaw=yaw)
    else:
        motors = flight(ego, target_vel=velocities)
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

sys.argv[0] = str(ROOT / 'benchmark' / 'run.py')
runpy.run_path(str(ROOT / 'benchmark' / 'run.py'), run_name='__main__')
