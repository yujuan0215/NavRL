"""Interface tests for the RQ1 shared-benchmark adapter (host, no Isaac Sim).

  python test_adapter.py --runs <runs_3d dir> --shared <shared-benchmark worktree> [--out result.json]

1. strict checkpoint load into train.Policy (imported) and into the class compiled from train.py's
   source by the adapter; identical outputs over a 20-step GRU rollout.
2. observation parity against SharedWarehouseEnv3D.observe(): shared-format packets are built by the
   shared benchmark's own sensor.pattern / sensor.sense (nearest-surface rule, moving cubes in the
   depth channel) on states from closed-loop rollouts of the checkpoint in the 3D env.
   - full 360 deg static-only packet: the whole 194-vector must match (ordering / units / frames)
   - rq1_fov90 and reference 160 deg packets: ego exact, mover slots (90 deg: exact), LiDAR bins
     inside / outside the fan, value ranges
3. action conversion, 4. decision schedule (10 Hz on 62 Hz ticks, GRU only updated on decisions).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RQ1 = HERE.parent
sys.path[:0] = [str(HERE), str(RQ1)]
import rq1_adapter as A                      # noqa: E402
from train import Policy as TrainPolicy     # noqa: E402  (host only: research modules)
from shared_env3d import SharedWarehouseEnv3D, ray_boxes   # noqa: E402

CONDS = ('s3_cross_fix_s0', 's3_lane_trig_fix_s0', 's3_canon_fix_s0')


def load_shared_sensor(shared):
    import importlib.util
    spec = importlib.util.spec_from_file_location('shared_sensor', Path(shared) / 'benchmark/sensor.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Grid:
    def __init__(self, horizontal):
        self.horizontal, self.vertical = horizontal, [-10, 0, 10, 20]


def shared_packet(env, i, sensor, horizontal, static_only=False):
    """Packet for env i as the shared SharedEnv._compute_state_and_obs would build it (single UAV)."""
    pos, vel, yaw = env.pos[i:i + 1], env.vel[i:i + 1], env.yaw[i:i + 1]
    quat = torch.stack([(yaw / 2).cos(), torch.zeros_like(yaw), torch.zeros_like(yaw), (yaw / 2).sin()], -1)
    _, dirs = sensor.pattern(Grid(horizontal), 'cpu')
    dirs = sensor.rotate_yaw(dirs[None], quat)                           # (1, R, 3) world rays
    static = ray_boxes(pos, dirs, env.s_lo[i:i + 1], env.s_hi[i:i + 1], 1e3).amin(-1)   # static surfaces
    static = torch.where(static.isfinite(), static, torch.full_like(static, 1e3))
    centers, mvel = env.o_pos[i], env.o_vel[i]
    if static_only:
        centers = centers + 1e3                                          # movers far away: no returns
    depth, hit, rows, valid = sensor.sense(pos, dirs[0][None], static, centers, mvel, 0.44, 4.0, 'opaque')
    h = len(range(horizontal[0], horizontal[1] + 1, horizontal[2]))
    ego = torch.cat([pos[0], quat[0], vel[0], torch.zeros(3)])
    return dict(ego=ego, depth=depth[0].reshape(h, 4), hit=hit[0].reshape(h, 4), dynamic=rows[0],
                dynamic_valid=valid[0], goal=torch.tensor(A.DEFAULT_GOAL))


def test_load(runs):
    out = {}
    for c in CONDS:
        path = Path(runs) / c / 'policy.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        p_train = TrainPolicy(ck['obs_dim'], act_dim=ck['act_dim'], recurrent=ck['cfg']['recurrent'])
        p_train.load_state_dict(ck['state'], strict=True)
        p_ad, _ = A.load_policy(path, 'cpu')
        torch.manual_seed(0)
        h1 = p_train.init_h(4, 'cpu'); h2 = p_ad.init_h(4, 'cpu')
        diff = 0.0
        for t in range(20):
            x = torch.randn(4, 194)
            first = torch.full((4,), t == 0)
            m1, _, h1 = p_train.step(x, h1, first)
            m2, _, h2 = p_ad.step(x, h2, first)
            diff = max(diff, float((m1 - m2).abs().max()))
        out[c] = dict(strict_load=True, obs_dim=ck['obs_dim'], act_dim=ck['act_dim'], cfg=ck['cfg'],
                      max_abs_output_diff=diff)
        assert diff == 0.0, (c, diff)
    return out


def rollout_states(runs, cond, n_env=64, steps=110, seed=1):
    ck = torch.load(Path(runs) / cond / 'policy.pt', map_location='cpu', weights_only=True)
    import train
    env = train.make_env(ck['cfg'], n_env, torch.device('cpu'), seed, auto_reset=False)
    pol, _ = A.load_policy(Path(runs) / cond / 'policy.pt', 'cpu')
    obs, h = env.observe(), pol.init_h(n_env, 'cpu')
    first = torch.ones(n_env, dtype=torch.bool)
    snaps = []
    for t in range(steps):
        with torch.no_grad():
            mu, _, h = pol.step(obs, h, first)
        first = torch.zeros_like(first)
        obs, _, done, _ = env.step(mu)
        if t % 10 == 9:
            snaps.append((env, obs.clone(), done.clone(), {k: getattr(env, k).clone() for k in ('pos', 'vel', 'yaw', 'o_pos', 'o_vel')}))
    return env, snaps


def test_parity(runs, sensor):
    res = {}
    torch.manual_seed(0)
    for cond in ('s3_canon_fix_s0', 's3_cross_fix_s0'):
        env, snaps = rollout_states(runs, cond)
        stats = {k: dict(n=0, ego_max=0.0, slot_exact=0, lidar_in_max=0.0, lidar_in_mean=0.0, lidar_out_nonzero=0,
                         vis_train=0, vis_adapter=0, bins_filled=None, obs_min=1e9, obs_max=-1e9, full_max=0.0)
                 for k in ('full360', 'rq1_fov90', 'reference160')}
        for _, _, done, st in snaps:
            for k, v in st.items():
                setattr(env, k, v)
            env._kinematics  # movers already stored in o_pos / o_vel
            train_obs = env.observe()
            for i in range(env.B):
                if done[i]:
                    continue
                for name, hz, static_only in (('full360', (-180, 170, 10), True), ('rq1_fov90', (-45, 45, 10), False),
                                              ('reference160', (-80, 80, 10), False)):
                    pk = shared_packet(env, i, sensor, list(hz), static_only)
                    x, extra = A.pack_observation(pk, pk['goal'], hz)
                    ref = train_obs[i]
                    s = stats[name]
                    s['n'] += 1
                    s['obs_min'] = min(s['obs_min'], float(x.min())); s['obs_max'] = max(s['obs_max'], float(x.max()))
                    s['ego_max'] = max(s['ego_max'], float((x[:10] - ref[:10]).abs().max()))
                    _, filled = A.lidar_from_depth(pk['depth'], hz, torch.tensor(0.0))
                    s['bins_filled'] = int(filled.sum())
                    lx, lr = x[10:154].reshape(36, 4), ref[10:154].reshape(36, 4)
                    if name == 'full360':
                        # static-only full ring: the full observation except mover slots (movers removed)
                        s['full_max'] = max(s['full_max'], float((x[:154] - ref[:154]).abs().max()))
                        continue
                    d_in = (lx[filled] - lr[filled]).abs()
                    s['lidar_in_max'] = max(s['lidar_in_max'], float(d_in.max()))
                    s['lidar_in_mean'] += float(d_in.mean())
                    s['lidar_out_nonzero'] += int((lx[~filled] != 0).sum())
                    vt, va = int(ref[154::8].sum()), int(x[154::8].sum())
                    s['vis_train'] += vt; s['vis_adapter'] += va
                    s['slot_exact'] += int(torch.allclose(x[154:], ref[154:], atol=1e-5))
        for name, s in stats.items():
            if s['n'] and name != 'full360':
                s['lidar_in_mean'] /= s['n']
                s['slot_exact_frac'] = s['slot_exact'] / s['n']
        res[cond] = stats
        assert stats['full360']['ego_max'] < 1e-5 and stats['full360']['full_max'] < 1e-5, stats['full360']
        assert stats['rq1_fov90']['slot_exact_frac'] == 1.0, stats['rq1_fov90']
        assert stats['rq1_fov90']['lidar_out_nonzero'] == 0 and stats['reference160']['lidar_out_nonzero'] == 0
    return res


def test_action():
    cases = {
        'forward': ([1, 0, 0, 0], [A.VMAX, 0, 0]),
        'diagonal_clipped': ([1, 1, 1, 1], [A.VMAX / math.sqrt(2), A.VMAX / math.sqrt(2), 0.45]),
        'out_of_range': ([3, 0, -5, 9], [A.VMAX, 0, -0.45]),
        'half': ([0.5, -0.5, 0.5, -1], [0.5 * A.VMAX, -0.5 * A.VMAX, 0.225]),
    }
    out = {}
    for k, (a, want) in cases.items():
        got = A.action_to_velocity(torch.tensor(a, dtype=torch.float32))
        assert torch.allclose(got, torch.tensor(want, dtype=torch.float32), atol=1e-5), (k, got)
        out[k] = [round(float(v), 5) for v in got]
    return out


def test_schedule(runs):
    ctl = A.create(dict(checkpoint=str(Path(runs) / 's3_canon_fix_s0' / 'policy.pt'), device='cpu',
                        horizontal=[-45, 45, 10], physics_hz=62))
    ctl.reset(seed=0, map_prior=None)
    ego = torch.tensor([-6.5, 0, 1.2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.])
    pk = dict(ego=ego, depth=torch.full((10, 4), 4.0), hit=torch.zeros(10, 4, dtype=torch.bool),
              dynamic=torch.zeros(5, 10), dynamic_valid=torch.zeros(5, dtype=torch.bool), goal=torch.tensor(A.DEFAULT_GOAL))
    hs, vs = [], []
    for t in range(124):
        vs.append(ctl(pk).clone()); hs.append(ctl.h.clone())
    ticks = ctl.log['decision_ticks']
    h_changes = [t for t in range(1, 124) if not torch.equal(hs[t], hs[t - 1])]
    v_changes = [t for t in range(1, 124) if not torch.equal(vs[t], vs[t - 1])]
    assert len(ticks) == 20 and ticks[:10] == [0, 6, 12, 19, 25, 31, 37, 43, 50, 56], ticks
    assert set(h_changes) <= set(ticks) and set(v_changes) <= set(ticks)
    # reset clears the memory
    ctl.reset(seed=1, map_prior=None)
    assert float(ctl.h.abs().sum()) == 0.0 and ctl.tick == 0
    gaps = sorted({b - a for a, b in zip(ticks, ticks[1:])})
    return dict(decision_ticks_first_2s=ticks, gaps=gaps, mean_hz=(len(ticks) - 1) / ((ticks[-1] - ticks[0]) / 62),
                hidden_updates_only_on_decisions=True, first_velocity=[round(float(v), 4) for v in vs[0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--shared', required=True)
    ap.add_argument('--out')
    a = ap.parse_args()
    sensor = load_shared_sensor(a.shared)
    result = dict(load=test_load(a.runs), action=test_action(), schedule=test_schedule(a.runs),
                  parity=test_parity(a.runs, sensor))
    text = json.dumps(result, indent=1, default=str)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print('ALL ADAPTER INTERFACE TESTS PASSED')


if __name__ == '__main__':
    main()
