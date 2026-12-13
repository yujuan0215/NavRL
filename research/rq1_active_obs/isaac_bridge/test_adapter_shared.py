"""Interface tests for sensor="shared" checkpoints (batch 3D-B v2, s3p_* / s3p90_*), host side.

  python test_adapter_shared.py --ckpt <policy.pt> --shared <shared-benchmark worktree>
                                [--isaac-packets <isaac_runs/NAME/packets> ...] [--out result.json]

(a) strict load into train.Policy (imported) and into the adapter's class compiled from train.py's
    source; identical outputs over a 20-step GRU rollout. The legacy 194-dim path still loads.
(b1) same state -> same observation: packets are built by the shared benchmark's own sensor.py
    (pattern / rotate_yaw / sense, nearest-surface rule) from the 3D env's own surfaces (z=0 floor +
    shelf boxes + mover cubes), then packed by the adapter and compared with
    SharedWarehouseEnv3D(sensor="shared").observe() on closed-loop / scripted states, 160 and 90 deg.
(b2) Isaac packets (run_rq1.py --dump-packets): the raw packet Isaac produced is packed by the adapter
    and compared with observe() of the 3D env put in the same state (drone pose / velocity, mover
    centres / velocities from the simulator). Depth errors are split by what the 3D env's ray hits
    (floor, shelf, mover, nothing), to separate floor / mesh offsets from layout or ordering errors.
alt_filter: the adapter's copy (compiled from shared_env3d.py) equals shared_env3d.alt_filter.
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
import train                                 # noqa: E402  (host only: research modules)
from shared_env3d import SharedWarehouseEnv3D, ray_boxes, alt_filter   # noqa: E402

GRIDS = {160.0: [-80, 80, 10], 90.0: [-45, 45, 10]}


def load_shared_sensor(shared):
    import importlib.util
    spec = importlib.util.spec_from_file_location('shared_sensor', Path(shared) / 'benchmark/sensor.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Grid:
    def __init__(self, horizontal):
        self.horizontal, self.vertical = horizontal, [-10, 0, 10, 20]


def load_ckpt(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        return torch.load(path, map_location='cpu', weights_only=False)


def quat_of(yaw):
    return torch.stack([(yaw / 2).cos(), torch.zeros_like(yaw), torch.zeros_like(yaw), (yaw / 2).sin()], -1)


def packet_from_env(env, i, sensor, horizontal):
    """Packet for env i as SharedEnv._compute_state_and_obs builds it, from the 3D env's own surfaces."""
    pos, vel, yaw = env.pos[i:i + 1], env.vel[i:i + 1], env.yaw[i:i + 1]
    quat = quat_of(yaw)
    _, dirs = sensor.pattern(Grid(horizontal), 'cpu')
    dirs = sensor.rotate_yaw(dirs[None], quat)
    static = ray_boxes(pos, dirs, env.v_lo[i:i + 1], env.v_hi[i:i + 1], 1e3).amin(-1)
    static = torch.where(static.isfinite(), static, torch.full_like(static, 1e3))
    depth, hit, rows, valid = sensor.sense(pos, dirs[0][None], static, env.o_pos[i], env.o_vel[i], 0.44, 4.0, 'opaque')
    h = len(range(horizontal[0], horizontal[1] + 1, horizontal[2]))
    ego = torch.cat([pos[0], quat[0], vel[0], torch.zeros(3)])
    return dict(ego=ego, depth=depth[0].reshape(h, 4), hit=hit[0].reshape(h, 4), dynamic=rows[0],
                dynamic_valid=valid[0], goal=torch.tensor(A.DEFAULT_GOAL))


def test_load(ckpt_path, legacy=None):
    out = {}
    for path in [ckpt_path] + ([legacy] if legacy else []):
        ck = load_ckpt(path)
        p_train = train.Policy(ck['obs_dim'], act_dim=ck['act_dim'], recurrent=ck['cfg']['recurrent'])
        p_train.load_state_dict(ck['state'], strict=True)
        p_ad, _ = A.load_policy(path, 'cpu')
        torch.manual_seed(0)
        h1, h2 = p_train.init_h(4, 'cpu'), p_ad.init_h(4, 'cpu')
        diff = 0.0
        for t in range(20):
            x = torch.randn(4, ck['obs_dim'])
            first = torch.full((4,), t == 0)
            m1, _, h1 = p_train.step(x, h1, first)
            m2, _, h2 = p_ad.step(x, h2, first)
            diff = max(diff, float((m1 - m2).abs().max()))
        assert diff == 0.0, (path, diff)
        cfg = ck['cfg']
        out[str(path)] = dict(cond=ck.get('cond'), strict_load=True, obs_dim=ck['obs_dim'], act_dim=ck['act_dim'],
                              sensor=cfg.get('sensor', 'lidar'), fov=cfg.get('fov'), z_bounds=cfg.get('z_bounds'),
                              yaw_fixed=cfg.get('yaw_fixed'), max_abs_output_diff=diff)
    return out


def test_controller_checks(ckpt_path):
    """The controller accepts the checkpoint only with its own sensor grid."""
    ck = load_ckpt(ckpt_path)
    good = GRIDS[float(ck['cfg']['fov'])]
    bad = GRIDS[90.0 if good == GRIDS[160.0] else 160.0]
    ctl = A.create(dict(checkpoint=str(ckpt_path), device='cpu', horizontal=good))
    try:
        A.create(dict(checkpoint=str(ckpt_path), device='cpu', horizontal=bad))
        rejected = False
    except ValueError:
        rejected = True
    assert rejected and ctl.sensor == 'shared' and ctl.z_bounds == (0.9, 1.5)
    return dict(accepts=good, rejects_other_grid=rejected, z_bounds=ctl.z_bounds)


def test_alt_filter():
    z = torch.linspace(0.3, 2.3, 201)
    worst = 0.0
    for vz in torch.linspace(-0.6, 0.6, 25):
        ref = alt_filter(z, torch.full_like(z, float(vz)), 0.9, 1.5, 0.45)
        ctl_fn = A.load_function(A.DEFAULT_ENV3D_PY, 'alt_filter')
        got = torch.stack([ctl_fn(zz, vz, 0.9, 1.5, 0.45) for zz in z])
        worst = max(worst, float((ref - got).abs().max()))
    assert worst == 0.0
    # full climb from 1.2 m with the filter at 62 Hz on an ideal vertical integrator: converges to 1.5 m
    zz, dt = torch.tensor(1.2), 1 / 62
    for _ in range(62 * 10):
        zz = zz + dt * alt_filter(zz, torch.tensor(0.45), 0.9, 1.5, 0.45)
    return dict(max_abs_diff_vs_shared_env3d=worst, ideal_full_climb_z_after_10s=round(float(zz), 4))


def env_for(cond_cfg, n_env, seed, fov):
    cfg = dict(cond_cfg, fov=fov)
    return train.make_env(cfg, n_env, torch.device('cpu'), seed, auto_reset=False)


def compare(env, sensor, horizontal, stats, mask=None):
    ref_all = env.observe()
    n_az = len(range(horizontal[0], horizontal[1] + 1, horizontal[2]))
    d0, d1 = 10, 10 + 4 * n_az
    for i in range(env.B):
        if mask is not None and not mask[i]:
            continue
        pk = packet_from_env(env, i, sensor, horizontal)
        x, extra = A.pack_shared_observation(pk, pk['goal'])
        ref = ref_all[i]
        assert x.shape == ref.shape, (x.shape, ref.shape)
        stats['n'] += 1
        stats['ego_max'] = max(stats['ego_max'], float((x[:d0] - ref[:d0]).abs().max()))
        stats['depth_max'] = max(stats['depth_max'], float((x[d0:d1] - ref[d0:d1]).abs().max()) * 4.0)   # metres
        sd = (x[d1:] - ref[d1:]).abs().max()
        stats['slot_max'] = max(stats['slot_max'], float(sd))
        stats['slot_mismatch'] += int(sd > 1e-5)
        stats['valid_slots'] += int(ref[d1::8].sum())
        stats['obs_min'] = min(stats['obs_min'], float(x.min())); stats['obs_max'] = max(stats['obs_max'], float(x.max()))


def new_stats():
    return dict(n=0, ego_max=0.0, depth_max=0.0, slot_max=0.0, slot_mismatch=0, valid_slots=0, obs_min=1e9, obs_max=-1e9)


def test_parity(ckpt_path, sensor):
    ck = load_ckpt(ckpt_path)
    res = {}
    torch.manual_seed(0)
    # closed loop: the checkpoint in its own env
    fov = float(ck['cfg']['fov'])
    env = env_for(ck['cfg'], 64, 1, fov)
    pol, _ = A.load_policy(ckpt_path, 'cpu')
    obs, h = env.observe(), pol.init_h(env.B, 'cpu')
    first = torch.ones(env.B, dtype=torch.bool)
    alive = torch.ones(env.B, dtype=torch.bool)
    st = new_stats()
    for t in range(120):
        with torch.no_grad():
            mu, _, h = pol.step(obs, h, first)
        first = torch.zeros_like(first)
        obs, _, done, _ = env.step(mu)
        alive &= ~done
        if t % 10 == 9:
            compare(env, sensor, GRIDS[fov], st, alive)
    res[f'{ck["cond"]}_closed_loop'] = st
    # scripted states (forward + noise, full corridor) for every v2 condition family and both fans
    for name in ('s3p_lane_trig_fix', 's3p_cross_fix', 's3p_canon_fix', 's3p90_lane_trig_fix', 's3p90_cross_fix'):
        cfg = train.CONDITIONS[name]
        env = env_for(cfg, 64, 2, float(cfg['fov']))
        g = torch.Generator().manual_seed(3)
        alive = torch.ones(env.B, dtype=torch.bool)
        st = new_stats()
        for t in range(150):
            a = torch.zeros(env.B, 4)
            a[:, 0] = 0.6
            a[:, 1:3] = 0.8 * (torch.rand(env.B, 2, generator=g) * 2 - 1)
            _, _, done, _ = env.step(a)
            alive &= ~done
            if t % 10 == 9:
                compare(env, sensor, GRIDS[float(cfg['fov'])], st, alive)
        res[f'{name}_scripted'] = st
    for k, s in res.items():
        assert s['ego_max'] < 1e-5 and s['depth_max'] < 1e-4 and s['slot_mismatch'] == 0, (k, s)
    return res


def test_isaac_packets(dirs, fov_by_dir):
    """(b2) Isaac packet vs 3D env observe() in the same state."""
    out = {}
    for d in dirs:
        d = Path(d)
        fov = fov_by_dir.get(str(d), 160.0)
        horizontal = GRIDS[fov]
        n_az = len(range(horizontal[0], horizontal[1] + 1, horizontal[2]))
        d0, d1 = 10, 10 + 4 * n_az
        agg = dict(packets=0, ego_max=0.0, origin_offset_max=0.0, depth=dict(), slot_valid_agree=0,
                   slot_valid_total=0, slot_max_when_agree=0.0, worst=[])
        shelf_cmp = None
        for f in sorted(d.glob('seed_*.pt')):
            blob = torch.load(f, map_location='cpu', weights_only=False)
            K = blob['packets'][0]['movers'].shape[0]
            env = SharedWarehouseEnv3D(1, 'cpu', K=K, fov_deg=fov, sensor='shared', yaw_fixed=True, movers='canonical',
                                       z_bounds=(0.9, 1.5), auto_reset=False)
            if shelf_cmp is None:
                lows, highs = blob['lows'], blob['highs']
                ref = torch.cat([env.s_lo[0, :env.n_shelves], env.s_hi[0, :env.n_shelves]], -1)
                got = torch.cat([lows, highs], -1)
                # match each Isaac box to the nearest env shelf by centre
                c_ref = (ref[:, :3] + ref[:, 3:]) / 2
                c_got = (got[:, :3] + got[:, 3:]) / 2
                idx = torch.cdist(c_got[:, :2], c_ref[:, :2]).argmin(-1)
                shelf_cmp = dict(n_isaac_boxes=len(got), n_env_shelves=int(env.n_shelves),
                                 max_abs_corner_diff_m=float((got - ref[idx]).abs().max()),
                                 isaac_box_extents=[[round(v, 3) for v in r] for r in got[:3].tolist()])
            for pk in blob['packets']:
                ego = pk['ego']
                env.pos[0] = ego[:3]; env.vel[0] = ego[7:10]
                env.yaw[0] = A.yaw_of(ego[3:7])
                env.o_pos[0] = pk['movers']; env.o_vel[0] = pk['mover_vel']
                ref = env.observe()[0]
                # what each 3D-env ray hits, to split the depth error
                dirs3 = env._cam_dirs(env.yaw)
                ds_floor = ray_boxes(env.pos, dirs3, env.v_lo[:, -1:], env.v_hi[:, -1:], 4.0).amin(-1)[0]
                ds_shelf = ray_boxes(env.pos, dirs3, env.v_lo[:, :-1], env.v_hi[:, :-1], 4.0).amin(-1)[0]
                dd = ray_boxes(env.pos, dirs3, env.o_pos - env.half, env.o_pos + env.half, 4.0).amin(-1)[0]
                kind = torch.full((dirs3.shape[1],), 3)                     # 3: no hit
                best = torch.stack([ds_floor, ds_shelf, dd], -1)
                m, arg = best.min(-1)
                kind = torch.where(m <= 4.0, arg, kind)
                x, _ = A.pack_shared_observation({k: pk[k] for k in ('ego', 'depth', 'dynamic', 'dynamic_valid')},
                                                 torch.tensor(A.DEFAULT_GOAL))
                agg['packets'] += 1
                agg['ego_max'] = max(agg['ego_max'], float((x[:d0] - ref[:d0]).abs().max()))
                agg['origin_offset_max'] = max(agg['origin_offset_max'], float((pk['origin'] - ego[:3]).norm()))
                err = ((x[d0:d1] - ref[d0:d1]).abs() * 4.0)
                for kk, name in enumerate(('floor', 'shelf', 'mover', 'none')):
                    e = err[kind == kk]
                    if len(e):
                        s = agg['depth'].setdefault(name, dict(rays=0, max_m=0.0, sum_m=0.0, over_0p1=0))
                        s['rays'] += len(e); s['max_m'] = max(s['max_m'], float(e.max()))
                        s['sum_m'] += float(e.sum()); s['over_0p1'] += int((e > 0.1).sum())
                if float(err.max()) > 0.1 and len(agg['worst']) < 5:
                    j = int(err.argmax())
                    agg['worst'].append(dict(pos=[round(v, 3) for v in ego[:3].tolist()], ray=j,
                                             kind=['floor', 'shelf', 'mover', 'none'][int(kind[j])],
                                             isaac_depth=round(float(pk['depth'].reshape(-1)[j]), 3),
                                             env_depth=round(float(4 - 4 * ref[d0 + j]), 3)))
                va, vr = x[d1::8], ref[d1::8]
                agg['slot_valid_total'] += 1
                if torch.equal(va, vr):
                    agg['slot_valid_agree'] += 1
                    agg['slot_max_when_agree'] = max(agg['slot_max_when_agree'], float((x[d1:] - ref[d1:]).abs().max()))
        for s in agg['depth'].values():
            s['mean_m'] = s.pop('sum_m') / s['rays']
        agg['shelves'] = shelf_cmp
        out[str(d)] = agg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--legacy-ckpt')
    ap.add_argument('--shared', required=True)
    ap.add_argument('--isaac-packets', nargs='*', default=[])
    ap.add_argument('--isaac-fov', nargs='*', default=[], help='DIR=FOV pairs for --isaac-packets (default 160)')
    ap.add_argument('--out')
    a = ap.parse_args()
    sensor = load_shared_sensor(a.shared)
    fov_by_dir = {k: float(v) for k, v in (s.split('=') for s in a.isaac_fov)}
    result = dict(load=test_load(a.ckpt, a.legacy_ckpt), controller=test_controller_checks(a.ckpt),
                  alt_filter=test_alt_filter(), parity=test_parity(a.ckpt, sensor))
    if a.isaac_packets:
        result['isaac_packets'] = test_isaac_packets(a.isaac_packets, fov_by_dir)
    text = json.dumps(result, indent=1, default=str)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print('SHARED-SENSOR ADAPTER TESTS PASSED (a, b1, alt_filter)')


if __name__ == '__main__':
    main()
