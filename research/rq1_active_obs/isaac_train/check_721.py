"""RQ1 7.21 checks in Isaac (launched like train_s1.py through run_train.sh).

  regress: fixed action sequence (CPU generator) on a training env (rq1_yaw, h044, rstp, const, canon, N = 64,
           reset_on_done): saves observation, reward, done, drone state, box positions and target_yaw per decision
           (regress.pt). Run before and after a code change and compare bit by bit (compare mode, host).
  lock:    planar_yaw (altitude lock): random horizontal actions U(-1, 1), yaw rate at full +-1 (switching every
           2 s); per tick |z - 1.2| of the active envs; lock diagnostics (fly-over / under ticks).
  mirror:  rq1_layout mirror: box centres y negated; physical box prims vs analytic positions; batched packet vs the
           shared sensor.visible_surfaces env by env (as train_s1 smoke).

  stress:  7.21 check 2, second version: random horizontal actions (new one every --hold decisions), full yaw rate;
           per tick position, roll / pitch, angular velocity and distance from the drone centre to the unpadded
           shelf / box surfaces -> stress.pt. --clear: diagnostic world without obstacles (one shelf at (18, 18),
           boxes parked at y = -15), so nothing is within 1 m of any flight.
  analyze: host; acceptance criteria and first |z - 1.2| > 0.10 m events of stress.pt (analyze RUN_DIR ...).

Usage (stage + container): bash run_train.sh NAME check_721.py regress|lock|mirror [--decisions N]
Host:  ~/miniforge3/bin/python check_721.py compare A/regress.pt B/regress.pt
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['regress', 'lock', 'mirror', 'stress', 'compare', 'analyze'])
    p.add_argument('paths', nargs='*')
    p.add_argument('--decisions', type=int, default=120)
    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--label', default='')
    p.add_argument('--hold', type=int, default=1, help='lock: decisions each random action is held')
    p.add_argument('--yaw', type=float, default=1.0, help='lock: |yaw-rate action| (sign switching every 2 s)')
    p.add_argument('--base-action', default='planar_yaw', choices=['planar_yaw', 'planar_yaw_g4', 'rq1_yaw'],
                   help='lock: rq1_yaw = baseline without the lock (vz action 0)')
    p.add_argument('--lock-gain', type=float, default=None, help='lock: diagnostic override of the lock gain (not the config)')
    p.add_argument('--clear', action='store_true', help='stress: world without obstacles (diagnostic only)')
    return p.parse_args()


STRESS_COLUMNS = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz', 'd_shelf', 'd_box', 'tick']


def stress(args, env, torch, rep):
    """Run the random-action stress; every tick is recorded from the env's own lock diagnostics hook (`track`)."""
    N, dev = env.num_envs, env.device
    rows, live, over = [], [], []
    if args.clear:                                     # the shelf was replaced before the scene was built (main)
        env.box_center[:] = torch.tensor([[-8.0 + 4 * i, -15.0, 1.2] for i in range(env.box_center.shape[0])], device=dev)
        env.box_amp[:] = 0.0
        env.reset_envs(torch.arange(N, device=dev))
        env.obs = env.observe()
    inner = type(env)._lock_diag_tick

    def hook(self, prev, pos, bo, track):
        before = self.acc['over'].clone()
        inner(self, prev, pos, bo, track)
        over.append((self.acc['over'] > before).clone())
        s = self.state[:, 0]
        w, x, y, z = s[:, 3:7].unbind(-1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        q = pos[:, None]
        ds = torch.maximum(self._lows - q, q - self._highs).clamp_min(0).norm(dim=-1).amin(-1)
        db = ((q - self.box_pos).abs() - self.box_dims / 2).clamp_min(0).norm(dim=-1).amin(-1)
        rows.append(torch.stack([*pos.unbind(-1), roll, pitch, yaw, *s[:, 7:13].unbind(-1), ds, db, self.tick.float()], -1).clone())
        live.append(track.clone())
    type(env)._lock_diag_tick = hook
    env.enable_lock_diag()
    g = torch.Generator().manual_seed(1234)
    for t in range(args.decisions):
        if t % args.hold == 0:
            a = (torch.rand(N, env.act_dim, generator=g) * 2 - 1).to(dev)
        a[:, 2] = args.yaw * (1.0 if (t * 6 / 62) % 4.0 < 2.0 else -1.0)
        env.decision_step(a)
    rep.update(action=args.base_action, lock=env.alt_lock, hold=args.hold, clear=args.clear, episodes_ended=len(env.records),
               min_dist_any=float(torch.stack(rows)[..., 12:14].min()))
    torch.save(dict(rows=torch.stack(rows).cpu(), live=torch.stack(live).cpu(), over=torch.stack(over).cpu(), columns=STRESS_COLUMNS,
                    records=env.records, meta={k: v for k, v in rep.items() if k != 'describe'}), args.output_dir / 'stress.pt')


def analyze(run, window=31, near=0.35):
    """Criteria (7.21 decision (b)) and events of one stress run. window: 31 ticks = 0.5 s at 62 Hz."""
    import torch
    d = torch.load(Path(run) / 'stress.pt', weights_only=False)
    R, live, over = d['rows'], d['live'], d['over']
    T, N, _ = R.shape
    dz = (R[..., 2] - 1.2).abs()
    dist = R[..., 12:14].amin(-1)
    by_env = {i: [r for r in d['records'] if r['env'] == i] for i in range(N)}
    far = torch.zeros_like(live)
    events, eps = [], []
    for i in range(N):
        starts = (R[:, i, 14] == 1).nonzero().squeeze(-1).tolist()
        for e, s in enumerate(starts):
            stop = starts[e + 1] if e + 1 < len(starts) else T
            idx = [t for t in range(s, stop) if live[t, i]]
            a, b = idx[0], idx[-1] + 1
            rec = by_env[i][e] if e < len(by_env[i]) else None
            if rec is not None:
                assert rec['ticks'] == b - a, (rec['ticks'], b - a)
            outcome = rec['outcome'] if rec else 'unfinished'
            m = torch.stack([dist[max(a, t - window + 1):t + 1, i].min() for t in range(a, b)])
            far[a:b, i] = m >= near
            z = R[a:b, i, 2]
            out = ((z < 0.88) | (z > 1.52)).nonzero().squeeze(-1)
            eps.append(dict(outcome=outcome, left_band=len(out) > 0))
            if len(out):
                eps[-1].update(env=i, first_out=[round(float(v), 3) for v in R[a + int(out[0]), i, :3]],
                               z_range=[round(float(z.min()), 3), round(float(z.max()), 3)],
                               highest_xyz=[round(float(v), 3) for v in R[a + int(z.argmax()), i, :3]])
            hit = (dz[a:b, i] > 0.10).nonzero().squeeze(-1)
            if len(hit):
                k = a + int(hit[0])
                w0 = max(a, k - window + 1)
                r = R[k, i]
                events.append(dict(env=i, tick=int(r[14]), outcome=outcome, max_dz=float(dz[a:b, i].max()),
                                   xyz=[round(float(v), 3) for v in r[:3]],
                                   min_shelf_m=float(R[w0:k + 1, i, 12].min()), min_box_m=float(R[w0:k + 1, i, 13].min()),
                                   min_dist_before_m=float(dist[w0:k + 1, i].min()),
                                   roll_deg=float(r[3]) * 57.2958, pitch_deg=float(r[4]) * 57.2958,
                                   ang_vel_rad_s=float(r[9:12].norm()), max_ang_vel_window=float(R[w0:k + 1, i, 9:12].norm(dim=-1).max()),
                                   ticks_since_closest=int(k - w0 - int(dist[w0:k + 1, i].argmin()))))
    st = lambda v: dict(ticks=len(v), max=float(v.max()), p99=float(v.double().quantile(0.99)), p50=float(v.double().quantile(0.5)),
                        frac_gt_0p10=float((v > 0.10).float().mean()))
    allv, farv = dz[live], dz[live & far]
    left = [e for e in eps if e['left_band']]
    count = lambda xs: {o: sum(x['outcome'] == o for x in xs) for o in dict.fromkeys(x['outcome'] for x in xs)}
    bins = [0, .2, .27, .37, .5, 1.0, 1e9]
    big = [e for e in events if e['max_dz'] > 0.32]
    hist = lambda xs: {f'{lo}-{hi}': sum(lo <= x['min_dist_before_m'] < hi for x in xs) for lo, hi in zip(bins[:-1], bins[1:])}
    over_n = int(over.sum())
    res = dict(run=str(run), meta=d['meta'], episodes=len(eps), outcomes=count(eps), all_ticks=st(allv), far_ticks=st(farv),
               over_ticks=over_n, left_band=dict(n=len(left), outcomes=count(left)),
               left_band_above=[e for e in left if e['z_range'][1] > 1.52],
               criteria={'1_far_p99<0.10': st(farv)['p99'] < 0.10, '2_far_max<0.32': st(farv)['max'] < 0.32,
                         '3_over=0': over_n == 0, '4_left_band_success=0': not any(e['outcome'] == 'success' for e in left)},
               events=len(events), events_min_dist_hist=hist(events), events_big_dz_gt_0p32=len(big), big_min_dist_hist=hist(big))
    (Path(run) / 'stress_analysis.json').write_text(json.dumps(dict(res, event_list=events, left_band_list=left), indent=1))
    return res, events


def compare(a, b):
    import torch
    A, B = torch.load(a, weights_only=False), torch.load(b, weights_only=False)
    out = {}
    for k in A:
        if not torch.is_tensor(A[k]):
            continue
        same = A[k].shape == B[k].shape and bool(torch.equal(A[k], B[k]))
        diff = None if A[k].shape != B[k].shape else float((A[k].double() - B[k].double()).abs().max())
        out[k] = dict(bit_identical=same, max_abs_diff=diff, shape=list(A[k].shape))
    print(json.dumps(out, indent=1))
    return all(v['bit_identical'] for v in out.values())


def main():
    args = parse()
    if args.mode == 'compare':
        sys.exit(0 if compare(*args.paths) else 1)
    if args.mode == 'analyze':
        for run in args.paths:
            print(json.dumps(analyze(run)[0], indent=1))
        return
    import torch
    import train_s1
    from isaacsim import SimulationApp

    action = args.base_action if args.mode in ('lock', 'stress') else 'rq1_yaw'
    targs = SimpleNamespace(action=action, obsheight='h044', train='rstp', speed='k100', ppo='const',
                            layout='mirror' if args.mode == 'mirror' else 'canon', safety='none',
                            num_envs=args.num_envs, seed=0, output_dir=args.output_dir)
    config, scenario = train_s1.compose(targs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480, 'fast_shutdown': True})
    try:
        train_s1.shared_run.prepare_reference_imports(config)
        if args.clear:                                 # diagnostic world: one far shelf instead of the warehouse
            import s1_env
            s1_env.RQ1S1Env._terrain_shelves = lambda self: [('FAR', 18.0, 18.0, 0.5, 0.5, 2.0)]
        env = train_s1.build_env(targs, config, scenario)
        N, dev, K = env.num_envs, env.device, env._box_count
        g = torch.Generator().manual_seed(1234)
        rep = dict(mode=args.mode, describe=env.describe())
        if args.mode == 'regress':
            rec = {k: [] for k in ('obs', 'reward', 'done', 'state', 'box_pos', 'target_yaw', 'action')}
            rec['obs'].append(env.obs.cpu())
            for t in range(args.decisions):
                a = (torch.rand(N, env.act_dim, generator=g) * 2.4 - 1.2).to(dev)
                obs, r, done, info = env.decision_step(a)
                for k, v in (('obs', obs), ('reward', r), ('done', done), ('state', env.state[:, 0, :13]),
                             ('box_pos', env.box_pos), ('target_yaw', env.target_yaw), ('action', a)):
                    rec[k].append(v.detach().cpu().clone())
            torch.save({k: torch.stack(v) for k, v in rec.items()}, args.output_dir / 'regress.pt')
            rep['episodes_ended'] = len(env.records)
        elif args.mode == 'lock':
            env.enable_lock_diag()
            if args.lock_gain is not None and env.alt_lock is not None:
                env.alt_lock = dict(env.alt_lock, gain=args.lock_gain)
            env.tick_log = []
            live_log = []
            for t in range(args.decisions):
                if t % args.hold == 0:
                    a = (torch.rand(N, env.act_dim, generator=g) * 2 - 1).to(dev)
                sign = 1.0 if (t * 6 / 62) % 4.0 < 2.0 else -1.0
                if env.planar:
                    a[:, 2] = sign * args.yaw                    # planar_yaw: [vx, vy, yaw rate]
                else:
                    a[:, 2], a[:, 3] = 0.0, sign * args.yaw      # rq1_yaw baseline: vz command 0, no lock
                n0 = len(env.tick_log)
                rec0 = len(env.records)
                env.decision_step(a)
                # live mask per tick of this decision: env not yet past its episode end (end tick inclusive)
                for j in range(len(env.tick_log) - n0):
                    live_log.append(torch.ones(N, dtype=torch.bool, device=dev))
                if env.records[rec0:]:
                    end_dec = torch.zeros(N, dtype=torch.long, device=dev)
                    for r in env.records[rec0:]:
                        end_dec[r['env']] = r['ticks'] % 6 if r['ticks'] % 6 else 6       # tick within decision
                    for j in range(6):
                        live_log[n0 + j] &= ~((end_dec > 0) & (j + 1 > end_dec))
            ticks = torch.stack(env.tick_log)                    # (T, N, 6): x, y, z, yaw, target_yaw, vx
            torch.save(dict(ticks=ticks.cpu(), live=torch.stack(live_log).cpu(), records=env.records,
                            columns=['x', 'y', 'z', 'yaw', 'target_yaw', 'vx']), args.output_dir / 'lock_ticks.pt')
            z = ticks[..., 2]
            dz = (z - 1.2).abs()
            rep['ticks'] = int(z.shape[0])
            rep['variant'] = dict(action=args.base_action, hold=args.hold, yaw=args.yaw, lock=env.alt_lock)
            rep['max_abs_z_minus_1p2'] = float(dz.max())
            live = torch.stack(live_log)
            rep['live_ticks_max_abs_z_minus_1p2'] = float(dz[live].max())
            rep['live_ticks_p999'] = float(dz[live].quantile(0.999))
            rep['live_ticks_p99'] = float(dz[live].quantile(0.99))
            rep['live_ticks_p50'] = float(dz[live].quantile(0.5))
            rep['live_ticks_frac_gt_0p10'] = float((dz[live] > 0.10).float().mean())
            rep['p99_abs_z_minus_1p2'] = float(dz.flatten().quantile(0.99))
            rep['z_min'], rep['z_max'] = float(z.min()), float(z.max())
            rep['episodes_ended'] = len(env.records)
            rep['outcomes'] = {k: sum(r['outcome'] == k for r in env.records) for k in ('success', 'shelf', 'box', 'oob', 'timeout')}
            rep['over_ticks_total'] = int(sum(r.get('over_ticks', 0) for r in env.records))
            rep['over_ticks_live_envs'] = float(env.acc['over'].sum())
            rep['record_zmin_zmax'] = [min(r['zmin'] for r in env.records), max(r['zmax'] for r in env.records)] if env.records else None
            rep['box_collision_band_m'] = env.band
        elif args.mode == 'stress':
            stress(args, env, torch, rep)
        elif args.mode == 'mirror':
            from sensor import visible_surfaces
            from s1_obs import box_hits, visible_surfaces_batched
            for t in range(10):
                env.decision_step(torch.zeros(N, env.act_dim, device=dev))
            phys = torch.stack([obj.data.root_pos_w for obj in env.dyn_obs_list], 1)       # (N, K, 3)
            rep['physical_box_vs_analytic_max_m'] = float((phys - env.box_pos).norm(dim=-1).max())
            rep['centre_y_canon'] = env.box_center[:, 1].tolist()
            rep['centre_y_env0'] = env.box_center_env[0, :, 1].tolist()
            rep['all_envs_mirrored'] = bool(env.ep_mirror.all())
            amp = env.box_amp
            ana = env.box_center_env + amp * torch.sin(env.box_phase + env.box_freq * (env.tick.float() * env.dt)[:, None])[..., None]
            rep['box_pos_vs_formula_max_m'] = float((ana - env.box_pos).norm(dim=-1).max())
            data = env.lidar.data
            origins, rays, hits = data.pos_w, env.lidar._ray_directions_w, data.ray_hits_w
            static = (hits - origins[:, None]).norm(dim=-1)
            dists = box_hits(origins, rays, env.box_pos, env.box_dims)
            mine = visible_surfaces_batched(origins, static, dists, env.box_pos, env.box_vel, env.box_dims,
                                            env.lidar_range, 5)
            worst = 0.0
            for i in range(N):
                ref = visible_surfaces(origins[i:i + 1], static[i:i + 1], dists[i:i + 1], env.box_pos[i], env.box_vel[i],
                                       env.box_dims, env.lidar_range, 'opaque', 5)
                for x, y in zip(mine, ref):
                    worst = max(worst, float((x[i:i + 1].float() - y.float()).abs().max()))
            rep['packet_vs_shared_visible_surfaces_max_abs'] = worst
            rep['visible_slots_total'] = int(mine[3].sum())
        (args.output_dir / f'{args.mode}.json').write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps({k: v for k, v in rep.items() if k != 'describe'}, default=str), flush=True)
        print('RQ1_TRAIN_COMPLETE', flush=True)
        app.close(skip_cleanup=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        app.close(skip_cleanup=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
