"""RQ1 7.21 checks in Isaac (launched like train_s1.py through run_train.sh).

  regress: fixed action sequence (CPU generator) on a training env (rq1_yaw, h044, rstp, const, canon, N = 64,
           reset_on_done): saves observation, reward, done, drone state, box positions and target_yaw per decision
           (regress.pt). Run before and after a code change and compare bit by bit (compare mode, host).
  lock:    planar_yaw (altitude lock): random horizontal actions U(-1, 1), yaw rate at full +-1 (switching every
           2 s); per tick |z - 1.2| of the active envs; lock diagnostics (fly-over / under ticks).
  mirror:  rq1_layout mirror: box centres y negated; physical box prims vs analytic positions; batched packet vs the
           shared sensor.visible_surfaces env by env (as train_s1 smoke).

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
    p.add_argument('mode', choices=['regress', 'lock', 'mirror', 'compare'])
    p.add_argument('paths', nargs='*')
    p.add_argument('--decisions', type=int, default=120)
    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--label', default='')
    p.add_argument('--hold', type=int, default=1, help='lock: decisions each random action is held')
    p.add_argument('--yaw', type=float, default=1.0, help='lock: |yaw-rate action| (sign switching every 2 s)')
    p.add_argument('--base-action', default='planar_yaw', choices=['planar_yaw', 'rq1_yaw'],
                   help='lock: rq1_yaw = baseline without the lock (vz action 0)')
    p.add_argument('--lock-gain', type=float, default=None, help='lock: diagnostic override of the lock gain (not the config)')
    return p.parse_args()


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
    import torch
    import train_s1
    from isaacsim import SimulationApp

    action = args.base_action if args.mode == 'lock' else 'rq1_yaw'
    targs = SimpleNamespace(action=action, obsheight='h044', train='rstp', speed='k100', ppo='const',
                            layout='mirror' if args.mode == 'mirror' else 'canon', safety='none',
                            num_envs=args.num_envs, seed=0, output_dir=args.output_dir)
    config, scenario = train_s1.compose(targs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480, 'fast_shutdown': True})
    try:
        train_s1.shared_run.prepare_reference_imports(config)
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
