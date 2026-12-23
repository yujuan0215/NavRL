"""RQ1 7.23 checks of the symmetric policy (rq1_policy/sym_y), its observation mirror and rq1_layout/jitter.

  collect (container, run_train.sh; --layout canon | jitter): training env (planar_yaw_g4, h044, rstp, reset_on_done),
          random actions: observation / reset sequence, per-episode seed, phase, frequency, start and middle-box y ->
          seq.pt. canon also: (3) equivariance of a random-weight policy on that sequence and (4) geometry: y-mirrored
          drone states and boxes through the real sensing code vs Mo(observation).
  draws   (host): jitter vs canon draws of the same episode seeds.   check_723.py draws CANON_DIR JITTER_DIR
  weights (host): bit comparison of checkpoints and logs.            check_723.py weights A_DIR B_DIR [A B ...]
"""
import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['collect', 'draws', 'weights'])
    p.add_argument('dirs', nargs='*', type=Path)
    p.add_argument('--layout', choices=['canon', 'jitter'], default='canon')
    p.add_argument('--decisions', type=int, default=200)
    p.add_argument('--num-envs', type=int, default=256)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--label', default='')
    return p.parse_args()


def equivariance(torch, base, obs, first):
    """max |mu(o) - Ma(mu(Mo(o)))| and |v(o) - v(Mo(o))| along the sequence; weights random (init) / all enlarged."""
    import s1_sym
    out = dict(decisions=len(obs), envs=obs.shape[1], resets_inside=int(first[1:].sum()),
               envs_with_reset=int(first[1:].any(0).sum()),
               involution_obs=float((s1_sym.mirror_obs(s1_sym.mirror_obs(obs)) - obs).abs().max()))
    a = torch.randn(1000, 3, device=obs.device)
    out['involution_action'] = float((s1_sym.mirror_action(s1_sym.mirror_action(a)) - a).abs().max())
    for name in ('init', 'mu_head_x100'):
        for cls in ('sym_y', 'plain'):
            torch.manual_seed(5)
            pol = s1_sym.policy_class(base, cls)(133, act_dim=3).to(obs.device)
            with torch.no_grad():
                if name != 'init':
                    pol.mu.weight *= 100.0
                h1, h2 = pol.init_h(obs.shape[1], obs.device), pol.init_h(obs.shape[1], obs.device)
                dm = dv = dh = mm = 0.0
                for o, f in zip(obs, first):
                    m1, v1, h1 = pol.step(o, h1, f)
                    m2, v2, h2 = pol.step(s1_sym.mirror_obs(o), h2, f)
                    dm = max(dm, float((m1 - s1_sym.mirror_action(m2)).abs().max()))
                    dv = max(dv, float((v1 - v2).abs().max()))
                    mm = max(mm, float(m1.abs().max()))
                    if cls == 'sym_y':
                        dh = max(dh, float((h1 - torch.cat([h2[:, 256:], h2[:, :256]], -1)).abs().max()))
            out[f'{cls}_{name}'] = dict(mu_max_diff=dm, v_max_diff=dv, hidden_swap_max_diff=dh, mu_abs_max=mm,
                                        hidden_shape=list(h1.shape), params=sum(p.numel() for p in pol.parameters()))
    return out


def geometry(torch, env, rounds=8):
    """Envs 0..N/2-1: random states; envs N/2..: their y-mirror. Real sensing (env.observe) for both."""
    import s1_sym
    from isaacsim.core.simulation_manager import SimulationManager
    from s1_obs import box_hits, visible_surfaces_batched, pack_observation, yaw_of
    N, H, dev, K = env.num_envs, env.num_envs // 2, env.device, env._box_count
    g = torch.Generator().manual_seed(7)
    U = lambda lo, hi, *s: (lo + (hi - lo) * torch.rand(*s, generator=g)).to(dev)
    ids = torch.arange(N, device=dev)
    both = lambda x, s: torch.cat([x, x * torch.tensor(s, device=dev)])
    my = [1., -1., 1.]
    slot_err, depth, dmask, own_err, state_err = [], [], [], [], []
    valid_mismatch, slots_total, order_swaps, ana_err, ana_mesh, ana_slot_err, examples, yaws = 0, 0, 0, [], [], [], [], []
    shelf_c, shelf_d = (env._lows + env._highs) / 2, env._highs - env._lows
    for r in range(rounds):
        x, z = U(-7, 7, H), U(1.1, 1.3, H)
        lane = torch.randint(0, 5, (H,), generator=g).to(dev)          # 3/5 middle aisle, else a side aisle
        y = torch.where(lane < 3, U(-.6, .6, H), torch.where(lane == 3, 2.6, -2.6) + U(-.6, .6, H))
        yaw, roll, pitch = U(-math.pi, math.pi, H), U(-.15, .15, H), U(-.15, .15, H)
        yaws.append(yaw)
        cy, sy, cp, sp, cr, sr = (yaw / 2).cos(), (yaw / 2).sin(), (pitch / 2).cos(), (pitch / 2).sin(), (roll / 2).cos(), (roll / 2).sin()
        q = torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                         cr * cp * sy - sr * sp * cy], -1)
        pos, quat = both(torch.stack([x, y, z], -1), my), both(q, [1., -1., 1., -1.])
        vel = both(torch.stack([U(-1.3, 1.3, H), U(-1.3, 1.3, H), U(-.4, .4, H)], -1), my)
        env.drone.set_world_poses(pos[:, None], quat[:, None], ids)
        env.drone.set_velocities(torch.cat([vel, torch.zeros_like(vel)], -1)[:, None], ids)
        env.lidar.reset(ids)
        view = SimulationManager.get_physics_sim_view()
        if view is not None:
            view.flush()
        env.state = env.drone.get_state(env_frame=False)
        s = env.state[:, 0, :10]
        state_err.append((s - torch.cat([pos, quat * torch.sign((quat * s[:, 3:7]).sum(-1, keepdim=True)), vel], -1)).abs().max())
        centre = env.box_center.expand(H, K, 3).clone()
        centre[:, 2, 1] = U(-.3, .3, H)
        ang, fr = U(0, 2 * math.pi, H, K), U(.4, 1.1, H, K)
        env.box_pos = both(centre + env.box_amp * ang.sin()[..., None], my)
        env.box_vel = both(env.box_amp * (fr * ang.cos())[..., None], my)
        o = env.observe().clone()
        a, b = s1_sym.mirror_obs(o[:H]), o[H:]
        own_err.append((a[:, :10] - b[:, :10]).abs().max())
        sa, sb = a[:, 78:].reshape(H, 5, 11), b[:, 78:].reshape(H, 5, 11)
        ok = ((sa[..., 0] > .5) == (sb[..., 0] > .5)).all(-1)
        valid_mismatch += int((~ok).sum())
        slots_total += int((sa[..., 0] > .5).sum())
        e = (sa - sb).abs().amax((-1, -2))
        swap = ok & ((sa[..., 1:4] - sb[..., 1:4]).abs().amax((-1, -2)) > 1e-3)
        order_swaps += int(swap.sum())
        slot_err.append(torch.where(ok, e, torch.nan))
        dd = (a[:, 10:78] - b[:, 10:78]).abs() * 4.0                    # metres
        depth.append(dd)
        # analytic shelves + floor instead of the terrain mesh, same rays
        data = env.lidar.data
        org, rays = data.pos_w, env.lidar._ray_directions_w
        mesh = (data.ray_hits_w - org[:, None]).norm(dim=-1)
        floor = torch.where(rays[..., 2] < -1e-6, -org[:, None, 2] / rays[..., 2].clamp(max=-1e-6), torch.inf)
        static = box_hits(org, rays, shelf_c.expand(N, -1, 3), shelf_d).amin(-1).minimum(floor)
        dist = box_hits(org, rays, env.box_pos, env.box_dims)
        de, hit, rows, valid = visible_surfaces_batched(org, static, dist, env.box_pos, env.box_vel, env.box_dims, env.lidar_range, 5)
        oa = pack_observation(dict(ego=env.state[:, 0, :13], depth=de, dynamic=rows, dynamic_valid=valid), env.goal, env.vmax, env.vzmax)
        diff = (s1_sym.mirror_obs(oa[:H]) - oa[H:]).abs()
        ana_err.append(diff[:, 10:78] * 4.0)
        ana_slot_err.append(diff[:, 78:].amax(-1))
        ana_mesh.append((mesh.clamp(max=4.) - static.clamp(max=4.)).abs()[:H])
        for i in (~ok).nonzero().squeeze(-1).tolist()[:5]:
            examples.append(dict(pos=[round(v, 3) for v in pos[i].tolist()], yaw=round(float(yaw[i]), 3),
                                 n=[int((sa[i, :, 0] > .5).sum()), int((sb[i, :, 0] > .5).sum())]))
    st = lambda v: dict(max=float(v.max()), p99=float(v.double().flatten().quantile(.99)), p999=float(v.double().flatten().quantile(.999)),
                        frac_gt_1mm=float((v > 1e-3).double().mean()), frac_gt_0p1m=float((v > .1).double().mean()),
                        frac_gt_0p15m=float((v > .15).double().mean()), n=v.numel())
    D, S, A, AS = torch.cat(depth), torch.cat(slot_err), torch.cat(ana_err), torch.cat(ana_slot_err)
    torch.save(dict(depth=D.cpu(), slot=S.cpu(), analytic=A.cpu()), env._out / 'geometry.pt')
    return dict(pairs=rounds * H, state_set_max_err=float(max(state_err)), own_state_max_err=float(max(own_err)),
                visible_slots=slots_total, pairs_with_different_slot_validity=valid_mismatch, pairs_with_different_slot_order=order_swaps,
                slot_max_err_same_validity=float(S[~S.isnan()].max()), slot_pairs_gt_1em4=int((S > 1e-4).sum()),
                depth_m_mesh=st(D), depth_m_analytic_shelves=st(A), slot_max_err_analytic_shelves=float(AS.max()),
                slot_pairs_gt_1em4_analytic=int((AS > 1e-4).sum()), mesh_vs_analytic_depth_m=st(torch.cat(ana_mesh)),
                examples_validity=examples[:12])


def collect(args):
    import torch
    import train_s1
    from isaacsim import SimulationApp
    targs = SimpleNamespace(action='planar_yaw_g4', obsheight='h044', train='rstp', speed='k100', ppo='lock', layout=args.layout,
                            safety='none', num_envs=args.num_envs, seed=0, output_dir=args.output_dir)
    config, scenario = train_s1.compose(targs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480, 'fast_shutdown': True})
    try:
        train_s1.shared_run.prepare_reference_imports(config)
        env = train_s1.build_env(targs, config, scenario)
        env._out = args.output_dir
        N, dev = env.num_envs, env.device
        eps, seen = {}, set()

        def note():
            for i in range(N):
                s = int(env.ep_seed[i])
                if s not in seen:
                    seen.add(s)
                    c = env.box_center if env.box_center_env is None else env.box_center_env[i]
                    eps[s] = dict(phase=env.box_phase[i].tolist(), freq=env.box_freq[i].tolist(), start=env.start_pos[i].tolist(),
                                  centre=c.tolist())
        note()
        g = torch.Generator().manual_seed(99)
        obs, first = [env.obs.clone()], [torch.ones(N, dtype=torch.bool, device=dev)]
        a = torch.zeros(N, 3, device=dev)
        for t in range(args.decisions - 1):
            if t % 10 == 0:
                a = (torch.rand(N, 3, generator=g) * 2 - 1).to(dev)
                a[:, 0] = a[:, 0].abs()
            o, _, done, _ = env.decision_step(a)
            obs.append(o.clone())
            first.append(done.clone())
            if bool(done.any()):
                note()
        phys = torch.stack([b.data.root_pos_w for b in env.dyn_obs_list], 1)
        rep = dict(layout=args.layout, episodes=len(eps), physical_box_vs_analytic_max_m=float((phys - env.box_pos).norm(dim=-1).max()))
        obs, first = torch.stack(obs), torch.stack(first)
        torch.save(dict(obs=obs[:, :32].cpu(), first=first[:, :32].cpu(), episodes=eps), args.output_dir / 'seq.pt')
        if args.layout == 'canon':                      # the static terrain the LiDAR sees (shelves as a 0.1 m height field)
            mesh = {str(k): m for k, m in env.lidar.meshes.items()}
            torch.save(dict(meshes={k: dict(points=torch.as_tensor(m.points.numpy()), faces=torch.as_tensor(m.indices.numpy()))
                                    for k, m in mesh.items()}, lows=env._lows.cpu(), highs=env._highs.cpu()), args.output_dir / 'terrain.pt')
            base, _ = train_s1.load_trainer(HERE / 'train.py', {}, None)
            rep['equivariance'] = equivariance(torch, base, obs, first)
            rep['geometry'] = geometry(torch, env)
        (args.output_dir / 'check_723.json').write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1), flush=True)
        print('RQ1_CHECK_COMPLETE', flush=True)
        app.close(skip_cleanup=True)
    except BaseException:
        import os
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def draws(dirs):
    import torch
    A, B = (torch.load(d / 'seq.pt', weights_only=False)['episodes'] for d in dirs)
    both = sorted(set(A) & set(B))
    same = {k: all(A[s][k] == B[s][k] for s in both) for k in ('phase', 'freq', 'start')}
    others = all(A[s]['centre'][i] == B[s]['centre'][i] for s in both for i in (0, 1, 3, 4))
    y = torch.tensor([B[s]['centre'][2][1] for s in B])
    expect = [(-.3 + .6 * float(torch.rand(1, generator=torch.Generator().manual_seed(s + 9 * 10 ** 9)))) for s in B]
    res = dict(common_seeds=len(both), identical=same, other_boxes_canon=others, mid_y=dict(n=len(y), min=float(y.min()),
               max=float(y.max()), mean=float(y.mean()), std=float(y.std()), uniform_std=0.6 / 12 ** .5,
               deciles=[round(v, 3) for v in y.quantile(torch.linspace(0, 1, 11)).tolist()]),
               reproducible_from_seed_max_err=float((y - torch.tensor(expect)).abs().max()))
    print(json.dumps(res, indent=1))
    return all(same.values()) and others and res['reproducible_from_seed_max_err'] < 1e-6


def weights(dirs):
    import torch
    ok = True
    for a, b in zip(dirs[::2], dirs[1::2]):
        pa, pb = (next(d.glob('*/policy.pt')) for d in (a, b))
        A, B = (torch.load(p, map_location='cpu', weights_only=False) for p in (pa, pb))
        same = {k: bool(torch.equal(A['state'][k], B['state'][k])) for k in A['state']}
        drop = lambda r: {k: v for k, v in r.items() if k not in ('wall', 'decisions_per_s')}
        logs = {n: [drop(json.loads(x)) for x in open(pa.parent / n)] == [drop(json.loads(x)) for x in open(pb.parent / n)]
                for n in ('log.jsonl', 'env_log.jsonl')}
        new = {k: B['cfg'][k] for k in B['cfg'] if k not in A['cfg']}
        cfg = all(A['cfg'][k] == B['cfg'][k] for k in A['cfg'])
        print(json.dumps(dict(pair=[a.name, b.name], weights_bit_identical=all(same.values()), tensors=len(same), logs_identical=logs,
                              old_cfg_fields_equal=cfg, new_cfg_fields=new)))
        ok &= all(same.values()) and all(logs.values()) and cfg
    return ok


if __name__ == '__main__':
    a = parse()
    if a.mode == 'collect':
        collect(a)
    else:
        sys.exit(0 if dict(draws=draws, weights=weights)[a.mode](a.dirs) else 1)
