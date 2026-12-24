"""Batched evaluation of RQ1 S1 checkpoints in Isaac Sim (run through run_train.sh, checkpoints under /inputs).

  eval --checkpoint /inputs/<run>/<cond>_s<seed>/policy.pt [--seeds shared,heldout] [--no-look-too]

One environment per (seed, condition), deterministic mean action, GRU reset at the episode start, no auto-reset.
The action variant and box height come from the checkpoint cfg. Seeds: shared = 10000-10011 (the benchmark's
evaluation seeds), heldout = 20000-20199; final = 30000-30399 (7.24); training seeds start at 1e8 (s1_env.TRAIN_SEED_STRIDE), so both sets
are outside training. --no-look-too adds a copy of every seed with the no_look counterfactual (slots outside
+-80 deg of the goal direction removed; depth unchanged).
Options (s1_evalopts.py, off by default): --alt-safety applies the altitude safety filter between the policy and
Lee every tick, --full-safety the altitude + wall filter; --tick-diag also writes ticks.pt (per-tick command /
velocity / nearest box).
--layout canon | mirror (7.21; rq1_layout): box centres as trained / y negated. The lock diagnostics (s1_env
enable_lock_diag: per-tick z range, ticks over / under a box, detour |y| at x = +-2, back-off before x = -2) are
always on (evaluation only). --act-diag also writes actions.pt (per-decision policy mean action and the Lee velocity
command of the decision's first tick, for the eval_s1 / run_s1_shared parity check).
7.23: the policy class (rq1_policy plain | sym_y) comes from the checkpoint cfg (absent = plain); --mid-y Y fixes the
middle box's centre y; every row has the side on which the drone first passed the middle box (mid_pass); --hit-diag: collision_diag per box hit; --bob-flip negates
every box's z amplitude (y / z of a box share one phase, so the bob otherwise tells canon from mirror).
Writes episodes.json (one row per episode) and summary.json (per seed set and condition).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_s1   # noqa: E402  (puts the shared benchmark on sys.path)
import s1_evalopts  # noqa: E402
import s1_sym  # noqa: E402
from s1_action import official  # noqa: E402

SEED_SETS = {'shared': list(range(10000, 10012)), 'heldout': list(range(20000, 20200)),
             'final': list(range(30000, 30400))}


def safety_mode(args):
    assert not (args.alt_safety and args.full_safety), '--alt-safety or --full-safety, not both'
    return 'full' if args.full_safety else 'z' if args.alt_safety else None


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['eval'])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--seeds', default='shared,heldout')
    p.add_argument('--no-look-too', action='store_true')
    p.add_argument('--alt-safety', action='store_true', help='evaluation-only altitude safety filter (default off)')
    p.add_argument('--tick-diag', action='store_true', help='write per-tick diagnostics to ticks.pt')
    p.add_argument('--full-safety', action='store_true', help='altitude + wall safety filter (default off)')
    p.add_argument('--vis-diag', action='store_true',
                   help='write per-decision box visibility (observation the policy acted on) to visibility.pt')
    p.add_argument('--speed', choices=['k075', 'k100', 'k125', 'k150', 'k200'], default=None,
                   help="box speed variant (default: the checkpoint's training speed)")
    p.add_argument('--layout', choices=['canon', 'mirror'], default='canon',
                   help='box layout (rq1_layout): canon, or mirror (every box centre y negated)')
    p.add_argument('--mid-y', type=float, default=None,
                   help='evaluation only: fixed centre y of the middle box (index 2); other boxes canonical')
    p.add_argument('--bob-flip', action='store_true',
                   help="evaluation only: negate every box's z amplitude (vertical bob in antiphase; default off)")
    p.add_argument('--hit-diag', action='store_true',
                   help='evaluation only: per box collision, visibility before it, velocities at impact, contact face (row["hit"])')
    p.add_argument('--act-diag', action='store_true', help='write per-decision actions / first-tick commands to actions.pt')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--label', default='')
    return p.parse_args()


def summarize(rows):
    n = len(rows)
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    succ = [r for r in rows if r['outcome'] == 'success']
    out = dict(n=n, success=len(succ) / n)
    for k in ('shelf', 'box', 'oob', 'timeout'):
        out[k] = sum(r['outcome'] == k for r in rows) / n
    for k in ('ceiling', 'floor', 'side'):
        out[f'oob_{k}'] = sum(r['oob_kind'] == k for r in rows) / n
    out.update(arrival_s=mean([r['time_s'] for r in succ]), path_m=mean([r['path_m'] for r in succ]),
               min_static_mean=mean([r['min_static_m'] for r in rows]), min_static_min=min(r['min_static_m'] for r in rows),
               min_dynamic_mean=mean([r['min_dynamic_m'] for r in rows]),
               min_dynamic_min=min(r['min_dynamic_m'] for r in rows),
               mid_z=mean([r['mid_z'] for r in rows if r['mid_z'] is not None]),
               max_z=max(r['max_z'] for r in rows), max_z_mean=mean([r['max_z'] for r in rows]),
               frac_mid_above_box=mean([r['frac_mid_above_box'] for r in rows if r['frac_mid_above_box'] is not None]),
               frac_mid_below_box=mean([r['frac_mid_below_box'] for r in rows if r['frac_mid_below_box'] is not None]),
               mean_abs_yaw=mean([r['mean_abs_yaw'] for r in rows]))
    if rows and 'zmin' in rows[0]:              # lock diagnostics (7.21)
        out.update(z_min=min(r['zmin'] for r in rows), z_max=max(r['zmax'] for r in rows),
                   over_ticks=sum(r['over_ticks'] for r in rows),
                   episodes_with_over_ticks=sum(r['over_ticks'] > 0 for r in rows),
                   detour_frac=sum(r['detour'] for r in rows) / n,
                   backoff_gt1m_frac=sum(r['backoff_pre_m2_m'] > 1.0 for r in rows) / n,
                   backoff_mean_m=mean([r['backoff_pre_m2_m'] for r in rows]))
    if rows and 'altitude_violation' in rows[0]:   # planar models: official success excludes altitude violations
        out.update(official(rows, lambda r: r['outcome'] == 'success'))
    if rows and 'mid_pass' in rows[0]:         # side of the middle box when first passing it (left = +y)
        out['mid_pass'] = {str(s): dict(n=sum(r['mid_pass'] == s for r in rows),
                                        success=sum(r['mid_pass'] == s and r['outcome'] == 'success' for r in rows))
                           for s in ('left', 'right', None)}
    looks = [j for r in rows for j in r.get('junctions', [])]
    if looks:
        big = [j for j in looks if abs(j['peak_yaw']) >= LOOK_RAD]
        out['junction'] = dict(approaches=len(looks), frac_look_20deg=len(big) / len(looks),
                               frac_look_45deg=sum(abs(j['peak_yaw']) >= math.radians(45) for j in looks) / len(looks),
                               frac_looks_toward_box_side=(sum(j['toward_box'] for j in big) / len(big)) if big else None,
                               mean_peak_abs_yaw=mean([abs(j['peak_yaw']) for j in looks]))
    return out


LOOK_RAD = math.radians(20)
JUNCTIONS = ((-2.8, 0, -2.0), (1.2, 1, 2.0))    # cross-aisle near edge x, crossing box index, aisle centre x


def junction_looks(traj, i, dec_dt):
    """Peak signed yaw in the 1 s before the drone first crosses each cross aisle's near edge (active decisions)."""
    active = traj[:, i, 6] > 0
    x, yaw = traj[:, i, 0], traj[:, i, 3]
    out = []
    win = max(1, round(1.0 / dec_dt))
    for edge, k, centre in JUNCTIONS:
        hit = ((x >= edge) & active).nonzero()
        if len(hit) == 0:
            continue
        t = int(hit[0])
        seg = yaw[max(0, t - win + 1):t + 1]
        peak = float(seg[seg.abs().argmax()])
        box_y = float(traj[t, i, 4 + k])
        out.append(dict(junction_x=centre, peak_yaw=peak, box_y=box_y,
                        toward_box=bool(abs(peak) >= LOOK_RAD and (peak > 0) == (box_y > 0))))
    return out


def middle_pass(traj, i):
    """First active decision with drone x > middle-box x: side = sign of drone y - box y (left = +y, flying +x)."""
    t = traj[traj[:, i, 6] > 0, i]
    hit = (t[:, 0] > t[:, 7]).nonzero()
    if len(hit) == 0:
        return dict(mid_pass=None, mid_pass_dy=None, mid_end_dy=float(t[-1, 1] - t[-1, 8]))
    r = t[int(hit[0])]
    dy = float(r[1] - r[8])
    return dict(mid_pass='left' if dy > 0 else 'right', mid_pass_dy=dy, mid_end_dy=None)


STOPPED_MPS, FACE_WINDOW = 0.3, 5         # 7.24 definitions (RESULTS.md 7.24.1), fixed before the P4L training


def collision_diag(traj, vis, row, h, dt):
    """7.24: one box collision. visible_s: how long the box had been in every consecutive observation up to the last one
    the policy acted on (0 = not in the last one); first_seen_s: time since it was first visible; speed_0p5s: drone path
    length / time over the last 5 decisions; face: side of the padded box that was entered (x or y, smaller overlap);
    kind: stopped (speed_0p5s < 0.3 m/s: hit while hovering), else drove_into_side (x face: the drone flew into the side
    of a box moving along y) or swept (y face: moving drone, entered through the box's front / rear face)."""
    i, b = row['env'], h['box']
    n = int((traj[:, i, 6] > 0).sum())
    v = vis[:n, i, b].tolist()
    run = next((k for k, x in enumerate(reversed(v)) if not x), n)
    first = v.index(True) if True in v else None
    t_dec = 6 * dt
    k0 = max(n - 1 - FACE_WINDOW, 0)
    path = float((traj[k0 + 1:n, i, :2] - traj[k0:n - 1, i, :2]).norm(dim=-1).sum())
    speed = path / max((row['ticks'] - 6 * (k0 + 1)) * dt, dt)
    dx, dy = (abs(h['drone_pos'][j] - h['box_pos'][j]) for j in (0, 1))
    face = 'x' if dx > dy else 'y'              # same half extents in x and y: the smaller overlap is the larger offset
    kind = 'stopped' if speed < STOPPED_MPS else 'drove_into_side' if face == 'x' else 'swept'
    return dict({k: x for k, x in h.items() if k != 'env'}, visible_s=run * t_dec, first_seen_s=None if first is None else (n - first) * t_dec,
                drone_speed=math.hypot(*h['drone_vel'][:2]), box_speed=math.hypot(*h['box_vel'][:2]), speed_0p5s=speed, face=face, kind=kind)


def main():
    args = parse()
    import torch

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cc = ckpt['cfg']
    targs = SimpleNamespace(action=cc['action'], obsheight=cc['obsheight'], num_envs=0, seed=0,
                            output_dir=args.output_dir, speed=args.speed or cc.get('speed', 'k100'), layout=args.layout,
                            policy=cc.get('rq1_policy', 'plain'))
    config, scenario = train_s1.compose(targs)
    from omegaconf import OmegaConf
    from isaacsim import SimulationApp

    seeds, sets = [], []
    for name in args.seeds.split(','):
        seeds += SEED_SETS[name]
        sets += [name] * len(SEED_SETS[name])
    conds = ['normal'] * len(seeds)
    if args.no_look_too:
        seeds, sets, conds = seeds * 2, sets * 2, conds + ['no_look'] * len(seeds)
    targs.num_envs = len(seeds)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, args.output_dir / 'benchmark.yaml', resolve=True)
    meta = dict(label=args.label, argv=sys.argv, checkpoint=args.checkpoint,
                checkpoint_sha256=train_s1.sha256(args.checkpoint), checkpoint_cfg=cc, cond=ckpt.get('cond'),
                seeds=args.seeds, no_look_too=args.no_look_too, policy='deterministic mean action',
                alt_safety=s1_evalopts.alt_safety_desc() if args.alt_safety else None, tick_diag=args.tick_diag,
                safety_filter=s1_evalopts.safety_desc(safety_mode(args)), checkpoint_safety=cc.get('safety', 'none'),
                speed=targs.speed, checkpoint_speed=cc.get('speed', 'k100'), layout=args.layout, mid_y=args.mid_y, bob_flip=args.bob_flip, hit_diag=args.hit_diag,
                rq1_policy=targs.policy, research_dirty=os.environ.get('RQ1_RESEARCH_DIRTY'),
                checkpoint_layout=cc.get('layout', 'canon'), altitude_lock=cc.get('altitude_lock'),
                shared_commit=os.environ.get('NAVRL_SHARED_COMMIT'),
                research_commit=os.environ.get('RQ1_RESEARCH_COMMIT'),
                files_sha256={p.name: train_s1.sha256(p) for p in sorted(HERE.glob('*.py'))})
    (args.output_dir / 'rq1_eval.json').write_text(json.dumps(meta, indent=2))
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480, 'fast_shutdown': True})
    try:
        train_s1.shared_run.prepare_reference_imports(config)
        dev = 'cuda'
        no_look = torch.tensor([c == 'no_look' for c in conds], device=dev)
        env = train_s1.build_env(targs, config, scenario, seeds=seeds, reset_on_done=False, no_look=no_look, mid_y=args.mid_y,
                                 bob_flip=args.bob_flip)
        assert env.obs_dim == ckpt['obs_dim'] and env.act_dim == ckpt['act_dim'], 'checkpoint / env mismatch'
        Policy, _ = train_s1.load_trainer(HERE / 'train.py', {}, None)
        Policy = s1_sym.policy_class(Policy, targs.policy)
        pol = Policy(ckpt['obs_dim'], act_dim=ckpt['act_dim'], recurrent=cc.get('recurrent', True)).to(dev)
        pol.load_state_dict(ckpt['state'], strict=True)
        pol.eval()
        policy_std = pol.logstd.detach().clamp(-3.0, 0.0).exp().tolist()
        if env.planar:                      # the lock (z, gain, vmax) comes from the checkpoint cfg
            assert env.alt_lock == cc['altitude_lock'], (env.alt_lock, cc['altitude_lock'])
            env.alt_lock = dict(cc['altitude_lock'])
        env.enable_lock_diag()
        N = env.num_envs
        hook = None
        if safety_mode(args) or args.tick_diag:
            hook = s1_evalopts.LeeHook(env.lee, env, diag=args.tick_diag, mode=safety_mode(args))
            env.lee = hook
        env.traj_log = []
        if args.hit_diag:
            env.hit_diag = []
        if args.vis_diag or args.hit_diag:
            env.vis_log = []
            env.observe()       # recompute the first observation's packet with visibility on (same observation)
        h = pol.init_h(N, dev)
        first = torch.ones(N, dtype=torch.bool, device=dev)
        acts, cmds = [], []
        if args.act_diag:                        # record the first tick's Lee velocity command of every decision
            class LeeRecorder(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner

                def forward(self, *a, **k):
                    if len(cmds) < len(acts):
                        cmds.append(k['target_vel'][:, 0].detach().clone())
                    return self.inner(*a, **k)
            env.lee = LeeRecorder(env.lee)
        with torch.no_grad():
            for _ in range(env.max_decisions + 2):
                mu, _, h = pol.step(env.obs, h, first)
                first = torch.zeros_like(first)
                if args.act_diag:
                    acts.append(mu.detach().clone())
                env.decision_step(mu)
                if bool(env.finished.all()):
                    break
        if not bool(env.finished.all()):
            bad = (~env.finished).nonzero().squeeze(-1).tolist()
            dump = [dict(env=i, seed=seeds[i], cond=conds[i], tick=int(env.tick[i]), dec=int(env.dec[i]),
                         state=env.state[i, 0, :13].tolist()) for i in bad[:20]]
            (args.output_dir / 'unfinished.json').write_text(json.dumps(dict(n=len(bad), first=dump), indent=1))
            raise RuntimeError(f'{len(bad)} episodes did not end; see unfinished.json')
        traj = torch.stack(env.traj_log).cpu()            # (T, N, 9) per decision
        dec_dt = env.dt * 6
        rows = sorted((dict(r, set=sets[r['env']], cond=conds[r['env']], junctions=junction_looks(traj, r['env'], dec_dt),
                            **middle_pass(traj, r['env']))
                       for r in env.records), key=lambda r: r['env'])
        if args.hit_diag:
            vis = torch.stack(env.vis_log).cpu()
            by_env = {h['env']: h for h in env.hit_diag}
            for r in rows:
                r['hit'] = collision_diag(traj, vis, r, by_env[r['env']], env.dt) if r['outcome'] == 'box' else None
        lo, hi = env._lows.cpu(), env._highs.cpu()
        xy = traj[..., None, :2]
        inside = ((xy >= lo[:, :2]) & (xy <= hi[:, :2])).all(-1).any(-1) & (traj[..., 6] > 0)
        shelves = dict(shelf_top_m=float(hi[:, 2].max()), flight_ceiling_m=env.bounds[3],
                       decisions_with_xy_over_a_shelf=int(inside.sum()),
                       max_z_any=float(traj[..., 2][traj[..., 6] > 0].max()))
        torch.save(dict(traj=traj, columns=['x', 'y', 'z', 'yaw', 'box0_y', 'box1_y', 'active', 'mid_x', 'mid_y'], seeds=seeds,
                        conds=conds), args.output_dir / 'trajectories.pt')
        assert [r['env'] for r in rows] == list(range(N)) and all(r['seed'] == seeds[r['env']] for r in rows)
        if args.vis_diag:
            torch.save(dict(visible=torch.stack(env.vis_log).cpu(), seeds=seeds, conds=conds,
                            note='(T, N, K) per decision: box visible in the observation the policy acted on'),
                       args.output_dir / 'visibility.pt')
        if hook is not None and hook.rows:
            torch.save(dict(ticks=torch.stack(hook.rows).cpu(), columns=s1_evalopts.TICK_COLUMNS, seeds=seeds,
                            conds=conds, dt=env.dt), args.output_dir / 'ticks.pt')
        if args.act_diag:
            torch.save(dict(actions=torch.stack(acts).cpu(), commands=torch.stack(cmds).cpu(), seeds=seeds, conds=conds,
                            note='(T, N, act_dim) policy mean action per decision; (T, N, 3) Lee target_vel at the '
                                 "decision's first tick"), args.output_dir / 'actions.pt')
        (args.output_dir / 'episodes.json').write_text(json.dumps(rows, indent=1))
        summary = {}
        for s in dict.fromkeys(sets):
            for c in dict.fromkeys(conds):
                sel = [r for r in rows if r['set'] == s and r['cond'] == c]
                if sel:
                    summary[f'{s}/{c}'] = summarize(sel)
        if env.dz_log:                      # |z - lock z| over every tick of every episode
            dz = torch.stack(env.dz_log).cpu()
            for key in [k for k in summary if '/' in k]:
                s, c = key.split('/')
                v = dz[:, [i for i in range(N) if sets[i] == s and conds[i] == c]]
                v = v[~v.isnan()].double()
                summary[key]['altitude_dev'] = dict(ticks=len(v), max=float(v.max()), p99=float(v.quantile(0.99)),
                                                    p50=float(v.quantile(0.5)), frac_gt_0p10=float((v > 0.10).double().mean()))
        summary['shelves'] = shelves
        summary['policy_std'] = policy_std
        summary['layout'] = dict(layout=args.layout, box_center_env0=(env.box_center_env[0] if env.box_center_env is not None
                                                                     else env.box_center).tolist(),
                                 box_amplitude=env.box_amp.tolist(), mid_y=args.mid_y, bob_flip=args.bob_flip)
        vmax_box = env.box_amp.norm(dim=-1)[None] * env.box_freq.abs()              # (N, K): max |v| = |A| f
        summary['box_speed'] = dict(speed_k=env.speed_k, max_mps=vmax_box.max(0).values.tolist(),
                                    mean_episode_max_mps=vmax_box.mean(0).tolist())
        (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
        print('RQ1_EVAL_COMPLETE', flush=True)
        app.close(skip_cleanup=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
