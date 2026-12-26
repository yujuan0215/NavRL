"""'check' mode of run_rq1_train_final.py: geometry checks of the mission generator and a scripted (no avoidance) flight."""
import json
from collections import Counter

import torch


def check(args, config, scenario):
    import train_s1
    from s1_obs import wrap, yaw_of

    env = train_s1.build_env(args, config, scenario)
    N, dev, rep = env.num_envs, env.device, {}
    ar = torch.arange(N, device=dev)
    rel = (env.box_pos - env.start_pt[:, None]).norm(dim=-1)
    pm, op = env.peer_mode, env.open_mode
    rep['frac'] = dict(peer=float(pm.float().mean()), open=float(op.float().mean()), peers_on=float(env.pk_on[pm].float().mean()),
                       change=float(env.t_change.isfinite()[pm].float().mean()), legs=dict(Counter(env.n_legs[pm].tolist())), dwell=dict(Counter(round(x) for x in env.dwell_req[pm, 0].tolist())))
    rep['start_min_dist'] = dict(cube=float(rel[~pm][:, :5].min()), peer=float(rel[pm][:, 5:].min()))
    phys = torch.stack([o.data.root_pos_w for o in env.dyn_obs_list], 1) - env.off[:, None]
    rep['physical_box_err'] = float((phys - env.box_pos).norm(dim=-1).max())
    rep['start_err'] = float((env.state[:, 0, :3] - env.start_pt).norm(dim=-1).max())
    met, tot, open_static = torch.full((N,), 9., device=dev), Counter(), 0
    recs, mind, peer_err = [], [], 0.
    prev, prev_tick = env.box_pos.clone(), env.tick.clone()
    for k in range(int(__import__('os').environ.get('CHECK_STEPS', 620))):
        st = env.state[:, 0]
        yaw, d = yaw_of(st[:, 3:7]), env.goal - st[:, :3]
        u = d[:, :2] / d[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sp = (d[:, :2].norm(dim=-1) * 1.5).clamp(max=.8)
        c, s = yaw.cos(), yaw.sin()
        a = torch.stack([(c * u[:, 0] + s * u[:, 1]) * sp, (-s * u[:, 0] + c * u[:, 1]) * sp,
                         (wrap(torch.atan2(u[:, 1], u[:, 0]) - yaw) * 2).clamp(-1, 1)], -1)
        env.decision_step(a)
        # box velocity vs finite difference (same episode only)
        same = env.tick == prev_tick + 6
        fd = (env.box_pos - prev)[same] / (6 * env.dt)
        e = (fd - env.box_vel[same]).norm(dim=-1)
        mind.append(float((e > .4).float().mean()))
        prev, prev_tick = env.box_pos.clone(), env.tick.clone()
        # open scene: every depth ray that is not on a box is at maximum range
        pk = env.last_packet
        nobox = ~pk['dynamic_valid'].any(-1) & env.open_mode
        if nobox.any():
            open_static = max(open_static, float((4. - pk['depth'][nobox]).max()))
        recs += env.records; env.records = []
    for m in ('cube_wh', 'cube_open', 'peer_wh', 'peer_open'):
        r = [x for x in recs if x['mode'] == m]
        ok = [x['time_s'] for x in r if x['outcome'] == 'success']
        rep[m] = dict(n=len(r), **dict(Counter(x['outcome'] for x in r)), mean_success_s=sum(ok) / max(len(ok), 1),
                      max_s=max([x['time_s'] for x in r], default=0), places=sum(x['places'] for x in r) / max(len(r), 1), box_hits=dict(Counter(x['box_index'] for x in r)))
    rep.update(goal_changes=env.n_changes, box_vel_mismatch_frac=sum(mind) / len(mind), open_depth_error=open_static,
               z_range=[float(env.state[:, 0, 2].min()), float(env.state[:, 0, 2].max())])
    (args.output_dir / 'check_final.json').write_text(json.dumps(rep, indent=1))
    print('CHECK ' + json.dumps(rep), flush=True)
