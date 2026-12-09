"""Matched evaluation for the shared-warehouse runs (2 x 2 x 3 design).

Outcome: success / coll_dyn / coll_stat / timeout / t_goal
Seeing:  surprise, danger_surprise, coll_unseen (as in evaluate.py; 1.5 m encounters, 1 s look-back)
Approach-zone behaviour (0.6-2.6 m before a blind junction, in the central aisle):
  look_side   mean |sin(heading)|: 0 = looking ahead, 1 = looking straight into the side aisle
  lateral     mean |y| offset from the aisle centre (side-step peeking)
  speed       mean speed;  stop_frac  fraction of steps with speed < 0.2 m/s (waiting at the corner)
  look_side_transp / look_side_opaque: same, split by whether the junction's corner shelves are see-through
Usage: python eval_shared.py "runs_shared/*/policy.pt" results_shared.jsonl
"""
import glob, json, sys
import torch
from train import Policy, make_env


@torch.no_grad()
def evaluate(ckpt, n=2048, seed=12345, device="cuda", scene_override=None):
    c = torch.load(ckpt, map_location=device)
    cfg = dict(c["cfg"]); cfg.update(scene_override or {})
    env = make_env(cfg, n, device, seed, auto_reset=False)
    pol = Policy(c["obs_dim"], act_dim=c.get("act_dim", 3), recurrent=cfg["recurrent"]).to(device)
    pol.load_state_dict(c["state"], strict=False); pol.eval()   # train2 checkpoints carry extra critic/aux heads
    obs = env.observe(); h = pol.init_h(n, device)
    first = torch.ones(n, dtype=torch.bool, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    res = {k: torch.zeros(n, dtype=torch.bool, device=device) for k in ("success", "coll_dyn", "coll_stat", "timeout")}
    t_end = torch.zeros(n, device=device)
    ret = torch.zeros(n, device=device)                 # task return (shaping excluded)
    acc = {k: 0.0 for k in ("appr", "side", "lat", "spd", "stop", "tr_n", "tr_side", "op_n", "op_side", "yaw", "steps")}
    WIN = 30
    hist = torch.zeros(n, env.K, WIN, dtype=torch.bool, device=device)
    met = torch.zeros(n, env.K, dtype=torch.bool, device=device)
    enc = dict(n=0., sur=0., dn=0., dsur=0., cn=0., csur=0.)
    for _ in range(env.max_steps):
        mu, _, h = pol.step(obs, h, first)
        first = torch.zeros_like(first)
        obs, rew, done, info = env.step(mu)
        A = active; A2 = A[:, None]
        ret += (rew - info["shaping"]) * A.float()
        hist = torch.cat([hist[..., 1:], info["vis"][..., None]], -1)
        rel = env.o_pos - env.pos[:, None, :]
        d = rel.norm(dim=-1)
        new = (d < 1.5) & ~met & A2
        met |= d < 1.5
        if new.any():
            vh = hist[new]
            enc["n"] += vh.shape[0]; enc["sur"] += (~vh[:, -10:].any(-1)).sum().item()
            closing = -(rel * (env.o_vel - env.vel[:, None, :])).sum(-1) / d.clamp(min=1e-6)
            ahead = ((rel * env.vel[:, None, :]).sum(-1) > 0) | (env.vel.norm(dim=-1, keepdim=True) < 0.3)
            ds = ((closing > 0.3) & ahead)[new]
            enc["dn"] += ds.sum().item(); enc["dsur"] += (~vh[ds][:, -10:].any(-1)).sum().item()
        cm = info["coll_dyn"] & A
        if cm.any():
            ch = hist[torch.arange(n, device=device), d.argmin(-1)][cm]
            enc["cn"] += ch.shape[0]; enc["csur"] += (~ch[:, -11:-1].any(-1)).sum().item()
        ap = A & info["near_corner"]
        acc["appr"] += ap.sum().item()
        acc["side"] += info["look_side"][ap].sum().item(); acc["lat"] += info["lateral"][ap].sum().item()
        acc["spd"] += info["speed"][ap].sum().item(); acc["stop"] += (info["speed"][ap] < 0.2).sum().item()
        tr = ap & (info["corner_transp"] > 0.99); op = ap & (info["corner_transp"] < 0.01)
        acc["tr_n"] += tr.sum().item(); acc["tr_side"] += info["look_side"][tr].sum().item()
        acc["op_n"] += op.sum().item(); acc["op_side"] += info["look_side"][op].sum().item()
        acc["yaw"] += info["yaw_rate"][A].sum().item(); acc["steps"] += A.sum().item()
        for k in res:
            res[k] |= info[k] & A
        t_end = torch.where(A & done, info["t"].float() * env.dt, t_end)
        active = active & ~done
        if not active.any():
            break
    ok = lambda a, b: a / b if b > 0 else float("nan")
    s = res["success"]
    return dict(ckpt=ckpt, cond=c["cond"], override=scene_override or {}, n=n,
                **{k: v.float().mean().item() for k, v in res.items()},
                t_goal=t_end[s].mean().item() if s.any() else float("nan"),
                surprise=ok(enc["sur"], enc["n"]), danger_surprise=ok(enc["dsur"], enc["dn"]),
                coll_unseen=ok(enc["csur"], enc["cn"]),
                look_side=ok(acc["side"], acc["appr"]), lateral=ok(acc["lat"], acc["appr"]),
                speed_appr=ok(acc["spd"], acc["appr"]), stop_frac=ok(acc["stop"], acc["appr"]),
                look_side_transp=ok(acc["tr_side"], acc["tr_n"]), look_side_opaque=ok(acc["op_side"], acc["op_n"]),
                yaw_rate=ok(acc["yaw"], acc["steps"]), ret=ret.mean().item())


if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else "runs_shared/*/policy.pt"
    out = sys.argv[2] if len(sys.argv) > 2 else "results_shared.jsonl"
    override = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None     # e.g. '{"no_look": true}'
    with open(out, "a") as f:
        for ck in sorted(glob.glob(pattern)):
            r = evaluate(ck, scene_override=override)
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["cond"], ck, f"succ {r['success']:.3f} look_side {r['look_side']:.2f} stop {r['stop_frac']:.2f}", flush=True)
