"""Matched evaluation: every policy sees the identical N episodes (same layouts, start/goal,
obstacle motion and wind draws). Only the first episode of each env counts.

Behaviour metrics for "active observation":
  vis_rel      fraction of (step, obstacle within 4 m) pairs where the obstacle is visible
  gaze_hidden  mean |camera heading - bearing| (deg) to obstacles within 4 m that are hidden
               behind shelves. Uniform-random heading gives 90 deg; lower = looking at the threat.
  aim_hidden   fraction of those hidden-obstacle steps with the threat inside the FOV cone
               (camera pre-aimed at where it will re-appear)
  hidden_run   mean steps an obstacle within 4 m stays unseen before it is re-acquired
  head_dev     mean |heading - velocity direction| (deg) while moving: >0 means the camera is
               decoupled from travel direction (looking sideways)
  side_corner  mean |sin(heading)| near the blind-corner aisles minus elsewhere
  slow_corner  mean speed elsewhere minus near blind corners (positive = slows at corners)
"""
import argparse, glob, json, math, os
import torch
from warehouse_env import WarehouseEnv
from train import Policy


@torch.no_grad()
def evaluate(ckpt, n=2048, wind=0.0, fov=None, seed=12345, device="cuda", obs_noise=0.0):
    c = torch.load(ckpt, map_location=device)
    cfg = c["cfg"]
    fov = cfg["fov"] if fov is None else fov
    env = WarehouseEnv(n, device, fov_deg=fov, obs_mode=cfg["obs_mode"], r_obs=0.0,
                       wind_std=wind, obs_noise=obs_noise, auto_reset=False, seed=seed, sort_dyn=cfg.get("sort", False), track_grid=True,
                       yaw_follow_vel=cfg.get("yaw_follow_vel", False))
    pol = Policy(c["obs_dim"], recurrent=cfg["recurrent"]).to(device)
    pol.load_state_dict(c["state"]); pol.eval()
    obs = env.observe()
    h = pol.init_h(n, device)
    first = torch.ones(n, dtype=torch.bool, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    res = {k: torch.zeros(n, dtype=torch.bool, device=device) for k in ("success", "coll_dyn", "coll_stat", "timeout")}
    t_end = torch.zeros(n, device=device)
    acc = dict(rel=0., vis_rel=0., hid=0., gaze_hid=0., aim_hid=0., reacq=0., mov=0., head_dev=0.,
               nc=0., side_nc=0., spd_nc=0., fc=0., side_fc=0., spd_fc=0., yaw=0., steps=0.,
               gain=0., gain_nc=0., gain_fc=0., groute=0.)
    prev_vis = torch.zeros(n, env.K, dtype=torch.bool, device=device)
    fov_half = math.radians(fov) / 2
    # close encounters: first time each obstacle comes within ENC_D of the ego in the episode
    ENC_D, WIN = 1.5, 30                                   # 1.5 m, 3 s look-back window
    hist = torch.zeros(n, env.K, WIN, dtype=torch.bool, device=device)   # ring buffer of visibility
    met = torch.zeros(n, env.K, dtype=torch.bool, device=device)
    enc = dict(n=0., surprise=0., lead=0., dn=0., dsur=0., dlead=0., cn=0., csur=0.)
    for _ in range(env.max_steps):
        mu, _, h = pol.step(obs, h, first)
        first = torch.zeros_like(first)
        obs, _, done, info = env.step(mu)
        A = active
        A2 = A[:, None]
        rel = info["relevant"] & A2
        hidden = rel & info["blocked"]
        acc["rel"] += rel.sum().item(); acc["vis_rel"] += (rel & info["vis"]).sum().item()
        acc["hid"] += hidden.sum().item()
        acc["gaze_hid"] += info["gaze_err"][hidden].sum().item()
        acc["aim_hid"] += (hidden & (info["gaze_err"] <= fov_half)).sum().item()
        acc["reacq"] += (rel & info["vis"] & ~prev_vis).sum().item()
        prev_vis = info["vis"]
        hist = torch.cat([hist[..., 1:], info["vis"][..., None]], -1)
        d_dyn = (env.o_pos - env.pos[:, None, :]).norm(dim=-1)
        new_enc = (d_dyn < ENC_D) & ~met & A2
        met |= d_dyn < ENC_D
        if new_enc.any():
            vh = hist[new_enc]                                 # (E,WIN), last column = now
            seen_1s = vh[:, -10:].any(-1)
            first_idx = torch.where(vh.any(-1), vh.float().argmax(-1), torch.full_like(vh[:, 0], WIN, dtype=torch.long))
            enc["n"] += vh.shape[0]
            enc["surprise"] += (~seen_1s).sum().item()
            enc["lead"] += ((WIN - first_idx).float() * env.dt).sum().item()   # 0 s if never seen
            # dangerous encounter: obstacle is closing in (>0.3 m/s) AND lies ahead of the ego's motion
            rel = env.o_pos - env.pos[:, None, :]
            vrel = env.o_vel - env.vel[:, None, :]
            closing = -(rel * vrel).sum(-1) / rel.norm(dim=-1).clamp(min=1e-6)
            spd = env.vel.norm(dim=-1, keepdim=True)
            ahead = ((rel * env.vel[:, None, :]).sum(-1) > 0) | (spd < 0.3)
            dmask = (closing > 0.3) & ahead
            dsel = dmask[new_enc]
            if dsel.any():
                dh = vh[dsel]
                enc["dn"] += dh.shape[0]
                enc["dsur"] += (~dh[:, -10:].any(-1)).sum().item()
                enc["dlead"] += ((WIN - first_idx[dsel]).float() * env.dt).sum().item()
        # dynamic collisions: was the obstacle that was hit seen in the 1 s before impact (excluding now)?
        cmask = info["coll_dyn"] & A
        if cmask.any():
            hit = d_dyn.argmin(-1)
            ch = hist[torch.arange(n, device=device), hit][cmask]
            enc["cn"] += ch.shape[0]
            enc["csur"] += (~ch[:, -11:-1].any(-1)).sum().item()
        mov = A & (info["speed"] > 0.3)
        acc["mov"] += mov.sum().item(); acc["head_dev"] += info["heading_dev"][mov].sum().item()
        nc, fc = A & info["near_corner"], A & ~info["near_corner"]
        acc["nc"] += nc.sum().item(); acc["fc"] += fc.sum().item()
        acc["side_nc"] += info["look_side"][nc].sum().item(); acc["side_fc"] += info["look_side"][fc].sum().item()
        acc["spd_nc"] += info["speed"][nc].sum().item(); acc["spd_fc"] += info["speed"][fc].sum().item()
        acc["yaw"] += info["yaw_rate"][A].sum().item(); acc["steps"] += A.sum().item()
        acc["gain"] += info["peek_gain"][A].sum().item(); acc["groute"] += info["peek_route"][A].sum().item()
        acc["gain_nc"] += info["peek_gain"][nc].sum().item(); acc["gain_fc"] += info["peek_gain"][fc].sum().item()
        for k in res:
            res[k] |= info[k] & A
        t_end = torch.where(A & done, info["t"].float() * env.dt, t_end)
        active = active & ~done
        if not active.any():
            break
    ok = lambda a, b: a / max(b, 1e-9)
    s = res["success"]
    return dict(
        ckpt=ckpt, cond=c["cond"], wind=wind, fov=fov, n=n,
        success=s.float().mean().item(), coll_dyn=res["coll_dyn"].float().mean().item(),
        coll_stat=res["coll_stat"].float().mean().item(), timeout=res["timeout"].float().mean().item(),
        t_goal=t_end[s].mean().item() if s.any() else float("nan"),
        vis_rel=ok(acc["vis_rel"], acc["rel"]),
        gaze_hidden=math.degrees(ok(acc["gaze_hid"], acc["hid"])),
        aim_hidden=ok(acc["aim_hid"], acc["hid"]),
        hidden_run=ok(acc["rel"] - acc["vis_rel"], acc["reacq"]),
        head_dev=math.degrees(ok(acc["head_dev"], acc["mov"])),
        side_corner=ok(acc["side_nc"], acc["nc"]) - ok(acc["side_fc"], acc["fc"]),
        slow_corner=ok(acc["spd_fc"], acc["fc"]) - ok(acc["spd_nc"], acc["nc"]),
        yaw_rate=ok(acc["yaw"], acc["steps"]),
        encounters=enc["n"] / n,                                         # close encounters per episode
        surprise=ok(enc["surprise"], enc["n"]),   # unseen in the last 1 s before coming within 1.5 m
        lead_time=ok(enc["lead"], enc["n"]),
        danger_enc=enc["dn"] / n, danger_surprise=ok(enc["dsur"], enc["dn"]), danger_lead=ok(enc["dlead"], enc["dn"]),
        coll_unseen=ok(enc["csur"], enc["cn"]),   # of dynamic collisions: hit obstacle unseen in prior 1 s      # s between first sighting (<=3 s window) and encounter
        peek_gain=ok(acc["gain"], acc["steps"]),
        peek_route=ok(acc["groute"], acc["steps"]),                    # route blind-spot cells cleared / step                       # uncertain cells cleared / step
        peek_corner=ok(acc["gain_nc"], acc["nc"]) - ok(acc["gain_fc"], acc["fc"]),  # extra near blind corners
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--winds", default="0,1,2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results.jsonl")
    p.add_argument("--checkpoints", action="store_true", help="also evaluate intermediate checkpoints (wind 0)")
    a = p.parse_args()
    rows = []
    for ck in sorted(glob.glob(os.path.join(a.runs, "*", "policy.pt"))):
        for w in [float(x) for x in a.winds.split(",")]:
            rows.append(evaluate(ck, a.n, w, device=a.device))
            print(json.dumps(rows[-1]), flush=True)
        if "null360" in ck:   # yaw-irrelevant training, tested with the real 90 deg camera
            rows.append(dict(evaluate(ck, a.n, 0.0, fov=90.0, device=a.device), cond="null360_gru@fov90"))
            print(json.dumps(rows[-1]), flush=True)
    if a.checkpoints:
        for ck in sorted(glob.glob(os.path.join(a.runs, "*", "policy_it*.pt"))):
            r = evaluate(ck, a.n, 0.0, device=a.device)
            r["it"] = int(ck.split("policy_it")[1].split(".")[0])
            rows.append(r); print(json.dumps(r), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
