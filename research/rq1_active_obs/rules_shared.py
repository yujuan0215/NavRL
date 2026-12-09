"""Rule-based baselines on the shared warehouse scene: does *actively obtained* early information have value?

blind    : fly straight to the goal, ignore obstacles
react    : stop when a currently visible obstacle is predicted to come within the safety margin (3 s);
           never stop inside an obstacle lane (commit once in the crossing band)
react_mem: react + remembers every obstacle seen in the last 3 s (extrapolates its motion)
peek     : react_mem + at every junction creep past the shelf edge, stop just before the obstacle lane,
           look left then right (head turn), and cross only when the remembered tracks are clear
           (like a person at a blind corner)
sham_peek: identical motion and head turns as peek, but the views gained while looking sideways are discarded
           (only views with |yaw| > 0.6 rad; with look_yaw <= ~0.9 much of the side aisle leaks in mid-turn)
sham_fwd : identical motion and stops as peek, but perceives exactly what a goal-facing camera would see at
           each moment -> the clean "same stopping, no extra information" control
oracle   : react using ground truth of every obstacle within 4 m (as if all shelves were see-through)
waitN    : react_mem + stop at every junction mouth for N s with the head kept forward, then cross
           (blind waiting: the best a drone can do without looking)
peek_opq : peek, but only toward a side whose corner shelf is opaque (a see-through corner is already visible)
Paired episodes (same seed). Heading toward the goal except while peeking.
"""
import json, sys
import torch
from train import CONDITIONS, make_env
from shared_env import JUNCTIONS_X
from warehouse_env import wrap

RULES = ("blind", "react", "react_mem", "peek", "sham_peek", "oracle")
TRIG_RULES = ("react_mem", "wait2", "wait4", "wait6", "peek", "peek_opq", "oracle")


@torch.no_grad()
def run(scene, rule, n=2048, seed=12345, device="cuda", mem_s=3.0, horizon=3.0, look_yaw=1.3, planner="stop", dwa_margin=0.1, y_ref=0.0, **kw):
    """planner "stop": brake when a remembered obstacle is predicted to come close (original rules).
    planner "dwa": pick the best safe velocity among the shared benchmark's rule candidates (forward
    0/0.35/0.7/1.1 x lateral -0.7..0.7 m/s), so the drone can side-step an oncoming mover."""
    env = make_env(CONDITIONS[scene], n, device, seed, auto_reset=False, **kw)
    cand = torch.cartesian_prod(torch.tensor([0.0, 0.35, 0.7, 1.1], device=device),
                                torch.tensor([-0.7, -0.35, 0.0, 0.35, 0.7], device=device))   # (20, 2) world m/s
    cruise = 0.92 * 1.2                                  # 1.104 m/s (2D and 3D alike)
    is3d = getattr(env, "is3d", False)
    act_dim = getattr(env, "act_dim", 3)
    K = env.K
    active = torch.ones(n, dtype=torch.bool, device=device)
    out = {k: torch.zeros(n, dtype=torch.bool, device=device) for k in ("success", "coll_dyn", "coll_stat", "timeout")}
    t_end = torch.zeros(n, device=device)
    ret = torch.zeros(n, device=device)                 # task return (without any shaping term)
    tt = torch.arange(0, int(horizon / 0.1) + 1, device=device).float() * 0.1
    jx = torch.tensor(JUNCTIONS_X, device=device)
    m_pos = torch.zeros(n, K, 2, device=device); m_vel = torch.zeros(n, K, 2, device=device)
    m_age = torch.full((n, K), 99.0, device=device)
    looked = torch.zeros(n, 2, dtype=torch.long, device=device)      # per junction: 0, 1 (left done), 2 (both)
    look_steps = torch.zeros(n, device=device)
    peeking = rule in ("peek", "sham_peek", "sham_fwd", "peek_opq")
    wait_s = float(rule[4:]) if rule.startswith("wait") else 0.0
    waited = torch.zeros(n, 2, device=device)
    # per junction: is the corner shelf on the left (+y, row 2) / right (-y, row 1) see-through?
    left_tr = (~env.opaque).gather(1, env.occl_idx[:, 1][None].expand(n, -1))
    right_tr = (~env.opaque).gather(1, env.occl_idx[:, 0][None].expand(n, -1))
    for _ in range(env.max_steps):
        # ---- perception -> memory (rules plan in the horizontal plane; the 3D drone holds 1.2 m altitude)
        P, G = env.pos[:, :2], env.goal[:, :2]
        OP, OV = env.o_pos[..., :2], env.o_vel[..., :2]
        vis = env._visibility()
        if rule == "sham_peek":
            vis = vis & ~(env.yaw.abs() > 0.6)[:, None]                  # sideways views are thrown away
        if rule == "sham_fwd" and is3d:
            vis = env._visibility(yaw=torch.atan2(G[:, 1] - P[:, 1], G[:, 0] - P[:, 0]))
        elif rule == "sham_fwd":                                         # see exactly what a goal-facing camera sees
            rel = env.o_pos - env.pos[:, None, :]
            gdir = env.goal - env.pos
            fwd = torch.atan2(gdir[:, 1], gdir[:, 0])
            in_fwd = wrap(torch.atan2(rel[..., 1], rel[..., 0]) - fwd[:, None]).abs() <= env.fov_half
            vis = (rel.norm(dim=-1) <= env.cam_range) & in_fwd & ~env._los_blocked()
        if rule == "oracle":
            vis = (env.o_pos - env.pos[:, None, :]).norm(dim=-1) <= 4.0
        m_pos = torch.where(vis[..., None], OP, m_pos)
        m_vel = torch.where(vis[..., None], OV, m_vel)
        m_age = torch.where(vis, torch.zeros_like(m_age), m_age + env.dt)
        mem = mem_s if (rule == "react_mem" or peeking or wait_s > 0) else 0.0
        known = m_age <= mem + 1e-6
        # ---- nominal velocity along the central aisle
        gd = G - P
        v = gd / gd.norm(dim=-1, keepdim=True).clamp(min=1e-6) * cruise
        v[:, 1] = v[:, 1] + (-1.0 * P[:, 1]).clamp(-0.5, 0.5)
        before = jx[None] - P[:, 0:1]                                # (n,2) distance to junction centre
        inside = (before.abs() < 0.55).any(-1)                             # in an obstacle lane band
        yaw_t = torch.zeros_like(env.yaw)
        hold = torch.zeros(n, dtype=torch.bool, device=device)
        if wait_s > 0:
            at_mouth = (before > 0.55) & (before < 0.85)
            need = at_mouth & (waited < wait_s - 1e-6)
            waited = waited + need.float() * env.dt
            hold = need.any(-1)
            look_steps = look_steps + hold.float()
            pending = (before > 0.55) & (before < 3.0) & (waited < wait_s - 1e-6)
            vx_cap = torch.where(pending, (1.2 * (before - 0.7)).clamp(min=0.0), torch.full_like(before, 9.0)).min(-1).values
            v[:, 0] = torch.minimum(v[:, 0], vx_cap)
        if peeking:
            if rule == "peek_opq":                                         # skip sides that are already visible
                looked = torch.where((looked == 0) & left_tr, torch.ones_like(looked), looked)
                looked = torch.where((looked == 1) & right_tr, torch.full_like(looked, 2), looked)
            at_mouth = (before > 0.55) & (before < 0.85)
            tgt = torch.where(looked == 0, look_yaw, -look_yaw)
            reached = (env.yaw[:, None] - tgt).abs() < 0.15
            looked = torch.where(at_mouth & (looked < 2) & reached, looked + 1, looked)
            need = at_mouth & (looked < 2)
            hold = need.any(-1)
            yaw_t = torch.where(hold, (tgt * need.float()).sum(-1), yaw_t)
            look_steps = look_steps + hold.float()
            # brake smoothly so the drone actually comes to rest at the peek point (stop distance ~0.45 m)
            pending = (before > 0.55) & (before < 3.0) & (looked < 2)
            vx_cap = torch.where(pending, (1.2 * (before - 0.7)).clamp(min=0.0), torch.full_like(before, 9.0)).min(-1).values
            v[:, 0] = torch.minimum(v[:, 0], vx_cap)
        if rule != "blind" and planner == "dwa":
            o = (m_pos + m_vel * m_age[..., None])[:, :, None, :] + m_vel[:, :, None, :] * tt[None, None, :, None]
            p = P[:, None, None, :] + cand[None, :, None, :] * tt[None, None, :, None]            # (n, C, T, 2)
            dd = (p[:, :, None] - o[:, None]).norm(dim=-1).min(-1).values                      # (n, C, K)
            dd = torch.where(known[:, None, :], dd, torch.full_like(dd, 9.0)).min(-1).values    # (n, C)
            ps = p[:, :, :16, None, :]                                                         # 1.5 s, static
            rc = env.rects[:, None, None]
            m = env.r_ego + 0.05
            hit = ((ps[..., 0] > rc[..., 0] - m) & (ps[..., 0] < rc[..., 1] + m) &
                   (ps[..., 1] > rc[..., 2] - m) & (ps[..., 1] < rc[..., 3] + m)).any(-1).any(-1)
            feas = cand[None, :, 0] <= v[:, 0:1] + 1e-6                     # respects the peek / wait braking cap
            safe = (dd > env.r_ego + env.r_dyn + dwa_margin) & ~hit & feas
            yend = P[:, 1:2] + cand[None, :, 1] - y_ref               # keep to the y_ref lane
            score = cand[None, :, 0] - 0.5 * yend.abs() - 0.05 * cand[None, :, 1].abs()
            fallback = -1e6 + dd.clamp(max=5.0) - 1e3 * hit.float()          # no safe option: keep max clearance
            v = cand[torch.where(safe, score, fallback).argmax(-1)]
            v = torch.where(hold[:, None], torch.zeros_like(v), v)
        elif rule != "blind":
            p = P[:, None, None, :] + v[:, None, None, :] * tt[None, None, :, None]
            o = (m_pos + m_vel * m_age[..., None])[:, :, None, :] + m_vel[:, :, None, :] * tt[None, None, :, None]
            close = ((p - o).norm(dim=-1).min(-1).values < env.r_ego + env.r_dyn + 0.35) & known
            stop = (close.any(-1) & ~inside) | hold
            v = torch.where(stop[:, None], torch.zeros_like(v), v)
        a = torch.zeros(n, act_dim, device=device)
        a[:, :2] = (v / env.vmax).clamp(-1, 1)
        if is3d:                                                         # altitude hold at 1.2 m
            a[:, 2] = ((1.2 - env.pos[:, 2]) * 2.0 / env.vzmax).clamp(-1, 1)
        a[:, -1] = (-(env.yaw - yaw_t) * 2).clamp(-1, 1)
        _, rew, done, info = env.step(a)
        ret += (rew - info["shaping"]) * active.float()
        for k in out:
            out[k] |= info[k] & active
        t_end = torch.where(active & done, info["t"].float() * env.dt, t_end)
        active &= ~done
        if not active.any():
            break
    s = out["success"]
    return dict(scene=scene, rule=rule, planner=planner, **{k: v.float().mean().item() for k, v in out.items()},
                t_goal=t_end[s].mean().item() if s.any() else float("nan"), look_s=(look_steps * env.dt).mean().item(), ret=ret.mean().item())


if __name__ == "__main__":
    # rules_shared.py SCENES [RULES] [OUT] [JSON scene/run overrides]
    scenes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["sh_base", "sh_corner"]
    rules = sys.argv[2].split(",") if len(sys.argv) > 2 else RULES
    out = sys.argv[3] if len(sys.argv) > 3 else "results_rules_shared.jsonl"
    kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    rows = []
    for sc in scenes:
        for rule in rules:
            r = run(sc, rule, **kw); r.update(override=kw); rows.append(r)
            print(f"{sc:16s} {rule:10s} succ {r['success']:.3f} dyn {r['coll_dyn']:.3f} stat {r['coll_stat']:.3f} "
                  f"timeout {r['timeout']:.3f} t {r['t_goal']:.2f}s ret {r['ret']:.2f}", flush=True)
    with open(out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
