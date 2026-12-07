"""Render episodes of the 2D warehouse env as an animated GIF (side-by-side policies, same episode).

Examples
  # mask_gru vs fixed-yaw on the same episode, auto-pick one where they differ
  python render.py runs/mask_gru_s0/policy.pt runs/mask_gru_fixyaw_s0/policy.pt --pick diff
  # a specific episode index
  python render.py runs/mask_gru_s0/policy.pt --ep 7 --out ep7.gif

Legend: blue = drone (with trail), yellow wedge = camera FOV clipped by shelves,
red filled = obstacle visible to the camera, grey hollow = obstacle hidden (behind shelf / out of FOV),
dashed green = global-planner route, star = goal.
"""
import argparse, math
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, Circle, Polygon
from warehouse_env import WarehouseEnv, seg_rect_hit
from train import Policy


@torch.no_grad()
def rollout(ckpt, n, seed, device):
    c = torch.load(ckpt, map_location=device)
    cfg = c["cfg"]
    env = WarehouseEnv(n, device, fov_deg=cfg["fov"], obs_mode=cfg["obs_mode"], r_obs=0.0,
                       auto_reset=False, seed=seed, sort_dyn=cfg.get("sort", False),
                       yaw_follow_vel=cfg.get("yaw_follow_vel", False))
    pol = Policy(c["obs_dim"], recurrent=cfg["recurrent"]).to(device)
    pol.load_state_dict(c["state"]); pol.eval()
    obs = env.observe(); h = pol.init_h(n, device)
    first = torch.ones(n, dtype=torch.bool, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    outcome = torch.zeros(n, dtype=torch.long, device=device)   # 0 running/timeout 1 succ 2 dyn 3 static
    frames = []
    static = dict(rects=env.rects.cpu(), wps=env.wps.cpu(), goal=env.goal.cpu(), start=env.pos.cpu().clone())

    def snap(vis):
        frames.append(dict(pos=env.pos.cpu().clone(), yaw=env.yaw.cpu().clone(), o_pos=env.o_pos.cpu().clone(),
                           o_vel=env.o_vel.cpu().clone(), vis=vis.cpu().clone(), active=active.cpu().clone(),
                           fov=fov_poly(env)))
    snap(env._visibility())
    for _ in range(env.max_steps):
        mu, _, h = pol.step(obs, h, first)
        first = torch.zeros_like(first)
        obs, _, done, info = env.step(mu)
        outcome = torch.where(active & info["success"], 1, outcome)
        outcome = torch.where(active & info["coll_dyn"], 2, outcome)
        outcome = torch.where(active & info["coll_stat"] & ~info["coll_dyn"], 3, outcome)
        snap(info["vis"])
        active = active & ~done
        if not active.any():
            break
    return dict(cond=c["cond"], fov=cfg["fov"], static=static, frames=frames, outcome=outcome.cpu())


def fov_poly(env, n_rays=41):
    """Camera FOV wedge, each ray clipped at the first shelf/wall it hits. Returns (B, n_rays+1, 2)."""
    B = env.B
    half = min(env.fov_half, math.pi)
    ang = env.yaw[:, None] + torch.linspace(-half, half, n_rays, device=env.dev)[None]
    d = torch.stack([ang.cos(), ang.sin()], -1) * env.cam_range               # (B,R,2)
    p0 = env.pos[:, None, None, :].expand(-1, n_rays, env.rects.shape[1], -1)
    t_lo, hit = seg_rect_hit(p0, d[:, :, None, :].expand_as(p0), env.rects[:, None])
    t = torch.where(hit & (t_lo >= 0), t_lo, torch.ones_like(t_lo)).min(-1).values.clamp(0, 1)
    pts = env.pos[:, None, :] + d * t[..., None]
    return torch.cat([env.pos[:, None, :], pts], 1).cpu()


OUT = {0: "timeout", 1: "SUCCESS", 2: "hit dynamic obstacle", 3: "hit shelf"}


def animate(runs, ep, out, fps=10):
    W = len(runs)
    fig, axes = plt.subplots(1, W, figsize=(5.2 * W, 5.6), squeeze=False)
    axes = axes[0]
    T = max(len(r["frames"]) for r in runs)
    art = []
    for ax, r in zip(axes, runs):
        s = r["static"]
        ax.set_xlim(-0.3, 12.3); ax.set_ylim(-6.3, 6.3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for x0, x1, y0, y1 in s["rects"][ep].tolist():
            if x0 > 50:
                continue
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#555", zorder=1))
        route = torch.cat([s["start"][ep][None], s["wps"][ep]], 0)
        ax.plot(route[:, 0], route[:, 1], "--", color="#2a9d4a", lw=1, zorder=2)
        ax.plot(*s["goal"][ep].tolist(), marker="*", color="#2a9d4a", ms=16, zorder=3)
        fov = Polygon([[0, 0]], closed=True, color="#f4c430", alpha=0.35, zorder=2); ax.add_patch(fov)
        trail, = ax.plot([], [], color="#1f6fd1", lw=1.2, zorder=4)
        ego = Circle((0, 0), 0.25, color="#1f6fd1", zorder=6); ax.add_patch(ego)
        head, = ax.plot([], [], color="k", lw=1.5, zorder=7)
        obs = [Circle((0, 0), 0.25, zorder=5) for _ in range(r["frames"][0]["o_pos"].shape[1])]
        for o in obs:
            ax.add_patch(o)
        arrows = [ax.plot([], [], color="#b22", lw=1, zorder=5)[0] for _ in obs]
        title = ax.set_title("cond\nt", fontsize=10)
        art.append((r, fov, trail, ego, head, obs, arrows, title))

    def update(t):
        for r, fov, trail, ego, head, obs, arrows, title in art:
            fr = r["frames"][min(t, len(r["frames"]) - 1)]
            p = fr["pos"][ep]; y = fr["yaw"][ep].item()
            fov.set_xy(fr["fov"][ep].numpy())
            tr = torch.stack([f["pos"][ep] for f in r["frames"][:min(t, len(r["frames"]) - 1) + 1]])
            trail.set_data(tr[:, 0], tr[:, 1])
            ego.center = p.tolist()
            head.set_data([p[0], p[0] + 0.5 * math.cos(y)], [p[1], p[1] + 0.5 * math.sin(y)])
            for k, (o, a) in enumerate(zip(obs, arrows)):
                q = fr["o_pos"][ep, k]; v = fr["o_vel"][ep, k]
                o.center = q.tolist()
                if fr["vis"][ep, k]:
                    o.set_facecolor("#d62828"); o.set_edgecolor("#d62828")
                else:
                    o.set_facecolor("none"); o.set_edgecolor("#888")
                a.set_data([q[0], q[0] + 0.6 * v[0]], [q[1], q[1] + 0.6 * v[1]])
            done = t >= len(r["frames"]) - 1
            status = OUT[r["outcome"][ep].item()] if done else ""
            title.set_text(f"{r['cond']}  (FOV {r['fov']:.0f}°)\nt = {min(t, len(r['frames']) - 1) * 0.1:4.1f} s   {status}")
        return []

    anim = animation.FuncAnimation(fig, update, frames=T + fps, interval=1000 / fps)
    fig.tight_layout()
    anim.save(out, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--ep", type=int, default=None, help="episode index (default: picked by --pick)")
    p.add_argument("--pick", default="diff", choices=["diff", "dyn", "first"],
                   help="diff: first policy succeeds, another hits a dynamic obstacle; dyn: first policy hits one")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="episode.gif")
    a = p.parse_args()
    runs = [rollout(c, a.n, a.seed, a.device) for c in a.ckpts]
    ep = a.ep
    if ep is None:
        o = torch.stack([r["outcome"] for r in runs])
        if a.pick == "diff" and len(runs) > 1:
            cand = ((o[0] == 1) & (o[1:] == 2).any(0)).nonzero().flatten()
        elif a.pick == "dyn":
            cand = (o[0] == 2).nonzero().flatten()
        else:
            cand = torch.arange(a.n)
        ep = cand[0].item() if len(cand) else 0
    print("episode", ep, {r["cond"]: OUT[r["outcome"][ep].item()] for r in runs})
    animate(runs, ep, a.out)
    print("saved", a.out)
