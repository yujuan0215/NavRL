"""Recurrent PPO for the warehouse occlusion env.

Conditions (see README):
  oracle_ff   : GT obstacle state always given (NavRL leak), MLP          -> upper bound
  mask_ff     : visibility-masked, MLP, no memory                         -> reactive
  mask_gru    : visibility-masked, GRU memory, task reward only           -> RQ1 key arm
  mask_gru_ro : as mask_gru + explicit re-observation reward (r_obs)      -> RQ1 comparison
  null360_gru : 360 deg FOV (occlusion kept), GRU -> camera yaw carries no info: null for gaze
"""
import argparse, json, os, time
import torch
import torch.nn as nn
from warehouse_env import WarehouseEnv
from shared_env import SharedWarehouseEnv
from shared_env3d import SharedWarehouseEnv3D

CONDITIONS = {
    "oracle_ff":   dict(obs_mode="oracle", recurrent=False, r_obs=0.0, fov=90.0),
    "oracle_gru":  dict(obs_mode="oracle", recurrent=True,  r_obs=0.0, fov=90.0),
    "mask_ff":     dict(obs_mode="mask",   recurrent=False, r_obs=0.0, fov=90.0),
    "mask_gru":    dict(obs_mode="mask",   recurrent=True,  r_obs=0.0, fov=90.0),
    "mask_gru_ro": dict(obs_mode="mask",   recurrent=True,  r_obs=0.1, fov=90.0),
    "null360_gru": dict(obs_mode="mask",   recurrent=True,  r_obs=0.0, fov=360.0),
    # "peek" reward: any newly observed / long-unseen floor area (like peeking round a corner)
    # control: 90 deg camera locked to the travel direction (no free head turning)
    "mask_gru_fixyaw": dict(obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, yaw_follow_vel=True),
    "mask_gru_peek": dict(obs_mode="mask", recurrent=True,  r_obs=0.0, fov=90.0, r_peek=0.1),
    # v2: only blind spots beside the planned route ahead, gated by forward progress; weight sweep
    "peekroute_w003": dict(obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, r_peek=0.03, peek_route=True),
    "peekroute_w005": dict(obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, r_peek=0.05, peek_route=True),
    "peekroute_w01":  dict(obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, r_peek=0.1,  peek_route=True),
    "peekroute_w02":  dict(obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, r_peek=0.2,  peek_route=True),
    "peekroute_w03":  dict(obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, r_peek=0.3,  peek_route=True),
    # --- oracle repair candidates ---
    "oracle_ff_sort":  dict(obs_mode="oracle",     recurrent=False, r_obs=0.0, fov=90.0, sort=True),
    "oracle_gru_sort": dict(obs_mode="oracle",     recurrent=True,  r_obs=0.0, fov=90.0, sort=True),
    "mask_gru_sort":   dict(obs_mode="mask",       recurrent=True,  r_obs=0.0, fov=90.0, sort=True),
}

# ---- 2026-12: shared warehouse scene (unified FOV 160 deg / 4 m / 12-shelf map), 2 x 2 x 3 design
# scene factor (one at a time vs the shared base) x observation reward (none / peek-route 0.1)
_SH = dict(env="shared", obs_mode="mask", recurrent=True, r_obs=0.0, fov=160.0)
_SCENES = {"base": {}, "corner": dict(corner=True), "transp": dict(transparent=True), "heavy": dict(time_cost=0.10)}
for _n, _kw in _SCENES.items():
    CONDITIONS[f"sh_{_n}"] = dict(_SH, **_kw)
    CONDITIONS[f"sh_{_n}_peek"] = dict(_SH, r_peek=0.1, **_kw)
# controls: heading locked toward the goal (NavRL deployment behaviour)
CONDITIONS["sh_base_fix"] = dict(_SH, yaw_fixed=True)
CONDITIONS["sh_corner_fix"] = dict(_SH, corner=True, yaw_fixed=True)
# same 2 x 2 x 3 design with a 90 deg camera (close to the RealSense D435 used by NavRL on hardware, ~79 deg)
for _k in [k for k in list(CONDITIONS) if k.startswith("sh_")]:
    CONDITIONS["sh90" + _k[2:]] = dict(CONDITIONS[_k], fov=90.0)
# potential-based shaping (policy-invariant, see shared_env.py): 90 deg, base / corner, lambda 1 and 3
for _n in ("base", "corner"):
    for _l in (1, 3):
        CONDITIONS[f"sh90_{_n}_pbrs{_l}"] = dict(CONDITIONS[f"sh90_{_n}"], pbrs=float(_l))
# reward fix: near-obstacle penalty scaled by own speed (waiting at a corner while traffic passes is free)
for _n in ("base", "corner"):
    CONDITIONS[f"sh90_{_n}_pspd"] = dict(CONDITIONS[f"sh90_{_n}"], prox_mode="speed")
    CONDITIONS[f"sh90_{_n}_pspd_pbrs1"] = dict(CONDITIONS[f"sh90_{_n}"], prox_mode="speed", pbrs=1.0)
# drone-triggered corner traffic (slowing down no longer defuses it), p = 0.5, waiting is free (prox x speed)
CONDITIONS["sh90_trig"] = dict(CONDITIONS["sh90_base"], corner=True, corner_mode="trigger", p_corner=0.5,
                               prox_mode="speed")
CONDITIONS["sh90_trig_transp"] = dict(CONDITIONS["sh90_trig"], transparent=True)
CONDITIONS["sh_trig"] = dict(CONDITIONS["sh90_trig"], fov=160.0)        # unified 160 deg camera, for comparison
# batch E: free head vs head locked toward the goal (the strongest RL-optimised "no looking" policy), + pbrs;
# crash penalty 10 (original) and 20 (rules: looking beats the best non-looking rule by 1.4 vs 2.7 return)
CONDITIONS["sh90_trig_fix"] = dict(CONDITIONS["sh90_trig"], yaw_fixed=True)
CONDITIONS["sh90_trig_rc20"] = dict(CONDITIONS["sh90_trig"], r_coll=20.0)
CONDITIONS["sh90_trig_rc20_fix"] = dict(CONDITIONS["sh90_trig_rc20"], yaw_fixed=True)
CONDITIONS["sh90_trig_rc20_pbrs1"] = dict(CONDITIONS["sh90_trig_rc20"], pbrs=1.0)
# scenario tiers on the shared map with the shared benchmark's sinusoidal movers (simple -> hard);
# drone, sensing and reward as in sh90_trig (waiting is free). sc_* = 160 deg, sc90_* = 90 deg.
_SC = dict(CONDITIONS["sh_base"], movers="canonical", prox_mode="speed")
_TIERS = {
    "static":     dict(mover_active=(0, 0, 0, 0, 0)),                       # shelves only
    "cross":      dict(mover_active=(1, 1, 0, 0, 0)),                       # the two junction crossers only
    "canon":      dict(),                                                   # all five shared-benchmark movers
    "canon_trig": dict(corner=True, corner_mode="trigger", p_corner=0.5),   # crossers wait for the drone
    "hard":       dict(corner=True, corner_mode="trigger", p_corner=0.5, freq_mult=(1.2, 1.6)),  # + faster
}
for _n, _kw in _TIERS.items():
    CONDITIONS[f"sc_{_n}"] = dict(_SC, **_kw)
    CONDITIONS[f"sc90_{_n}"] = dict(_SC, fov=90.0, **_kw)
    CONDITIONS[f"sc90_{_n}_fix"] = dict(_SC, fov=90.0, yaw_fixed=True, **_kw)
# ---- 3D version (shared_env3d.py, PLAN_3D.md): 90 deg camera baseline, benchmark-aligned geometry / limits
_S3 = dict(env="shared3d", obs_mode="mask", recurrent=True, r_obs=0.0, fov=90.0, prox_mode="speed")
_S3_SCENES = {
    "static":    dict(movers="canonical", mover_active=(0, 0, 0, 0, 0)),
    "lane_base": dict(movers="lanes"),
    "lane_trig": dict(movers="lanes", corner=True, corner_mode="trigger", p_corner=0.5),
    "cross":     dict(movers="canonical", mover_active=(1, 1, 0, 0, 0)),
    "canon":     dict(movers="canonical"),
    "canon_trig": dict(movers="canonical", corner=True, corner_mode="trigger", p_corner=0.5),
}
for _n, _kw in _S3_SCENES.items():
    CONDITIONS[f"s3_{_n}"] = dict(_S3, **_kw)
    CONDITIONS[f"s3_{_n}_fix"] = dict(_S3, yaw_fixed=True, **_kw)
# ---- batch 3D-B: flight corridor z in [0.9, 1.5] (movers cannot be overflown); canonical 160 deg sensor
# (benchmark: -80..80 every 10 deg x 4 elevations) as the main setting, 90 deg as a named FOV variant
for _n in ("lane_trig", "cross", "canon"):
    for _fov, _tag in ((160.0, "s3z"), (90.0, "s3z90")):
        CONDITIONS[f"{_tag}_{_n}"] = dict(CONDITIONS[f"s3_{_n}"], fov=_fov, z_bounds=(0.9, 1.5))
        CONDITIONS[f"{_tag}_{_n}_fix"] = dict(CONDITIONS[f"s3_{_n}_fix"], fov=_fov, z_bounds=(0.9, 1.5))
# ---- batch 3D-B v2: same corridor, but the policy sees exactly the shared benchmark packet (sensor="shared":
# forward depth fan incl. movers + ray-qualified slots, no 360 deg static LiDAR), so checkpoints transfer to Isaac
for _n in ("lane_trig", "cross", "canon"):
    for _fov, _tag in ((160.0, "s3p"), (90.0, "s3p90")):
        # free head: head-unlock curriculum. With only a heading-fixed forward fan, free-head runs collapsed into
        # hovering (batch 3D-B v2 first attempt: 5/5 at 160 deg, 0 success after 400 iters) while fixed-head runs
        # reached 98%. The yaw-rate command is scaled 0 -> 1 between iterations 100 and 200 (the drone first learns
        # to fly with the head locked, then may learn to turn it); same 400-iteration budget as _fix.
        CONDITIONS[f"{_tag}_{_n}"] = dict(CONDITIONS[f"s3z_{_n}"], fov=_fov, sensor="shared", head_unlock=(100, 200))
        CONDITIONS[f"{_tag}_{_n}_fix"] = dict(CONDITIONS[f"s3z_{_n}_fix"], fov=_fov, sensor="shared")
SHARED_KEYS = ("corner", "transparent", "time_cost", "r_peek", "yaw_fixed", "vmax", "o_speed", "wmax", "no_look",
               "pbrs", "prox_mode", "corner_mode", "p_corner", "trig_dist", "trig_delay", "r_coll", "no_side",
               "movers", "mover_active", "freq_mult", "z_bounds", "sensor")


def make_env(cfg, num_envs, device, seed, **kw):
    if cfg.get("env") == "shared3d":
        args = {k: cfg[k] for k in SHARED_KEYS if k in cfg}
        args.update(kw)
        return SharedWarehouseEnv3D(num_envs, device, fov_deg=cfg["fov"], obs_mode=cfg["obs_mode"], seed=seed, **args)
    if cfg.get("env") == "shared":
        args = {k: cfg[k] for k in SHARED_KEYS if k in cfg}
        args.update(kw)
        return SharedWarehouseEnv(num_envs, device, fov_deg=cfg["fov"], obs_mode=cfg["obs_mode"], seed=seed, **args)
    return WarehouseEnv(num_envs, device, fov_deg=cfg["fov"], obs_mode=cfg["obs_mode"],
                        r_obs=cfg["r_obs"], seed=seed, sort_dyn=cfg.get("sort", False),
                        r_peek=cfg.get("r_peek", 0.0), peek_route=cfg.get("peek_route", False),
                        yaw_follow_vel=cfg.get("yaw_follow_vel", False), **kw)


class Policy(nn.Module):
    def __init__(self, obs_dim, act_dim=3, hidden=256, recurrent=True):
        super().__init__()
        self.recurrent, self.hidden = recurrent, hidden
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, hidden) if recurrent else None
        self.mu = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(hidden, 1)
        self.logstd = nn.Parameter(torch.full((act_dim,), -0.5))
        nn.init.orthogonal_(self.mu.weight, 0.01); nn.init.zeros_(self.mu.bias)

    def init_h(self, B, device):
        return torch.zeros(B, self.hidden, device=device)

    def step(self, obs, h, first):
        x = self.enc(obs)
        if self.recurrent:
            h = self.gru(x, h * (1.0 - first.float())[:, None])
            x = h
        return self.mu(x), self.v(x).squeeze(-1), h

    def dist(self, mu):
        return torch.distributions.Normal(mu, self.logstd.clamp(-3.0, 0.0).exp().expand_as(mu))


def train(args):
    cfg = CONDITIONS[args.cond]
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    env = make_env(cfg, args.num_envs, dev, args.seed)
    pol = Policy(env.obs_dim, act_dim=getattr(env, "act_dim", 3), recurrent=cfg["recurrent"]).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr, eps=1e-5)
    T, B = args.horizon, args.num_envs
    out = os.path.join(args.out, f"{args.cond}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "w")

    obs = env.observe()
    h = pol.init_h(B, dev)
    done_prev = torch.ones(B, dtype=torch.bool, device=dev)
    t0 = time.time()
    for it in range(args.iters):
        if cfg.get("head_unlock"):                          # curriculum: scale the yaw-rate command 0 -> 1
            a0, a1 = cfg["head_unlock"]
            env.w_scale = min(max((it - a0) / max(a1 - a0, 1), 0.0), 1.0)
        h0 = h.clone()
        bo = torch.zeros(T, B, env.obs_dim, device=dev)
        bf = torch.zeros(T, B, dtype=torch.bool, device=dev)
        ba = torch.zeros(T, B, getattr(env, "act_dim", 3), device=dev)
        blp = torch.zeros(T, B, device=dev)
        bv = torch.zeros(T, B, device=dev)
        br = torch.zeros(T, B, device=dev)
        bd = torch.zeros(T, B, dtype=torch.bool, device=dev)
        n_done = n_succ = n_coll = 0
        with torch.no_grad():
            for t in range(T):
                mu, v, h = pol.step(obs, h, done_prev)
                d = pol.dist(mu)
                a = d.sample()
                bo[t], bf[t], ba[t], blp[t], bv[t] = obs, done_prev, a, d.log_prob(a).sum(-1), v
                obs, r, done, info = env.step(a)
                br[t], bd[t] = r, done
                done_prev = done
                n_done += done.sum().item(); n_succ += info["success"].sum().item()
                n_coll += info["collision"].sum().item()
            _, v_last, _ = pol.step(obs, h, done_prev)
            adv = torch.zeros(T, B, device=dev)
            gae = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else bv[t + 1]
                nd = 1.0 - bd[t].float()
                delta = br[t] + args.gamma * nv * nd - bv[t]
                gae = delta + args.gamma * args.lam * nd * gae
                adv[t] = gae
            ret = adv + bv

        stats = []
        for _ in range(args.epochs):
            perm = torch.randperm(B, device=dev).chunk(args.minibatches)
            for idx in perm:
                hh = h0[idx]
                mus, vs = [], []
                for t in range(T):
                    mu, v, hh = pol.step(bo[t, idx], hh, bf[t, idx])
                    mus.append(mu); vs.append(v)
                mu = torch.stack(mus); v = torch.stack(vs)
                d = pol.dist(mu)
                lp = d.log_prob(ba[:, idx]).sum(-1)
                A = adv[:, idx]
                A = (A - A.mean()) / (A.std() + 1e-8)
                ratio = (lp - blp[:, idx]).exp()
                pl = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = 0.5 * ((v - ret[:, idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                bound = (torch.relu(mu.abs() - 1.0) ** 2).mean()   # keep mean inside action range
                loss = pl + args.vf * vl - args.ent * ent + 0.1 * bound
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                opt.step()
                stats.append([pl.item(), vl.item(), ent.item()])
        s = torch.tensor(stats).mean(0).tolist()
        rec = dict(it=it, steps=(it + 1) * T * B, episodes=n_done,
                   succ=n_succ / max(n_done, 1), coll=n_coll / max(n_done, 1),
                   rew=br.sum().item() / max(n_done, 1), pl=s[0], vl=s[1], ent=s[2],
                   wall=time.time() - t0)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if it % 20 == 0 or it == args.iters - 1:
            print(f"[{args.cond} s{args.seed}] it {it:4d} steps {rec['steps']/1e6:6.1f}M "
                  f"succ {rec['succ']:.3f} coll {rec['coll']:.3f} ent {s[2]:.2f} "
                  f"{rec['wall']:.0f}s", flush=True)
        if args.save_every and (it + 1) % args.save_every == 0 and it + 1 < args.iters:
            torch.save(dict(state=pol.state_dict(), cond=args.cond, cfg=cfg, obs_dim=env.obs_dim, act_dim=getattr(env, "act_dim", 3)),
                       os.path.join(out, f"policy_it{it + 1}.pt"))
    torch.save(dict(state=pol.state_dict(), cond=args.cond, cfg=cfg, obs_dim=env.obs_dim, act_dim=getattr(env, "act_dim", 3)),
               os.path.join(out, "policy.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cond", required=True, choices=list(CONDITIONS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--out", default="runs")
    train(p.parse_args())
