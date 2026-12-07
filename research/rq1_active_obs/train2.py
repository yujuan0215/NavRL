"""Recurrent PPO with two learning aids that do NOT change the reward (no bonus for looking):

  priv : asymmetric actor-critic. The actor sees only the occluded observation; the critic additionally
         gets the ground truth of every obstacle within 4 m (training only). Better value estimates tell the
         actor sooner when a corner is dangerous, so the value of looking can be learned faster.
  aux  : auxiliary prediction. A head on the actor's GRU memory is trained (supervised, MSE) to predict that
         ground truth, so the memory has to keep track of hidden obstacles / its own uncertainty.
Deployment uses only the actor (same inputs as train.py) -> no GT leak at test time.
Checkpoints load with train.Policy (strict=False) and are evaluated with eval_shared.py unchanged.
"""
import argparse, json, os, time
import torch
import torch.nn as nn
from train import CONDITIONS, Policy, make_env

for _scene, _kw in {"base": {}, "corner": dict(corner=True)}.items():
    _b = CONDITIONS[f"sh90_{_scene}"]
    CONDITIONS[f"sh90_{_scene}_priv"] = dict(_b, priv=True)
    CONDITIONS[f"sh90_{_scene}_aux"] = dict(_b, aux=True)
    CONDITIONS[f"sh90_{_scene}_privaux"] = dict(_b, priv=True, aux=True)


class Policy2(Policy):
    def __init__(self, obs_dim, priv_dim, priv=False, aux=False, hidden=256):
        super().__init__(obs_dim, recurrent=True, hidden=hidden)
        self.use_priv, self.use_aux = priv, aux
        if priv:
            self.critic = nn.Sequential(nn.Linear(obs_dim + priv_dim, hidden), nn.ELU(),
                                        nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        if aux:
            self.aux = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, priv_dim))

    def step2(self, obs, priv, h, first):
        x = self.enc(obs)
        h = self.gru(x, h * (1.0 - first.float())[:, None])
        v = self.critic(torch.cat([obs, priv], -1)).squeeze(-1) if self.use_priv else self.v(h).squeeze(-1)
        pred = self.aux(h) if self.use_aux else None
        return self.mu(h), v, h, pred


def train(args):
    cfg = CONDITIONS[args.cond]
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    env = make_env(cfg, args.num_envs, dev, args.seed)
    P = env.privileged().shape[1]
    pol = Policy2(env.obs_dim, P, priv=cfg.get("priv", False), aux=cfg.get("aux", False)).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr, eps=1e-5)
    T, B = args.horizon, args.num_envs
    out = os.path.join(args.out, f"{args.cond}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "w")
    obs, priv = env.observe(), env.privileged()
    h = pol.init_h(B, dev)
    done_prev = torch.ones(B, dtype=torch.bool, device=dev)
    t0 = time.time()
    for it in range(args.iters):
        h0 = h.clone()
        bo = torch.zeros(T, B, env.obs_dim, device=dev); bp = torch.zeros(T, B, P, device=dev)
        bf = torch.zeros(T, B, dtype=torch.bool, device=dev); ba = torch.zeros(T, B, 3, device=dev)
        blp = torch.zeros(T, B, device=dev); bv = torch.zeros(T, B, device=dev)
        br = torch.zeros(T, B, device=dev); bd = torch.zeros(T, B, dtype=torch.bool, device=dev)
        n_done = n_succ = n_coll = 0
        with torch.no_grad():
            for t in range(T):
                mu, v, h, _ = pol.step2(obs, priv, h, done_prev)
                d = pol.dist(mu); a = d.sample()
                bo[t], bp[t], bf[t], ba[t], blp[t], bv[t] = obs, priv, done_prev, a, d.log_prob(a).sum(-1), v
                obs, r, done, info = env.step(a)
                priv = env.privileged()
                br[t], bd[t] = r, done
                done_prev = done
                n_done += done.sum().item(); n_succ += info["success"].sum().item(); n_coll += info["collision"].sum().item()
            _, v_last, _, _ = pol.step2(obs, priv, h, done_prev)
            adv = torch.zeros(T, B, device=dev); gae = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else bv[t + 1]
                nd = 1.0 - bd[t].float()
                gae = br[t] + args.gamma * nv * nd - bv[t] + args.gamma * args.lam * nd * gae
                adv[t] = gae
            ret = adv + bv
        stats = []
        for _ in range(args.epochs):
            for idx in torch.randperm(B, device=dev).chunk(args.minibatches):
                hh = h0[idx]; mus, vs, preds = [], [], []
                for t in range(T):
                    mu, v, hh, pr = pol.step2(bo[t, idx], bp[t, idx], hh, bf[t, idx])
                    mus.append(mu); vs.append(v); preds.append(pr)
                mu = torch.stack(mus); v = torch.stack(vs)
                d = pol.dist(mu)
                lp = d.log_prob(ba[:, idx]).sum(-1)
                A = adv[:, idx]; A = (A - A.mean()) / (A.std() + 1e-8)
                ratio = (lp - blp[:, idx]).exp()
                pl = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = 0.5 * ((v - ret[:, idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                bound = (torch.relu(mu.abs() - 1.0) ** 2).mean()
                loss = pl + args.vf * vl - args.ent * ent + 0.1 * bound
                al = torch.zeros((), device=dev)
                if pol.use_aux:
                    al = ((torch.stack(preds) - bp[:, idx]) ** 2).mean()
                    loss = loss + args.aux_coef * al
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
                stats.append([pl.item(), vl.item(), ent.item(), al.item()])
        s = torch.tensor(stats).mean(0).tolist()
        rec = dict(it=it, steps=(it + 1) * T * B, episodes=n_done, succ=n_succ / max(n_done, 1),
                   coll=n_coll / max(n_done, 1), pl=s[0], vl=s[1], ent=s[2], aux=s[3], wall=time.time() - t0)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if it % 20 == 0 or it == args.iters - 1:
            print(f"[{args.cond} s{args.seed}] it {it:4d} steps {rec['steps']/1e6:6.1f}M succ {rec['succ']:.3f} "
                  f"coll {rec['coll']:.3f} ent {s[2]:.2f} aux {s[3]:.4f} {rec['wall']:.0f}s", flush=True)
    torch.save(dict(state=pol.state_dict(), cond=args.cond, cfg=cfg, obs_dim=env.obs_dim), os.path.join(out, "policy.pt"))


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
    p.add_argument("--aux_coef", type=float, default=1.0)
    p.add_argument("--out", default="runs_shared90b")
    train(p.parse_args())
