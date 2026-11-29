"""PPO with sequence minibatches and optional GRU, sharing the same sensors."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal
from env import ProbeEnv


class Policy(nn.Module):
    def __init__(self, recurrent=False, hidden=64):
        super().__init__()
        self.recurrent, self.hidden = recurrent, hidden
        self.encoder = nn.Sequential(nn.Linear(ProbeEnv.obs_dim, hidden), nn.Tanh(),
                                     nn.Linear(hidden, hidden), nn.Tanh())
        if recurrent:
            self.gru = nn.GRUCell(hidden, hidden)
        self.actor, self.critic = nn.Linear(hidden, 2), nn.Linear(hidden, 1)
        self.logstd = nn.Parameter(torch.full((2,), -.5))
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, obs, h, reset):
        x = self.encoder(obs)
        h = self.gru(x, h * (~reset)[:, None]) if self.recurrent else x
        return self.actor(h), self.critic(h).squeeze(-1), h

    def sequence(self, obs, h, resets):
        mus, values = [], []
        for o, r in zip(obs, resets):
            mu, v, h = self(o, h, r)
            mus.append(mu)
            values.append(v)
        return torch.stack(mus), torch.stack(values)

    def distribution(self, mu):
        return Normal(mu, self.logstd.clamp(-2.5, .5).exp())


def squash_logprob(distribution, raw):
    return (distribution.log_prob(raw) - torch.log(1-raw.tanh().square()+1e-6)).sum(-1)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    (out/'config.json').write_text(json.dumps(config, indent=2))
    env = ProbeEnv(args.envs, device, args.seed, info_coef=.5 if args.variant == 'gru_info' else 0.)
    net = Policy(args.variant != 'reactive').to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
    obs = env.observe()
    h = torch.zeros(args.envs, net.hidden, device=device)
    reset = torch.ones(args.envs, dtype=torch.bool, device=device)
    horizon = 64
    n_updates = max(1, args.steps//(horizon*args.envs))
    records, recent = [], []
    start = time.time()
    for update in range(n_updates):
        initial_h = h.detach().clone()
        store = {k: [] for k in ['obs','reset','raw','logp','value','reward','done','next_value']}
        with torch.no_grad():
            for _ in range(horizon):
                mu, value, h = net(obs, h, reset)
                dist = net.distribution(mu)
                raw = dist.sample()
                logp = squash_logprob(dist, raw)
                next_obs, reward, done, info = env.step(raw.tanh())
                # Time limits bootstrap the terminal observation; collisions/goals do not.
                _, nv, _ = net(next_obs, h, torch.zeros_like(done))
                nv = nv * (~(info['success'] | info['collision']))
                for k, v in dict(obs=obs, reset=reset, raw=raw, logp=logp, value=value,
                                 reward=reward, done=done, next_value=nv).items():
                    store[k].append(v.clone())
                if done.any():
                    recent.extend(zip(info['success'][done].float().cpu().tolist(),
                                      info['collision'][done].float().cpu().tolist(),
                                      info['episode_return'][done].cpu().tolist()))
                    recent = recent[-512:]
                obs, reset = env.reset(done), done
        data = {k: torch.stack(v) for k,v in store.items()}
        advantage = torch.zeros_like(data['reward'])
        gae = torch.zeros(args.envs, device=device)
        for t in reversed(range(horizon)):
            delta = data['reward'][t] + .99*data['next_value'][t] - data['value'][t]
            gae = delta + .99*.95*(~data['done'][t])*gae
            advantage[t] = gae
        returns = advantage + data['value']
        advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
        for _ in range(4):
            for ids in torch.randperm(args.envs, device=device).chunk(4):
                mu, values = net.sequence(data['obs'][:,ids], initial_h[ids], data['reset'][:,ids])
                dist = net.distribution(mu)
                logp = squash_logprob(dist, data['raw'][:,ids])
                ratio = (logp-data['logp'][:,ids]).exp()
                adv = advantage[:,ids]
                policy_loss = -torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv).mean()
                value_loss = .5*(values-returns[:,ids]).square().mean()
                loss = policy_loss + .5*value_loss - .005*dist.entropy().sum(-1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite PPO loss')
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), .5)
                opt.step()
        # Recompute hidden state with current weights over this rollout.
        with torch.no_grad():
            h = initial_h
            for o, r in zip(data['obs'], data['reset']):
                _, _, h = net(o, h, r)
        if update % 5 == 0 or update == n_updates-1:
            row = dict(update=update, steps=(update+1)*horizon*args.envs,
                       loss=float(loss.detach()), success=sum(x[0] for x in recent)/max(1,len(recent)),
                       collision=sum(x[1] for x in recent)/max(1,len(recent)),
                       episode_return=sum(x[2] for x in recent)/max(1,len(recent)),
                       seconds=round(time.time()-start,2))
            records.append(row)
            print(json.dumps(row), flush=True)
        if update % 20 == 0 or update == n_updates-1:
            torch.save(dict(model=net.state_dict(), recurrent=net.recurrent,
                            config=config, steps=(update+1)*horizon*args.envs), out/'policy.pt')
            with (out/'train.csv').open('w') as f:
                writer=csv.DictWriter(f, fieldnames=records[0]); writer.writeheader(); writer.writerows(records)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variant', choices=['reactive','gru','gru_info'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=524288)
    p.add_argument('--envs', type=int, default=128)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', required=True)
    train(p.parse_args())
