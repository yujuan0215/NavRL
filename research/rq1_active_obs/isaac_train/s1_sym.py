"""RQ1 7.23 rq1_policy/sym_y: left-right (y -> -y) symmetric policy around train.py's Policy (train.py unchanged).

One set of weights f, applied to the observation o and to its mirror Mo(o), each copy with its own GRU state:
  (mu1, v1, h1) = f(o, h1);  (mu2, v2, h2) = f(Mo(o), h2)
  mu = (mu1 + Ma(mu2)) / 2;  v = (v1 + v2) / 2;  hidden = cat(h1, h2)
so mu(Mo(o)) = Ma(mu(o)) and v(Mo(o)) = v(o) by construction. std: the one logstd per action dimension.
Interface (init_h / step / dist) and parameters (names, shapes, initialisation) are those of the base Policy; a sym_y
checkpoint therefore loads into a plain Policy without an error: always build the class from cfg['rq1_policy'].

Observation (s1_obs.pack_observation, 133): own state 0-9 = vx, vy, vz, cos yaw, sin yaw, goal unit x y z, |goal|,
z - 1.2; depth 10-77 = (17 azimuths, 4 elevations), elevation fastest; 5 slots x 11 from 78 = valid, rel xyz, vel xyz,
distance, dims xyz (world axes). Action (planar_yaw_g4): vx, vy, yaw rate.
"""
import torch

OBS_DIM, N_AZ, N_EL, SLOT0, SLOTS, SLOT = 133, 17, 4, 78, 5, 11
OBS_NEG = (1, 4, 6) + tuple(SLOT0 + SLOT * i + j for i in range(SLOTS) for j in (2, 5))
ACT_NEG = (1, 2)
NAMES = ('plain', 'sym_y')


def obs_permutation():
    p = torch.arange(OBS_DIM)
    p[10:SLOT0] = p[10:SLOT0].reshape(N_AZ, N_EL).flip(0).flatten()
    return p


def signs(n, neg):
    s = torch.ones(n)
    s[list(neg)] = -1.0
    return s


def mirror_obs(o):
    return o[..., obs_permutation().to(o.device)] * signs(OBS_DIM, OBS_NEG).to(o)


def mirror_action(a):
    assert a.shape[-1] == 3
    return a * signs(3, ACT_NEG).to(a)


def policy_class(base, name):
    """base: train.Policy (compiled from train.py). plain -> base itself (original path)."""
    if name in (None, 'plain'):
        return base
    assert name == 'sym_y', name

    class SymYPolicy(base):
        def __init__(self, obs_dim, act_dim=3, hidden=256, recurrent=True):
            assert obs_dim == OBS_DIM and act_dim == 3 and recurrent, 'sym_y: 133-dim observation, planar_yaw action, GRU'
            super().__init__(obs_dim, act_dim=act_dim, hidden=hidden, recurrent=recurrent)
            self.register_buffer('_perm', obs_permutation(), persistent=False)
            self.register_buffer('_so', signs(OBS_DIM, OBS_NEG), persistent=False)
            self.register_buffer('_sa', signs(3, ACT_NEG), persistent=False)

        def init_h(self, B, device):
            return torch.zeros(B, 2 * self.hidden, device=device)

        def step(self, obs, h, first):
            B = len(obs)
            both = torch.cat([obs, obs[:, self._perm] * self._so])
            mu, v, hh = super().step(both, torch.cat([h[:, :self.hidden], h[:, self.hidden:]]), torch.cat([first, first]))
            return 0.5 * (mu[:B] + mu[B:] * self._sa), 0.5 * (v[:B] + v[B:]), torch.cat([hh[:B], hh[B:]], -1)

    return SymYPolicy
