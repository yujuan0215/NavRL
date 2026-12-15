"""Evaluation-only options for RQ1 S1 checkpoints (never used in training; off by default).

* Altitude safety filter (--alt-safety): applied to the velocity command after the policy and before the Lee
  controller, every physics tick, with the drone's current altitude z:
      vz = clamp(vz, lo, hi),  lo = clamp((0.45 - z) / 0.5, -0.45, 0.45),  hi = clamp((2.0 - z) / 0.5, -0.45, 0.45)
  The closer the drone is to the 2.0 m upper / 0.45 m lower limit, the smaller the allowed climb / descent rate
  (it is pushed back once past a limit). Horizontal command and yaw are untouched.
* Per-tick diagnostics (--tick-diag): position, velocity, commanded velocity (policy, after the shared
  limit_velocity) and the vz actually sent to Lee, and the nearest box: clearance to its surface (box dims, no
  padding), whether it moves toward the drone, and its speed toward the drone. Simulator truth, evaluator side only.

`LeeHook` wraps the environment's Lee controller (eval_s1.py), `alt_safety` is also used by run_s1_shared.py.
"""
import torch

ALT_LO, ALT_HI, ALT_TAU, ALT_VZ = 0.45, 2.0, 0.5, 0.45
TICK_COLUMNS = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'vx_cmd', 'vy_cmd', 'vz_cmd', 'vz_sent', 'near_box', 'near_clear',
                'box_toward', 'box_closing', 'active']


def alt_safety(vz, z):
    lo = ((ALT_LO - z) / ALT_TAU).clamp(-ALT_VZ, ALT_VZ)
    hi = ((ALT_HI - z) / ALT_TAU).clamp(-ALT_VZ, ALT_VZ)
    return torch.maximum(torch.minimum(vz, hi), lo)


def alt_safety_desc():
    return dict(rule='vz = clamp(vz, lo, hi); lo = clamp((0.45 - z)/0.5, -0.45, 0.45); '
                     'hi = clamp((2.0 - z)/0.5, -0.45, 0.45)', applied='every physics tick, after the policy, before Lee',
                z_low=ALT_LO, z_high=ALT_HI, tau_s=ALT_TAU, vz_max=ALT_VZ)


class LeeHook(torch.nn.Module):
    """Stands in for env.lee: optional altitude filter on target_vel, optional per-tick log; then the real Lee."""

    def __init__(self, lee, env, alt=False, diag=False):
        super().__init__()
        self.inner, self.alt, self.diag = lee, alt, diag
        self.env_ref = [env]                 # not a submodule
        self.rows = []

    def forward(self, ego, target_vel=None, target_yaw=None):
        z = ego[..., 2]
        sent = target_vel
        if self.alt:
            sent = target_vel.clone()
            sent[..., 2] = alt_safety(target_vel[..., 2], z)
        if self.diag:
            env = self.env_ref[0]
            p, v = ego[:, 0, :3], ego[:, 0, 7:10]
            rel = p[:, None] - env.box_pos                                    # box -> drone (N, K, 3)
            clear = (rel.abs() - env.box_dims / 2).clamp_min(0).norm(dim=-1)  # to the box surface
            k = clear.argmin(-1)
            i = torch.arange(len(k), device=k.device)
            r, bv = rel[i, k], env.box_vel[i, k]
            closing = (bv * r).sum(-1) / r.norm(dim=-1).clamp_min(1e-6)       # box speed toward the drone
            self.rows.append(torch.stack([p[:, 0], p[:, 1], p[:, 2], v[:, 0], v[:, 1], v[:, 2],
                                          target_vel[:, 0, 0], target_vel[:, 0, 1], target_vel[:, 0, 2], sent[:, 0, 2],
                                          k.float(), clear[i, k], (closing > 0).float(), closing,
                                          (~env.finished).float()], -1).clone())
        return self.inner(ego, target_vel=sent, target_yaw=target_yaw)
