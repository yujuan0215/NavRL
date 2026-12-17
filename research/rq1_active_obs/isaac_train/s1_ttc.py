"""RQ1 7.19 TTC penalty (training variant rq1_train rstpttc; reward only, simulator truth, observation unchanged).

For every box at the end of a decision: extrapolate the drone and the box linearly with their current velocities
(relative velocity) over the next `horizon` s and find the predicted closest approach: the smallest distance from
the drone centre to the box surface (the unpadded box, its dims from rq1_obsheight; the 0.2 m collision padding is
NOT subtracted, so a collision is predicted at < 0.2 m) and the time it happens (time grid of `steps` points,
0 .. horizon). The box counts when
  * the predicted closest distance is < `dist`,
  * the box is approaching (centre distance decreasing: rel . v_rel < 0),
  * the box was visible in the observation the policy acted on (some ray's nearest box hit was this box, in range
    and in front of the static scene: the rule that fills the packet's box slots).
Penalty per decision = the largest over boxes of  w * (1 - t_closest / horizon) * (1 - d_closest / dist).
"""
import torch


def box_visibility(static, distances, limit):
    """Per-box visibility (N, K) from the ray distances: static (N, R), distances (N, R, K) -- the packet rule of
    s1_obs.visible_surfaces_batched (nearest box per ray, within range and in front of the static hit)."""
    dynamic, index = distances.min(-1)
    visible = (dynamic <= limit) & (dynamic < static)
    k = distances.shape[-1]
    return ((torch.arange(k, device=distances.device) == index[..., None]) & visible[..., None]).any(1)


def ttc_penalty(pos, vel, box_pos, box_vel, box_dims, seen, w, horizon, dist, steps=31):
    """pos, vel (N, 3); box_pos, box_vel (N, K, 3); box_dims (K, 3); seen (N, K) bool.
    Returns penalty (N,) >= 0, and the per-box predicted closest distance / time (N, K) for diagnostics."""
    rel = box_pos - pos[:, None]                                     # box relative to drone
    vrel = box_vel - vel[:, None]
    approaching = (rel * vrel).sum(-1) < 0
    ts = torch.linspace(0.0, horizon, steps, device=pos.device, dtype=pos.dtype)
    q = rel[..., None, :] + vrel[..., None, :] * ts[:, None]         # (N, K, T, 3)
    gap = (q.abs() - box_dims[:, None, :] / 2).clamp_min(0).norm(dim=-1)
    d_min, k_min = gap.min(-1)                                       # first time of the closest approach
    t_min = ts[k_min]
    on = (d_min < dist) & approaching & seen
    per_box = torch.where(on, w * (1 - t_min / horizon) * (1 - d_min / dist), torch.zeros_like(d_min))
    return per_box.amax(-1), d_min, t_min
