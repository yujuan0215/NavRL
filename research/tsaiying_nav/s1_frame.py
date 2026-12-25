"""Heading frame of run_rq1_train_final.py; rq1_multi.py applies the same rotation at evaluation."""
import torch

from s1_obs import yaw_of


def to_heading(v, c, s):
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def heading_frame(packet, goal):
    """packet (batched; ego, dynamic in world axes) and world goal (B, 3) -> the same with every horizontal vector in the heading frame."""
    ego = packet['ego'].float().clone()
    yaw = yaw_of(ego[:, 3:7])
    c, s = yaw.cos(), yaw.sin()
    pos = ego[:, :3].clone()
    ego[:, 7:10] = to_heading(ego[:, 7:10], c, s)
    ego[:, 3:7] = ego.new_tensor([1., 0., 0., 0.])          # absolute heading is not observed
    dyn = packet['dynamic'].float().clone()
    dyn[..., 0:3] = to_heading(dyn[..., 0:3], c[:, None], s[:, None])
    dyn[..., 3:6] = to_heading(dyn[..., 3:6], c[:, None], s[:, None])
    return dict(packet, ego=ego, dynamic=dyn), pos + to_heading(goal - pos, c, s)
