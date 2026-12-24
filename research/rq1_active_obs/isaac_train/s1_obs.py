"""Packet -> observation for the RQ1 S1 models (no Isaac imports: used by s1_env.py, the eval adapter and host tests).

Batched versions of the shared sensing pieces with per-env box centres, plus the observation layout
(sensor="shared" layout of the 3D-B adapter + dims / 2.4 per slot) and the no_look counterfactual.
"""
import math

import torch

from sensor import _box_intersections

DECISION_TICKS = 6
SLOTS = 5
GOAL_NORM, CRUISE_Z, DEPTH_RANGE = 13.0, 1.2, 4.0
VEL_SCALE, POS_SCALE, DIM_SCALE = 1.5, 4.0, 2.4
NO_LOOK_HALF_DEG = 80.0
EVAL_SEED_SETS = (range(10000, 10012), range(20000, 20200), range(30000, 30400))   # shared, held-out, final (eval_s1.py)
TRAIN_SEED_STRIDE = 10 ** 8                                     # run seed s draws episode seeds from (s+1)*1e8 on



def wrap(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def obs_dim(n_rays):
    return 10 + n_rays + 11 * SLOTS


# ---------------------------------------------------------------------------------------------- packet + observation
def box_hits(origins, directions, centers, dims):
    """Per-env analytic box returns: origins (N,3), directions (N,R,3), centers (N,K,3), dims (K,3) -> (N,R,K).
    Same intersection as sensor.box_distances (which takes shared centres and a scalar cube width)."""
    delta = centers[:, None] - origins[:, None, None]
    return _box_intersections(delta, directions[:, :, None], dims)


def visible_surfaces_batched(origin, static, distances, centers, velocity, dimensions, limit, slots):
    """sensor.visible_surfaces (condition 'opaque') with per-env centres / velocities: (N,K,3) instead of (K,3)."""
    dynamic, index = distances.min(-1)
    depth = static.minimum(dynamic)
    hit = depth <= limit
    visible = (dynamic <= limit) & (dynamic < static)
    count = centers.shape[1]
    wins = torch.arange(count, device=centers.device) == index[..., None]
    distance = torch.where(wins & visible[..., None], dynamic[..., None], torch.inf).amin(1)
    order = distance.argsort(stable=True)[:, :slots]
    ranked = distance.gather(1, order)
    valid = ranked.isfinite()
    take = lambda x: x.gather(1, order[..., None].expand(-1, -1, x.shape[-1]))
    dims = dimensions.expand(len(origin), -1, -1)
    values = torch.cat((take(centers) - origin[:, None], take(velocity), take(dims), ranked[..., None]), -1)
    values = torch.where(valid[..., None], values, 0.)
    pad = slots - values.shape[1]
    return (depth.clamp_max(limit), hit, torch.nn.functional.pad(values, (0, 0, 0, pad)),
            torch.nn.functional.pad(valid, (0, pad)))


def no_look_filter(rows, valid, goal_delta, half_deg=NO_LOOK_HALF_DEG):
    """Counterfactual: keep only slots whose box bearing lies within +-half_deg of the goal direction (xy), then
    re-rank the kept rows to the front in their packet order (as shared_env3d's no_look ranks after filtering)."""
    fwd = torch.atan2(goal_delta[:, 1], goal_delta[:, 0])
    bearing = torch.atan2(rows[..., 1], rows[..., 0])
    keep = valid & (wrap(bearing - fwd[:, None]).abs() <= math.radians(half_deg))
    order = (~keep).float().argsort(dim=-1, stable=True)
    rows = rows.gather(1, order[..., None].expand_as(rows))
    keep = keep.gather(1, order)
    return torch.where(keep[..., None], rows, 0.), keep


def pack_observation(packet, goal, vmax, vzmax, no_look=False):
    """Shared policy packet (batched) -> observation (B, 10 + n_rays + 11 * 5).

    ego (10): v_xy / vmax, v_z / vzmax, cos yaw, sin yaw, unit 3D goal vector, |goal| / 13, z - 1.2
    depth (n_rays): (4 - depth) / 4, the packet's (n_az, 4) depth flattened in its own order (elevation fastest)
    slots (5 x 11): valid, rel / 4 (3), vel / 1.5 (3), hit distance / 4, dims / 2.4 (3), packet row order
    = the sensor="shared" layout of the 3D-B adapter (rq1_adapter.pack_shared_observation) + dims / 2.4 per slot.
    """
    ego = packet['ego'].float()
    pos, quat, vel = ego[:, :3], ego[:, 3:7], ego[:, 7:10]
    yaw = yaw_of(quat)
    gd = goal - pos
    gn = gd.norm(dim=-1, keepdim=True)
    own = torch.cat([vel[:, :2] / vmax, vel[:, 2:3] / vzmax, yaw.cos()[:, None], yaw.sin()[:, None],
                     gd / gn.clamp(min=1e-6), gn / GOAL_NORM, pos[:, 2:3] - CRUISE_Z], -1)
    depth = packet['depth'].float().reshape(len(ego), -1).clamp(max=DEPTH_RANGE)
    rows, valid = packet['dynamic'].float()[:, :SLOTS], packet['dynamic_valid'].bool()[:, :SLOTS]
    if isinstance(no_look, torch.Tensor):              # per-env mask (evaluation runs both conditions at once)
        f_rows, f_valid = no_look_filter(rows, valid, gd)
        rows = torch.where(no_look[:, None, None], f_rows, rows)
        valid = torch.where(no_look[:, None], f_valid, valid)
    elif no_look:
        rows, valid = no_look_filter(rows, valid, gd)
    v = valid.float()[..., None]
    slots = torch.cat([v, v * rows[..., 0:3] / POS_SCALE, v * rows[..., 3:6] / VEL_SCALE,
                       v * rows[..., 9:10] / POS_SCALE, v * rows[..., 6:9] / DIM_SCALE], -1)
    return torch.cat([own, (DEPTH_RANGE - depth) / DEPTH_RANGE, slots.flatten(1)], -1)


def segment_enters_sphere(prev, pos, center, radius):
    """mission._inside_interval for a batch: does the tick's segment prev -> pos enter the open sphere?"""
    off, d = prev - center, pos - prev
    a = (d * d).sum(-1)
    b = (off * d).sum(-1)
    c = (off * off).sum(-1) - radius ** 2
    disc = b * b - a * c
    root = disc.clamp_min(0).sqrt()
    safe = torch.where(a > 0, a, torch.ones_like(a))
    first, last = ((-b - root) / safe).clamp_min(0.), ((-b + root) / safe).clamp_max(1.)
    return torch.where(a > 0, (disc > 0) & (last > first), c < 0)


def motion_state_batched(center, amplitude, phase, frequency, elapsed):
    """layout.motion_state with per-env phase / frequency (N,K) and elapsed (N,1): same formula, batched axis."""
    angle = phase + frequency * elapsed
    return center + amplitude * angle.sin()[..., None], amplitude * (frequency * angle.cos())[..., None]
