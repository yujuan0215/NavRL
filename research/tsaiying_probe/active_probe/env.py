"""Fixed-altitude kinematic active-perception benchmark (meters, seconds).

This is deliberately independent of Isaac/flight dynamics. Only observe() is
available to the actor. Full simulator state is reserved for rewards/evaluation.
"""
import math
import torch

DT = 0.1
SHELF = (-0.35, 0.4, 0.35, 2.6)
START = (-2.2, 0.0)
GOAL = (2.6, 0.0)
RADIUS = 0.18
MAX_STEPS = 120


def segment_box(start, end, low, high):
    """Closed segment/AABB slab intersection, with correct parallel handling."""
    delta = end - start
    parallel = delta.abs() < 1e-8
    safe = torch.where(parallel, torch.ones_like(delta), delta)
    a, b = (low - start) / safe, (high - start) / safe
    near, far = torch.minimum(a, b), torch.maximum(a, b)
    near = torch.where(parallel, torch.full_like(near, -torch.inf), near)
    far = torch.where(parallel, torch.full_like(far, torch.inf), far)
    valid = (~parallel | ((start >= low) & (start <= high))).all(-1)
    enter = near.amax(-1).clamp_min(0)
    leave = far.amin(-1).clamp_max(1)
    return valid & (enter <= leave), enter


class ProbeEnv:
    """Vectorized single-drone/shelf/moving-obstacle episodes.

    Sensor heading is +x, not controlled yaw. The goal is on +x. An obstacle
    crosses the route with randomized phase, speed, amplitude and x position.
    'transparent' changes dynamic sensing only, preserving collision geometry.
    'unhelpful' suppresses early sight until beyond the shelf, so lateral peeking
    cannot reveal the obstacle before the crossing. No online hidden-state input.
    """
    obs_dim = 26
    action_dim = 2

    def __init__(self, n=128, device='cpu', seed=0, sensing='opaque', info_coef=0.):
        self.n, self.device, self.sensing, self.info_coef = n, device, sensing, info_coef
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.low = torch.tensor(SHELF[:2], device=device)
        self.high = torch.tensor(SHELF[2:], device=device)
        self.goal = torch.tensor(GOAL, device=device)
        self.angles = torch.linspace(-math.pi / 2, math.pi / 2, 13, device=device)
        self.dirs = torch.stack((self.angles.cos(), self.angles.sin()), -1)
        self.pos = torch.zeros(n, 2, device=device)
        self.vel = torch.zeros_like(self.pos)
        self.step_count = torch.zeros(n, dtype=torch.long, device=device)
        self.phase = torch.zeros(n, device=device)
        self.omega = torch.zeros(n, device=device)
        self.amplitude = torch.zeros(n, device=device)
        self.cross_x = torch.zeros(n, device=device)
        self.obstacle = torch.zeros_like(self.pos)
        self.obstacle_vel = torch.zeros_like(self.pos)
        self.last_visible = torch.zeros(n, dtype=torch.bool, device=device)
        self.ever_visible = self.last_visible.clone()
        self.was_lost = self.last_visible.clone()
        self.last_seen_step = torch.zeros(n, dtype=torch.long, device=device)
        self.reacquisitions = torch.zeros(n, device=device)
        self.first_sight = torch.full((n,), MAX_STEPS, device=device, dtype=torch.long)
        self.path_length = torch.zeros(n, device=device)
        self.lateral_travel = torch.zeros(n, device=device)
        self.peek_steps = torch.zeros(n, device=device)
        self.returns = torch.zeros(n, device=device)
        self.reset()

    def rand(self, k):
        return torch.rand(k, generator=self.gen, device=self.device)

    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        k = int(mask.sum())
        if not k:
            return self.observe()
        self.pos[mask] = torch.tensor(START, device=self.device)
        self.vel[mask] = 0
        self.step_count[mask] = 0
        self.phase[mask] = self.rand(k) * 2 * math.pi
        self.omega[mask] = (0.65 + self.rand(k) * .7) * torch.where(self.rand(k) > .5, 1., -1.)
        self.amplitude[mask] = 1.4 + self.rand(k) * .6
        self.cross_x[mask] = .85 + self.rand(k) * .5
        for v in [self.last_visible, self.ever_visible, self.was_lost,
                  self.reacquisitions, self.path_length, self.lateral_travel,
                  self.peek_steps, self.returns, self.last_seen_step]:
            v[mask] = 0
        self.first_sight[mask] = MAX_STEPS
        self.update_obstacle()
        visible = self.visibility()
        self.last_visible[mask] = visible[mask]
        self.ever_visible[mask] = visible[mask]
        self.first_sight[mask & visible] = 0
        return self.observe()

    def update_obstacle(self):
        theta = self.phase + self.omega * self.step_count * DT
        self.obstacle[:, 0] = self.cross_x
        self.obstacle[:, 1] = .55 + self.amplitude * torch.sin(theta)
        self.obstacle_vel[:, 0] = 0
        self.obstacle_vel[:, 1] = self.amplitude * self.omega * torch.cos(theta)

    def visibility(self):
        rel = self.obstacle - self.pos
        dist = rel.norm(dim=-1)
        # +/- 80 degrees horizontal FOV; center-point visibility sensor.
        in_fov = rel[:, 0] / dist.clamp_min(1e-6) >= math.cos(math.radians(80))
        blocked, _ = segment_box(self.pos, self.obstacle, self.low, self.high)
        if self.sensing == 'transparent':
            blocked = torch.zeros_like(blocked)
        elif self.sensing == 'unhelpful':
            blocked = blocked | (self.pos[:, 0] < .55)
        return (dist < 5) & in_fov & ~blocked

    def lidar(self):
        starts = self.pos[:, None, :].expand(-1, 13, -1)
        ends = starts + self.dirs[None] * 5
        hit, fraction = segment_box(starts, ends, self.low, self.high)
        # Static geometry only. Dynamic target has its own visible measurement.
        return torch.where(hit, fraction, torch.ones_like(fraction)).clamp(0, 1)

    def observe(self):
        visible = self.visibility()
        # Mask every hidden field, not only location. No hidden sort or IDs.
        rel = torch.where(visible[:, None], (self.obstacle - self.pos) / 5, 0.)
        vel = torch.where(visible[:, None], self.obstacle_vel / 3, 0.)
        obs = torch.cat((self.pos / 5, (self.goal - self.pos) / 5,
                         self.vel / 1.2, self.lidar(), visible[:, None].float(),
                         rel, vel, (self.goal - self.pos).norm(dim=-1, keepdim=True) / 6,
                         (self.step_count.float() / MAX_STEPS)[:, None]), -1)
        assert obs.shape == (self.n, self.obs_dim), obs.shape
        return obs

    def step(self, action):
        action = action.clamp(-1, 1)
        before = self.pos.clone()
        obs_before = self.obstacle.clone()
        old_dist = (self.goal - before).norm(dim=-1)
        # Simple velocity lag; not a multirotor dynamics model.
        self.vel = .5 * self.vel + .5 * action * 1.2
        self.pos = self.pos + self.vel * DT
        self.step_count += 1
        self.update_obstacle()
        # Swept geometry to avoid tunnelling and account for both moving bodies.
        static_hit, _ = segment_box(before, self.pos, self.low - RADIUS, self.high + RADIUS)
        r0, r1 = before - obs_before, self.pos - self.obstacle
        dr = r1 - r0
        t = (-(r0 * dr).sum(-1) / dr.square().sum(-1).clamp_min(1e-8)).clamp(0, 1)
        moving_hit = (r0 + t[:, None] * dr).norm(dim=-1) < RADIUS + .22
        bounds = (self.pos[:, 0] < -3) | (self.pos[:, 0] > 3.4) | (self.pos[:, 1].abs() > 2.9)
        collision = static_hit | moving_hit | bounds
        dist = (self.goal - self.pos).norm(dim=-1)
        success = (dist < .25) & ~collision
        timeout = (self.step_count >= MAX_STEPS) & ~collision & ~success
        done = collision | success | timeout
        visible = self.visibility()
        newly_visible = visible & ~self.last_visible
        self.was_lost |= self.last_visible & ~visible
        reacq = newly_visible & self.ever_visible & self.was_lost
        # Bounded age-based proxy, not calibrated entropy / mutual information.
        age = (self.step_count - self.last_seen_step).float() * DT
        gain = newly_visible.float() * age.clamp(max=2) / 2
        gain *= (self.pos[:, 0] < .55).float()
        reward = 2. * (old_dist - dist) - .025 - .002 * action.square().sum(-1)
        reward += 12 * success.float() - 12 * collision.float() - 2 * timeout.float()
        reward += self.info_coef * gain
        self.reacquisitions += reacq.float()
        self.first_sight = torch.where(visible, torch.minimum(self.first_sight, self.step_count), self.first_sight)
        self.last_seen_step = torch.where(visible, self.step_count, self.last_seen_step)
        self.ever_visible |= visible
        self.last_visible = visible
        self.path_length += (self.pos - before).norm(dim=-1)
        self.lateral_travel += (self.pos[:, 1] - before[:, 1]).abs()
        self.peek_steps += ((self.pos[:, 0] < .55) & (self.pos[:, 1] < -.45)).float()
        self.returns += reward
        info = dict(success=success, collision=collision, timeout=timeout,
                    moving_collision=moving_hit, static_collision=static_hit,
                    first_sight_s=self.first_sight.float()*DT,
                    reacquisitions=self.reacquisitions.clone(),
                    path_length=self.path_length.clone(), lateral_travel=self.lateral_travel.clone(),
                    peek_steps=self.peek_steps.clone(), episode_return=self.returns.clone(),
                    duration_s=self.step_count.float()*DT, visible=visible, gain=gain)
        return self.observe(), reward, done, info
