"""[div variant: random start/goal, random initial heading, per-episode A* routes, heading-alignment reward HEAD_W]
Mixed-scene training of yujuan's method (her train_s1.py unmodified on disk) for ONE policy that has to work in S0-S3.
Always the warehouse (shelves) scene, altitude held at HOLD_Z (1.2 m). Per episode (research-side, in-memory patches):
  mode A (40%, S0/S1-like): one UAV (base 1 -> station 1), the 5 scripted cubes move, the 3 peer boxes are parked far away;
  mode B (60%, S2/S3-like): learner k in {0..3} (base k -> station k -> back to base k), 3 scripted peer UAVs replay the other
  UAVs' routes (staggered start, random speed/dwell), cubes parked. 40% of mode-B episodes start on the return leg.
Goal given to the policy = the shared A* waypoint of the current leg (same rule as WaypointFollower: next waypoint once within
0.4 m), arrival = the final point of the leg. Mode B: reaching the station switches to the return route (half success reward),
success = back at base. Time limit 45 s. Unchanged: obs (133), reward terms, PPO, yaw-rate head spec, decisions every 6 ticks.
S0 and S2 (no shelves) are evaluated zero-shot (shelf-trained policy in an open scene).
Usage: RQ1_FLAT=<dir> NAVRL_SHARED_ROOT=<shared checkout> HOLD_Z=1.2 python run_rq1_train_mix.py train ...
"""
import inspect
import os
import sys
import types
from pathlib import Path

RQ1 = Path(os.environ['RQ1_FLAT'])
sys.path.insert(0, str(RQ1))
import train_s1  # noqa: E402

src = inspect.getsource(train_s1.compose)
src = src.replace("'scenario=warehouse_single'", "'scenario=warehouse_single', 'scenario.num_scripted_obstacles=5'")
exec(src, train_s1.__dict__)

code = (RQ1 / 's1_env.py').read_text()


def sub(old, new, count=1):
    global code
    assert code.count(old) == count, (old, code.count(old))
    code = code.replace(old, new)


sub("self.t_max = float(scenario.max_episode_time_s)", "self.t_max = 45.0")
sub("self.goal = torch.tensor(scenario.stations[0], device=dev, dtype=torch.float32)",
    """import placements, random as _random
        from planner import GlobalPlanner
        self._rnd = _random.Random(12345)
        bases = torch.tensor(placements.BASE_POSITIONS, dtype=torch.float32)
        stations = torch.tensor(placements.STATION_CONFIGS[4], dtype=torch.float32)
        self.bases_all, self.stations_all = bases.to(dev), stations.to(dev)
        self.planner = GlobalPlanner(scenario.nominal_map)
        self.WM = 14
        self.wpe = torch.zeros(N, 2, self.WM, 3, device=dev)        # per-env waypoints of leg 0 (out) and leg 1 (return)
        self.wlen_e = torch.ones(N, 2, dtype=torch.long, device=dev)
        self.start_pt = torch.zeros(N, 3, device=dev)
        self.goal = self.stations_all[0].expand(N, 3).clone()
        self.final = self.goal.clone()
        self.leg = torch.zeros(N, dtype=torch.long, device=dev)
        self.wp_idx = torch.zeros(N, dtype=torch.long, device=dev)
        self.peer_mode = torch.zeros(N, dtype=torch.bool, device=dev)
        self._sw = torch.zeros(N, dtype=torch.bool, device=dev)
        self.ep_uav = torch.zeros(N, dtype=torch.long, device=dev)
        self.pk_from, self.pk_to = torch.zeros(N, 3, 3, device=dev), torch.zeros(N, 3, 3, device=dev)
        self.pk_delay, self.pk_speed, self.pk_dwell = (torch.zeros(N, 3, device=dev), torch.ones(N, 3, device=dev),
                                                       torch.zeros(N, 3, device=dev))
        self._others = torch.tensor([[j for j in range(4) if j != k] for k in range(4)], device=dev)""")

sub("""    def _move_boxes(self):
        elapsed = (self.tick.float() * self.dt)[:, None]
        self.box_pos, self.box_vel = motion_state_batched(self.box_center, self.box_amp, self.box_phase, self.box_freq, elapsed)
""", """    def _draw_peers(self, ids):
        n, dev = len(ids), self.device
        mode = torch.rand(n, device=dev) < 0.6
        self.peer_mode[ids] = mode
        uav = torch.where(mode, torch.randint(0, 4, (n,), device=dev), torch.zeros(n, dtype=torch.long, device=dev))
        self.ep_uav[ids] = uav
        idx = self._others[uav]
        self.pk_from[ids], self.pk_to[ids] = self.bases_all[idx], self.stations_all[idx]
        self.pk_delay[ids] = torch.rand(n, 3, device=dev) * 3.0 * (torch.rand(n, 3, device=dev) < 0.6)
        self.pk_speed[ids] = 0.5 + 0.75 * torch.rand(n, 3, device=dev)
        self.pk_dwell[ids] = torch.rand(n, 3, device=dev) * 3.0

    def _move_boxes(self):
        elapsed = (self.tick.float() * self.dt)[:, None]
        cpos, cvel = motion_state_batched(self.box_center, self.box_amp, self.box_phase, self.box_freq, elapsed)
        t = elapsed
        fr, to = self.pk_from, self.pk_to
        L = (to - fr).norm(dim=-1).clamp_min(1e-6)
        tl = L / self.pk_speed
        s = t - self.pk_delay
        out = (s >= 0) & (s < tl)
        b0 = tl + self.pk_dwell
        back = (s >= b0) & (s < b0 + tl)
        at_to = (s >= tl) & (s < b0)
        frac = torch.where(out, s / tl, torch.where(back, 1 - (s - b0) / tl, at_to.float()))
        ppos = fr + frac[..., None] * (to - fr)
        dirv = (to - fr) / L[..., None] * self.pk_speed[..., None]
        pvel = torch.where(out[..., None], dirv, torch.where(back[..., None], -dirv, torch.zeros_like(dirv)))
        park = torch.tensor([40., 40., 1.2], device=self.device)
        pm = self.peer_mode[:, None, None]
        pos, vel = cpos.clone(), cvel.clone()
        pos[:, :5] = torch.where(pm, park, cpos[:, :5]); vel[:, :5] = torch.where(pm, torch.zeros_like(cvel[:, :5]), cvel[:, :5])
        pos[:, 5:] = torch.where(pm, ppos, park); vel[:, 5:] = torch.where(pm, pvel, torch.zeros_like(pvel))
        self.box_pos, self.box_vel = pos, vel

    def _free_point(self, rnd):
        while True:
            p = (rnd.uniform(-6.8, 6.8), rnd.uniform(-4.8, 4.8))
            if self.planner.allows(p):
                return p

    def _plan(self, a, b):
        wp = self.planner.plan(tuple(a), tuple(b))[:self.WM]
        return torch.tensor(wp, dtype=torch.float32)

    def _draw_start(self, ids):
        out = torch.zeros(len(ids), 3, device=self.device)
        rnd = self._rnd
        for j, i in enumerate(ids.tolist()):
            k, two = int(self.ep_uav[i]), bool(self.peer_mode[i])
            if rnd.random() < 0.6:        # random start / goal anywhere in the free arena
                for _ in range(50):
                    a, b = self._free_point(rnd), self._free_point(rnd)
                    if math.dist(a, b) >= 4.0:
                        break
                A, B = torch.tensor([a[0], a[1], 1.2]), torch.tensor([b[0], b[1], 1.2])
            else:                         # canonical base k -> station k
                A, B = self.bases_all[k].cpu(), self.stations_all[k].cpu()
            legs = [self._plan(A[:2].tolist(), B[:2].tolist()), self._plan(B[:2].tolist(), A[:2].tolist())]
            polys = [torch.cat([A[None], legs[0]]), torch.cat([B[None], legs[1]])]
            for L in range(2):
                n_w = len(legs[L])
                self.wpe[i, L, :n_w] = legs[L].to(self.device)
                self.wpe[i, L, n_w:] = legs[L][-1].to(self.device)
                self.wlen_e[i, L] = n_w
            leg = 1 if (two and rnd.random() < 0.4) else 0
            poly = polys[leg]
            cum = torch.cat([torch.zeros(1), (poly[1:] - poly[:-1]).norm(dim=-1).cumsum(0)])
            r = rnd.random()
            f = 0. if r < 0.3 else 0.8 * (r - 0.3) / 0.7
            sdist = f * float(cum[-1])
            seg = min(int((cum[1:] <= sdist).sum()), len(poly) - 2)
            w = (sdist - float(cum[seg])) / max(float(cum[seg + 1] - cum[seg]), 1e-6)
            p = (poly[seg] + w * (poly[seg + 1] - poly[seg])).to(self.device)
            if f > 0 and self.planner.allows((p[0].item(), p[1].item() + 0.1)):
                p[1] += 0.2 * (rnd.random() - .5)
            if (p - self.box_pos[i]).norm(dim=-1).amin() < 0.8:
                seg, p = 0, poly[0].to(self.device).clone()
            self.leg[i], self.wp_idx[i] = leg, seg
            self.final[i] = self.wpe[i, leg, int(self.wlen_e[i, leg]) - 1]
            self.goal[i] = self.wpe[i, leg, seg]
            out[j] = p
        return out

    def _advance(self, pos):
        ar = torch.arange(self.num_envs, device=self.device)
        for _ in range(self.WM):
            cur = self.wpe[ar, self.leg, self.wp_idx]
            adv = (self.wp_idx < self.wlen_e[ar, self.leg] - 1) & ((pos[:, :2] - cur[:, :2]).norm(dim=-1) < 0.4)
            if not adv.any():
                break
            self.wp_idx = self.wp_idx + adv.long()
            nxt = self.wpe[ar, self.leg, self.wp_idx]
            self.goal = torch.where(adv[:, None], nxt, self.goal)
            self.prev_dist = torch.where(adv, (nxt - pos).norm(dim=-1), self.prev_dist)
""")
sub("        n = len(ids)\n        self.tick[ids] = 0", "        n = len(ids)\n        self._draw_peers(ids)\n        self.tick[ids] = 0")
sub("pos = self.start.expand(n, 1, 3).clone()\n        if self.random_start:",
    "self._move_boxes()\n        pos = self._draw_start(ids)[:, None]\n        if False:")
sub("self.prev_dist[ids] = (self.goal - pos[:, 0]).norm(dim=-1)", "self.prev_dist[ids] = (self.goal[ids] - pos[:, 0]).norm(dim=-1)")
sub("""    def arrival(self, prev, pos):
        return segment_enters_sphere(prev, pos, self.goal, self.radius)""",
    """    def arrival(self, prev, pos):
        hit = segment_enters_sphere(prev, pos, self.final, self.radius)
        sw = hit & self.peer_mode & (self.leg == 0)
        if sw.any():
            ar = torch.arange(self.num_envs, device=self.device)
            self.leg = torch.where(sw, torch.ones_like(self.leg), self.leg)
            self.wp_idx = torch.where(sw, torch.zeros_like(self.wp_idx), self.wp_idx)
            self.final = torch.where(sw[:, None], self.wpe[ar, self.leg, self.wlen_e[ar, self.leg] - 1], self.final)
            self.goal = torch.where(sw[:, None], self.wpe[ar, self.leg, 0], self.goal)
            self.prev_dist = torch.where(sw, (self.goal - pos).norm(dim=-1), self.prev_dist)
            self._sw |= sw
        return hit & ~sw""")
sub("        dist = (self.goal - end_pos).norm(dim=-1)\n", "        self._advance(end_pos)\n        dist = (self.goal - end_pos).norm(dim=-1)\n")
sub("        reward = reward - rc.r_timeout * timeout.float()\n",
    "        reward = reward - rc.r_timeout * timeout.float() + 0.5 * rc.r_success * self._sw.float()\n        self._sw[:] = False\n")
sub("""        quat = torch.zeros(n, 1, 4, device=self.device)
        quat[..., 0] = 1.""", """        quat = torch.zeros(n, 1, 4, device=self.device)
        yaw0 = torch.where(torch.rand(n, device=self.device) < 0.5, (torch.rand(n, device=self.device) * 2 - 1) * math.pi,
                           torch.zeros(n, device=self.device))
        quat[..., 0], quat[..., 3] = (yaw0 / 2).cos()[:, None], (yaw0 / 2).sin()[:, None]
        self.target_yaw[ids] = yaw0""")
# heading-alignment reward
sub("        reward = reward - rc.smooth_w * ((a - self.prev_act) ** 2).sum(-1)\n",
    """        reward = reward - rc.smooth_w * ((a - self.prev_act) ** 2).sum(-1)
        hv = self.state[:, 0, 7:9]
        hs = hv.norm(dim=-1)
        hy = yaw_of(self.state[:, 0, 3:7])
        hcos = (hv[:, 0] * hy.cos() + hv[:, 1] * hy.sin()) / hs.clamp_min(1e-6)
        reward = reward - float(os.environ.get('HEAD_W', '0.03')) * (1 - hcos) * (hs / self.vmax).clamp(max=1.0)
""")
if os.environ.get('BODY') == '1':   # policy works in the drone's own (heading) frame: obs rotated world->body, action body->world
    sub("""        cmd = torch.cat([a[:, :2] * self.vmax, a[:, 2:3] * self.vzmax], -1)""",
        """        _y = yaw_of(self.state[:, 0, 3:7])
        _c, _s = _y.cos(), _y.sin()
        cmd = torch.cat([(_c * a[:, 0] - _s * a[:, 1])[:, None] * self.vmax, (_s * a[:, 0] + _c * a[:, 1])[:, None] * self.vmax,
                         a[:, 2:3] * self.vzmax], -1)""")
    sub("""        return pack_observation(self.last_packet, self.goal, self.vmax, self.vzmax, no_look=self.no_look)""",
        """        pk = dict(self.last_packet)
        ego = pk['ego'].clone()
        yw = yaw_of(ego[:, 3:7])
        c, sn = yw.cos(), yw.sin()
        rot = lambda v, c_, s_: torch.stack([c_ * v[..., 0] + s_ * v[..., 1], -s_ * v[..., 0] + c_ * v[..., 1], v[..., 2]], -1)
        ego[:, 7:10] = rot(ego[:, 7:10], c, sn)
        pos = ego[:, :3]
        goal_b = pos + rot(self.goal - pos, c, sn)
        ego[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=ego.device)     # absolute heading not observed
        dyn = pk['dynamic'].clone()
        dyn[..., 0:3] = rot(dyn[..., 0:3], c[:, None], sn[:, None])
        dyn[..., 3:6] = rot(dyn[..., 3:6], c[:, None], sn[:, None])
        pk['ego'], pk['dynamic'] = ego, dyn
        return pack_observation(pk, goal_b, self.vmax, self.vzmax, no_look=self.no_look)""")
old = "motors = self.lee(ego, target_vel=cmd[:, None], target_yaw=yaw_target)"
sub(old, """cv = cmd.clone()
            if os.environ.get('HOLD_Z'):
                cv[:, 2] = (1.5 * (float(os.environ['HOLD_Z']) - ego[:, 0, 2])).clamp(-self.vzmax, self.vzmax)
            motors = self.lee(ego, target_vel=cv[:, None], target_yaw=yaw_target)""")
code = "import os\n" + code + """
_Draw = _ScenarioDraw
class _ScenarioDraw(_Draw):      # the shared scenario draw is for 5 scripted cubes; padded with zeros for the 3 peer boxes
    def __init__(self, cfg, device, count):
        super().__init__(cfg, device, 5)

    def draw(self, seed):
        ph, fq = super().draw(seed)
        z = torch.zeros(3, device=ph.device)
        return torch.cat([ph, z]), torch.cat([fq, z])


_bg = box_geometry
def box_geometry(config):
    c, a, d = _bg(config)
    return c + [[0., 0., 1.2]] * 3, a + [[0., 0., 0.]] * 3, d + [[0.4, 0.4, 0.15]] * 3
"""


def install_env():   # after SimulationApp is up (s1_env imports omni modules)
    if 's1_env' in sys.modules:
        return
    mod = types.ModuleType('s1_env')
    mod.__file__ = str(RQ1 / 's1_env.py')
    sys.modules['s1_env'] = mod
    exec(compile(code, str(RQ1 / 's1_env.py'), 'exec'), mod.__dict__)


_build_env = train_s1.build_env


def build_env(*a, **k):
    install_env()
    return _build_env(*a, **k)


train_s1.build_env = build_env

sys.argv[0] = str(RQ1 / 'train_s1.py')
train_s1.main()
