"""Mixed-scene training of yujuan's method (her train_s1.py unmodified on disk) for ONE policy that has to work in S0-S3.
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
        planner = GlobalPlanner(scenario.nominal_map)
        self.polys, self.wps = [], []
        for k in range(4):
            for a, b in ((bases[k], stations[k]), (stations[k], bases[k])):
                wp = [tuple(p) for p in planner.plan(tuple(a.tolist()), tuple(b.tolist()))]
                self.wps.append(torch.tensor(wp, dtype=torch.float32))
                self.polys.append(torch.cat([a[None], self.wps[-1]]))
        self.wmax = max(len(w) for w in self.wps)
        self.wp = torch.stack([torch.cat([w, w[-1:].expand(self.wmax - len(w), 3)]) for w in self.wps]).to(dev)
        self.wlen = torch.tensor([len(w) for w in self.wps], device=dev)
        self.poly_cum = [torch.cat([torch.zeros(1), (p[1:] - p[:-1]).norm(dim=-1).cumsum(0)]) for p in self.polys]
        self.goal = self.stations_all[0].expand(N, 3).clone()
        self.final = self.goal.clone()
        self.route = torch.zeros(N, dtype=torch.long, device=dev)
        self.wp_idx = torch.zeros(N, dtype=torch.long, device=dev)
        self.phase = torch.zeros(N, dtype=torch.long, device=dev)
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

    def _draw_start(self, ids):
        out = torch.zeros(len(ids), 3, device=self.device)
        rnd = self._rnd
        for j, i in enumerate(ids.tolist()):
            k, two = int(self.ep_uav[i]), bool(self.peer_mode[i])
            rt = 2 * k + (1 if (two and rnd.random() < 0.4) else 0)
            r = rnd.random()
            f = 0. if r < 0.3 else 0.8 * (r - 0.3) / 0.7
            poly, cum = self.polys[rt], self.poly_cum[rt]
            sdist = f * float(cum[-1])
            seg = min(int((cum[1:] <= sdist).sum()), len(poly) - 2)
            a, b = poly[seg], poly[seg + 1]
            w = (sdist - float(cum[seg])) / max(float(cum[seg + 1] - cum[seg]), 1e-6)
            p = (a + w * (b - a)).to(self.device)
            if f > 0:
                p[1] += 0.2 * (rnd.random() - .5)
            if (p - self.box_pos[i]).norm(dim=-1).amin() < 0.8:
                seg, p = 0, poly[0].to(self.device).clone()
            self.route[i], self.phase[i], self.wp_idx[i] = rt, rt % 2, seg
            self.final[i] = self.wp[rt, int(self.wlen[rt]) - 1]
            self.goal[i] = self.wp[rt, seg]
            out[j] = p
        return out

    def _advance(self, pos):
        for _ in range(self.wmax):
            cur = self.wp[self.route, self.wp_idx]
            adv = (self.wp_idx < self.wlen[self.route] - 1) & ((pos[:, :2] - cur[:, :2]).norm(dim=-1) < 0.4)
            if not adv.any():
                break
            self.wp_idx = self.wp_idx + adv.long()
            nxt = self.wp[self.route, self.wp_idx]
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
        sw = hit & self.peer_mode & (self.phase == 0)
        if sw.any():
            self.phase = torch.where(sw, torch.ones_like(self.phase), self.phase)
            self.route = torch.where(sw, self.route + 1, self.route)
            self.wp_idx = torch.where(sw, torch.zeros_like(self.wp_idx), self.wp_idx)
            self.final = torch.where(sw[:, None], self.wp[self.route, self.wlen[self.route] - 1], self.final)
            self.goal = torch.where(sw[:, None], self.wp[self.route, 0], self.goal)
            self.prev_dist = torch.where(sw, (self.goal - pos).norm(dim=-1), self.prev_dist)
            self._sw |= sw
        return hit & ~sw""")
sub("        dist = (self.goal - end_pos).norm(dim=-1)\n", "        self._advance(end_pos)\n        dist = (self.goal - end_pos).norm(dim=-1)\n")
sub("        reward = reward - rc.r_timeout * timeout.float()\n",
    "        reward = reward - rc.r_timeout * timeout.float() + 0.5 * rc.r_success * self._sw.float()\n        self._sw[:] = False\n")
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
