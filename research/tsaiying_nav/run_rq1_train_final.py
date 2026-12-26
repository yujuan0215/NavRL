"""Final S0-S3 training on yujuan's 7.24 trainer (her files unmodified on disk; all changes are in-memory patches here).
Run with: train --action planar_yaw_g4 --obsheight h044 --train rstp --ppo lock2400 --policy sym_y --layout jitter --speed k100

Always the heading (body) frame: ego velocity, goal and slot vectors are rotated into it, the action is rotated back.
Every episode (one drone per env, altitude locked at 1.2 m by planar_yaw_g4):
  scene     50% warehouse, 50% open (flown 60 m away in x, where the terrain has no shelves; all state is kept in local coordinates)
  60% cube  the 5 scripted cubes (middle cube y: 50% benchmark value, 50% uniform +-0.3; absent in half of these
            episodes). 50% base 1 -> station 1, 50% random
            free start and goal. Time limit 25.8 s (the evaluation limit).
  40% peer  3 scripted peer UAVs fly A* routes between random sites (out, dwell, back, repeat); with p = 0.6 a peer is chosen so that
            it meets the learner's route in space and time. Learner flies a benchmark-like mission (from 2026-12-26; seed 0 was
            trained with the two-goal version of commit 2190f98): own base (50%) or random start -> 1-3 random stations of all
            12 -> base. At every place it must stay within 0.4 m without interruption for the service time (15% 0 s, 25%
            0.3-3 s, 60% 3 / 5 / 7 s; base 0-4 s), like Mission.step. 40% get another station in flight. Limit 90 s.
Start: random point on the first leg (30% at its beginning), heading 50% uniform, else 0. Goal = the current A* waypoint, as WaypointFollower.
Heading reward -HEAD_W (1 - cos(velocity, heading)) min(|v| / vmax, 1), default 0.03. Every completed station pays half r_success, the end of the mission r_success.
mode_log.jsonl (next to env_log.jsonl): outcomes per cube/peer x warehouse/open for every iteration; 'places' = share of places completed.
"""
import inspect
import json
import os
import sys
import types
from pathlib import Path

RQ1 = Path(os.environ['RQ1_FLAT'])
sys.path.insert(0, str(RQ1))
import train_s1  # noqa: E402

src = inspect.getsource(train_s1.compose)
assert src.count("'scenario=warehouse_single'") == 1
exec(src.replace("'scenario=warehouse_single'", "'scenario=warehouse_single', 'scenario.num_scripted_obstacles=5'"), train_s1.__dict__)
code = (RQ1 / 's1_env.py').read_text()


def sub(old, new, count=1):
    global code
    assert code.count(old) == count, (old, code.count(old))
    code = code.replace(old, new)


# ---- state of the episode generator
sub("        self.goal = torch.tensor(scenario.stations[0], device=dev, dtype=torch.float32)\n", """        self._init_missions(scenario)
""")
sub("        self.t_max = float(scenario.max_episode_time_s)\n", """        self.t_max = PEER_LIMIT_S
        self.t_lim = torch.full((N,), CUBE_LIMIT_S, device=dev)
""")
sub("(self.tick.float() * self.dt >= self.t_max - 1e-12)", "(self.tick.float() * self.dt >= self.t_lim - 1e-6)")
sub("remaining = (self.max_decisions - self.dec).clamp(min=0).float()",
    "remaining = (self.t_lim / self.dt / DECISION_TICKS - self.dec).clamp(min=0).float()")
sub("""    def _move_boxes(self):
        elapsed = (self.tick.float() * self.dt)[:, None]
        center = self.box_center if self.box_center_env is None else self.box_center_env     # canon: original path
        self.box_pos, self.box_vel = motion_state_batched(center, self.box_amp, self.box_phase, self.box_freq, elapsed)
""", '''    def _init_missions(self, scenario):
        import random
        import placements
        from planner import GlobalPlanner, NominalMap
        N, dev = self.num_envs, self.device
        self._rnd = random.Random(1000003 * (int(self.cfg.get('div_seed', 0)) + 1))
        self._gen = torch.Generator().manual_seed(7919 * (int(self.cfg.get('div_seed', 0)) + 1))
        self.sites = [tuple(p) for p in (*placements.BASE_POSITIONS, *placements.STATION_POSITIONS)]   # 4 bases, 12 stations
        self.planners = (GlobalPlanner(scenario.nominal_map), GlobalPlanner(NominalMap((), scenario.nominal_map.bounds)))
        # peer route library per scene: polylines between all site pairs (WM points, padded with the last one)
        self.WM, self.LM = 14, 4                                    # waypoints per leg, legs per mission
        pairs = [(i, j) for i in range(16) for j in range(16) if i != j]
        self.lib_from = torch.tensor([p[0] for p in pairs])
        self.lib_to = torch.tensor([p[1] for p in pairs])
        self.site_xy = torch.tensor(self.sites)[:, :2]
        self.lib = torch.stack([torch.stack([self._pad([self.sites[i], *pl.plan(self.sites[i], self.sites[j])], self.WM)
                                             for i, j in pairs]) for pl in self.planners])            # (2, R, WM, 3)
        self.lib_cum = self._cum(self.lib)                                                              # (2, R, WM)
        t = torch.linspace(0, 1, 60)
        pts = self._along(self.lib, self.lib_cum, self.lib_cum[..., -1:] * t)[0][..., :2]                # (2, R, 60, 2)
        self.lib_near = (pts[:, :, None] - self.site_xy[None, None, :, None]).norm(dim=-1).amin(-1)      # route to site (2, R, 16)
        z = lambda *s, **k: torch.zeros(*s, device=dev, **k)
        self.wpe, self.wlen_e = z(N, self.LM, self.WM, 3), torch.ones(N, self.LM, dtype=torch.long, device=dev)
        self.dwell_req, self.dwell_t = z(N, self.LM), z(N)
        self.leg_site = torch.zeros(N, self.LM, dtype=torch.long)
        self.goal, self.final, self.start_pt = z(N, 3), z(N, 3), z(N, 3)
        self.leg, self.wp_idx, self.n_legs = z(N, dtype=torch.long), z(N, dtype=torch.long), torch.ones(N, dtype=torch.long, device=dev)
        self.peer_mode, self.open_mode, self._sw = (z(N, dtype=torch.bool) for _ in range(3))
        self.t_change = torch.full((N,), torch.inf, device=dev)
        self.n_changes = 0
        self.off = z(N, 3)
        self.pk_path, self.pk_cum = z(N, 3, self.WM, 3), z(N, 3, self.WM)
        self.pk_delay, self.pk_speed, self.pk_dwell = z(N, 3), torch.ones(N, 3, device=dev), z(N, 3)
        self.pk_on = z(N, 3, dtype=torch.bool)
        self.no_mid = z(N, dtype=torch.bool)

    @staticmethod
    def _pad(points, n):
        assert len(points) <= n, len(points)
        return torch.tensor([*points, *[points[-1]] * (n - len(points))], dtype=torch.float32)

    @staticmethod
    def _cum(poly):
        d = (poly[..., 1:, :] - poly[..., :-1, :]).norm(dim=-1).cumsum(-1)
        return torch.cat([torch.zeros_like(d[..., :1]), d], -1)

    @staticmethod
    def _along(poly, cum, s):
        """poly (..., W, 3), cum (..., W), s (..., T) -> points and unit tangents (..., T, 3)"""
        W = cum.shape[-1]
        s = torch.minimum(s.clamp_min(0), cum[..., -1:])
        k = ((cum[..., None, :] < s[..., None] - 1e-6).sum(-1) - 1).clamp(0, W - 2)
        g = lambda i: poly.gather(-2, i[..., None].expand(*i.shape, 3))
        a, b = g(k), g(k + 1)
        ca = cum.gather(-1, k)
        L = (b - a).norm(dim=-1).clamp_min(1e-6)
        u = (b - a) / L[..., None]
        return a + u * (s - ca)[..., None], u

    @staticmethod
    def _shuttle(t, delay, speed, dwell, total):
        """arclength and direction of: wait, fly out, dwell, fly back, dwell, repeat"""
        tl = total / speed
        s = t - delay
        ph = torch.remainder(s.clamp_min(0), 2 * (tl + dwell))
        out, back = ph < tl, (ph >= tl + dwell) & (ph < 2 * tl + dwell)
        at = torch.where(out, ph * speed, torch.where(back, total - (ph - tl - dwell) * speed,
                                                      torch.where(ph < tl + dwell, total, torch.zeros_like(ph))))
        return at, (out.float() - back.float()) * (s >= 0).float()

    def _free_point(self, pl):
        while True:
            p = (self._rnd.uniform(-6.8, 6.8), self._rnd.uniform(-4.8, 4.8), 1.2)
            if pl.allows(p):
                return p

    def _site(self, avoid, stations_only=False):
        while True:
            p = self.sites[self._rnd.randrange(4 if stations_only else 0, 16)]
            if math.dist(p, avoid) >= 1.5:
                return p

    def _draw_missions(self, ids):
        rnd, n = self._rnd, len(ids)
        starts, polys, s0 = [], [], []
        for i in ids.tolist():
            peer, opn = rnd.random() < 0.4, rnd.random() < 0.5
            pl = self.planners[int(opn)]
            self.peer_mode[i], self.open_mode[i] = peer, opn
            self.off[i, 0] = OPEN_OFFSET_X if opn else 0.
            self.t_lim[i] = PEER_LIMIT_S if peer else CUBE_LIMIT_S
            self.t_change[i] = torch.inf
            self.no_mid[i] = not peer and rnd.random() < 0.5
            if not peer:
                if rnd.random() < 0.5:
                    pts = [self.sites[0], self.sites[4]]
                else:
                    a = b = self._free_point(pl)
                    while (math.dist(a, b) < 4.0                           # also: no cube at the start point
                           or float((torch.tensor(a, device=self.device) - self.box_pos[i, :5]).norm(dim=-1).amin()) < 1.0):
                        a, b = self._free_point(pl), self._free_point(pl)
                    pts = [a, b]
                if self.box_center_env is not None and rnd.random() < 0.5:
                    self.box_center_env[i, self.mid_box, 1] = self.box_center[self.mid_box, 1]
            else:
                k = rnd.randrange(4)
                own = rnd.random() < 0.5
                a = self.sites[k] if own else self._free_point(pl)
                near = [j for j in range(4, 16) if math.dist(self.sites[j], a) >= 1.0]
                order = [*rnd.sample(near, rnd.randint(1, 3)), k]
                pts = [a, *(self.sites[j] for j in order)]
                self.leg_site[i] = torch.tensor([*order, *[k] * (self.LM - len(order))])
                if rnd.random() < 0.4:
                    self.t_change[i] = rnd.uniform(1.5, 25.0)
            self.dwell_req[i], self.dwell_t[i] = 0., 0.
            if peer:
                for L in range(len(pts) - 2):
                    r = rnd.random()
                    self.dwell_req[i, L] = 0. if r < .15 else rnd.uniform(.3, 3.) if r < .4 else rnd.choice((3., 5., 7.))
                self.dwell_req[i, len(pts) - 2] = rnd.uniform(0., 4.)
            self.n_legs[i], self.leg[i] = len(pts) - 1, 0
            for L in range(len(pts) - 1):
                self._set_leg(i, L, pl.plan(pts[L], pts[L + 1]))
            wp = [pts[0], *pl.plan(pts[0], pts[1])]
            poly = self._pad(wp, self.WM + 1)
            cum = self._cum(poly)
            r = rnd.random()
            sd = 0. if r < 0.3 else 0.8 * (r - 0.3) / 0.7 * float(cum[-1])
            p = self._along(poly, cum, torch.tensor([sd]))[0][0]
            if sd > 0:
                q = p.clone(); q[1] += 0.2 * (rnd.random() - .5)
                if pl.allows(q.tolist()):
                    p = q
            if not peer and float((p.to(self.device) - self.box_pos[i, :5]).norm(dim=-1).amin()) < 0.8:
                sd, p = 0., poly[0].clone()
            seg = min(int((cum[1:len(wp)] <= sd).sum()), len(wp) - 2)
            self.wp_idx[i], self.final[i], self.goal[i] = seg, self.wpe[i, 0, int(self.wlen_e[i, 0]) - 1], self.wpe[i, 0, seg]
            self.start_pt[i] = p.to(self.device)
            starts.append(p); polys.append(poly); s0.append(sd)
        self._draw_peers(ids, torch.stack(starts), torch.stack(polys), torch.tensor(s0))

    def _set_leg(self, i, L, wp):
        self.wpe[i, L], self.wlen_e[i, L] = self._pad(wp, self.WM).to(self.device), len(wp)

    def _draw_peers(self, ids, start, poly, s0):
        n, C, g = len(ids), 16, self._gen
        U = lambda *s: torch.rand(*s, generator=g)
        opn, dev = self.open_mode[ids].cpu().long(), self.device
        r = torch.randint(0, self.lib.shape[1], (n, 3, C), generator=g)
        delay, speed, dwell = U(n, 3, C) * 3 * (U(n, 3, C) < .6), .5 + .75 * U(n, 3, C), .5 + 6.5 * U(n, 3, C)
        path, cum = self.lib[opn[:, None, None], r], self.lib_cum[opn[:, None, None], r]                # (n, 3, C, WM, ..)
        t = torch.arange(0., 12.01, .4)
        me = self._along(poly, self._cum(poly), s0[:, None] + 0.9 * t)[0]                                  # (n, T, 3), 0.9 m/s guess
        s, _ = self._shuttle(t.expand(n, 3, C, -1), delay[..., None], speed[..., None], dwell[..., None], cum[..., -1:])
        d = (self._along(path, cum, s)[0] - me[:, None, None]).norm(dim=-1)                                # (n, 3, C, T)
        places = self.leg_site[ids.cpu()]                                                                 # (n, LM)
        ends = torch.stack([self.site_xy[self.lib_from[r]], self.site_xy[self.lib_to[r]]], -2)             # peers never dwell at the
        keep = lambda q: ((ends - q[:, None, None, None]).norm(dim=-1) >= 1.2).all(-1)                     # learner's places, and
        ok = (d[..., :4].amin(-1) >= 1.5) & keep(start[:, :2])
        for L in range(self.LM):
            ok &= keep(self.site_xy[places[:, L]])
        thru = self.lib_near[opn[:, None, None], r].gather(-1, places[:, None, None].expand(n, 3, C, self.LM)).amin(-1) < 0.8
        ok &= ~(thru & (U(n, 1, 1) < .7))                                                                 # 70%: never fly through them
        near = d[..., 4:].amin(-1)
        score = torch.where(U(n, 3, 1) < .6, near, U(n, 3, C) * 10) + 1e3 * (~ok)
        best = score.argmin(-1, keepdim=True)
        pick = lambda x: x.gather(2, best.reshape(n, 3, 1, *[1] * (x.dim() - 3)).expand(n, 3, 1, *x.shape[3:]))[:, :, 0].to(dev)
        self.pk_path[ids], self.pk_cum[ids] = pick(path), pick(cum)
        self.pk_delay[ids], self.pk_speed[ids], self.pk_dwell[ids] = pick(delay), pick(speed), pick(dwell)
        self.pk_on[ids] = pick(ok) & self.peer_mode[ids][:, None]

    def _move_boxes(self):
        elapsed = (self.tick.float() * self.dt)[:, None]
        center = self.box_center if self.box_center_env is None else self.box_center_env
        pos, vel = motion_state_batched(center, self.box_amp, self.box_phase, self.box_freq, elapsed)
        s, sign = self._shuttle(elapsed.expand(-1, 3), self.pk_delay, self.pk_speed, self.pk_dwell, self.pk_cum[..., -1])
        pp, u = self._along(self.pk_path, self.pk_cum, s[..., None])
        park = pos.new_tensor([40., 40., 1.2])
        pm, on = self.peer_mode[:, None, None], self.pk_on[..., None]
        gone = self.no_mid[:, None] & (torch.arange(pos.shape[1], device=pos.device) == self.mid_box)
        pos, vel = torch.where(gone[..., None], park, pos), torch.where(gone[..., None], 0., vel)
        pos = torch.cat([torch.where(pm, park, pos[:, :5]), torch.where(on, pp[:, :, 0], park)], 1)
        vel = torch.cat([torch.where(pm, 0., vel[:, :5]),
                         torch.where(on, u[:, :, 0] * (sign * self.pk_speed)[..., None], 0.)], 1)
        self.box_pos, self.box_vel = pos, vel

    def _advance(self, pos):
        change = (self.tick.float() * self.dt >= self.t_change) & (self.leg < self.n_legs - 1)
        for i in change.nonzero().flatten().tolist():                 # the allocator picks another station in flight
            self.t_change[i] = torch.inf
            L, pl, p = int(self.leg[i]), self.planners[int(self.open_mode[i])], tuple(pos[i].tolist())
            if pl.allows(p):
                after = self.sites[int(self.leg_site[i, L + 1])]
                b = self._site(p, stations_only=True)
                while math.dist(b, after) < 1.0:
                    b = self._site(p, stations_only=True)
                self.leg_site[i, L] = self.sites.index(b)
                self._set_leg(i, L, pl.plan(p, b)); self._set_leg(i, L + 1, pl.plan(b, after))
                self.wp_idx[i], self.final[i], self.goal[i] = 0, self.wpe[i, L, int(self.wlen_e[i, L]) - 1], self.wpe[i, L, 0]
                self.dwell_t[i] = 0.
                self.prev_dist[i] = (self.goal[i] - pos[i]).norm()
                self.n_changes += 1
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

    def _get_state(self):
        st = self.drone.get_state(env_frame=False).clone()
        st[:, 0, :3] -= self.off
        return st
''')

# ---- reset: missions first (boxes of the new episodes at t = 0 are needed to keep the start clear of them)
sub("""        self.tick[ids] = 0
        self._move_boxes()                                       # the new episodes' boxes at t = 0
""", """        self.tick[ids] = 0
        self.peer_mode[ids] = False
        self.no_mid[ids] = False
        self._move_boxes()
        self._draw_missions(ids)
        self._move_boxes()                                       # the new episodes' boxes and peers at t = 0
""")
sub("""        pos = self.start.expand(n, 1, 3).clone()
        if self.random_start:""", """        pos = self.start_pt[ids][:, None].clone()
        if False:""")
sub("        quat[..., 0] = 1.\n        self.drone.set_world_poses(pos, quat, ids)\n", """        yaw0 = torch.where(torch.rand(n, device=self.device) < 0.5, (torch.rand(n, device=self.device) * 2 - 1) * math.pi, 0.)
        quat[..., 0], quat[..., 3] = (yaw0 / 2).cos()[:, None], (yaw0 / 2).sin()[:, None]
        self.target_yaw[ids] = yaw0
        self.drone.set_world_poses(pos + self.off[ids][:, None], quat, ids)
""")
sub("self.prev_dist[ids] = (self.goal - pos[:, 0]).norm(dim=-1)", "self.prev_dist[ids] = (self.goal[ids] - pos[:, 0]).norm(dim=-1)")

# ---- open scene = local coordinates 60 m away from the shelves
sub("self.state = self.drone.get_state(env_frame=False)", "self.state = self._get_state()", 2)
sub("self._box_state[..., :3] = self.box_pos.transpose(0, 1)", "self._box_state[..., :3] = (self.box_pos + self.off[:, None]).transpose(0, 1)")
sub("origins, rays, hits = data.pos_w, self.lidar._ray_directions_w, data.ray_hits_w",
    "origins, rays, hits = data.pos_w - self.off, self.lidar._ray_directions_w, data.ray_hits_w - self.off[:, None]")
sub("        bx, by = self.bounds[0], self.bounds[1]\n", "        shelves = torch.where(self.open_mode, torch.inf, shelves)\n        bx, by = self.bounds[0], self.bounds[1]\n")
sub("self._highs + self.pad).any(-1)\n", "self._highs + self.pad).any(-1) & ~self.open_mode\n")

# ---- missions with one or two goals
sub("        return segment_enters_sphere(prev, pos, self.goal, self.radius)", """        hit = segment_enters_sphere(prev, pos, self.final, self.radius)
        ar = torch.arange(self.num_envs, device=self.device)
        need = self.dwell_req[ar, self.leg]                            # uninterrupted stay, as Mission.step
        self.dwell_t = torch.where((pos - self.final).norm(dim=-1) < self.radius, self.dwell_t + self.dt, 0.)
        hit = torch.where(need > 0, self.dwell_t >= need - 1e-6, hit)
        sw = hit & (self.leg < self.n_legs - 1)
        if sw.any():
            self.dwell_t = torch.where(sw, 0., self.dwell_t)
            self.leg = torch.where(sw, self.leg + 1, self.leg)
            self.wp_idx = torch.where(sw, torch.zeros_like(self.wp_idx), self.wp_idx)
            self.final = torch.where(sw[:, None], self.wpe[ar, self.leg, self.wlen_e[ar, self.leg] - 1], self.final)
            self.goal = torch.where(sw[:, None], self.wpe[ar, self.leg, 0], self.goal)
            self.prev_dist = torch.where(sw, (self.goal - pos).norm(dim=-1), self.prev_dist)
            self._sw |= sw
        return hit & ~sw""")
sub("        dist = (self.goal - end_pos).norm(dim=-1)\n", "        self._advance(end_pos)\n        dist = (self.goal - end_pos).norm(dim=-1)\n")
sub("        reward = reward - rc.r_timeout * timeout.float()\n",
    "        reward = reward - rc.r_timeout * timeout.float() + 0.5 * rc.r_success * self._sw.float()\n        self._sw[:] = False\n")

# ---- heading reward; heading frame
sub("        reward = reward - rc.smooth_w * ((a - self.prev_act) ** 2).sum(-1)\n",
    """        reward = reward - rc.smooth_w * ((a - self.prev_act) ** 2).sum(-1)
        hv, hy = self.state[:, 0, 7:9], yaw_of(self.state[:, 0, 3:7])
        hs = hv.norm(dim=-1)
        hcos = (hv[:, 0] * hy.cos() + hv[:, 1] * hy.sin()) / hs.clamp_min(1e-6)
        reward = reward - HEAD_W * (1 - hcos) * (hs / self.vmax).clamp(max=1.0)
""")
sub("        cmd = torch.cat([a4[:, :2] * self.vmax, a4[:, 2:3] * self.vzmax], -1)\n",
    """        _y = yaw_of(self.state[:, 0, 3:7])
        _c, _s = _y.cos(), _y.sin()
        cmd = torch.stack([(_c * a4[:, 0] - _s * a4[:, 1]) * self.vmax, (_s * a4[:, 0] + _c * a4[:, 1]) * self.vmax,
                           a4[:, 2] * self.vzmax], -1)
""")
sub("        return pack_observation(self.last_packet, self.goal, self.vmax, self.vzmax, no_look=self.no_look)",
    """        pk, goal_b = heading_frame(self.last_packet, self.goal)
        return pack_observation(pk, goal_b, self.vmax, self.vzmax, no_look=self.no_look)""")
sub("            if self.layout != 'canon':\n", "            self.records[-1].update(mode=('peer' if self.peer_mode[slots[j]] else 'cube') + ('_open' if self.open_mode[slots[j]] else '_wh'), mid=not self.no_mid[slots[j]].item(),\n                                        places=(int(self.leg[slots[j]]) + (outcome == 'success')) / int(self.n_legs[slots[j]]))\n            if self.layout != 'canon':\n")

code = code + """
import os
from s1_frame import heading_frame
HEAD_W = float(os.environ.get('HEAD_W', '0.03'))
CUBE_LIMIT_S, PEER_LIMIT_S, OPEN_OFFSET_X = 1600 / 62, 90.0, 60.0
_Draw = _ScenarioDraw
class _ScenarioDraw(_Draw):      # the shared scenario draw is for the 5 scripted cubes; padded with zeros for the 3 peer boxes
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


def install_env():               # after SimulationApp is up (s1_env imports omni modules)
    if 's1_env' not in sys.modules:
        mod = types.ModuleType('s1_env')
        mod.__file__ = str(RQ1 / 's1_env.py')
        sys.modules['s1_env'] = mod
        exec(compile(code, str(RQ1 / 's1_env.py'), 'exec'), mod.__dict__)


_build_env, _flush, _cfg = train_s1.build_env, train_s1.VecEnv.flush, train_s1.checkpoint_cfg


def build_env(args, config, scenario, **k):
    install_env()
    orig = train_s1.shared_run.navrl_runtime_config

    def with_seed(*a, **kw):
        from omegaconf import open_dict
        cfg = orig(*a, **kw)
        with open_dict(cfg):
            cfg.div_seed = args.seed
        return cfg
    train_s1.shared_run.navrl_runtime_config = with_seed
    try:
        return _build_env(args, config, scenario, **k)
    finally:
        train_s1.shared_run.navrl_runtime_config = orig


def flush(self):
    recs = self.env.records
    row = dict(it=self.n // self.horizon - 1 + RESUME_IT, goal_changes=self.env.n_changes)
    self.env.n_changes = 0
    for m in ('cube_wh', 'cube_open', 'peer_wh', 'peer_open'):
        r = [x['outcome'] for x in recs if x['mode'] == m]
        pl = [x['places'] for x in recs if x['mode'] == m]
        row[m] = dict(n=len(r), **{o: round(r.count(o) / len(r), 3) for o in ('success', 'shelf', 'box', 'oob', 'timeout')},
                      places=round(sum(pl) / len(pl), 3)) if r else None
        c = [x['outcome'] == 'success' for x in recs if x['mode'] == m and x['mid']]
        if m.startswith('cube') and r:
            row[m].update(with_mid=round(sum(c) / max(len(c), 1), 3), no_mid=round((r.count('success') - sum(c)) / max(len(r) - len(c), 1), 3))
    if self.log:
        with open(Path(self.log.name).with_name('mode_log.jsonl'), 'a') as f:
            f.write(json.dumps(row) + '\n')
    return _flush(self)


train_s1.build_env, train_s1.VecEnv.flush = build_env, flush

# RESUME=policy_itK.pt RESUME_IT=K : continue an interrupted run (weights and entropy schedule; Adam's moments restart). Pass --iters 2400 - K.
RESUME, RESUME_IT = os.environ.get('RESUME'), int(os.environ.get('RESUME_IT') or 0)
if RESUME:
    import s1_ppo
    import torch
    _Proj, _ent_at = s1_ppo.LogstdProjection, s1_ppo.ent_at

    class ResumeProjection(_Proj):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)

            class ResumedPolicy(self.policy_cls):
                def __init__(self, *a, **k):
                    super().__init__(*a, **k)
                    self.load_state_dict(torch.load(RESUME, map_location='cpu', weights_only=False)['state'])
                    print(f'RESUMED {RESUME} at iteration {RESUME_IT}', flush=True)
            self.policy_cls = ResumedPolicy
    s1_ppo.LogstdProjection = ResumeProjection
    s1_ppo.ent_at = lambda it, pc, ent0=0.01: _ent_at(it + RESUME_IT, pc, ent0)
train_s1.checkpoint_cfg = lambda env, args: dict(_cfg(env, args), frame='heading')
if 'check' in sys.argv[1:2]:
    import check_final
    train_s1.check = check_final.check
sys.argv[0] = str(RQ1 / 'train_s1.py')
train_s1.main()
