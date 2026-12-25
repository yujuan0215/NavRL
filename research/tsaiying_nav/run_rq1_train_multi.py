"""Approximate S2/S3 training of yujuan's method (her train_s1.py, unmodified on disk): a single learner UAV plus three
SCRIPTED "fake peer UAVs" that replay the other UAVs' routes (base -> own station -> back to base, staggered start,
random speed and dwell). Research-side patches, in memory only:
1. train_s1.compose: scenario = open_single (LAYOUT=open, S2-like) or warehouse_single (LAYOUT=shelves, S3-like),
   scenario.num_scripted_obstacles=5, layout assertion dropped.
2. s1_env source:
   * the 3 scripted boxes are replaced by the 3 peers (0.4 x 0.4 x 0.15 m, z = 1.2, straight-line routes) -> they reach the
     policy through the same dynamic slots / lidar as in the shared S2/S3 (peer surfaces are in the packet there),
     and are collision objects with the usual 0.20 m padding;
   * each episode draws the learner's identity k in {0..3}: start = base k, goal = station k (fixed assignment,
     open_multi / warehouse_multi with num_stations=4), peers = the other three UAVs' routes;
   * random start (rstp) = a point on the base -> station segment (30% exactly at base);
   * altitude held at HOLD_Z (default 1.2): the vertical command is replaced every tick by 1.5 (HOLD_Z - z);
   * LAYOUT=open: no shelves.
Not modelled: peers do not react to the learner; the return-to-base leg is not trained (episode ends at the station).
Usage: RQ1_FLAT=<dir> NAVRL_SHARED_ROOT=<shared checkout> LAYOUT=open|shelves HOLD_Z=1.2 python run_rq1_train_multi.py train ...
"""
import inspect
import os
import sys
import types
from pathlib import Path

RQ1 = Path(os.environ['RQ1_FLAT'])
LAYOUT = os.environ.get('LAYOUT', 'open')
sys.path.insert(0, str(RQ1))
import train_s1  # noqa: E402

src = inspect.getsource(train_s1.compose)
scenario = 'open_single' if LAYOUT == 'open' else 'warehouse_single'
src = src.replace("'scenario=warehouse_single'", f"'scenario={scenario}', 'scenario.num_scripted_obstacles=5'")
src = src.replace("scenario.layout != 'warehouse'", "False")
exec(src, train_s1.__dict__)

code = (RQ1 / 's1_env.py').read_text()


def sub(old, new, count=1):
    global code
    assert code.count(old) == count, (old, code.count(old))
    code = code.replace(old, new)


if LAYOUT == 'open':
    empty = "torch.full(q.shape[:1], 9.99, device=q.device)"
    old = "torch.maximum(self._lows - q, q - self._highs).clamp_min(0).norm(dim=-1).amin(-1)"
    sub(old, "(" + old + " if self._lows.numel() else " + empty + ")", 2)

sub("self.goal = torch.tensor(scenario.stations[0], device=dev, dtype=torch.float32)",
    """import placements
        self.bases_all = torch.tensor(placements.BASE_POSITIONS, device=dev, dtype=torch.float32)
        self.stations_all = torch.tensor(placements.STATION_CONFIGS[4], device=dev, dtype=torch.float32)
        self.goal = self.stations_all[0].expand(N, 3).clone()
        self.start_all = self.bases_all[0].expand(N, 3).clone()
        self.ep_uav = torch.zeros(N, dtype=torch.long, device=dev)
        self.pk_from, self.pk_to = torch.zeros(N, 3, 3, device=dev), torch.zeros(N, 3, 3, device=dev)
        self.pk_delay, self.pk_speed, self.pk_dwell = (torch.zeros(N, 3, device=dev), torch.ones(N, 3, device=dev),
                                                       torch.zeros(N, 3, device=dev))
        self._others = torch.tensor([[j for j in range(4) if j != k] for k in range(4)], device=dev)""")

# peers replace the scripted cubes
sub("""    def _move_boxes(self):
        elapsed = (self.tick.float() * self.dt)[:, None]
        self.box_pos, self.box_vel = motion_state_batched(self.box_center, self.box_amp, self.box_phase, self.box_freq, elapsed)
""", """    def _draw_peers(self, ids):
        n, dev = len(ids), self.device
        uav = torch.randint(0, 4, (n,), device=dev)
        self.ep_uav[ids] = uav
        self.start_all[ids] = self.bases_all[uav]
        self.goal[ids] = self.stations_all[uav]
        idx = self._others[uav]
        self.pk_from[ids], self.pk_to[ids] = self.bases_all[idx], self.stations_all[idx]
        self.pk_delay[ids] = torch.rand(n, 3, device=dev) * 3.0 * (torch.rand(n, 3, device=dev) < 0.6)
        self.pk_speed[ids] = 0.5 + 0.75 * torch.rand(n, 3, device=dev)
        self.pk_dwell[ids] = torch.rand(n, 3, device=dev) * 3.0

    def _move_boxes(self):
        t = (self.tick.float() * self.dt)[:, None]
        fr, to = self.pk_from, self.pk_to
        L = (to - fr).norm(dim=-1).clamp_min(1e-6)
        tl = L / self.pk_speed
        s = t - self.pk_delay
        out = (s >= 0) & (s < tl)
        b0 = tl + self.pk_dwell
        back = (s >= b0) & (s < b0 + tl)
        at_to = (s >= tl) & (s < b0)
        frac = torch.where(out, s / tl, torch.where(back, 1 - (s - b0) / tl, at_to.float()))
        self.box_pos = fr + frac[..., None] * (to - fr)
        dirv = (to - fr) / L[..., None] * self.pk_speed[..., None]
        self.box_vel = torch.where(out[..., None], dirv, torch.where(back[..., None], -dirv, torch.zeros_like(dirv)))
""")
sub("        n = len(ids)\n        self.tick[ids] = 0", "        n = len(ids)\n        self._draw_peers(ids)\n        self.tick[ids] = 0")
sub("pos = self.start.expand(n, 1, 3).clone()", "pos = self.start_all[ids][:, None].clone()")
sub("""            pos[:, 0, 0] = RS_X0 + RS_XSPAN * u[:, 0]
            pos[:, 0, 1] = RS_YSPAN * (u[:, 1] - .5)
            near = (pos[:, 0, None, :] - self.box_pos[ids]).norm(dim=-1).amin(-1) < RS_NEAR
            pos[near, 0, 0] = RS_X0""", """            frac = (0.8 * (u[:, 0] - 0.3) / 0.7).clamp_min(0.)
            base = pos[:, 0].clone()
            pos[:, 0] = base + frac[:, None] * (self.goal[ids] - base)
            pos[:, 0, 1] += RS_YSPAN * (u[:, 1] - .5)
            near = (pos[:, 0, None, :] - self.box_pos[ids]).norm(dim=-1).amin(-1) < RS_NEAR
            pos[near, 0] = base[near]""")
sub("self.prev_dist[ids] = (self.goal - pos[:, 0]).norm(dim=-1)", "self.prev_dist[ids] = (self.goal[ids] - pos[:, 0]).norm(dim=-1)")
old = "motors = self.lee(ego, target_vel=cmd[:, None], target_yaw=yaw_target)"
sub(old, """cv = cmd.clone()
            if os.environ.get('HOLD_Z'):
                cv[:, 2] = (1.5 * (float(os.environ['HOLD_Z']) - ego[:, 0, 2])).clamp(-self.vzmax, self.vzmax)
            motors = self.lee(ego, target_vel=cv[:, None], target_yaw=yaw_target)""")
# peers are not Isaac-scene boxes of the old size: geometry
code = "import os\n" + code + """
_Draw = _ScenarioDraw
class _ScenarioDraw(_Draw):      # the shared scenario draw is for 5 scripted boxes; the 3 peers use their own routes
    def __init__(self, cfg, device, count):
        super().__init__(cfg, device, 5)

    def draw(self, seed):
        ph, fq = super().draw(seed)
        return ph[:3], fq[:3]


box_geometry = lambda config: ([[0., 0., 1.2]] * 3, [[0., 0., 0.]] * 3, [[0.4, 0.4, 0.15]] * 3)
"""
if LAYOUT == 'open':
    code += "\nRQ1S1Env._scene_layout = lambda self: 'open'\nRQ1S1Env._terrain_shelves = lambda self: ()\n"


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
