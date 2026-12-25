"""Train yujuan's method (her train_s1.py, unmodified on disk) on S0 = open_single + 5 scripted cubes with the altitude held
at HOLD_Z (default 1.2 m), instead of warehouse_single with free altitude. Research-side patches, in memory only:
1. train_s1.compose: scenario=open_single, scenario.num_scripted_obstacles=5, S1 layout assertion dropped.
2. s1_env source: open layout without shelves (_scene_layout -> 'open', _terrain_shelves -> ()), shelf-clearance reductions
   guarded for the empty shelf set, and the vertical command replaced every tick by my altitude hold
   clamp(1.5 (HOLD_Z - z), +-vzmax) (the policy's vz output then has no effect).
Usage: RQ1_FLAT=<dir with her isaac_train/*.py + train.py> NAVRL_SHARED_ROOT=<shared checkout> HOLD_Z=1.2 python run_rq1_train_s0.py train ...
"""
import importlib.util
import inspect
import os
import sys
import types
from pathlib import Path

RQ1 = Path(os.environ['RQ1_FLAT'])
sys.path.insert(0, str(RQ1))
import train_s1  # noqa: E402

src = inspect.getsource(train_s1.compose)
src = src.replace("'scenario=warehouse_single'", "'scenario=open_single', 'scenario.num_scripted_obstacles=5'")
src = src.replace("scenario.layout != 'warehouse'", "False")
exec(src, train_s1.__dict__)

code = (RQ1 / 's1_env.py').read_text()
empty = "torch.full(q.shape[:1], 9.99, device=q.device)"
old = "torch.maximum(self._lows - q, q - self._highs).clamp_min(0).norm(dim=-1).amin(-1)"
assert code.count(old) == 2
code = code.replace(old, "(" + old + " if self._lows.numel() else " + empty + ")")
old = "motors = self.lee(ego, target_vel=cmd[:, None], target_yaw=yaw_target)"
assert code.count(old) == 1
code = code.replace(old, """cv = cmd.clone()
            if os.environ.get('HOLD_Z'):
                cv[:, 2] = (1.5 * (float(os.environ['HOLD_Z']) - ego[:, 0, 2])).clamp(-self.vzmax, self.vzmax)
            motors = self.lee(ego, target_vel=cv[:, None], target_yaw=yaw_target)""")
code = "import os\n" + code + "\nRQ1S1Env._scene_layout = lambda self: 'open'\nRQ1S1Env._terrain_shelves = lambda self: ()\n"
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
