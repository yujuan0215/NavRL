"""Research-side launcher: the unmodified shared runner (benchmark/run.py), except that mission_runner._step also
passes the adapter's heading target to the Lee controller (``method.yaw_mode=command``). The shared interface itself
carries no yaw, so this is a declared research-side difference (same device as yujuan's run_s1_shared.py), single UAV only.

    navrl-python -B research/tsaiying_nav/run_yaw.py eval --scenario open_single --method research.tsaiying_nav.adapter:create \
        --override method.checkpoint=CKPT --override method.yaw_mode=command --headless --shutdown-mode fast --output-dir OUT ...
"""
import importlib
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'benchmark'), str(ROOT)]

import mission_runner  # noqa: E402  (plain-python imports only; Kit starts later inside run.py)
from tensordict import TensorDict  # noqa: E402


def _step(env, flight, ego, velocities):
    target = importlib.import_module('research.tsaiying_nav.adapter').TARGET_YAW[0]
    yaw = ego.new_full((1, 1, 1), float(target))
    motors = flight(ego, target_vel=velocities, target_yaw=yaw)
    return env.step(TensorDict({'agents': {'action': motors}}, env.batch_size))['next']


mission_runner._step = _step
sys.argv[0] = str(ROOT / 'benchmark' / 'run.py')
runpy.run_path(str(ROOT / 'benchmark' / 'run.py'), run_name='__main__')
