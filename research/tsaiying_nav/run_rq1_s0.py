"""yujuan's rq1 evaluation launcher (isaac_train/run_s1_shared.py, her file, unmodified on disk) on S0
(open_single + 5 scripted cubes) instead of warehouse_single. Research-side patches, applied to a copy of her source in memory:
1. train_s1.compose: scenario=open_single, scenario.num_scripted_obstacles=5, the S1-only layout assertion dropped.
2. evaluator-side static clearance diagnostic guarded for the shelf-free open layout.
3. run_missions scenario name 'warehouse_single' -> 'open_single'.
4. HOLD_Z=1.2 (env var, optional): after her install(), every tick vz is replaced by my altitude hold
   clamp(1.5*(HOLD_Z - z), +-0.45) so the policy cannot change altitude (same rule as my own controller).
Usage: NAVRL_SHARED_ROOT=<shared checkout> python run_rq1_s0.py eval --checkpoint CK --output-dir OUT [--speed ...]
"""
import inspect
import os
import runpy
import sys
from pathlib import Path

RQ1 = Path(os.environ['RQ1_FLAT'])
sys.path.insert(0, str(RQ1))
import train_s1  # noqa: E402

src = inspect.getsource(train_s1.compose)
S1 = os.environ.get('SCENE') == 's1'     # SCENE=s1: her unmodified S1 (warehouse_single), only the altitude hold applies
if not S1:
    src = src.replace("'scenario=warehouse_single'", "'scenario=open_single', 'scenario.num_scripted_obstacles=5'")
    src = src.replace("scenario.layout != 'warehouse'", "False")
exec(src, train_s1.__dict__)

code = (RQ1 / 'run_s1_shared.py').read_text()
if not S1:
    code = code.replace("scenario='warehouse_single'", "scenario='open_single'")
if os.environ.get('EVAL_SEEDS'):   # "a,b" -> seeds a..b inclusive (held-out evaluation)
    lo, hi = (int(v) for v in os.environ['EVAL_SEEDS'].split(','))
    code = code.replace("config.method.checkpoint = args.checkpoint", "config.evaluation.seeds = list(range(%d, %d)); config.method.checkpoint = args.checkpoint" % (lo, hi + 1), 1)
hook = '''band, env_name = install(config, cc, args.output_dir, mode=mode)
        if os.environ.get('HOLD_Z'):
            import mission_runner
            hold = float(os.environ['HOLD_Z'])
            inner_step = mission_runner._step

            def _step_hold(env, flight, ego, velocities):
                v = velocities.clone()
                v[..., 2] = (1.5 * (hold - ego[..., 2].reshape(v[..., 2].shape))).clamp(-0.45, 0.45)
                return inner_step(env, flight, ego, v)
            mission_runner._step = _step_hold'''
old = "static = float(torch.maximum(env._lows - q, q - env._highs).clamp_min(0).norm(dim=-1).amin())"
assert old in code
code = code.replace(old, old + " if env._lows.numel() else 9.99", 1)   # open layout: no shelves
assert "band, env_name = install(config, cc, args.output_dir, mode=mode)" in code
code = code.replace("band, env_name = install(config, cc, args.output_dir, mode=mode)", hook, 1)
sys.argv[0] = str(RQ1 / 'run_s1_shared.py')
exec(compile(code, str(RQ1 / 'run_s1_shared.py'), 'exec'), {'__name__': '__main__', '__file__': str(RQ1 / 'run_s1_shared.py')})
