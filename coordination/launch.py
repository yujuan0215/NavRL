"""Select a coordination experiment YAML for the shared runner.

benchmark/run.py always composes benchmark.yaml and accepts only preset names
for --scenario. This wrapper composes the named experiment YAML under
benchmark/config/, compares it with what run.py composes for the preset, and
passes the differences as --override arguments. Only scenario.* and method.*
may differ; anything else is refused rather than silently dropped.

  /isaac-sim/python.sh -B coordination/launch.py validate
  /isaac-sim/python.sh -B coordination/launch.py smoke --output-dir DIR --headless --shutdown-mode fast
  ... --config coordination_open_multi --set method.coordination.mode=trajectory --print
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'benchmark/config'
ALLOWED = ('scenario.', 'method.', 'information.map_prior')


def flatten(node, prefix=''):
    out = {}
    for key, value in node.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            out.update(flatten(value, name + '.'))  # an empty group such as method: {} adds no keys
        else:
            out[name] = value
    return out


def compose(name, overrides=()):
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        cfg = hydra_compose(config_name=name, overrides=list(overrides))
    return OmegaConf.to_container(cfg, resolve=True)


def literal(value):
    return json.dumps(value)


def build(args):
    mine = compose(args.config)
    experiment = mine.pop('experiment', None) or {}
    preset = experiment.get('preset')
    if not preset:
        raise SystemExit(f'{args.config}.yaml needs experiment.preset')
    if experiment.get('allocator', 'coordination.allocator:create') == 'coordination.allocator:create':
        validation_config = compose(args.config, args.set)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from coordination.allocator import _settings
        _settings(validation_config.get('method') or {})
    # --profile NAME runs on an official research profile (benchmark/config/NAME.yaml,
    # e.g. research_360). Its sensor block comes from that profile, so sensor.* is
    # compared against the profile, not against our (canonical-sensor) experiment.
    base = flatten(compose(args.profile or 'benchmark', [f'scenario={preset}']))
    ours = flatten(mine)
    if args.profile:
        ours.update({k: v for k, v in base.items() if k.startswith('sensor.')})
    overrides, refused = [], []
    for key in sorted(set(base) | set(ours)):
        if key in ours and (key not in base or base[key] != ours[key]):
            (overrides if key.startswith(ALLOWED) else refused).append(f'{key}={literal(ours[key])}')
        elif key not in ours:
            refused.append(f'{key} (absent)')
    if refused:
        raise SystemExit('only scenario.* and method.* may differ from the canonical composition:\n  '
                         + '\n  '.join(refused))
    bad = [o for o in args.set if not o.startswith(ALLOWED)]
    if bad:
        raise SystemExit(f'--set accepts only scenario.* and method.* keys: {bad}')
    overrides += args.set
    if args.output_dir and not any(o.startswith('method.coordination.log_dir=') for o in overrides):
        overrides.append(f'method.coordination.log_dir={Path(args.output_dir).resolve() / "allocator_logs"}')
    if args.record and not args.output_dir and args.mode != 'validate':
        raise SystemExit('--record requires --output-dir')
    script = 'coordination/navrl_record.sh' if args.record else 'scripts/navrl_benchmark.sh'
    command = ['bash', str(ROOT / script), args.mode, '--scenario', preset]
    if args.profile:
        command += ['--config', args.profile]
    command += [
               '--allocator', experiment.get('allocator', 'coordination.allocator:create')]
    for o in overrides:
        command += ['--override', o]
    if args.output_dir:
        command += ['--output-dir', args.output_dir]
    return command + args.rest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['validate', 'init', 'smoke', 'eval'])
    parser.add_argument('--config', default='coordination_open_multi')
    parser.add_argument('--set', action='append', default=[], help='extra run.py override, key=value')
    parser.add_argument('--output-dir')
    parser.add_argument('--profile', help='official research profile for run.py --config, e.g. research_360')
    parser.add_argument('--print', action='store_true', help='print the command and exit')
    parser.add_argument('--record', action='store_true',
                        help='save per-tick truth/observation traces under <output-dir>/traces')
    args, args.rest = parser.parse_known_args()
    command = build(args)
    print(shlex.join(command), flush=True)
    if args.print:
        return
    env = dict(os.environ)
    env.setdefault('NAVRL_PYTHON', '/isaac-sim/python.sh')
    sys.exit(subprocess.call(command, cwd=ROOT, env=env))


if __name__ == '__main__':
    main()
