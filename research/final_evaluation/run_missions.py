"""Evaluate the GRU and Transformer with the same frozen navigation checkpoint."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from coordination.checkpoint import sha256
from coordination.perturb import seed_durations

ROOT = Path(__file__).resolve().parents[2]
MODES = {'gru': 'trajectory_gru', 'transformer': 'belief_transformer', 'recording': 'none'}


def navigation_method(checkpoint):
    """Select the navigation adapter for the known checkpoint contracts."""
    import torch

    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict):
        cfg = state.get('cfg')
        if (isinstance(cfg, dict) and cfg.get('sensor') == 'packet11'
                and state.get('obs_dim') == 133 and state.get('act_dim') in (3, 4)
                and isinstance(state.get('state'), dict)):
            return 'research.rq1_active_obs.isaac_train.mission_adapter:create'
        fusion = state.get('feature_extractor.module.3.module.0.weight')
        dynamic = state.get('feature_extractor.module.1.module.1.0.weight')
        if torch.is_tensor(fusion) and torch.is_tensor(dynamic) and dynamic.shape == (128, 50):
            if fusion.shape == (256, 200):
                return 'ppo'
            if fusion.shape == (256, 202):
                return 'research.tsaiying_nav.adapter:create'
    raise ValueError(f'{checkpoint} has an unsupported navigation architecture; '
                     'expected the 8-state reference PPO, 10-state Tsaiying PPO or RQ1 S1 packet11 policy')


def run_trial(layout, seed, model, world_checkpoint, nav_checkpoint, nav_method, output, device):
    command = [sys.executable, '-B', str(ROOT / 'coordination/launch.py'), 'eval',
               '--config', f'coordination_{layout}_multi_occupancy_local', '--record',
               '--output-dir', str(output), '--headless', '--shutdown-mode', 'fast',
               '--method', nav_method]
    settings = {'method.coordination.mode': MODES[model],
                'scenario.station_service_durations_s': seed_durations(seed),
                'information.map_prior': True}
    if world_checkpoint is not None:
        settings.update({'method.coordination.checkpoint': str(world_checkpoint),
                         'method.coordination.checkpoint_sha256': sha256(world_checkpoint),
                         'method.coordination.device': device})
    for key, value in settings.items():
        command.extend(['--set', f'{key}={json.dumps(value)}'])
    overrides = {'evaluation.seeds': [seed], 'method.coordination.peers': 'typed_peer_uav',
                 'method.coordination.use_intent': False}
    command.extend(['--checkpoint', str(nav_checkpoint)])
    if nav_method != 'ppo':
        overrides['method.checkpoint'] = str(nav_checkpoint)
    if nav_method == 'research.tsaiying_nav.adapter:create':
        overrides['method.yaw_mode'] = 'hold'
    for key, value in overrides.items():
        command.extend(['--override', f'{key}={json.dumps(value)}'])

    env = dict(os.environ)
    env.setdefault('NAVRL_PYTHON', sys.executable)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f'{layout} seed={seed} method={model}', flush=True)
    with output.with_suffix('.log').open('x') as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    episodes = json.loads((output / 'episodes.json').read_text())
    if len(episodes) != 1 or episodes[0]['seed'] != seed or not episodes[0]['episode_complete']:
        raise RuntimeError(f'incomplete or unexpected evaluation episode in {output}')
    return episodes[0]


def summarize(rows):
    count = len(rows)
    if not count:
        raise ValueError('no completed episodes')
    safety = ('static_obstacle_collision', 'scripted_dynamic_obstacle_collision',
              'uav_to_uav_collision', 'out_of_bounds', 'timeout', 'mission_success')
    return {'episodes': count, **{f'{key}_rate': sum(row[key] for row in rows) / count for key in safety},
            'mean_completed_stations': sum(row['completed_stations'] for row in rows) / count,
            'mean_duration_s': sum(row['duration_s'] for row in rows) / count,
            'mean_path_length_m': sum(sum(row['path_length_by_uav_m']) for row in rows) / count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world-checkpoints', type=Path)
    parser.add_argument('--gru-checkpoint', type=Path)
    parser.add_argument('--transformer-checkpoint', type=Path)
    parser.add_argument('--nav-checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--layout', choices=('open', 'warehouse', 'all'), default='all')
    parser.add_argument('--weights', choices=('all', 'layout'), default='all')
    parser.add_argument('--stage', choices=('prediction', 'mission', 'both'), default='both')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(10000, 10012)))
    parser.add_argument('--device', default='cpu', help='world-model inference device')
    args = parser.parse_args()
    layouts = ('open', 'warehouse') if args.layout == 'all' else (args.layout,)
    nav = args.nav_checkpoint.resolve(strict=True)
    nav_method = navigation_method(nav)
    root = args.world_checkpoints.resolve(strict=True) if args.world_checkpoints else None
    if root is None and (args.gru_checkpoint is None or args.transformer_checkpoint is None):
        parser.error('supply --world-checkpoints or both explicit world-model checkpoint paths')
    output = args.output.resolve()
    checkpoints = {}
    for layout in layouts:
        suffix = layout if args.weights == 'layout' else 'all'
        checkpoints[layout] = {
            'gru': (args.gru_checkpoint or root / f'gru_{suffix}.pt').resolve(strict=True),
            'transformer': (args.transformer_checkpoint or root / f'trans_{suffix}.pt').resolve(strict=True),
        }
    if len(args.seeds) != len(set(args.seeds)) or any(seed not in range(10000, 10012) for seed in args.seeds):
        parser.error('use distinct held-out seeds 10000–10011')
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'seeds': args.seeds, 'weights': args.weights, 'navigation_checkpoint': str(nav),
                'navigation_sha256': sha256(nav), 'navigation_method': nav_method, 'intent_used': False,
                'world_checkpoints': {layout: {name: {'path': str(path), 'sha256': sha256(path)}
                                               for name, path in models.items()}
                                      for layout, models in checkpoints.items()}}
    (output / 'experiment.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for layout in layouts:
        if args.stage in ('prediction', 'both'):
            for seed in args.seeds:
                run_trial(layout, seed, 'recording', None, nav, nav_method,
                          output / layout / 'recording' / f'seed{seed}', args.device)
            from .score_traces import run
            run([output / layout / 'recording'], checkpoints[layout]['gru'], checkpoints[layout]['transformer'],
                output / layout / 'prediction_metrics', args.device)
        if args.stage in ('mission', 'both'):
            scores = {}
            for model, path in checkpoints[layout].items():
                rows = [run_trial(layout, seed, model, path, nav, nav_method,
                                  output / layout / model / f'seed{seed}', args.device)
                        for seed in args.seeds]
                scores[model] = {'summary': summarize(rows), 'per_seed': rows}
            (output / layout / 'mission_comparison.json').write_text(json.dumps(scores, indent=2) + '\n')


if __name__ == '__main__':
    main()
