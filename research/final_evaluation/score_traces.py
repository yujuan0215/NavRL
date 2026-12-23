"""Run both trained predictors on a common set of recorded benchmark episodes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmark'))

from coordination import gru_dataset, trans_dataset
from coordination.checkpoint import sha256
from coordination.gru_inference import Task3InferenceAdapter
from coordination.trans_model import load_task4_checkpoint
from .prediction_metrics import evaluate_file


def _aligned_windows(path, config):
    arrays, metadata = gru_dataset._load_episode(path)
    if gru_dataset._split_for(metadata['_seed'], config) != 'test':
        raise ValueError(f'{path} is not a held-out seed')
    if not arrays['object_type_available'].any():
        raise ValueError(f'{path} lacks the runtime peer-type and sensor-origin annotations')
    g_rows, _ = gru_dataset._episode_windows(arrays, metadata, config)
    t_rows, _ = trans_dataset._episode_task4_windows(arrays, metadata, config)
    g, t = gru_dataset._stack_rows(g_rows), gru_dataset._stack_rows(t_rows)
    if not g or not t:
        return None
    for field in ('meta__seed', 'meta__observer_index', 'meta__anchor_time_s'):
        if not np.array_equal(g[field], t[field]):
            raise ValueError(f'{path}: model datasets disagree on {field}')
    return g, t


def _predict_transformer(model, checkpoint, data, start, stop, device):
    norm = checkpoint['normalization']

    def tensor(field):
        return torch.as_tensor(data[field][start:stop], device=device)

    def normalized(field):
        stat = norm[field]
        raw = tensor(field + '_raw').float()
        mean = torch.as_tensor(stat['mean'], device=device, dtype=torch.float32)
        scale = torch.as_tensor(stat['scale'], device=device, dtype=torch.float32)
        return (raw - mean) / scale

    with torch.inference_mode():
        result = model(
            normalized('input__ego_state'), tensor('input__ego_history_valid_mask'),
            normalized('input__peer_observation'), tensor('input__peer_history_valid_mask'),
            tensor('input__peer_visible_mask'), normalized('input__station_positions'),
            tensor('input__station_completed'), normalized('input__schedule_prior'),
            layout_id=tensor('input__layout_id'),
        )
        return (tensor('input__schedule_prior_raw')[:, :, None, :3]
                + result['position_delta']).cpu().numpy()


def _score_episode(g, t, gru, transformer, checkpoint, device, batch_size):
    target = t['label__future_peer_position']
    visible_points = t['mask__visible_peer_label_valid']
    valid = visible_points | t['mask__invisible_peer_label_valid']
    gru_positions = np.zeros_like(target)
    gru_mask = np.zeros(target.shape[:2], dtype=bool)
    transformer_positions = np.empty_like(target)
    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        pred = gru.predict(
            g['input__peer_observation_raw'][start:stop],
            g['input__peer_visible_mask'][start:stop],
            g['input__peer_history_valid_mask'][start:stop],
        )
        xyz = pred['predicted_peer_positions'].cpu().numpy()
        mask = pred['prediction_mask'].cpu().numpy()
        # GRU predicts anonymous local tracks; Transformer predicts public
        # roster roles. The recorder's truth association is used only here to
        # match an already-generated GRU prediction to its scoring target.
        for sample, slot in np.argwhere(mask):
            row = start + sample
            roster = int(g['meta__peer_roster_index'][row, slot])
            observer = int(g['meta__observer_index'][row])
            if roster < 0 or roster == observer:
                continue
            role = roster if roster < observer else roster - 1
            if gru_mask[row, role]:
                raise ValueError('multiple local-track predictions map to one peer')
            gru_positions[row, role] = xyz[sample, slot]
            gru_mask[row, role] = True
        transformer_positions[start:stop] = _predict_transformer(
            transformer, checkpoint, t, start, stop, device)
    return dict(target=target, target_valid=valid, peer_visible=visible_points.any(axis=-1),
                gru=gru_positions, gru_valid=gru_mask, transformer=transformer_positions,
                transformer_valid=np.ones(target.shape[:2], dtype=bool), seed=t['meta__seed'])


def run(traces, gru_path, trans_path, output, device='cpu', batch_size=256):
    if batch_size < 1:
        raise ValueError('batch size must be positive')
    paths = gru_dataset._episode_files(traces)
    config = gru_dataset._read_json(gru_dataset.DEFAULT_SPLIT_CONFIG)
    gru = Task3InferenceAdapter(gru_path, device)
    transformer, checkpoint = load_task4_checkpoint(trans_path, torch.device(device))
    if gru.horizon != transformer.prediction_horizon or gru.dt != config['dt_s']:
        raise ValueError('prediction horizons or sampling intervals differ')
    episodes = []
    skipped = []
    for path in paths:
        windows = _aligned_windows(path, config)
        if windows is not None:
            episodes.append(_score_episode(*windows, gru, transformer, checkpoint, device, batch_size))
        else:
            skipped.append(str(path))
    if not paths:
        raise ValueError('no benchmark traces found')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if episodes:
        paired = {key: np.concatenate([episode[key] for episode in episodes]) for key in episodes[0]}
        npz = output / 'paired_predictions.npz'
        np.savez_compressed(npz, **paired)
        report = evaluate_file(npz)
        report['status'] = 'scored'
    else:
        # A collision or another terminal outcome can end an episode before
        # its first complete history/horizon window. Preserve that result
        # without manufacturing prediction errors or blocking mission scoring.
        report = {'status': 'no_full_prediction_windows', 'overall': None, 'per_seed': {}}
    report['gru_checkpoint'] = str(Path(gru_path).resolve())
    report['transformer_checkpoint'] = str(Path(trans_path).resolve())
    report['gru_sha256'] = sha256(gru_path)
    report['transformer_sha256'] = sha256(trans_path)
    report['traces'] = [str(path) for path in paths]
    report['traces_without_full_windows'] = skipped
    (output / 'paired_metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', nargs='+', required=True)
    parser.add_argument('--gru', required=True)
    parser.add_argument('--transformer', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    report = run(args.traces, args.gru, args.transformer, args.output, args.device, args.batch_size)
    print(json.dumps({'status': report['status'], 'overall': report['overall']}, indent=2))


if __name__ == '__main__':
    main()
