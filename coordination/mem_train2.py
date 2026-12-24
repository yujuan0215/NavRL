"""mem_train with env-aware split and a cross-ego consistency loss (xinti 2026-12-25).

Consistency: samples sharing (episode, teammate u, second t) but different egos must
predict the same lateness. Loss = L1(label) + lam * mean |pred - group mean|.
Batches are built from whole groups so every group in a batch is complete.

usage: mem_train2.py DATA.npz OUT --train-env open|both [--cons 0.5] [--public] [--seed 0]
Split by seed (both envs): test 30014-30019, val 30012-30013.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mem_train import Net, prep, TEST, VAL


def report(pred, z, idx):
    y, vis = z['y'][idx], z['vis'][idx]
    late = y > 5.0
    out = {}
    for name, p in (('model', pred), ('filter', z['filt'][idx]), ('schedule', np.zeros_like(y))):
        e = np.abs(p - y)
        out[name] = dict(all=float(e.mean()), unseen=float(e[~vis].mean()),
                         unseen_late=float(e[~vis & late].mean()), n_unseen_late=int((~vis & late).sum()))
    return out


def spread(pred, gid):
    """mean over groups of (max - min) prediction across egos."""
    order = np.argsort(gid, kind='stable')
    g, p = gid[order], pred[order]
    cut = np.flatnonzero(np.diff(g)) + 1
    parts = np.split(p, cut)
    sp = np.array([x.max() - x.min() for x in parts if len(x) > 1])
    return float(sp.mean()), float((sp > 5).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--train-env', choices=('open', 'both'), default='both')
    ap.add_argument('--cons', type=float, default=0.0)
    ap.add_argument('--public', action='store_true')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    parts = []
    for path in a.data.split(','):
        d = dict(np.load(path))
        keep = np.ones(len(d['y']), bool) if 'ds_wh' in path else d['env'] == 0
        parts.append({k: v[keep] for k, v in d.items()})
    z = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    win, msk, stn, t = prep(z, 60, 'times')
    if a.public:
        msk[:] = False; win[:] = 0.0; stn[:, :, 1] = 0.0
    seed, env = z['seed'], z['env']
    gid = (z['ep'].astype(np.int64) * 8 + z['mate'].astype(np.int64)) * 100000 + np.round(z['t']).astype(np.int64)
    te = np.isin(seed, list(TEST)); va = np.isin(seed, list(VAL)); tr = ~(te | va)
    if a.train_env == 'open':
        tr &= env == 0; va_fit = va & (env == 0)
    else:
        va_fit = va
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    T = lambda x, i: torch.as_tensor(x[i], device=dev)
    net = Net(win.shape[-1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    tri = np.flatnonzero(tr)
    # groups of training samples
    order = tri[np.argsort(gid[tri], kind='stable')]
    cut = np.flatnonzero(np.diff(gid[order])) + 1
    groups = np.split(order, cut)
    per_batch = 512 // 3
    steps = a.epochs * (len(groups) // per_batch + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)

    def predict(idx):
        net.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(idx), 4096):
                i = idx[s:s + 4096]
                out.append(net(T(win, i), T(msk, i), T(stn, i), T(t, i)).cpu().numpy())
        net.train()
        return np.concatenate(out) if out else np.zeros(0)

    best, best_state, hist = 1e9, None, []
    for ep in range(a.epochs):
        perm = np.random.permutation(len(groups))
        for s in range(0, len(perm), per_batch):
            gs = [groups[g] for g in perm[s:s + per_batch]]
            i = np.concatenate(gs)
            lab = torch.as_tensor(np.repeat(np.arange(len(gs)), [len(g) for g in gs]), device=dev)
            pred = net(T(win, i), T(msk, i), T(stn, i), T(t, i))
            loss = (pred - T(z['y'], i)).abs().mean()
            if a.cons > 0:
                n = len(gs)
                sums = torch.zeros(n, device=dev).index_add_(0, lab, pred)
                cnt = torch.zeros(n, device=dev).index_add_(0, lab, torch.ones_like(pred))
                mean = (sums / cnt)[lab]
                loss = loss + a.cons * (pred - mean).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        v = float(np.abs(predict(np.flatnonzero(va_fit)) - z['y'][va_fit]).mean())
        hist.append(v)
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        print(f'ep {ep} val_MAE {v:.2f}', flush=True)
    net.load_state_dict(best_state)
    res = dict(train_env=a.train_env, cons=a.cons, public=a.public, seed=a.seed, val_hist=hist, n_train=int(tr.sum()))
    for name, e in (('open', 0), ('warehouse', 1)):
        ti = np.flatnonzero(te & (env == e))
        if not len(ti):
            continue
        p = predict(ti)
        r = report(p, z, ti)
        r['spread_mean'], r['spread_gt5'] = spread(p, gid[ti])
        r['filter_spread_mean'], r['filter_spread_gt5'] = spread(z['filt'][ti], gid[ti])
        res['test_' + name] = r
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(best_state, f'{a.out}/best.pt')
    json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith('test')}, indent=1))


if __name__ == '__main__':
    main()
