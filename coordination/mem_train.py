"""Memory-length ablation: same small Transformer, only the inputs it may see differ.

  --window  2|60   seconds of own observation history (1 Hz tokens)
  --events  snap|times   station board as a snapshot (done flags) or with completion times
Split by seed: test 30014-30019, val 30012-30013, train the rest.

usage: mem_train.py DATA.npz OUT_DIR --window 60 --events times [--seed 0]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TEST = set(range(30014, 30020))
VAL = {30012, 30013}


class Net(nn.Module):
    def __init__(self, tok_dim, d=64, layers=2):
        super().__init__()
        self.tok = nn.Linear(tok_dim, d)
        self.stn = nn.Linear(5, d)
        self.glob = nn.Linear(1, d)
        self.ttype = nn.Embedding(3, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, win, msk, stn, t):
        b = win.shape[0]
        x = torch.cat([self.cls.expand(b, -1, -1) + self.glob(t[:, None, None]),
                       self.tok(win) + self.ttype.weight[1], self.stn(stn) + self.ttype.weight[2]], 1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=win.device), ~msk,
                         torch.zeros(b, stn.shape[1], dtype=torch.bool, device=win.device)], 1)
        h = self.enc(x, src_key_padding_mask=pad)
        return nn.functional.softplus(self.head(h[:, 0, :]).squeeze(-1)) * 30.0


def prep(z, window, events):
    win = z['win'].astype(np.float32)[:, -window:].copy()
    msk = z['msk'][:, -window:].copy()
    win[..., 0] /= 60.0
    win[..., 1:3] /= 10.0
    win[..., 5:7] /= 10.0
    det = win[..., 7:].reshape(len(win), window, 3, 5)
    det[..., :2] /= 4.0
    det[..., 3] /= 30.0
    det[..., 4] = np.minimum(det[..., 4], 10.0) / 10.0
    win[..., 7:] = det.reshape(len(win), window, 15)
    stn = z['stn'].copy()
    stn[:, :, 2] /= 60.0
    stn[:, :, 4] = stn[:, :, 4] / 60.0 if events == 'times' else 0.0
    return win, msk, stn, z['t'] / 60.0


def report(pred, z, idx):
    y, vis = z['y'][idx], z['vis'][idx]
    late = y > 5.0
    out = {}
    for name, p in (('model', pred), ('filter', z['filt'][idx]), ('schedule', np.zeros_like(y))):
        e = np.abs(p - y)
        out[name] = dict(all=float(e.mean()), visible=float(e[vis].mean()), unseen=float(e[~vis].mean()),
                         unseen_late=float(e[~vis & late].mean()), n_unseen_late=int((~vis & late).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--window', type=int, default=60)
    ap.add_argument('--events', choices=('snap', 'times'), default='times')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--public', action='store_true', help='common-knowledge inputs only: no own observations, no owner==ego')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    z = dict(np.load(a.data))
    win, msk, stn, t = prep(z, a.window, a.events)
    if a.public:
        msk[:] = False
        win[:] = 0.0
        stn[:, :, 1] = 0.0
    seed = z['seed']
    te = np.isin(seed, list(TEST)); va = np.isin(seed, list(VAL)); tr = ~(te | va)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    T = lambda x, i: torch.as_tensor(x[i], device=dev)
    net = Net(win.shape[-1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    tri = np.flatnonzero(tr)
    steps = a.epochs * (len(tri) // 512 + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)

    def predict(idx):
        net.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(idx), 4096):
                i = idx[s:s + 4096]
                out.append(net(T(win, i), T(msk, i), T(stn, i), T(t, i)).cpu().numpy())
        net.train()
        return np.concatenate(out)

    best, best_state, hist = 1e9, None, []
    for ep in range(a.epochs):
        np.random.shuffle(tri)
        for s in range(0, len(tri), 512):
            i = tri[s:s + 512]
            loss = (net(T(win, i), T(msk, i), T(stn, i), T(t, i)) - T(z['y'], i)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        v = float(np.abs(predict(np.flatnonzero(va)) - z['y'][va]).mean())
        hist.append(v)
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        print(f'ep {ep} val_MAE {v:.2f}', flush=True)
    net.load_state_dict(best_state)
    ti = np.flatnonzero(te)
    res = dict(window=a.window, events=a.events, public=a.public, seed=a.seed, val_hist=hist,
               n_train=int(tr.sum()), n_test=int(te.sum()), test=report(predict(ti), z, ti))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(best_state, f'{a.out}/best.pt')
    json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
    print(json.dumps(res['test'], indent=1))


if __name__ == '__main__':
    main()
