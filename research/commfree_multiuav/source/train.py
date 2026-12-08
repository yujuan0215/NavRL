"""Train trajectory world model; report ADE/FDE and conflict proxy metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from world_model import HORIZON, TrajectoryWorldModel, ade_fde, save_checkpoint


def conflict_proxy(pred: np.ndarray, gt: np.ndarray, jobs: np.ndarray | None, radius: float = 1.0):
    """Approximate conflict detection: terminal near any job for pred vs gt."""
    if jobs is None or len(jobs) == 0:
        # Fallback: pred/gt terminals within radius of each other as agreement.
        hit = np.linalg.norm(pred[:, -1] - gt[:, -1], axis=-1) < radius
        return dict(agreement=float(hit.mean()), note="no_job_layout_fallback")
    # jobs (J,2); conflict if terminal within radius of same job
    def nearest(term):
        d = np.linalg.norm(jobs[None] - term[:, None, :], axis=-1)
        return d.argmin(-1), d.min(-1)

    pj, pd = nearest(pred[:, -1])
    gj, gd = nearest(gt[:, -1])
    pred_c = pd < radius
    gt_c = gd < radius
    tp = int(((pred_c) & (gt_c) & (pj == gj)).sum())
    fp = int((pred_c & ~((gt_c) & (pj == gj))).sum())
    fn = int((gt_c & ~((pred_c) & (pj == gj))).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return dict(precision=prec, recall=rec, tp=tp, fp=fp, fn=fn)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    blob = np.load(args.data)
    x, y = blob["x"], blob["y"]
    n = len(x)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    n_val = max(1, int(0.15 * n))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    device = torch.device(args.device)

    def loader(ii, shuffle):
        ds = TensorDataset(torch.tensor(x[ii]), torch.tensor(y[ii]))
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle)

    model = TrajectoryWorldModel(hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = loader(train_idx, True)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            pv = model(torch.tensor(x[val_idx], device=device)).cpu().numpy()
        ades, fdes = [], []
        for i in range(len(val_idx)):
            a, f = ade_fde(pv[i], y[val_idx[i]])
            ades.append(a)
            fdes.append(f)
        row = dict(
            epoch=epoch,
            train_mse=float(np.mean(losses)),
            val_ade=float(np.mean(ades)),
            val_fde=float(np.mean(fdes)),
        )
        history.append(row)
        print(json.dumps(row), flush=True)

    conflict = conflict_proxy(pv, y[val_idx], None)
    meta = dict(
        hidden=args.hidden,
        epochs=args.epochs,
        n_train=int(len(train_idx)),
        n_val=int(len(val_idx)),
        best_val_ade=min(h["val_ade"] for h in history),
        final_val_ade=history[-1]["val_ade"],
        final_val_fde=history[-1]["val_fde"],
        conflict_proxy=conflict,
        horizon=HORIZON,
        device=str(device),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "world_model.pt"
    save_checkpoint(model, ckpt, meta)
    (args.out / "train_history.json").write_text(json.dumps(history, indent=2))
    (args.out / "predict_metrics.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(saved=str(ckpt), **meta), indent=2), flush=True)


if __name__ == "__main__":
    main()
