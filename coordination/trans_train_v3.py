"""Train the Task 4 v3 belief Transformer (xinti fix 2026-12-23).

Losses (labels from the simulator; none of them is a model input):
* track:   Euclidean error of each anonymous track's trajectory against the
           teammate it belongs to (association derived offline);
* pointer: cross-entropy, which track (or none) is each roster teammate;
* modes:   winner-takes-all over K prior-anchored modes for teammates with no
           track, plus cross-entropy on the winning mode;
* mean:    Euclidean error of the identity-level mixture mean, with track and
           mode trajectories detached so it only shapes the mixing weights;
* sigma:   Gaussian NLL for track and winning-mode sigmas on detached means;
* intent:  cross-entropy over K stations + idle + returning.
Checkpoint selection: validation mean(identity visible ADE, identity invisible ADE).
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .trans_dataset import TASK4_SCHEMA_VERSION
from .trans_model_v3 import TASK4_V3_MODEL_FORMAT, Task4BeliefTransformerV3
from .trans_train_v2 import prepare_split as _prepare_v2

LOG2PI = math.log(2 * math.pi)


def prepare_split(dataset_root, split, env="all", dt=0.25):
    t = _prepare_v2(dataset_root, split, env, dt)
    t["prior_vel"] = t["_raw_prior"][..., 3:5].astype(np.float32)
    n, r = t["assoc"].shape
    p = t["peer_history"].shape[1]
    f = t["future_pos"].shape[2]
    lab = t["vis_mask"] | t["inv_mask"]
    tgt = np.zeros((n, p, f, 3), np.float32)
    msk = np.zeros((n, p, f), bool)
    tvis = np.zeros((n, p), bool)
    for row in range(r):
        j = t["assoc"][:, row]
        hit = np.flatnonzero(j >= 0)
        tgt[hit, j[hit]] = t["future_pos"][hit, row]
        msk[hit, j[hit]] = lab[hit, row]
        tvis[hit, j[hit]] = t["vis_mask"][hit, row, 0]
    t["track_target"], t["track_mask"], t["track_label_visible"] = tgt, msk, tvis
    return t


MODEL_KEYS = ("ego_history", "ego_valid", "peer_history", "peer_valid", "peer_visible",
              "track_last_norm", "track_offset", "track_last_pos", "track_last_vel", "track_age",
              "track_ok", "station_pos", "station_done", "schedule_prior", "prior_pos", "prior_vel",
              "layout_id")
LABEL_KEYS = ("future_pos", "vis_mask", "inv_mask", "intent_class", "intent_mask", "ptr_target",
              "ptr_valid", "track_target", "track_mask")


def to_device(t, dev):
    return {k: torch.from_numpy(np.ascontiguousarray(t[k])).to(dev) for k in MODEL_KEYS + LABEL_KEYS}


def batches(t, bs, shuffle, gen=None):
    n = t["ego_history"].shape[0]
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        idx = order[s:s + bs].to(t["ego_history"].device)
        yield {k: v[idx] for k, v in t.items()}


def _mmean(x, m):
    m = m.to(x.dtype)
    return (x * m).sum() / m.sum().clamp(min=1)


def _nll2(mu, log_std, y):
    return 0.5 * ((y - mu).square() * torch.exp(-2 * log_std) + 2 * log_std + LOG2PI).sum(-1)


def losses(out, b, w):
    P = out["track_traj"].shape[1]
    # track level
    e_tr = torch.linalg.vector_norm(out["track_traj"] - b["track_target"], dim=-1)
    l_track = _mmean(e_tr, b["track_mask"])
    l_tsig = _mmean(_nll2(out["track_traj"][..., :2].detach(), out["track_log_std"], b["track_target"][..., :2]),
                    b["track_mask"])
    # pointer
    pm = b["ptr_valid"]
    l_ptr = F.cross_entropy(out["pointer_logits"][pm], b["ptr_target"][pm])
    # modes for teammates without a track
    lab = b["vis_mask"] | b["inv_mask"]                               # (B,R,F)
    none_rows = pm & (b["ptr_target"] == P)
    e_m = torch.linalg.vector_norm(out["modes"] - b["future_pos"].unsqueeze(2), dim=-1)    # (B,R,K,F)
    lm = lab.unsqueeze(2).to(e_m.dtype)
    ade_m = (e_m * lm).sum(-1) / lm.sum(-1).clamp(min=1)              # (B,R,K)
    kstar = ade_m.argmin(-1)
    if none_rows.any():
        l_mode = ade_m.gather(-1, kstar.unsqueeze(-1)).squeeze(-1)[none_rows].mean()
        l_mcls = F.cross_entropy(out["mode_logits"][none_rows], kstar[none_rows])
        sel = kstar[..., None, None, None].expand(-1, -1, 1, *out["modes"].shape[3:])
        mu_k = out["modes"].gather(2, sel).squeeze(2)[..., :2].detach()
        ls_k = out["mode_log_std"].gather(2, sel[..., :2]).squeeze(2)
        l_msig = _mmean(_nll2(mu_k, ls_k, b["future_pos"][..., :2]), lab & none_rows.unsqueeze(-1))
    else:
        l_mode = l_mcls = l_msig = out["modes"].sum() * 0
    # identity mean, trajectories detached -> shapes mixing weights only
    wts = out["pointer_logits"].softmax(-1)
    pi = out["mode_logits"].softmax(-1)
    mean = (torch.einsum("brp,bpfc->brfc", wts[..., :P], out["track_traj"].detach())
            + wts[..., P:].unsqueeze(-1) * torch.einsum("brk,brkfc->brfc", pi, out["modes"].detach()))
    e_id = torch.linalg.vector_norm(mean - b["future_pos"], dim=-1)
    l_mean = _mmean(e_id, b["vis_mask"]) + w["inv"] * _mmean(e_id, b["inv_mask"])
    im = b["intent_mask"]
    l_int = F.cross_entropy(out["intent_logits"][im], b["intent_class"][im])
    total = (l_track + w["ptr"] * l_ptr + l_mode + w["mcls"] * l_mcls + w["mean"] * l_mean
             + w["intent"] * l_int + w["nll"] * (l_tsig + l_msig))
    return total, dict(track=l_track.item(), ptr=l_ptr.item(), mode=l_mode.item(), mcls=l_mcls.item(),
                       mean=l_mean.item(), intent=l_int.item(), tsig=l_tsig.item(), msig=l_msig.item())


@torch.no_grad()
def predict(model, t, bs=1024):
    model.eval()
    keep = ("position", "track_traj", "track_log_std", "pointer_logits", "modes", "mode_logits",
            "mode_log_std", "intent_logits")
    acc = {k: [] for k in keep}
    for b in batches(t, bs, False):
        o = model(b)
        for k in keep:
            acc[k].append(o[k].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in acc.items()}


def validate(model, t_dev, t_np):
    p = predict(model, t_dev)
    fp = t_np["future_pos"]
    e_id = np.linalg.norm(p["position"] - fp, axis=-1)
    vm, im = t_np["vis_mask"], t_np["inv_mask"]
    e_tr = np.linalg.norm(p["track_traj"] - t_np["track_target"], axis=-1)
    tm = t_np["track_mask"]
    tv = tm & t_np["track_label_visible"][..., None]
    P = p["track_traj"].shape[1]
    none = (t_np["ptr_target"] == P)[..., None] & im
    e_m = np.linalg.norm(p["modes"] - fp[:, :, None], axis=-1)        # (N,R,K,F)
    min_m = e_m.mean(-1).argmin(-1)
    e_min = np.take_along_axis(e_m, min_m[..., None, None], 2)[:, :, 0]
    pa = p["pointer_logits"].argmax(-1)
    vrow = vm[..., 0]
    ic, imask = t_np["intent_class"], t_np["intent_mask"]
    vis, inv = float(e_id[vm].mean()), float(e_id[im].mean())
    return dict(val_visible_ade=vis, val_invisible_ade=inv, val_score=0.5 * (vis + inv),
                val_track_visible_ade=float(e_tr[tv].mean()), val_track_all_ade=float(e_tr[tm].mean()),
                val_never_tracked_ade=float(e_id[none].mean()), val_never_tracked_minade6=float(e_min[none].mean()),
                val_pointer_acc_visible=float((pa[vrow] == t_np["ptr_target"][vrow]).mean()),
                val_intent_acc=float((p["intent_logits"].argmax(-1)[imask] == ic[imask]).mean()))


def train(dataset_root, output_dir, epochs=40, batch_size=256, lr=3e-4, weights=None, seed=42,
          device="auto", env="all", d_model=128, enc_layers=3, dec_layers=2, dropout=0.1, num_modes=6,
          weight_decay=1e-2, joint_assignment=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    dt = float(json.loads((Path(dataset_root) / "split_config.json").read_text())["dt_s"])
    tr_np = prepare_split(dataset_root, "train", env, dt)
    va_np = prepare_split(dataset_root, "validation", env, dt)
    tr, va = to_device(tr_np, dev), to_device(va_np, dev)
    cfg = dict(d_model=d_model, nhead=4, num_encoder_layers=enc_layers, num_decoder_layers=dec_layers,
               dim_feedforward=2 * d_model, dropout=dropout, history_length=int(tr_np["ego_history"].shape[1]),
               prediction_horizon=int(tr_np["future_pos"].shape[2]), peer_capacity=int(tr_np["peer_history"].shape[1]),
               station_count=int(tr_np["station_pos"].shape[1]), dt_s=dt, num_modes=num_modes,
               joint_assignment=bool(joint_assignment))
    w = dict(inv=1.0, ptr=0.5, mcls=0.5, mean=1.0, intent=0.5, nll=0.1)
    w.update(weights or {})
    model = Task4BeliefTransformerV3(**cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    spe = math.ceil(tr_np["ego_history"].shape[0] / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * spe, pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)
    norm = json.loads((Path(dataset_root) / "normalization.json").read_text())
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        agg, nb = {}, 0
        for b in batches(tr, batch_size, True, gen):
            opt.zero_grad()
            loss, parts = losses(model(b), b, w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            nb += 1
        vm = validate(model, va, va_np)
        rec = {"epoch": epoch, **{f"train_{k}": v / nb for k, v in agg.items()}, **vm}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        ck = dict(format=TASK4_V3_MODEL_FORMAT, schema_version=TASK4_SCHEMA_VERSION, model_config=cfg,
                  normalization=norm["statistics"], seed=seed, epoch=epoch, val_metrics=vm,
                  loss_weights=w, state_dict=model.state_dict())
        torch.save(ck, out_dir / "last.pt")
        if vm["val_score"] < best:
            best, best_epoch = vm["val_score"], epoch
            torch.save(ck, out_dir / "best.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    config = dict(dataset_root=str(Path(dataset_root).resolve()), epochs=epochs, batch_size=batch_size, lr=lr,
                  weight_decay=weight_decay, loss_weights=w, seed=seed, env=env, device=str(dev),
                  selection="validation mean(identity visible ADE, identity invisible ADE)", model_config=cfg,
                  train_windows=int(tr_np["ego_history"].shape[0]), validation_windows=int(va_np["ego_history"].shape[0]),
                  model_format=TASK4_V3_MODEL_FORMAT, schema_version=TASK4_SCHEMA_VERSION)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = dict(best_checkpoint=str(out_dir / "best.pt"), best_epoch=best_epoch, best_val_score=best,
                   best_validation_metrics=history[best_epoch - 1], env=env)
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--env", choices=("open", "warehouse", "all"), default="all")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--enc-layers", type=int, default=3)
    p.add_argument("--dec-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num-modes", type=int, default=6)
    p.add_argument("--weights", default="{}", help="JSON overrides of loss weights")
    p.add_argument("--joint-assignment", action="store_true")
    a = p.parse_args(argv)
    print(json.dumps(train(a.dataset, a.output_dir, a.epochs, a.batch_size, a.lr, json.loads(a.weights), a.seed,
                           a.device, a.env, a.d_model, a.enc_layers, a.dec_layers, a.dropout, a.num_modes,
                           a.weight_decay, a.joint_assignment), indent=2))


if __name__ == "__main__":
    main()
