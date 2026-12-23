"""Train the Task 4 v2 belief Transformer (xinti fix 2026-12-23).

Changes from ``trans_train.py`` (kept unchanged):
* position loss is the Euclidean error (ADE-like); the Gaussian NLL only
  trains the uncertainty head, on a detached mean;
* checkpoint selection uses validation ADE (mean of visible and invisible),
  not validation loss -- v1 picked epoch 1 because its NLL rose while ADE fell;
* an auxiliary pointer loss teaches each identity query which anonymous track
  is that teammate (label derived offline from the future label, never input);
* whole splits live on the device and are batched by index (much faster).
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .trans_assoc import associate, track_anchor
from .trans_dataset import TASK4_SCHEMA_VERSION
from .trans_model_v2 import TASK4_V2_MODEL_FORMAT, Task4BeliefTransformerV2


def _load(root, split):
    out = {}
    for name in ("inputs", "labels", "masks", "metadata"):
        with np.load(Path(root) / split / f"{name}.npz", allow_pickle=False) as f:
            out.update({k: f[k].copy() for k in f.files})
    return out


def prepare_split(dataset_root, split, env="all", dt=0.25):
    """Numpy arrays for model input, labels and offline bookkeeping."""
    a = _load(dataset_root, split)
    if env in ("open", "warehouse"):
        sel = a["input__layout_id"] == (1 if env == "warehouse" else 0)
        a = {k: v[sel] for k, v in a.items()}
    raw, hist = a["input__peer_observation_raw"], a["input__peer_history_valid_mask"]
    last_pos, last_vel, age, ok = track_anchor(raw, hist)
    h = hist.shape[-1]
    last_idx = np.clip(h - 1 - age, 0, h - 1)
    norm_seq = a["input__peer_observation"]
    last_norm = np.take_along_axis(norm_seq, last_idx[..., None, None].repeat(6, -1), axis=2)[:, :, 0]
    ego_pos = a["input__ego_state_raw"][:, -1, None, :3]
    offset = np.where(ok[..., None], (last_pos - ego_pos) / 5.0, 0.0)
    assoc = associate(raw, hist, a["label__future_peer_position"], dt)
    P = raw.shape[1]
    ptr_target = np.where(assoc >= 0, assoc, P)
    ptr_valid = (a["mask__visible_peer_label_valid"] | a["mask__invisible_peer_label_valid"]).any(-1)
    return {
        "ego_history": a["input__ego_state"].astype(np.float32),
        "ego_valid": a["input__ego_history_valid_mask"].astype(bool),
        "peer_history": norm_seq.astype(np.float32),
        "peer_valid": hist.astype(bool),
        "peer_visible": a["input__peer_visible_mask"].astype(bool),
        "track_last_norm": last_norm.astype(np.float32),
        "track_offset": offset.astype(np.float32),
        "track_last_pos": last_pos.astype(np.float32),
        "track_last_vel": last_vel.astype(np.float32),
        "track_age": age.astype(np.int64),
        "track_ok": ok.astype(bool),
        "station_pos": a["input__station_positions"].astype(np.float32),
        "station_done": a["input__station_completed"].astype(bool),
        "schedule_prior": a["input__schedule_prior"].astype(np.float32),
        "prior_pos": a["input__schedule_prior_raw"][..., :3].astype(np.float32),
        "layout_id": a["input__layout_id"].astype(np.int64),
        # labels / bookkeeping (not model inputs)
        "future_pos": np.nan_to_num(a["label__future_peer_position"]).astype(np.float32),
        "vis_mask": a["mask__visible_peer_label_valid"].astype(bool),
        "inv_mask": a["mask__invisible_peer_label_valid"].astype(bool),
        "intent_class": a["label__intent_class"].astype(np.int64),
        "intent_mask": a["mask__intent_class_valid"].astype(bool),
        "ptr_target": ptr_target.astype(np.int64),
        "ptr_valid": ptr_valid,
        "assoc": assoc,
        "_raw_prior": a["input__schedule_prior_raw"],
        "_seed": a["meta__seed"].astype(np.int64),
        "_episode": a["meta__episode_id"],
        "_observer": a["meta__observer_index"].astype(np.int64),
        "_anchor_t": a["meta__anchor_time_s"].astype(np.float64),
        "_condition": a["meta__source_condition"],
        "_strategy": a["meta__source_strategy"],
    }


MODEL_KEYS = ("ego_history", "ego_valid", "peer_history", "peer_valid", "peer_visible",
              "track_last_norm", "track_offset", "track_last_pos", "track_last_vel", "track_age",
              "track_ok", "station_pos", "station_done", "schedule_prior", "prior_pos", "layout_id")
LABEL_KEYS = ("future_pos", "vis_mask", "inv_mask", "intent_class", "intent_mask", "ptr_target", "ptr_valid")


def to_device(arrays, dev):
    return {k: torch.from_numpy(np.ascontiguousarray(arrays[k])).to(dev) for k in MODEL_KEYS + LABEL_KEYS}


def batches(t, batch_size, shuffle, gen=None):
    n = t["ego_history"].shape[0]
    order = torch.randperm(n, generator=gen, device="cpu") if shuffle else torch.arange(n)
    for s in range(0, n, batch_size):
        idx = order[s:s + batch_size].to(t["ego_history"].device)
        yield {k: v[idx] for k, v in t.items()}


def losses(out, b, w):
    err = torch.linalg.vector_norm(out["position"] - b["future_pos"], dim=-1)   # (B,R,F)
    def mmean(x, m):
        return (x * m).sum() / m.sum().clamp(min=1)
    l_vis, l_inv = mmean(err, b["vis_mask"]), mmean(err, b["inv_mask"])
    lab = b["vis_mask"] | b["inv_mask"]
    mu = out["position"].detach()
    var = torch.exp(2 * out["log_std"])
    nll = 0.5 * ((mu - b["future_pos"]).square() / var + 2 * out["log_std"] + math.log(2 * math.pi))
    l_nll = mmean(nll.mean(-1), lab)
    im = b["intent_mask"]
    l_int = F.cross_entropy(out["intent_logits"][im], b["intent_class"][im]) if im.any() else err.sum() * 0
    pm = b["ptr_valid"]
    l_ptr = F.cross_entropy(out["pointer_logits"][pm], b["ptr_target"][pm]) if pm.any() else err.sum() * 0
    total = l_vis + w["inv"] * l_inv + w["intent"] * l_int + w["ptr"] * l_ptr + w["nll"] * l_nll
    return total, dict(vis=l_vis.item(), inv=l_inv.item(), intent=l_int.item(), ptr=l_ptr.item(), nll=l_nll.item())


@torch.no_grad()
def predict(model, t, batch_size=1024):
    model.eval()
    pos, logits, ptr, log_std = [], [], [], []
    for b in batches(t, batch_size, False):
        o = model(b)
        pos.append(o["position"].cpu()); logits.append(o["intent_logits"].cpu())
        ptr.append(o["pointer_logits"].cpu()); log_std.append(o["log_std"].cpu())
    return dict(position=torch.cat(pos).numpy(), intent_logits=torch.cat(logits).numpy(),
                pointer_logits=torch.cat(ptr).numpy(), log_std=torch.cat(log_std).numpy())


def validate(model, t):
    p = predict(model, t)
    fp = t["future_pos"].cpu().numpy()
    err = np.linalg.norm(p["position"] - fp, axis=-1)
    vm, im = t["vis_mask"].cpu().numpy(), t["inv_mask"].cpu().numpy()
    imask = t["intent_mask"].cpu().numpy(); ic = t["intent_class"].cpu().numpy()
    pm = t["ptr_valid"].cpu().numpy(); pt = t["ptr_target"].cpu().numpy()
    vis, inv = float(err[vm].mean()), float(err[im].mean())
    return dict(val_visible_ade=vis, val_invisible_ade=inv, val_score=0.5 * (vis + inv),
                val_intent_acc=float((p["intent_logits"].argmax(-1)[imask] == ic[imask]).mean()),
                val_pointer_acc=float((p["pointer_logits"].argmax(-1)[pm] == pt[pm]).mean()))


def train(dataset_root, output_dir, epochs=40, batch_size=256, lr=3e-4, lambda_inv=1.0,
          lambda_intent=0.5, lambda_ptr=0.5, lambda_nll=0.1, seed=42, device="auto", env="all",
          d_model=128, num_layers=2, dropout=0.1):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    split_cfg = json.loads((Path(dataset_root) / "split_config.json").read_text())
    dt = float(split_cfg["dt_s"])
    tr = to_device(prepare_split(dataset_root, "train", env, dt), dev)
    va = to_device(prepare_split(dataset_root, "validation", env, dt), dev)
    cfg = dict(d_model=d_model, nhead=4, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
               dim_feedforward=2 * d_model, dropout=dropout,
               history_length=int(tr["ego_history"].shape[1]),
               prediction_horizon=int(tr["future_pos"].shape[2]),
               peer_capacity=int(tr["peer_history"].shape[1]),
               station_count=int(tr["station_pos"].shape[1]), dt_s=dt)
    model = Task4BeliefTransformerV2(**cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(tr["ego_history"].shape[0] / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    w = dict(inv=lambda_inv, intent=lambda_intent, ptr=lambda_ptr, nll=lambda_nll)
    norm = json.loads((Path(dataset_root) / "normalization.json").read_text())
    gen = torch.Generator().manual_seed(seed)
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
        vm = validate(model, va)
        rec = {"epoch": epoch, **{f"train_{k}": v / nb for k, v in agg.items()}, **vm}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        ck = dict(format=TASK4_V2_MODEL_FORMAT, schema_version=TASK4_SCHEMA_VERSION, model_config=cfg,
                  normalization=norm["statistics"], seed=seed, epoch=epoch, val_metrics=vm,
                  state_dict=model.state_dict())
        torch.save(ck, out_dir / "last.pt")
        if vm["val_score"] < best:
            best, best_epoch = vm["val_score"], epoch
            torch.save(ck, out_dir / "best.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    config = dict(dataset_root=str(Path(dataset_root).resolve()), epochs=epochs, batch_size=batch_size,
                  learning_rate=lr, loss_weights=w, seed=seed, device=str(dev), env=env,
                  selection="validation mean(visible ADE, invisible ADE)", model_config=cfg,
                  train_windows=int(tr["ego_history"].shape[0]), validation_windows=int(va["ego_history"].shape[0]),
                  model_format=TASK4_V2_MODEL_FORMAT, schema_version=TASK4_SCHEMA_VERSION)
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
    p.add_argument("--lambda-inv", type=float, default=1.0)
    p.add_argument("--lambda-intent", type=float, default=0.5)
    p.add_argument("--lambda-ptr", type=float, default=0.5)
    p.add_argument("--lambda-nll", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--env", choices=("open", "warehouse", "all"), default="all")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    a = p.parse_args(argv)
    print(json.dumps(train(a.dataset, a.output_dir, a.epochs, a.batch_size, a.lr, a.lambda_inv,
                           a.lambda_intent, a.lambda_ptr, a.lambda_nll, a.seed, a.device, a.env,
                           a.d_model, a.num_layers, a.dropout), indent=2))


if __name__ == "__main__":
    main()
