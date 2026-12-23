"""E4 three-panel belief visualisation (xinti 2026-12-23).

Left   - ground truth (spectator only): every UAV, trails, station state.
Middle - what the chosen observer actually has: own pose, 160 deg / 4 m
         field of view, anonymous tracks (filled = in view now, hollow =
         remembered, label = seconds since last seen).
Right  - the v3 belief: for each teammate (coloured by roster identity), the
         mixture over "it is track j" (track trajectories) and "no track"
         (prior-anchored modes), drawn with opacity = probability, a 1-sigma
         ellipse on the most likely component, and the top-3 intent stations.

Input windows come from the Task 4 dataset (same features the model sees);
truth is read from the raw trace only for the left panel.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle, Wedge, Ellipse

from .trans_model_v3 import load_task4_v3_checkpoint
from .trans_train_v3 import predict, prepare_split, to_device

UAV_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
FOV_DEG, FOV_RANGE = 160.0, 4.0


def _subset(t, sel):
    return {k: v[sel] for k, v in t.items()}


def load(dataset, split, trace_npz, observer, checkpoint, device):
    trace_npz = Path(trace_npz)
    episode = str(trace_npz.with_suffix(""))
    t = prepare_split(dataset, split)
    eps = np.array([str(e) for e in t["_episode"]])
    sel = np.flatnonzero((np.char.find(eps.astype(str), episode.split("/raw/")[-1]) >= 0) & (t["_observer"] == observer))
    if not len(sel):
        raise ValueError(f"no windows for {episode} observer {observer}")
    t = _subset(t, sel[np.argsort(t["_anchor_t"][sel])])
    dev = torch.device(device)
    model, ck = load_task4_v3_checkpoint(checkpoint, dev)
    p = predict(model, to_device(t, dev))
    raw = dict(np.load(trace_npz))
    meta = json.loads(trace_npz.with_suffix(".json").read_text())
    return t, p, raw, meta


def render(t, p, raw, meta, observer, out, t0=None, t1=None, stills=()):
    stations = np.asarray(meta["stations"])[:, :2]
    # warehouse shelves (benchmark/config/scenario/reference.yaml: shelf_x, shelf_y, shelf_size)
    mc = json.dumps(meta.get("method_config", {}))
    shelves = ([(x, y, 2.4, 1.0) for y in (-3.9, -1.3, 1.3, 3.9) for x in (-4.0, 0.0, 4.0)]
               if ("nominal_astar" in mc or "warehouse" in mc) else [])
    names = meta.get("station_ids") or [f"S{i+1:02d}" for i in range(len(stations))]
    times = raw["t"]
    anchors = t["_anchor_t"]
    keep = np.ones(len(anchors), bool)
    if t0 is not None:
        keep &= anchors >= t0
    if t1 is not None:
        keep &= anchors <= t1
    idx = np.flatnonzero(keep)
    n_uav = raw["truth"].shape[1]
    others = [u for u in range(n_uav) if u != observer]
    P = t["track_last_pos"].shape[1]
    K = p["modes"].shape[2]
    k_st = len(stations)
    w_all = torch.from_numpy(p["pointer_logits"]).softmax(-1).numpy()
    pi_all = torch.from_numpy(p["mode_logits"]).softmax(-1).numpy()
    intent_all = torch.from_numpy(p["intent_logits"]).softmax(-1).numpy()
    label = lambda c: names[c] if c < k_st else ("idle" if c == k_st else "home")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, title in zip(axes, ("Ground truth (spectator only)", f"UAV{observer+1} observation", f"UAV{observer+1} belief (v3)")):
        ax.set_title(title, fontsize=11)

    def setup(ax):
        ax.clear()
        ax.set_xlim(-8, 8); ax.set_ylim(-5.6, 5.6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for x, y, sx, sy in shelves:
            ax.add_patch(Rectangle((x - sx / 2, y - sy / 2), sx, sy, color="#8c8c8c", alpha=0.55, ec="none", zorder=0))

    def frame(fi):
        i = idx[fi]
        ta = anchors[i]
        k = int(np.argmin(np.abs(times - ta)))
        done = raw["station_completed"][k]
        ego = raw["truth"][k, observer, :2]
        for a, title in zip(axes, ("Ground truth (spectator only)", f"UAV{observer+1} observation", f"UAV{observer+1} belief (v3)")):
            setup(a)
            a.set_title(title, fontsize=11)
            a.scatter(stations[:, 0], stations[:, 1], marker="s", s=60, c=["#bbbbbb" if d else "#ffd27f" for d in done],
                      edgecolors="#666", zorder=1)
        axes[0].text(-7.8, 5.1, f"t = {ta:5.2f} s", fontsize=10)
        # left: truth
        k0 = max(0, k - 160)
        for u in range(n_uav):
            tr = raw["truth"][k0:k + 1, u, :2]
            axes[0].plot(tr[:, 0], tr[:, 1], color=UAV_COLORS[u], lw=1, alpha=0.5)
            axes[0].scatter(*tr[-1], color=UAV_COLORS[u], s=80, edgecolors="k", zorder=3)
            axes[0].text(tr[-1, 0] + 0.2, tr[-1, 1] + 0.2, f"UAV{u+1}", fontsize=8, color=UAV_COLORS[u])
        # middle: observation
        ax = axes[1]
        ax.add_patch(Wedge(ego, FOV_RANGE, -FOV_DEG / 2, FOV_DEG / 2, color="#9ecae1", alpha=0.35))
        ax.scatter(*ego, color=UAV_COLORS[observer], s=90, edgecolors="k", zorder=3)
        for j in range(P):
            if not t["track_ok"][i, j]:
                continue
            pos = t["track_last_pos"][i, j, :2]
            age = t["track_age"][i, j] * 0.25
            vis = bool(t["peer_visible"][i, j])
            ax.scatter(*pos, s=80, facecolors="#444" if vis else "none", edgecolors="#444", zorder=3)
            ax.arrow(pos[0], pos[1], t["track_last_vel"][i, j, 0], t["track_last_vel"][i, j, 1], head_width=0.12, color="#444")
            ax.text(pos[0] + 0.2, pos[1] - 0.45, f"track {j}" + ("" if vis else f"  ({age:.2f}s ago)"), fontsize=8)
        ax.text(-7.8, -5.3, "teammate IDs are not observed", fontsize=8, color="#666")
        # right: belief
        ax = axes[2]
        ax.scatter(*ego, color=UAV_COLORS[observer], s=90, edgecolors="k", zorder=3)
        for r, u in enumerate(others):
            c = UAV_COLORS[u]
            w = w_all[i, r]
            for j in range(P):
                if w[j] > 0.03 and t["track_ok"][i, j]:
                    tr = p["track_traj"][i, j, :, :2]
                    ax.plot(tr[:, 0], tr[:, 1], color=c, lw=2.5, alpha=float(min(1, w[j])))
            for m in range(K):
                pm = w[P] * pi_all[i, r, m]
                if pm > 0.03:
                    tr = p["modes"][i, r, m, :, :2]
                    ax.plot(tr[:, 0], tr[:, 1], color=c, lw=1.5, ls="--", alpha=float(min(1, pm)))
                    ax.scatter(*tr[-1], color=c, s=25, alpha=float(min(1, pm)))
            comp = np.concatenate([w[:P], w[P] * pi_all[i, r]])
            top = int(comp.argmax())
            if top < P:
                mu, ls = p["track_traj"][i, top, -1, :2], p["track_log_std"][i, top, -1]
            else:
                mu, ls = p["modes"][i, r, top - P, -1, :2], p["mode_log_std"][i, r, top - P, -1]
            sd = np.exp(ls)
            ax.add_patch(Ellipse(mu, 2 * sd[0], 2 * sd[1], fill=False, color=c, lw=1.2))
            ax.scatter(*p["position"][i, r, 0, :2], marker="x", color=c, s=60, zorder=4)
            top3 = np.argsort(-intent_all[i, r])[:3]
            txt = "  ".join(f"{label(cc)} {intent_all[i, r, cc]:.2f}" for cc in top3)
            ax.text(-7.8, 5.1 - 0.55 * r, f"UAV{u+1}: " + txt, fontsize=8, color=c)
        ax.text(-7.8, -5.3, "solid = it is a track, dashed = no-track modes, opacity = probability", fontsize=7, color="#666")
        return []

    for s in stills:
        fi = int(np.argmin(np.abs(anchors[idx] - s)))
        frame(fi)
        fig.savefig(str(out).replace(".gif", f"_t{s:05.1f}.png"), dpi=110, bbox_inches="tight")
    anim = FuncAnimation(fig, frame, frames=len(idx), blit=False)
    anim.save(out, writer=PillowWriter(fps=8), dpi=70)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--trace-npz", required=True)
    ap.add_argument("--observer", type=int, default=0)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--stills", default="", help="comma-separated times for PNG stills")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    t, p, raw, meta = load(a.dataset, a.split, a.trace_npz, a.observer, a.checkpoint, a.device)
    stills = [float(x) for x in a.stills.split(",") if x]
    render(t, p, raw, meta, a.observer, a.out, a.t0, a.t1, stills)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
