"""E4 belief visualisation, publication style (xinti 2026-12-23).

Same data as viz_belief.py / viz_neon.py, drawn as a paper figure:
  (a) ground truth (spectator only), (b) the observer's sensor data
  (160 deg / 4 m, anonymous tracks), (c) the v3 belief over the next 2 s as
  50 % / 90 % highest-density regions per teammate, (d) top-3 intent
  probabilities per teammate. White background, colour-blind safe palette.
"""

import argparse
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Wedge, Circle, Patch
from PIL import Image

from .viz_belief import load, FOV_DEG, FOV_RANGE

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": .7,
                     "xtick.major.width": .6, "ytick.major.width": .6,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # Okabe-Ito
INK, GRAY, SHELF_FC, SHELF_EC = "#222222", "#777777", "#e6e6e6", "#a6a6a6"
XL, YL = (-8.2, 8.2), (-5.8, 5.8)
GX, GY = np.meshgrid(np.linspace(*XL, 246), np.linspace(*YL, 174))
SHELVES = [(x, y, 2.4, 1.0) for y in (-3.9, -1.3, 1.3, 3.9) for x in (-4.0, 0.0, 4.0)]


def base(ax, title, shelves, stations, done, ylab=True):
    ax.clear()
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal")
    ax.set_xticks(range(-8, 9, 4)); ax.set_yticks(range(-4, 5, 4))
    ax.tick_params(length=2.5, pad=1.5, colors="#444444")
    if not ylab:
        ax.set_yticklabels([])
    for s in ax.spines.values():
        s.set_color("#555555")
    ax.set_title(title, fontsize=10, loc="left", pad=4, color=INK)
    for x, y, sx, sy in shelves:
        ax.add_patch(Rectangle((x - sx / 2, y - sy / 2), sx, sy, fc=SHELF_FC, ec=SHELF_EC, lw=.6, zorder=1))
    for (x, y), d in zip(stations, done):
        if d:
            ax.scatter(x, y, marker="s", s=14, color="#bbbbbb", lw=0, zorder=2)
        else:
            ax.scatter(x, y, marker="s", s=22, facecolor="white", edgecolor=INK, lw=.8, zorder=2)


def hdr(comps):
    """Time-integrated mixture density; returns (density, level90, level50)."""
    d = np.zeros_like(GX)
    for w, mu, sd in comps:
        if w < 0.01:
            continue
        for f in range(len(mu)):
            sx, sy = max(sd[f, 0], .12), max(sd[f, 1], .12)
            d += w * np.exp(-.5 * (((GX - mu[f, 0]) / sx) ** 2 + ((GY - mu[f, 1]) / sy) ** 2)) / (sx * sy)
    if d.sum() <= 0:
        return None
    v = np.sort(d.ravel())[::-1]
    c = np.cumsum(v) / v.sum()
    return d, v[np.searchsorted(c, .9)], v[np.searchsorted(c, .5)]


def render(t, p, raw, meta, observer, out, t0=None, t1=None, stills=(), fps=10):
    stations = np.asarray(meta["stations"])[:, :2]
    names = meta.get("station_ids") or [f"S{i+1:02d}" for i in range(len(stations))]
    mc = json.dumps(meta.get("method_config", {}))
    warehouse = "nominal_astar" in mc or "warehouse" in mc
    shelves = SHELVES if warehouse else []
    times, truth = raw["t"], raw["truth"][..., :2]
    anchors = t["_anchor_t"]
    keep = np.ones(len(anchors), bool)
    if t0 is not None:
        keep &= anchors >= t0
    if t1 is not None:
        keep &= anchors <= t1
    seq = [(int(i), float(anchors[i])) for i in np.flatnonzero(keep)]
    t_end = float(times[-1]) if t1 is None else min(float(times[-1]), t1)
    while seq and seq[-1][1] + .25 <= t_end + 1e-6:  # last belief covers the final 2 s
        seq.append((seq[-1][0], seq[-1][1] + .25))
    n_uav = truth.shape[1]
    others = [u for u in range(n_uav) if u != observer]
    P, K, ks = t["track_last_pos"].shape[1], p["modes"].shape[2], len(stations)
    w_all = torch.from_numpy(p["pointer_logits"]).softmax(-1).numpy()
    pi_all = torch.from_numpy(p["mode_logits"]).softmax(-1).numpy()
    it_all = torch.from_numpy(p["intent_logits"]).softmax(-1).numpy()
    label = lambda c: names[c] if c < ks else ("idle" if c == ks else "home")
    out_o = meta["outcome"]
    crash_t, crash_xy = None, None
    if out_o.get("uav_to_uav_collision"):
        kk = len(times) - 1
        dd = np.linalg.norm(truth[kk][:, None] - truth[kk][None], axis=-1) + np.eye(n_uav) * 99
        a_, b_ = np.unravel_index(dd.argmin(), dd.shape)
        crash_t, crash_xy = float(times[kk]), truth[kk, [a_, b_]].mean(0)
    env = "warehouse" if warehouse else "open field"
    cond = ", D+S" if "/D+S/" in str(meta.get("_trace", "")) else ", D"
    T = float(times[-1])

    fig = plt.figure(figsize=(16, 5.2), facecolor="white")
    W = .245
    axes = [fig.add_axes([.035 + i * (W + .012), .17, W, .70]) for i in range(3)]
    axi = fig.add_axes([.835, .17, .15, .70])
    axt = fig.add_axes([.035, .065, .76, .025])

    handles = [Line2D([], [], marker="o", ls="", color=COL[u], ms=6, label=f"UAV{u+1}") for u in range(n_uav)]
    handles += [Line2D([], [], marker="s", ls="", mfc="white", mec=INK, ms=5, label="open station"),
                Line2D([], [], marker="s", ls="", color="#bbbbbb", ms=5, label="served station")]
    if shelves:
        handles.append(Patch(fc=SHELF_FC, ec=SHELF_EC, lw=.6, label="shelf"))
    handles += [Line2D([], [], marker="o", ls="", color=INK, ms=5, label="track (in view)"),
                Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="track (memory)"),
                Patch(fc=GRAY, alpha=.45, label="belief 50% HDR"), Patch(fc=GRAY, alpha=.18, label="belief 90% HDR"),
                Line2D([], [], color=GRAY, ls="--", lw=1.2, label="predicted mean")]
    if crash_t is not None:
        handles.append(Line2D([], [], marker="x", ls="", color="#c00000", ms=7, mew=1.8, label="collision"))

    def frame(fi):
        i, ta = seq[fi]
        tb = float(anchors[i])
        k = int(np.argmin(np.abs(times - ta)))
        done = raw["station_completed"][k]
        ego, col = truth[k, observer], COL[observer]
        k0 = max(0, k - 250)
        fig.texts.clear()
        for lg in fig.legends:
            lg.remove()
        fig.text(.035, .935, f"Belief of UAV{observer+1} under partial observation without communication  "
                 f"({env}{cond}, seed {out_o['seed']})", fontsize=11.5, color=INK, weight="semibold")
        fig.text(.985, .935, f"t = {ta:5.2f} s", fontsize=11.5, color=INK, ha="right", family="DejaVu Sans Mono")
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.03, -.005), ncol=len(handles), frameon=False,
                   fontsize=7.8, handletextpad=.3, columnspacing=1.1)
        # (a) truth
        ax = axes[0]
        base(ax, "(a) Ground truth (spectator only)", shelves, stations, done)
        for u in range(n_uav):
            ax.plot(*truth[k0:k + 1:4, u].T, color=COL[u], lw=1.0, alpha=.55, zorder=3)
            ax.scatter(*truth[k, u], s=34, color=COL[u], edgecolor="white", lw=.6, zorder=5)
            ax.text(*(truth[k, u] + [.28, .28]), f"{u+1}", color=COL[u], fontsize=8, weight="bold", zorder=6)
        if crash_t is not None and ta >= crash_t - .3:
            ax.scatter(*crash_xy, marker="x", s=60, color="#c00000", lw=1.8, zorder=7)
        # (b) sensor
        ax = axes[1]
        base(ax, f"(b) UAV{observer+1} observation (160°, 4 m, no IDs)", shelves, stations, done, ylab=False)
        ax.add_patch(Wedge(ego, FOV_RANGE, -FOV_DEG / 2, FOV_DEG / 2, fc=col, alpha=.10, ec="none", zorder=2))
        ax.add_patch(Wedge(ego, FOV_RANGE, -FOV_DEG / 2, FOV_DEG / 2, fill=False, ec=col, lw=.7, alpha=.7, zorder=2))
        ax.plot(*truth[k0:k + 1:4, observer].T, color=col, lw=1.0, alpha=.55, zorder=3)
        ax.scatter(*ego, s=34, color=col, edgecolor="white", lw=.6, zorder=5)
        for j in range(P):
            if not t["track_ok"][i, j]:
                continue
            pos, vel = t["track_last_pos"][i, j, :2], t["track_last_vel"][i, j, :2]
            vis = bool(t["peer_visible"][i, j])
            ax.scatter(*pos, s=24, facecolor=INK if vis else "white", edgecolor=INK, lw=.8, zorder=6)
            if np.linalg.norm(vel) > .05:
                ax.annotate("", pos + vel, pos, arrowprops=dict(arrowstyle="-|>,head_width=.18,head_length=.3",
                                                                color=INK, lw=.7), zorder=6)
            if not vis:
                ax.text(*(pos + [.25, -.5]), f"{t['track_age'][i, j] * .25:.1f} s", fontsize=7, color="#444444", zorder=7)
        # (c) belief
        ax = axes[2]
        sub = "" if ta - tb < 1e-6 else f", issued t={tb:.2f} s"
        base(ax, f"(c) UAV{observer+1} belief, next 2 s{sub}", shelves, stations, done, ylab=False)
        ax.scatter(*ego, s=34, color=col, edgecolor="white", lw=.6, zorder=5)
        for r, u in enumerate(others):
            c, w = COL[u], w_all[i, r]
            comps = [(w[j], p["track_traj"][i, j, :, :2], np.exp(p["track_log_std"][i, j]))
                     for j in range(P) if t["track_ok"][i, j]]
            comps += [(w[P] * pi_all[i, r, m], p["modes"][i, r, m, :, :2], np.exp(p["mode_log_std"][i, r, m]))
                      for m in range(K)]
            h = hdr(comps)
            if h is not None:
                d, l90, l50 = h
                ax.contourf(GX, GY, d, levels=[l90, l50], colors=[c], alpha=.18, zorder=3)
                ax.contourf(GX, GY, d, levels=[l50, d.max() + 1], colors=[c], alpha=.45, zorder=3)
                ax.contour(GX, GY, d, levels=[l90], colors=[c], linewidths=.6, alpha=.8, zorder=3)
            mean = p["position"][i, r, :, :2]
            ax.plot(*mean.T, color=c, ls="--", lw=1.2, zorder=4)
            ax.scatter(*mean[-1], marker="o", s=12, color=c, zorder=4)
        # (d) intent
        axi.clear()
        rows, ylabels, colors, probs = [], [], [], []
        y = 0
        for r, u in enumerate(others):
            top3 = np.argsort(-it_all[i, r])[:3]
            for q, cc in enumerate(top3):
                rows.append(y); probs.append(float(it_all[i, r, cc])); colors.append(COL[u])
                ylabels.append(label(cc)); y -= 1
            y -= 1.0
        axi.barh(rows, probs, height=.75, color=colors, alpha=.85)
        for yy, pr in zip(rows, probs):
            axi.text(pr + .02, yy, f"{pr:.2f}", va="center", fontsize=7, color="#333333")
        axi.set_yticks(rows); axi.set_yticklabels(ylabels, fontsize=7.5)
        axi.set_xlim(0, 1.18); axi.set_xticks([0, .5, 1]); axi.set_ylim(min(rows) - .7, 1.2)
        axi.tick_params(length=2.5, pad=1.5)
        for s in ("top", "right"):
            axi.spines[s].set_visible(False)
        for r, u in enumerate(others):
            axi.text(0, rows[3 * r] + .72, f"UAV{u+1}", color=COL[u], fontsize=8, weight="bold", ha="left", va="center")
        axi.set_title("(d) Intent, top-3 probability", fontsize=10, loc="left", pad=4, color=INK)
        # timeline
        axt.clear()
        axt.set_xlim(0, T); axt.set_ylim(0, 1); axt.set_yticks([])
        axt.barh(.5, T, height=1, color="#eeeeee", lw=0)
        axt.barh(.5, ta, height=1, color="#9a9a9a", lw=0)
        if crash_t is not None:
            axt.axvline(crash_t, color="#c00000", lw=1.2)
        for s in axt.spines.values():
            s.set_color("#999999"); s.set_linewidth(.5)
        axt.tick_params(axis="x", length=2, labelsize=7, pad=1)
        axt.text(T, 1.5, f"{int(done.sum())}/{ks} stations served", fontsize=7.5, ha="right", color="#444444")
        axt.text(0, 1.5, "episode time [s]", fontsize=7.5, color="#444444")

    for s in stills:
        frame(int(np.argmin(np.abs(np.array([q[1] for q in seq]) - s))))
        fig.savefig(str(out).replace(".gif", f"_t{s:05.1f}.png"), dpi=200, facecolor="white")
        fig.savefig(str(out).replace(".gif", f"_t{s:05.1f}.pdf"), facecolor="white")
    frames = []
    for fi in range(len(seq)):
        frame(fi)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).resize((1440, 468), Image.LANCZOS)
        frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * int(fps * 1.5),
                   duration=int(1000 / fps), loop=0)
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
    ap.add_argument("--stills", default="")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    t, p, raw, meta = load(a.dataset, a.split, a.trace_npz, a.observer, a.checkpoint, a.device)
    meta["_trace"] = a.trace_npz
    render(t, p, raw, meta, a.observer, a.out, a.t0, a.t1, [float(x) for x in a.stills.split(",") if x], a.fps)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
