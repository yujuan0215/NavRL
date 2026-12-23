"""E4 'neon' belief visualisation (xinti 2026-12-23).

Same three panels and the same data as viz_belief.py, restyled for talks:
  GROUND TRUTH  - spectator view, glowing trails, station state
  SENSOR        - what the observer really has: 160 deg / 4 m cone with a
                  radial glow, anonymous tracks (solid = in view, ring = memory)
  BELIEF        - v3 posterior as a probability heat field per teammate
                  (mixture of all track/no-track components over the next 2 s),
                  the mean path, and a HUD with the top intents as bars.
A collision in the episode is marked with a shock-wave flash.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle, Wedge, Circle, FancyBboxPatch
from PIL import Image

from .viz_belief import load, FOV_DEG, FOV_RANGE

BG, PANEL, GRID, TXT, DIM = "#04060c", "#070c18", "#101a2e", "#a9c1dd", "#4a5d78"
NEON = ["#00e5ff", "#ff2e88", "#7cff4f", "#b98cff"]
AMBER, DONE = "#ffb547", "#1f6f6a"
XL, YL = (-8.2, 8.2), (-5.8, 5.8)
GX, GY = np.meshgrid(np.linspace(*XL, 200), np.linspace(*YL, 142))
SHELVES = [(x, y, 2.4, 1.0) for y in (-3.9, -1.3, 1.3, 3.9) for x in (-4.0, 0.0, 4.0)]


def glow_point(ax, xy, color, core=70, z=6):
    for s, a in ((1400, .05), (650, .10), (260, .22)):
        ax.scatter(*xy, s=s, color=color, alpha=a, lw=0, zorder=z)
    ax.scatter(*xy, s=core, color=color, edgecolors="white", linewidths=1.2, zorder=z + 1)


def glow_line(ax, xy, color, lw=2.0, fade=True, z=4):
    if len(xy) < 2:
        return
    seg = np.stack([xy[:-1], xy[1:]], 1)
    a = np.linspace(0.05, 1, len(seg)) if fade else np.ones(len(seg))
    rgb = np.array(to_rgb(color))
    for w, k in ((lw * 5, .07), (lw * 2.5, .18), (lw, 1.0)):
        cols = np.concatenate([np.tile(rgb, (len(seg), 1)), (a * k)[:, None]], 1)
        ax.add_collection(LineCollection(seg, colors=cols, linewidths=w, capstyle="round", zorder=z))


def base(ax, title, sub, shelves, stations, done):
    ax.clear()
    ax.set_facecolor(PANEL)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#1a2a44"); s.set_linewidth(1.2)
    for g in np.arange(-8, 9, 1.0):
        ax.axvline(g, color=GRID, lw=.5, zorder=0)
    for g in np.arange(-5, 6, 1.0):
        ax.axhline(g, color=GRID, lw=.5, zorder=0)
    for x, y, sx, sy in shelves:
        ax.add_patch(Rectangle((x - sx / 2 - .08, y - sy / 2 - .08), sx + .16, sy + .16, fc="none", ec="#2f6fb0", lw=3, alpha=.25, zorder=1))
        ax.add_patch(Rectangle((x - sx / 2, y - sy / 2), sx, sy, fc="#111c30", ec="#4f8fd0", lw=1, zorder=1))
        for k in range(1, 4):
            xx = x - sx / 2 + k * sx / 4
            ax.plot([xx, xx], [y - sy / 2 + .1, y + sy / 2 - .1], color="#1f3354", lw=.8, zorder=1)
    for (x, y), d in zip(stations, done):
        if d:
            ax.scatter(x, y, marker="D", s=40, color=DONE, edgecolors="#3fb5aa", lw=.8, zorder=2)
        else:
            ax.scatter(x, y, marker="D", s=260, color=AMBER, alpha=.12, lw=0, zorder=2)
            ax.scatter(x, y, marker="D", s=55, color=AMBER, edgecolors="#fff3d6", lw=.8, zorder=2)
    ax.text(XL[0] + .25, YL[1] - .45, title, color="white", fontsize=12, weight="bold", family="monospace", va="top", zorder=20)
    ax.text(XL[0] + .25, YL[1] - 1.05, sub, color=TXT, fontsize=8.5, family="monospace", va="top", zorder=20)


def fov(ax, ego, color):
    for r, a in ((FOV_RANGE, .05), (FOV_RANGE * .8, .05), (FOV_RANGE * .6, .06), (FOV_RANGE * .4, .07), (FOV_RANGE * .2, .08)):
        ax.add_patch(Wedge(ego, r, -FOV_DEG / 2, FOV_DEG / 2, color=color, alpha=a, lw=0, zorder=3))
    for ang in (-FOV_DEG / 2, FOV_DEG / 2):
        e = ego + FOV_RANGE * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        glow_line(ax, np.stack([ego, e]), color, lw=1.0, fade=False, z=3)
    ax.add_patch(Wedge(ego, FOV_RANGE, -FOV_DEG / 2, FOV_DEG / 2, width=.04, color=color, alpha=.6, lw=0, zorder=3))


def heat(comps, color):
    """comps: [(weight, mu (F,2), sd (F,2))] -> RGBA image of the time-integrated density."""
    d = np.zeros_like(GX)
    for w, mu, sd in comps:
        if w < 0.01:
            continue
        for f in range(len(mu)):
            sx, sy = max(sd[f, 0], .12), max(sd[f, 1], .12)
            d += w * np.exp(-.5 * (((GX - mu[f, 0]) / sx) ** 2 + ((GY - mu[f, 1]) / sy) ** 2)) / (sx * sy)
    if d.max() <= 0:
        return None
    d = (d / d.max()) ** .55
    img = np.zeros(GX.shape + (4,))
    img[..., :3] = to_rgb(color)
    img[..., 3] = .85 * d * (d > .04)
    return img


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
    idx = np.flatnonzero(keep)
    seq = [(int(i), float(anchors[i])) for i in idx]
    # windows stop 2 s before the end (labels need the future); keep the truth running to the
    # end with the last belief, whose 2 s forecast covers exactly that tail
    t_end = float(raw['t'][-1]) if t1 is None else min(float(raw['t'][-1]), t1)
    while seq and seq[-1][1] + .25 <= t_end + 1e-6:
        seq.append((seq[-1][0], seq[-1][1] + .25))
    n_uav = truth.shape[1]
    others = [u for u in range(n_uav) if u != observer]
    P, K, ks = t["track_last_pos"].shape[1], p["modes"].shape[2], len(stations)
    w_all = torch.from_numpy(p["pointer_logits"]).softmax(-1).numpy()
    pi_all = torch.from_numpy(p["mode_logits"]).softmax(-1).numpy()
    it_all = torch.from_numpy(p["intent_logits"]).softmax(-1).numpy()
    label = lambda c: names[c] if c < ks else ("IDLE" if c == ks else "HOME")
    out_o = meta["outcome"]
    crash_t, crash_pair = None, None
    if out_o.get("uav_to_uav_collision"):
        kk = len(times) - 1
        dd = np.linalg.norm(truth[kk][:, None] - truth[kk][None], axis=-1) + np.eye(n_uav) * 99
        crash_pair = np.unravel_index(dd.argmin(), dd.shape)
        crash_t = float(times[kk])
    env = "WAREHOUSE" if warehouse else "OPEN FIELD"
    cond = "D+S" if "/D+S/" in str(meta.get("_trace", "")) else ""

    fig = plt.figure(figsize=(19.2, 6.3), facecolor=BG)
    axes = [fig.add_axes([.012 + i * .3293, .09, .318, .76]) for i in range(3)]
    hud = fig.add_axes([.012, .015, .976, .05]); hud.axis("off")

    def frame(fi):
        i, ta = seq[fi]
        tb = float(anchors[i])
        k = int(np.argmin(np.abs(times - ta)))
        done = raw["station_completed"][k]
        ego = truth[k, observer]
        col = NEON[observer]
        fig.texts.clear()
        fig.text(.012, .945, "SEEING WITHOUT TALKING", color="white", fontsize=17, weight="bold", family="monospace")
        fig.text(.012, .9, f"multi-UAV belief under partial observation  ·  {env} {cond}  ·  seed {out_o['seed']}  ·  no communication",
                 color=TXT, fontsize=10, family="monospace")
        fig.text(.988, .925, f"t = {ta:05.2f} s", color=col, fontsize=18, weight="bold", family="monospace", ha="right")
        # ---- truth
        ax = axes[0]
        base(ax, "GROUND TRUTH", "spectator only - never given to the UAVs", shelves, stations, done)
        k0 = max(0, k - 250)
        for u in range(n_uav):
            glow_line(ax, truth[k0:k + 1:4, u], NEON[u], lw=1.8)
            glow_point(ax, truth[k, u], NEON[u])
            ax.text(*(truth[k, u] + [.3, .3]), f"UAV{u+1}", color=NEON[u], fontsize=9, weight="bold", family="monospace", zorder=9)
        # ---- sensor
        ax = axes[1]
        base(ax, f"UAV{observer+1} SENSOR", "160 deg / 4 m cone  ·  anonymous tracks, no IDs", shelves, stations, done)
        fov(ax, ego, col)
        glow_line(ax, truth[k0:k + 1:4, observer], col, lw=1.8)
        glow_point(ax, ego, col)
        for j in range(P):
            if not t["track_ok"][i, j]:
                continue
            pos = t["track_last_pos"][i, j, :2]
            vel = t["track_last_vel"][i, j, :2]
            vis = bool(t["peer_visible"][i, j])
            age = t["track_age"][i, j] * .25
            if vis:
                glow_point(ax, pos, "#ffffff", core=60)
            else:
                ax.add_patch(Circle(pos, .28, fill=False, ec="#c8d6ea", lw=1.4, ls=(0, (2, 2)), zorder=6))
            ax.annotate("", pos + vel, pos, arrowprops=dict(arrowstyle="-|>", color="#e8f0ff", lw=1.3), zorder=7)
            ax.text(*(pos + [.32, -.55]), f"#{j}" + ("" if vis else f"  {age:.1f}s ago"), color="#e8f0ff",
                    fontsize=8.5, family="monospace", zorder=8)
        # ---- belief
        ax = axes[2]
        base(ax, f"UAV{observer+1} BELIEF", "v3 posterior over the next 2 s" + (f"  ·  made at t={tb:.2f}s" if ta - tb > 1e-6 else ""), shelves, stations, done)
        glow_point(ax, ego, col)
        for r, u in enumerate(others):
            c = NEON[u]
            w = w_all[i, r]
            comps = []
            for j in range(P):
                if t["track_ok"][i, j]:
                    comps.append((w[j], p["track_traj"][i, j, :, :2], np.exp(p["track_log_std"][i, j])))
            for m in range(K):
                comps.append((w[P] * pi_all[i, r, m], p["modes"][i, r, m, :, :2], np.exp(p["mode_log_std"][i, r, m])))
            img = heat(comps, c)
            if img is not None:
                ax.imshow(img, extent=(*XL, *YL), origin="lower", interpolation="bilinear", zorder=4)
            mean = p["position"][i, r, :, :2]
            glow_line(ax, mean, c, lw=1.6, fade=True, z=5)
            ax.scatter(*mean[-1], marker="x", s=70, color=c, lw=2, zorder=6)
            # HUD bars
            y0 = -3.55 - .72 * r
            if r == 0:
                ax.add_patch(Rectangle((XL[0] + .1, -5.65), 9.6, 2.6, fc=PANEL, ec="#22324d", alpha=.88, lw=.8, zorder=19))
            top3 = np.argsort(-it_all[i, r])[:3]
            ax.text(XL[0] + .25, y0 + .18, f"UAV{u+1}", color=c, fontsize=9, weight="bold", family="monospace", zorder=21, va="center")
            for q, cc in enumerate(top3):
                pr = float(it_all[i, r, cc]); x0 = XL[0] + 1.45 + q * 2.75
                ax.add_patch(Rectangle((x0, y0), .9, .36, fc="#0d1526", ec="#22324d", lw=.6, zorder=20))
                ax.add_patch(Rectangle((x0, y0), .9 * pr, .36, fc=c, alpha=.85 if q == 0 else .4, lw=0, zorder=21))
                ax.text(x0 + .98, y0 + .18, f"{label(cc)} {pr:.0%}", color="white" if q == 0 else TXT,
                        fontsize=7.5, family="monospace", va="center", zorder=22)
        # ---- collision flash
        if crash_t is not None and ta >= crash_t - 1.2:
            ph = (ta - (crash_t - 1.2)) / 1.2
            cxy = truth[k, list(crash_pair)].mean(0)
            for a_ in axes:
                for rr in (.4, .8, 1.3):
                    a_.add_patch(Circle(cxy, rr * (0.5 + ph), fill=False, ec="#ff3355", lw=2.5, alpha=max(0, .9 - .5 * rr), zorder=15))
                a_.text(cxy[0], cxy[1] + 1.4, "COLLISION" if ph > .85 else "CONFLICT", color="#ff3355", fontsize=13,
                        weight="bold", family="monospace", ha="center", zorder=16)
        # ---- timeline
        hud.clear(); hud.axis("off"); hud.set_xlim(0, 1); hud.set_ylim(0, 1)
        T = float(times[-1])
        hud.add_patch(FancyBboxPatch((0, .35), 1, .3, boxstyle="round,pad=0,rounding_size=.15", fc="#0d1526", ec="#22324d"))
        hud.add_patch(FancyBboxPatch((0, .35), ta / T, .3, boxstyle="round,pad=0,rounding_size=.15", fc=col, ec="none", alpha=.85))
        if crash_t is not None:
            hud.plot([crash_t / T] * 2, [.15, .85], color="#ff3355", lw=2)
        hud.text(1, .9, f"{int(done.sum())}/{ks} stations served", color=TXT, fontsize=9, family="monospace", ha="right", va="bottom")
        return []

    for s in stills:
        frame(int(np.argmin(np.abs(np.array([q[1] for q in seq]) - s))))
        fig.savefig(str(out).replace(".gif", f"_t{s:05.1f}.png"), dpi=120, facecolor=BG)
    frames = []
    for fi in range(len(seq)):
        frame(fi)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).resize((1440, 472), Image.LANCZOS)
        frames.append(im.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG))
    hold = [frames[-1]] * int(fps * 1.5)
    frames[0].save(out, save_all=True, append_images=frames[1:] + hold, duration=int(1000 / fps), loop=0, optimize=False)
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
