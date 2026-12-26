"""Transformer predictions vs truth, two views (xinti 2026-12-25).

  ego  : first-person view of one observer (heading up, dark outside its sensor cone).
         For each teammate: predicted next-2 s path (neon dashed, the model's output),
         true next-2 s path (white), true position (grey x), and the model's top intent
         (station halo + text "U1 -> S06 62%", tick if it matches the teammate's real target).
  bird : 2x2 overhead, one panel per observer UAV: what THAT UAV's model predicts for its
         three teammates (dashed), against the true paths (white) everyone actually flew.

usage: viz_pred.py TRACE.json REPLAY.npz OUT.gif --mode ego|bird [--observer 0] [--step 0.5]
                   [--stills 20,43.5] [--fps 8]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from PIL import Image

BG, PANEL, GRID, TXT, DIM = "#04060c", "#03050b", "#101a2e", "#a9c1dd", "#4a5d78"
NEON = ["#00e5ff", "#ff2e88", "#7cff4f", "#b98cff"]
RED, DONE, AMBER, OK = "#ff3b3b", "#1f6f6a", "#ffb547", "#7cff4f"
FOV, RNG = 80.0, 4.0


def yaw_of(q):
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))


def intent_label(c, K):
    return f"S{c:02d}" if c < K else ("idle" if c == K else "return")


def true_intent(sel, done, u, K):
    s = int(sel[u])
    return s if 0 <= s < K and not done[s] else None


class Data:
    def __init__(self, trace, rep):
        self.j = json.load(open(trace)); self.raw = np.load(trace[:-5] + ".npz"); self.z = np.load(rep)
        self.st = np.asarray(self.j["stations"])[:, :2]; self.K = len(self.st)
        self.late = int(np.argmax([s.get("start_delay_s") or 0.0 for s in self.j["allocator_stats"]]))
        self.t = self.z["t"]; self.F = self.z["mean"].shape[3]

    def idx(self, t):
        return int(min(len(self.t) - 1, np.searchsorted(self.t, t)))

    def raw_idx(self, t):
        return int(min(len(self.raw["t"]) - 1, np.searchsorted(self.raw["t"], t)))


def to_ego(p, c, yaw):
    d = np.asarray(p, float) - c
    a = np.pi / 2 - yaw
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return d @ R.T


def glow_line(ax, xy, col, ls="-", lw=1.4, z=5):
    for w, a in ((lw * 4, .10), (lw * 2, .25), (lw, .95)):
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=w, alpha=a, ls=ls, zorder=z, solid_capstyle="round")


def draw_panel(ax, D, o, t, ego):
    i = D.idx(t); k = D.raw_idx(t); z = D.z; raw = D.raw
    me = raw["truth"][k, o, :2]; yaw = yaw_of(raw["ego"][k, o, 3:7])
    T = (lambda p: to_ego(p, me, yaw)) if ego else (lambda p: np.asarray(p, float))
    ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s_ in ax.spines.values():
        s_.set_color(GRID)
    if ego:
        ax.set_xlim(-7, 7); ax.set_ylim(-4, 8)
        for r, a in ((RNG, .15), (RNG * .6, .08)):
            ax.add_patch(Wedge((0, 0), r, 90 - FOV, 90 + FOV, color=NEON[o], alpha=a, lw=0, zorder=1))
    else:
        ax.set_xlim(-8.5, 8.5); ax.set_ylim(-6.2, 6.2)
        y0 = np.degrees(yaw)
        ax.add_patch(Wedge(tuple(me), RNG, y0 - FOV, y0 + FOV, color=NEON[o], alpha=.12, lw=0, zorder=1))
    done = z["completed"][i]; sel = z["selection"][i]
    # intent halos: summed predicted probability per station from this observer's model
    halo = np.zeros(D.K)
    for r, u in enumerate(z["others"][o]):
        halo += z["intent"][o, i, r, :D.K]
    for n, p in enumerate(D.st):
        q = T(p)
        if halo[n] > 0.15 and not done[n]:
            ax.scatter(*q, s=900 * min(1, halo[n]), color=AMBER, alpha=0.18, lw=0, zorder=2)
        ax.scatter(*q, s=55, marker="s", color=DONE if done[n] else AMBER, alpha=.5 if done[n] else .9,
                   edgecolors="white" if not done[n] else DONE, lw=.5, zorder=3)
        ax.text(q[0] + .22, q[1] + .18, f"S{n:02d}", color=DIM, fontsize=6, zorder=3, clip_on=True)
    lines = []
    for r, u in enumerate(z["others"][o]):
        pred = np.vstack([z["mean"][o, i, r, :1], z["mean"][o, i, r]])
        fut = z["truth"][i:i + D.F + 1, u]
        tq = T(z["truth"][i, u])
        if len(fut) > 1:
            glow_line(ax, np.array([T(p) for p in fut]), "white", lw=1.0, z=4)
        glow_line(ax, np.array([T(p) for p in pred]), NEON[u], ls="--", lw=1.4, z=5)
        pq = T(pred[0])
        ax.scatter(*pq, s=70, facecolors="none", edgecolors=NEON[u], lw=1.6, zorder=6)
        ax.scatter(*tq, s=26, marker="x", color="#9aa8bb", lw=1.1, zorder=6)
        err = float(np.linalg.norm(z["mean"][o, i, r, 0] - z["truth"][min(i + 1, len(D.t) - 1), u]))
        pi = z["intent"][o, i, r]; top = int(np.argmax(pi))
        ti = true_intent(sel, done, u, D.K)
        hit = (ti is not None and top == ti)
        seen = bool(z["seen"][o, i, r])
        lines.append((NEON[u], f"U{u}{'*' if u == D.late else ' '} {'SEEN ' if seen else 'unseen'} err {err:4.1f}m  "
                      f"-> {intent_label(top, D.K)} {100 * pi[top]:3.0f}%  "
                      f"(real: {intent_label(ti, D.K) if ti is not None else '-'}) {'OK' if hit else ''}"))
    for s, a in ((420, .15), (130, .45), (40, 1)):
        ax.scatter(*T(me), s=s, color=NEON[o], alpha=a, lw=0, zorder=7)
    for n_, (c, s) in enumerate(lines):
        ax.text(0.01, 0.02 + 0.055 * (len(lines) - 1 - n_), s, transform=ax.transAxes, color=c, fontsize=6.5,
                family="monospace", zorder=8)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("rep"); ap.add_argument("out")
    ap.add_argument("--mode", default="bird"); ap.add_argument("--observer", type=int, default=0)
    ap.add_argument("--step", type=float, default=0.5); ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--stills", default=""); ap.add_argument("--t0", type=float, default=0.0)
    a = ap.parse_args()
    D = Data(a.trace, a.rep)
    tmax = D.t[-1] - 0.25 * D.F
    stills = [float(x) for x in a.stills.split(",") if x]
    jobs = [(t, False) for t in np.arange(max(a.t0, 1.0), tmax, a.step)] + [(t, True) for t in stills]
    frames = []
    o_ = D.j["outcome"]
    end = "mission complete" if o_["mission_success"] else ("collision" if o_["uav_to_uav_collision"] else "failed")
    for t, still in jobs:
        if a.mode == "ego":
            fig = plt.figure(figsize=(7.4, 6.6), facecolor=BG)
            ax = fig.add_axes([0.03, 0.06, 0.94, 0.84])
            draw_panel(ax, D, a.observer, t, True)
            fig.text(0.03, 0.95, f"Transformer belief, first-person view of U{a.observer}    t = {t:5.1f}s"
                     f"    (episode ends: {end} at {D.raw['t'][-1]:.1f}s)", color=TXT, fontsize=9)
            fig.text(0.03, 0.915, "dashed = model's predicted next 2 s    white = true next 2 s    grey x = truth (unknown to U%d)"
                     "    halo = predicted intent    * = late UAV" % a.observer, color=DIM, fontsize=7)
        else:
            fig = plt.figure(figsize=(12, 8.6), facecolor=BG)
            gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.04, left=0.02, right=0.98, top=0.9, bottom=0.04)
            for o in range(4):
                ax = fig.add_subplot(gs[o // 2, o % 2])
                draw_panel(ax, D, o, t, False)
                ax.set_title(f"what U{o}'s Transformer predicts", color=NEON[o], fontsize=9, loc="left")
            fig.text(0.02, 0.955, f"Bird's-eye: each UAV's own predictions of its teammates vs truth    t = {t:5.1f}s"
                     f"    (episode ends: {end} at {D.raw['t'][-1]:.1f}s)", color=TXT, fontsize=10)
            fig.text(0.02, 0.928, "dashed = predicted next 2 s (from that UAV's own sensing only)    white = true next 2 s"
                     "    grey x = true position    wedge = its sensor    halo = predicted intent    * = late UAV",
                     color=DIM, fontsize=7.5)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        plt.close(fig)
        if still:
            img.save(a.out.replace(".gif", f"_t{t:.1f}.png"))
        else:
            frames.append(img)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print("frames", len(frames), "->", a.out)


if __name__ == "__main__":
    main()
