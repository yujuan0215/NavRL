"""Private vs common-knowledge belief, side by side (xinti 2026-12-25).

Two runs of the same seed (same late-start UAV), top: private filter (filte),
bottom: public / common-knowledge filter (pubfe). Each row:
  left   spectator map: glowing trails, each UAV's current claim as a beam to its
         station, a red pulse when two UAVs claim the same open station, collision flash
  right  "what each UAV thinks the late UAV's lateness is": one neon dot per observer
         (the late UAV's own view of itself included), the DP ground truth as a white
         line, and the spread between observers as a shaded band.

usage: viz_consensus.py PRIV_TRACE.json PUB_TRACE.json OUT.gif [--fps 8] [--step 0.5]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from coordination.e5_filter_eval import dp_lateness, knots_of
from coordination.e5_unseen import schedule

BG, PANEL, GRID, TXT, DIM = "#04060c", "#070c18", "#101a2e", "#a9c1dd", "#4a5d78"
NEON = ["#00e5ff", "#ff2e88", "#7cff4f", "#b98cff"]
RED, DONE = "#ff3b3b", "#1f6f6a"


def load(f, private):
    j = json.load(open(f))
    z = np.load(f[:-5] + ".npz")
    core = schedule(j)
    kn = knots_of(core)
    late = int(np.argmax([s.get("start_delay_s") or 0.0 for s in j["allocator_stats"]]))
    lab = dp_lateness(kn[late], z["t"], z["truth"][:, late, :2])[1]
    est = {i: [] for i in range(4)}
    for i, st in enumerate(j["allocator_stats"]):
        for t, u, d, s, src in st.get("ec_lateness", []):
            if u == late:
                est[i].append((t, d))
    # the late UAV's view of itself: private = own pose phase-fit (what the rule uses as 'self');
    # common knowledge = the public estimate, identical to its teammates' view of it
    T = z["t"]
    if private:
        est[late] = [(float(t), core._phase_lateness(late, z["truth"][min(len(T) - 1, int(np.searchsorted(T, t))), late, :2], float(t))[0])
                     for t in np.arange(0.0, T[-1], 1.0)]
    else:
        other = next(i for i in range(4) if i != late)
        est[late] = list(est[other])
    return dict(j=j, z=z, late=late, lab=lab, est={i: np.array(v) if v else np.zeros((0, 2)) for i, v in est.items()},
                st=np.asarray(j["stations"])[:, :2])


def est_at(e, t):
    if not len(e) or e[0, 0] > t:
        return None
    return float(e[np.searchsorted(e[:, 0], t, side="right") - 1, 1])


def draw_map(ax, R, t, title):
    z, st = R["z"], R["st"]
    T = z["t"]
    k = min(len(T) - 1, int(np.searchsorted(T, t)))
    ended = t > T[-1]
    ax.set_facecolor(PANEL)
    ax.set_xlim(-8.5, 8.5); ax.set_ylim(-6, 6); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_color(GRID)
    done = z["completed"][k]
    sel = z["selection"][k]
    claims = [x for x in sel if x >= 0 and not done[x]]
    dup = {x for x in claims if claims.count(x) > 1}
    for n, p in enumerate(st):
        c = DONE if done[n] else ("#ffb547" if n not in dup else RED)
        if n in dup:
            for s, a in ((900, .10), (420, .2)):
                ax.scatter(*p, s=s * (1 + 0.3 * np.sin(8 * t)), color=RED, alpha=a, lw=0, zorder=2)
        ax.scatter(*p, s=110, marker="s", color=c, edgecolors="white" if not done[n] else DONE, lw=0.8, zorder=3)
    tr = z["truth"][:, :, :2]
    for u in range(4):
        lo = max(0, k - 900)
        pts = tr[lo:k + 1, u]
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color=NEON[u], lw=1.4, alpha=0.55, zorder=4)
        p = tr[k, u]
        if sel[u] >= 0 and not done[sel[u]]:
            ax.plot([p[0], st[sel[u], 0]], [p[1], st[sel[u], 1]], color=NEON[u], lw=1.0, ls=(0, (2, 3)), alpha=0.8, zorder=4)
        for s, a in ((700, .06), (300, .14), (120, .3)):
            ax.scatter(*p, s=s, color=NEON[u], alpha=a, lw=0, zorder=5)
        ax.scatter(*p, s=50, color=NEON[u], edgecolors="white", lw=1.0, zorder=6)
        tag = f"UAV{u+1}" + (" (late)" if u == R["late"] else "")
        ax.text(p[0] + 0.3, p[1] + 0.3, tag, color=NEON[u], fontsize=7, zorder=7)
    o = R["j"]["outcome"]
    if ended or k == len(T) - 1:
        msg, col = ("MISSION COMPLETE", "#7cff4f") if o["mission_success"] else ("COLLISION" if o["uav_to_uav_collision"] else "FAILED", RED)
        ax.text(0, 0, msg, color=col, fontsize=18, ha="center", va="center", weight="bold", alpha=0.9, zorder=9)
    ax.set_title(title, color=TXT, fontsize=10, loc="left")
    ax.text(-8.3, -5.7, f"t = {min(t, T[-1]):5.1f} s   duplicate claims: {len(dup)}", color=TXT if not dup else RED, fontsize=8)


def draw_belief(ax, R, t, hist):
    ax.set_facecolor(PANEL)
    for s_ in ax.spines.values():
        s_.set_color(GRID)
    ax.tick_params(colors=DIM, labelsize=7)
    tmax = 90.0
    ax.set_xlim(0, tmax); ax.set_ylim(-2, 45)
    ax.set_xlabel("time (s)", color=DIM, fontsize=8)
    ax.set_ylabel(f"UAV{R['late']+1} lateness (s)", color=DIM, fontsize=8)
    ax.grid(color=GRID, lw=0.5)
    T = R["z"]["t"]
    tt = np.arange(0, min(t, T[-1]) + 1e-9, 0.25)
    if len(tt):
        ax.plot(tt, R["lab"][:len(tt)], color="white", lw=2.0, alpha=0.9, label="truth")
    hs = np.array(hist) if hist else np.zeros((0, 6))
    if len(hs):
        vals = hs[:, 1:5]
        lo, hi = np.nanmin(vals, 1), np.nanmax(vals, 1)
        ax.fill_between(hs[:, 0], lo, hi, color=RED, alpha=0.18, lw=0, label="disagreement")
        for i in range(4):
            ax.plot(hs[:, 0], vals[:, i], color=NEON[i], lw=1.2, alpha=0.9)
            if not np.isnan(vals[-1, i]):
                ax.scatter(hs[-1, 0], vals[-1, i], s=40, color=NEON[i], edgecolors="white", lw=0.8, zorder=5)
        sp = hi[-1] - lo[-1] if np.isfinite(hi[-1] - lo[-1]) else 0.0
        ax.text(2, 41, f"spread now {sp:4.1f} s", color=RED if sp > 2 else TXT, fontsize=9)
    ax.legend(loc="upper right", fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("priv"); ap.add_argument("pub"); ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--step", type=float, default=0.5)
    a = ap.parse_args()
    runs = [(load(a.priv, True), "PRIVATE belief: each UAV uses its own camera"),
            (load(a.pub, False), "COMMON-KNOWLEDGE belief: only what every UAV can see")]
    tend = max(R["z"]["t"][-1] for R, _ in runs) + 2.0
    hists = [[], []]
    frames = []
    stills = {}
    for t in np.arange(0.0, tend, a.step):
        fig = plt.figure(figsize=(13, 9), facecolor=BG)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.22, wspace=0.12, left=0.03, right=0.98, top=0.92, bottom=0.06)
        for r, (R, title) in enumerate(runs):
            if t <= R["z"]["t"][-1]:
                row = [t] + [np.nan] * 4 + [0]
                for i in range(4):
                    v = est_at(R["est"][i], t)
                    if v is not None:
                        row[1 + i] = v
                if R["late"] < 4 and np.isnan(row[1 + R["late"]]):
                    pass
                hists[r].append(row)
            draw_map(fig.add_subplot(gs[r, 0]), R, t, title)
            draw_belief(fig.add_subplot(gs[r, 1]), R, t, hists[r])
        fig.suptitle("Same seed, same late UAV.  Private beliefs diverge -> double claims;  common knowledge keeps the team in sync",
                     color=TXT, fontsize=12)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        frames.append(img.resize((img.width // 2, img.height // 2)))
        for s in (20.0, 35.0, 44.0, 70.0):
            if abs(t - s) < a.step / 2:
                fig.savefig(a.out.replace(".gif", f"_t{s:04.1f}.png"), dpi=110, facecolor=BG)
        plt.close(fig)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0)
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
