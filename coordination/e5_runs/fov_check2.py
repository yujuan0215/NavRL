import glob, numpy as np
from collections import defaultdict
c = defaultdict(lambda: [0, 0])
for f in sorted(glob.glob('/workspace/xinti-wm-fix-20261223/e5/ec_main/D+L/*/seed3000[0-3]/traces/*.npz'))[:8]:
    z = np.load(f)
    tr, vis, slot = z['truth'], z['peer_visible_mask'], z['slot_uav']
    q = tr[..., 3:7]
    yaw = np.arctan2(2*(q[..., 0]*q[..., 3]+q[..., 1]*q[..., 2]), 1-2*(q[..., 2]**2+q[..., 3]**2))
    for i in range(4):
        for u in range(4):
            if u == i: continue
            rel = tr[:, u, :2] - tr[:, i, :2]
            dist = np.linalg.norm(rel, axis=1)
            ang = np.arctan2(rel[:, 1], rel[:, 0]) - yaw[:, i]
            ang = np.abs((ang + np.pi) % (2*np.pi) - np.pi)
            dz = tr[:, u, 2] - tr[:, i, 2]
            geo = (dist <= 4.0) & (ang <= np.radians(80))
            seen = (vis[:, i] & (slot[:, i] == u)).any(1)
            for k in np.flatnonzero(geo):
                key = (int(dist[k]), 'low' if dz[k] < -0.4 else 'lvl', 'tz<0.3' if tr[k, u, 2] < 0.3 else 'air')
                c[key][0] += 1; c[key][1] += seen[k]
for k in sorted(c):
    n, s = c[k]
    print(k, n, round(s / n, 3))
