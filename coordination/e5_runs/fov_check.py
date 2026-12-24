import glob, numpy as np, sys
R, H = float(sys.argv[1]), float(sys.argv[2])
tot = np.zeros((2, 2))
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
            geo = (dist <= R) & (ang <= np.radians(H))
            seen = (vis[:, i] & (slot[:, i] == u)).any(1)
            for a in (0, 1):
                for b in (0, 1):
                    tot[a, b] += ((geo == a) & (seen == b)).sum()
print('rows geo(0/1), cols seen(0/1)\n', tot)
print('P(seen|geo)=%.3f  P(geo|seen)=%.3f' % (tot[1, 1]/tot[1].sum(), tot[1, 1]/tot[:, 1].sum()))
