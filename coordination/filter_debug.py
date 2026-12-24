import json, sys, numpy as np
from coordination.e5_unseen import schedule
from coordination.e5_filter_eval import knots_of, yaw_of
from coordination.lateness_filter import LatenessFilter
f = sys.argv[1]; kw = {a.split('=')[0]: float(a.split('=')[1]) for a in sys.argv[2:]}
j = json.load(open(f)); z = np.load(f[:-5] + '.npz'); core = schedule(j); kn = knots_of(core)
print('delays', [round(x, 1) for x in j.get('start_delay_s', [])] if 'start_delay_s' in j else [s.get('start_delay_s') for s in j['allocator_stats']])
T, ego, truth = z['t'], z['ego'], z['truth']
dyn, val, typ, org, vis, slot = z['dynamic'], z['valid'], z['object_type'], z['sensor_origin_world'], z['peer_visible_mask'], z['slot_uav']
for i in range(4):
    oth=[u for u in kn if u != i]; filt = LatenessFilter({u: kn[u] for u in oth}, routes={u: [(k, float(core.finish[k])) for k in core.plan[u]] for u in oth}, **kw); nt = 0; out = []
    for k in range(len(T)):
        if T[k] + 1e-9 < nt: continue
        nt += 0.25
        m = val[k, i] & (typ[k, i] == 1)
        filt.step(float(T[k]), ego[k, i, :2], float(yaw_of(ego[k, i, 3:7])), [org[k, i, :2] + dyn[k, i, s, :2] for s in np.flatnonzero(m)], z['completed'][k])
        if int(T[k] * 4) % 20 == 0 and i == 1:
            row = []
            for u in sorted(filt.move):
                dt_, _ = core._phase_lateness(u, truth[k, u, :2], T[k]); med, sd, ps, mn = filt.estimate(u)
                row.append(f"u{u}:{dt_:5.1f}/{med:5.1f}±{sd:4.1f}{'*' if (vis[k,i]&(slot[k,i]==u)).any() else ' '}")
            out.append(f"t={T[k]:5.1f} " + ' '.join(row))
    print('ego', i, 'plan', [[ (k, round(float(core.finish[k]),1)) for k in core.plan[u]] for u in range(4)]); print('\n'.join(out[:24]))
