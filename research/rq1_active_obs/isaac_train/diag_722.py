"""RQ1 7.22: does the P2 policy (lock + mix) know on which side of the aisle the middle box runs? No training of a policy.

  collect (container, through run_train.sh): final policy.pt on the 200 held-out seeds in one layout; per decision the
           observation, GRU hidden before / after, mean action, drone and box positions -> diag.pt.
           bash run_train.sh NAME diag_722.py collect --checkpoint /inputs/.../policy.pt --layout canon|mirror
  analyze (host, CPU): linear probes for canon / mirror (= middle box centre y +0.1 / -0.1) and the counterfactual
           relative-y shift.   ~/miniforge3/bin/python diag_722.py analyze CANON_DIR MIRROR_DIR --out OUT.json

Before passing = decisions up to the first one with drone x > middle-box x. Folds are split by seed: the canon and
the mirror episode of a seed share the box phases, so both are always in the same fold.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MID = 2                                       # box index of the middle box (moves along x)
BINS = ((0., 1.), (1., 2.), (2., 3.), (3., 5.))
PRIMARY = (1., 3.)
DY = 0.2                                      # counterfactual shift (m)
POS_SCALE, SLOTS = 4.0, 5


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['collect', 'analyze'])
    p.add_argument('dirs', nargs='*', type=Path)
    p.add_argument('--checkpoint')
    p.add_argument('--layout', choices=['canon', 'mirror'])
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--label', default='')
    p.add_argument('--out', type=Path)
    p.add_argument('--policy', type=Path, help='analyze: policy.pt on the host')
    return p.parse_args()


# ------------------------------------------------------------------------------------------------ container
def collect(args):
    import torch
    import train_s1
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cc = ckpt['cfg']
    seeds = list(range(20000, 20200))
    targs = SimpleNamespace(action=cc['action'], obsheight=cc['obsheight'], num_envs=len(seeds), seed=0,
                            output_dir=args.output_dir, speed=cc.get('speed', 'k100'), layout=args.layout)
    config, scenario = train_s1.compose(targs)
    from isaacsim import SimulationApp
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'rq1_diag.json').write_text(json.dumps(dict(
        argv=sys.argv, checkpoint_sha256=train_s1.sha256(args.checkpoint), layout=args.layout, cond=ckpt.get('cond'),
        research_commit=os.environ.get('RQ1_RESEARCH_COMMIT'), research_dirty=os.environ.get('RQ1_RESEARCH_DIRTY')), indent=1))
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480, 'fast_shutdown': True})
    try:
        train_s1.shared_run.prepare_reference_imports(config)
        env = train_s1.build_env(targs, config, scenario, seeds=seeds, reset_on_done=False)
        Policy, _ = train_s1.load_trainer(HERE / 'train.py', {}, None)
        pol = Policy(ckpt['obs_dim'], act_dim=ckpt['act_dim'], recurrent=True).to('cuda')
        pol.load_state_dict(ckpt['state'], strict=True)
        pol.eval()
        assert env.alt_lock == cc['altitude_lock']
        env.enable_lock_diag()
        h = pol.init_h(len(seeds), 'cuda')
        first = torch.ones(len(seeds), dtype=torch.bool, device='cuda')
        log = {k: [] for k in ('obs', 'h_in', 'h', 'mu', 'pos', 'box', 'active')}
        with torch.no_grad():
            for _ in range(env.max_decisions + 2):
                h_in = h * (1.0 - first.float())[:, None]
                obs = env.obs.clone()
                mu, _, h = pol.step(obs, h, first)
                first = torch.zeros_like(first)
                for k, v in dict(obs=obs, h_in=h_in, h=h, mu=mu, pos=env.state[:, 0, :3], box=env.box_pos,
                                 active=~env.finished).items():
                    log[k].append(v.detach().clone().cpu())
                env.decision_step(mu)
                if bool(env.finished.all()):
                    break
        assert bool(env.finished.all())
        rows = sorted(env.records, key=lambda r: r['env'])
        out = {k: torch.stack(v) for k, v in log.items()}
        out.update(seeds=seeds, outcome=[r['outcome'] for r in rows], layout=args.layout, goal=env.goal.cpu(),
                   vmax=float(env.vmax))
        torch.save(out, args.output_dir / 'diag.pt')
        print('RQ1_DIAG_COMPLETE', out['outcome'].count('success'), flush=True)
        app.close(skip_cleanup=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


# ------------------------------------------------------------------------------------------------ host
def fit_logistic(torch, X, y, w, lam):
    """L2 logistic regression (LBFGS), y in {0, 1}, w sample weights summing to 1."""
    b = torch.zeros(X.shape[1] + 1, dtype=X.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=150, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(X @ b[:-1] + b[-1], y, reduction='none')).sum()
        loss = loss + lam * (b[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return b.detach()


def balanced(y):
    n1 = y.sum().clamp(min=1)
    n0 = (1 - y).sum().clamp(min=1)
    return y / (2 * n1) + (1 - y) / (2 * n0)


def bacc(ok, y):
    if not (y == 1).any() or not (y == 0).any():
        return float('nan')
    return float((ok[y == 1].double().mean() + ok[y == 0].double().mean()) / 2)


def probe(torch, X, y, seed, folds=5, lams=(1e-4, 1e-3, 1e-2, 1e-1)):
    """Out-of-fold balanced accuracy; the penalty is chosen on an inner split (by seed) of each training fold."""
    fold = seed % folds
    ok = torch.zeros(len(y), dtype=torch.bool)

    def run(tr, te, lam):
        m, s = X[tr].mean(0), X[tr].std(0)
        keep = s > 1e-6
        Z = lambda i: ((X[i] - m) / s.clamp(min=1e-6))[:, keep]
        b = fit_logistic(torch, Z(tr), y[tr], balanced(y[tr]), lam)
        return (Z(te) @ b[:-1] + b[-1] > 0) == (y[te] > .5)

    def usable(i):
        return bool((y[i] == 1).any()) and bool((y[i] == 0).any())
    for f in range(folds):
        tr, te = fold != f, fold == f
        if not te.any():
            continue
        inner = (seed // folds) % 4 == 0
        a, v = tr & ~inner, tr & inner
        if not usable(tr):
            return None
        lam = 1e-2
        if usable(a) and usable(v):
            lam = max(lams, key=lambda q: bacc(run(a, v, q), y[v]))
        ok[te] = run(tr, te, lam)
    seeds = seed.unique()
    g = torch.Generator().manual_seed(0)       # cluster bootstrap over seeds
    c = torch.zeros(len(seeds), 4, dtype=torch.double)          # n1, ok1, n0, ok0 per seed
    pos = torch.searchsorted(seeds, seed)
    for j, v in enumerate((y, y * ok, 1 - y, (1 - y) * ok)):
        c[:, j].index_add_(0, pos, v.double())
    q = c[torch.randint(len(seeds), (1000, len(seeds)), generator=g)].sum(1)
    boot = (q[:, 1] / q[:, 0] + q[:, 3] / q[:, 2]) / 2
    lo, hi = boot[~boot.isnan()].quantile(torch.tensor([.025, .975], dtype=torch.double)).tolist()
    return dict(bacc=bacc(ok, y), lo=lo, hi=hi)


def load(torch, d):
    D = torch.load(d / 'diag.pt', weights_only=False)
    T, N = D['active'].shape
    rel = D['box'] - D['pos'][:, :, None]                           # true relative positions
    slots = D['obs'][:, :, -11 * SLOTS:].reshape(T, N, SLOTS, 11)
    valid = slots[..., 0] > .5
    match = valid[..., None] & ((slots[..., None, 1:4] * POS_SCALE - rel[:, :, None]).abs().amax(-1) < 5e-3)  # T,N,S,K
    vis = match.any(2)                                              # T,N,K: box is in the observation
    assert bool((match.sum(-1) == valid.long()).all()), 'slot without a unique box'
    passed = ((D['pos'][:, :, 0] > D['box'][:, :, MID, 0]) & D['active']).long().cummax(0).values > 0
    pre = D['active'] & ~passed
    seen_mid = vis[:, :, MID].long().cummax(0).values > 0
    seen_any = (vis[:, :, MID:].any(-1)).long().cummax(0).values > 0      # any box whose y differs between layouts
    seed = torch.tensor(D['seeds'])[None].expand(T, N)
    slot = match[:, :, :, MID].long().argmax(-1)
    s = slots.gather(2, slot[..., None, None].expand(T, N, 1, 11)).squeeze(2)
    own = D['obs'][:, :, :10]
    drone_y = D['goal'][1] - own[..., 6] * own[..., 8] * 13.0       # unit goal vector y * |goal|
    return dict(D=D, vis=vis[:, :, MID], pre=pre, seen_mid=seen_mid, seen_any=seen_any, seed=seed, slot=slot,
                dist=rel[:, :, MID, :2].norm(dim=-1), aligned=torch.cat([own, s], -1),
                box_y_from_obs=s[..., 2] * POS_SCALE + drone_y)


def analyze(args):
    import torch
    torch.set_num_threads(8)
    sys.path.insert(0, str(HERE.parent))
    st = torch.load(args.policy, map_location='cpu', weights_only=False)['state']
    F = torch.nn.functional

    def enc(o):
        return F.elu(F.linear(F.elu(F.linear(o, st['enc.0.weight'], st['enc.0.bias'])), st['enc.2.weight'], st['enc.2.bias']))
    gru = torch.nn.GRUCell(256, 256)
    gru.load_state_dict({k[4:]: v for k, v in st.items() if k.startswith('gru.')})
    head = lambda h: F.linear(h, st['mu.weight'], st['mu.bias'])
    L = [load(torch, d) for d in args.dirs]
    assert [l['D']['layout'] for l in L] == ['canon', 'mirror'] and L[0]['D']['seeds'] == L[1]['D']['seeds']
    vmax = L[0]['D']['vmax']

    def vy(mu):                                                     # horizontal command after clamp + limit_velocity
        v = mu[..., :2].clamp(-1, 1) * vmax
        return (v * (vmax / v.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1.0))[..., 1]
    out = dict(success={l['D']['layout']: l['D']['outcome'].count('success') / 200 for l in L})
    with torch.no_grad():
        err = 0.
        for l in L:
            D = l['D']
            l['enc'] = enc(D['obs'])
            m = head(gru(l['enc'].flatten(0, 1), D['h_in'].flatten(0, 1))).reshape(D['mu'].shape)
            err = max(err, float((m - D['mu'])[D['active']].abs().max()))
        out['replay_max_abs_mu_error'] = err
    groups = {f'visible {a:g}-{b:g} m': (lambda l, a=a, b=b: l['pre'] & l['vis'] & (l['dist'] >= a) & (l['dist'] < b)) for a, b in BINS}
    groups['PRIMARY visible 1-3 m'] = lambda l: l['pre'] & l['vis'] & (l['dist'] >= PRIMARY[0]) & (l['dist'] < PRIMARY[1])
    groups['visible all'] = lambda l: l['pre'] & l['vis']
    groups['seen before, now hidden'] = lambda l: l['pre'] & l['seen_mid'] & ~l['vis']
    groups['before middle box first seen'] = lambda l: l['pre'] & ~l['seen_mid']
    groups['before any of boxes 2-4 first seen'] = lambda l: l['pre'] & ~l['seen_any']
    out['probe'] = {}
    g = torch.Generator().manual_seed(1)
    flip = torch.randint(0, 2, (200,), generator=g)
    for name, sel in groups.items():
        m = [sel(l) for l in L]
        n = [int(x.sum()) for x in m]
        res = dict(decisions=n, seeds=[int(x.any(0).sum()) for x in m])
        if min(n) >= 50:
            y = torch.cat([torch.full((k,), float(i)) for i, k in enumerate(n)]).double()
            sd = torch.cat([l['seed'][x] for l, x in zip(L, m)])
            pick = lambda f: torch.cat([f(l)[x] for l, x in zip(L, m)]).double()
            feats = dict(a_obs=pick(lambda l: l['D']['obs']), b_enc=pick(lambda l: l['enc']), c_hidden=pick(lambda l: l['D']['h']))
            if 'visible' in name:
                feats['s_aligned_slot'] = pick(lambda l: l['aligned'])
                est = pick(lambda l: l['box_y_from_obs'])            # ideal decoder: absolute box y from the observation
                res['ideal_decoder'] = bacc((est < 0) == (y > .5), y)
            for k, X in feats.items():
                res[k] = probe(torch, X, y, sd)
            yn = (y.long() ^ flip[sd - 20000]).double()              # canon / mirror swapped at random per seed: chance level
            res['c_hidden_shuffled'] = probe(torch, feats['c_hidden'], yn, sd)
        out['probe'][name] = res
        print(name, json.dumps(res), flush=True)
    # counterfactual: only the middle box's relative y is shifted; same observation otherwise, same hidden
    out['counterfactual'] = {}
    with torch.no_grad():
        for l in L:
            D, lay = l['D'], l['D']['layout']
            T, N = D['active'].shape
            base = vy(D['mu'])
            col = D['obs'].shape[-1] - 11 * SLOTS + 11 * l['slot'] + 2
            for dy in (DY, -DY):
                o = D['obs'].clone()
                add = torch.where(l['vis'], dy / POS_SCALE, 0.)
                o.scatter_add_(2, col[..., None], add[..., None].to(o.dtype))
                e = enc(o)
                one = vy(head(gru(e.flatten(0, 1), D['h_in'].flatten(0, 1))).reshape(T, N, -1)) - base
                h, seq = torch.zeros(N, 256), []                    # supplement: shift kept over the recorded episode
                for t in range(T):
                    h = gru(e[t], h)
                    seq.append(head(h))
                seq = vy(torch.stack(seq)) - base
                for a, b in BINS + (PRIMARY,):
                    s = l['pre'] & l['vis'] & (l['dist'] >= a) & (l['dist'] < b)
                    if int(s.sum()) < 20:
                        continue
                    r = dict(n=int(s.sum()), base_vy_mean=float(base[s].mean()), base_vy_std=float(base[s].std()))
                    for k, d in (('one_step', one[s]), ('persistent', seq[s])):
                        r[k] = dict(abs_median=float(d.abs().median()), abs_p90=float(d.abs().quantile(.9)), mean=float(d.mean()),
                                    frac_away=float((d * dy < 0).double().mean()))
                    key = f'{lay} dy={dy:+.1f} {a:g}-{b:g} m' + (' PRIMARY' if (a, b) == PRIMARY else '')
                    out['counterfactual'][key] = r
                    print(key, json.dumps(r), flush=True)
    args.out.write_text(json.dumps(out, indent=1))
    print({k: out[k] for k in ('success', 'replay_max_abs_mu_error')})


if __name__ == '__main__':
    a = parse()
    collect(a) if a.mode == 'collect' else analyze(a)
