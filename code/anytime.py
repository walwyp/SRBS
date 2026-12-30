"""Anytime test accuracy: the subset each method outputs when 20/40/60/80/100% of the feature groups have arrived."""
import sys, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import sfsdpso_faithful as F, proto2, stream
from core import su_scores
FR = [0.2, 0.4, 0.6, 0.8, 1.0]


def job(args):
    name, run, method = args
    X, y = F.load_any(name)
    Xtr, Xte, ytr, yte = F.split(X, y, run)
    lo, hi = Xtr.min(0), Xtr.max(0); r = np.where(hi > lo, hi - lo, 1)
    Xtr = (Xtr - lo) / r; Xte = np.clip((Xte - lo) / r, 0, 1)
    D = Xtr.shape[1]; n_win = -(-D // F.GSIZE)
    at = sorted(set(max(1, int(round(f * n_win))) for f in FR))
    outs = {}
    if method.startswith('SRBS-500'):
        # SRBS-500 (with local search, as published so far); suffixes: -noLS, -F1 / -F2 (fast update k), c = conditional
        kw = {}
        if '-noLS' in method: kw['n_ls'] = 0
        for tok in method.split('-'):
            if tok.startswith('F') and tok[1:2].isdigit():
                kw['fast_k'] = int(tok[1]); kw['fast_cond'] = tok.endswith('c')
        groups = [np.arange(s, min(s + F.GSIZE, D)) for s in range(0, D, F.GSIZE)]
        cks = proto2.checkpoints(n_win, 5)
        Z = Xtr.astype(np.float32) - Xtr.mean(0); nz = np.linalg.norm(Z, axis=0); nz[nz == 0] = 1; Z /= nz
        ev = proto2.SVMEval(Xtr, ytr, run)
        ctx = dict(groups=groups, su=su_scores(Xtr, ytr), Z=Z, ev=ev)
        stream.WIN_BUDGET = 100
        rng = np.random.default_rng(run * 1000 + 7)
        for t, (S, nfe) in enumerate(stream.srbs(ctx, rng, history=False, search_at=cks, mode='restart', **kw), 1):
            if t in at: outs[t] = list(S)
    elif method == 'SAOLA-MI':
        # Python port of LOFS saola_mi.m on mRMR 3-state data (checked against the Octave output)
        import discrete
        groups = [np.arange(s, min(s + F.GSIZE, D)) for s in range(0, D, F.GSIZE)]
        for t, S in enumerate(discrete.saola_mi_stream(discrete.three_state(Xtr), ytr + 1, groups), 1):
            if t in at: outs[t] = list(S)
    else:
        F.sfsdpso(Xtr, ytr, run)
        last = []
        hist = dict(F.HIST)
        for t in range(1, n_win + 1):
            if t in hist: last = hist[t]
            if t in at: outs[t] = list(last)
    res = []
    for f, t in zip(FR, [max(1, int(round(f * n_win))) for f in FR]):
        acc, bac = F.test_scores(Xtr, ytr, Xte, yte, outs.get(t, []))
        res.append(dict(frac=f, window=t, acc=acc, bacc=bac, d=len(outs.get(t, []))))
    return dict(ds=name, run=run, method=method, anytime=res)


if __name__ == '__main__':
    from multiprocessing import Pool
    out, names, methods = sys.argv[1], sys.argv[2].split(','), sys.argv[4].split(',')
    runs = range(*[int(v) for v in sys.argv[3].split('-')]) if '-' in sys.argv[3] else range(int(sys.argv[3]))
    jobs = [(n, r, m) for m in methods for n in names for r in runs]
    with Pool(2) as p, open(out, 'a') as fo:
        for res in p.imap_unordered(job, jobs):
            fo.write(json.dumps(res) + '\n'); fo.flush()
