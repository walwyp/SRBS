"""Streaming experiment under the SFS-DPSO protocol (TEVC 2025):
groups of |G| = 100 features in original column order, linear SVM with 5-fold CV on the training set
as the wrapper, 70/30 split (same splits as sfsdpso_faithful.py), test accuracy of the final subset.

Methods
  SFS-DPSO     : sfsdpso_faithful.sfsdpso (startup condition, beta = 0.2)
  SFS-DPSO-eq  : same, but PSO forced at the same 10 checkpoints as SRBS with 300 FE each
                 (N = 20, 15 iterations -> 20 + 15*20 = 320 FE)
  SRBS-noHist  : proposed search (stream.srbs, history=False), searches at 10 evenly spaced
                 checkpoints (always including the last window), 300 FE each; other windows keep S_{t-1}.
"""
import os, sys, json, time, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, train_test_split
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import sfsdpso_faithful as F
import stream, discrete
from core import su_scores

ALPHA, N_CK, CK_BUDGET = 0.9, 10, 300
LAST_CV = None


class SVMEval:
    """Minimised fitness 0.9*(1 - CV acc) + 0.1*|S|/D_seen, linear SVM, 5-fold CV, precomputed kernel."""
    def __init__(self, X, y, seed, alpha=ALPHA, size_norm=None):
        self.X, self.y, self.D, self.nfe, self.cache = X.astype(np.float64), y, 1, 0, {}
        self.alpha, self.size_norm = alpha, size_norm      # size_norm=None -> |S|/D_seen (original)
        self.seed, self.fk = seed, 0
        self.fold_sets = {0: list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))}
        self.folds = self.fold_sets[0]

    def refold(self, k):
        if k not in self.fold_sets:
            self.fold_sets[k] = list(StratifiedKFold(5, shuffle=True, random_state=self.seed + 7919 * k).split(self.X, self.y))
        self.fk, self.folds = k, self.fold_sets[k]

    def score_on(self, S, k):
        """Fitness of S on fold set k; counts one FE if not cached; restores the current fold set."""
        cur = self.fk; self.refold(k)
        S = np.unique(np.asarray(list(S), dtype=np.int64))
        if (self.fk, S.tobytes()) not in self.cache: self.nfe += 1
        f = self.rescore(S); self.refold(cur)
        return f

    def acc(self, S):
        key = (self.fk, S.tobytes())
        if key not in self.cache:
            Xs = self.X[:, S]; K = Xs @ Xs.T; a = []
            for tr, te in self.folds:
                m = SVC(kernel='precomputed', C=1.0).fit(K[np.ix_(tr, tr)], self.y[tr])
                a.append(np.mean(m.predict(K[np.ix_(te, tr)]) == self.y[te]))
            self.cache[key] = float(np.mean(a))
        return self.cache[key]

    def rescore(self, S):
        S = np.unique(np.asarray(list(S), dtype=np.int64))
        if S.size == 0: return 1.0
        return self.alpha * (1 - self.acc(S)) + (1 - self.alpha) * S.size / (self.size_norm or self.D)

    def __call__(self, S):
        self.nfe += 1
        return self.rescore(S)


def checkpoints(n_win, n_ck=N_CK):
    if n_ck == 1: return {n_win}
    return set(int(v) for v in np.unique(np.round(np.linspace(1, n_win, n_ck))))


def run_srbs(Xtr, ytr, seed, n_ck=N_CK, ck_budget=CK_BUDGET, alpha=ALPHA, size_norm=None, mode='restart', **kw):
    D = Xtr.shape[1]
    groups = [np.arange(s, min(s + F.GSIZE, D)) for s in range(0, D, F.GSIZE)]
    cks = checkpoints(len(groups), n_ck)
    Z = Xtr.astype(np.float32) - Xtr.mean(0); nz = np.linalg.norm(Z, axis=0); nz[nz == 0] = 1; Z /= nz
    ev = SVMEval(Xtr, ytr, seed, alpha, size_norm)
    su_mode, pool_mode = kw.pop('su_mode', 'w10'), kw.pop('pool_mode', 'rel')
    B3 = discrete.three_state(Xtr) if (su_mode == 'd3' or pool_mode == 'saola') else None
    su = su_scores((B3 - 0.5) / 3.0, ytr, bins=3) if su_mode == 'd3' else su_scores(Xtr, ytr)
    ctx = dict(groups=groups, su=su, Z=Z, ev=ev)
    if pool_mode == 'saola':                      # candidate pool = SAOLA-MI's selection after each window
        ctx['pool_sets'] = list(discrete.saola_mi_stream(B3, ytr + 1, groups))
    if kw.pop('refold', False):
        ctx['refold'] = ev.refold
    stream.WIN_BUDGET = ck_budget
    rng = np.random.default_rng(seed * 1000 + 7)
    S = np.array([], np.int64)
    for S, nfe in stream.srbs(ctx, rng, history=False, search_at=cks, mode=mode, **kw):
        pass
    global LAST_CV
    LAST_CV = ev.acc(np.unique(np.asarray(S, np.int64))) if len(S) else 0.0
    return list(S), ev.nfe


def job(args):
    name, run, method = args
    X, y = F.load_any(name)
    Xtr, Xte, ytr, yte = F.split(X, y, run)
    lo, hi = Xtr.min(0), Xtr.max(0); r = np.where(hi > lo, hi - lo, 1)
    Xtr = (Xtr - lo) / r; Xte = np.clip((Xte - lo) / r, 0, 1)
    t0 = time.process_time()
    if method == 'SRBS-noHist':
        S, nfe = run_srbs(Xtr, ytr, run)
    elif method == 'SRBS-500':          # low budget: 5 checkpoints x 100 FE = 500 FE, about SFS-DPSO's own budget
        S, nfe = run_srbs(Xtr, ytr, run, n_ck=5, ck_budget=100)
    elif method.startswith('SRBS-N'):       # final method (no local search) and its discretisation / pool variants
        kw = dict(n_ls=0, fast_k=2)
        if 'D3' in method: kw['su_mode'] = 'd3'
        if 'SP' in method: kw['pool_mode'] = 'saola'
        if method.endswith('-norank'): kw['zpow'] = 0.0
        if method.endswith('-noredund'): kw['red_w'] = 1.0
        if method.endswith('-onesearch'):
            S, nfe = run_srbs(Xtr, ytr, run, n_ck=1, ck_budget=500, **kw)
        else:
            S, nfe = run_srbs(Xtr, ytr, run, n_ck=5, ck_budget=100, **kw)
    elif method == 'SAOLA-MI-py':           # Python port of LOFS saola_mi.m (checked against the Octave output)
        D = Xtr.shape[1]; groups = [np.arange(s, min(s + F.GSIZE, D)) for s in range(0, D, F.GSIZE)]
        *_, S = discrete.saola_mi_stream(discrete.three_state(Xtr), ytr + 1, groups); nfe = 0
    elif method.startswith('SRBS-500-X'):   # ablations of SRBS-500
        ab = method[len('SRBS-500-X'):]
        kw = {'norank': dict(zpow=0.0), 'noredund': dict(red_w=1.0), 'noLS': dict(n_ls=0)}.get(ab)
        if ab == 'onesearch':
            S, nfe = run_srbs(Xtr, ytr, run, n_ck=1, ck_budget=500)
        else:
            S, nfe = run_srbs(Xtr, ytr, run, n_ck=5, ck_budget=100, **kw)
    elif method.startswith('SRBS-500-H'):   # history variants: SRBS-500-Hcarry / -Helite / -Hprior / -Helite+prior
        md = method[len('SRBS-500-H'):]
        avg = md.endswith('-avg'); md = md.replace('-avg', '')
        rf = md.endswith('-refold'); md = md.replace('-refold', '')
        S, nfe = run_srbs(Xtr, ytr, run, n_ck=5, ck_budget=100, mode=md, refold=rf, val_avg=avg)
    elif method.startswith('SRBS-500-a'):   # size-penalty variants, e.g. SRBS-500-a90n100: alpha=0.90, size term |S|/100
        a, n = method[len('SRBS-500-a'):].split('n')
        S, nfe = run_srbs(Xtr, ytr, run, n_ck=5, ck_budget=100, alpha=int(a) / 100, size_norm=int(n))
    elif method == 'SFS-DPSO-eq':
        D = Xtr.shape[1]; n_win = -(-D // F.GSIZE)
        S, nfe, _ = F.sfsdpso(Xtr, ytr, run, force_windows=checkpoints(n_win), tmax=15)
    else:
        S, nfe, _ = F.sfsdpso(Xtr, ytr, run)
    tm = time.process_time() - t0
    acc, bac = F.test_scores(Xtr, ytr, Xte, yte, list(S))
    cv = LAST_CV if method.startswith('SRBS') else None
    if method == 'SAOLA-MI-py': cv = None
    return dict(ds=name, run=run, method=method, acc=acc, bacc=bac, cv=cv, d=len(S), nfe=int(nfe), time=tm)


if __name__ == '__main__':
    from multiprocessing import Pool
    out, names, methods = sys.argv[1], sys.argv[2].split(','), sys.argv[4].split(',')
    runs = range(*[int(v) for v in sys.argv[3].split('-')]) if '-' in sys.argv[3] else range(int(sys.argv[3]))
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r['ds'], r['run'], r['method']))
    jobs = [(n, r, m) for m in methods for n in names for r in runs if (n, r, m) not in done]
    with Pool(2) as p, open(out, 'a') as fo:
        for res in p.imap_unordered(job, jobs):
            fo.write(json.dumps(res) + '\n'); fo.flush()
