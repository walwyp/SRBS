"""SFS-DPSO (Song et al., IEEE TEVC 29(5), 2025) re-implemented from the paper, its supplement,
and the HFS-C-P paper it builds on (Song et al., IEEE TCYB 52(9), 2022).

Settings from the paper / supplement:
  |G| = 100 features per arriving group, beta = 0.2, lambda = 0.5 (Eq. 4), delta_t = eta (Eq. 6),
  alpha = 0.5 (Eq. 10), N = 20, Tmax = 20, SVM + 5-fold CV on the training set, 70/30 split, 30 runs.
Assumptions (not stated in the papers):
  linear SVM with C = 1; min-max scaling fitted on the training set; SU on 10 equal-width bins;
  features arrive in their original column order; q(F) in Eq. (9)-(10) taken as a fraction in [0, 1];
  'fast selection' for new clusters takes the cluster's highest-SU feature; no difference mutation (DM),
  because Algorithm 1 of SFS-DPSO only lists Eq. (4).
"""
import sys, json, time, math
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

GSIZE, BETA, LAM, ALPHA_IV, N, TMAX = 100, 0.2, 0.5, 0.5, 20, 20
BINS = int(__import__('os').environ.get('BINS', '10'))


import os
# Folder with the 12 datasets (see data/README.md); override with the SRBS_DATA environment variable.
DATA = os.environ.get('SRBS_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
DISC = os.environ.get('DISC', 'width')


def disc(X):
    if DISC == 'quantile':
        R = np.argsort(np.argsort(X, 0, kind='stable'), 0, kind='stable') / X.shape[0]
        return np.minimum((R * BINS).astype(np.int64), BINS - 1)
    return np.minimum((X * BINS).astype(np.int64), BINS - 1)


def entropy_counts(cnt):
    p = cnt[cnt > 0] / cnt.sum()
    return -(p * np.log2(p)).sum()


def su_vec(B, b):
    """SU between each column of B (n x k, binned) and binned vector b (values < nb)."""
    n, k = B.shape
    nb = int(b.max()) + 1
    hb = entropy_counts(np.bincount(b, minlength=nb).astype(float))
    flat = (np.arange(k)[None, :] * BINS * nb + B * nb + b[:, None]).ravel()
    joint = np.bincount(flat, minlength=k * BINS * nb).reshape(k, BINS, nb) / n
    px = joint.sum(2)
    with np.errstate(divide='ignore', invalid='ignore'):
        hx = -np.where(px > 0, px * np.log2(px), 0).sum(1)
        hxy = -np.where(joint > 0, joint * np.log2(joint), 0).sum((1, 2))
    den = hx + hb
    return np.clip(np.where(den > 0, 2 * (hx + hb - hxy) / den, 0), 0, 1)


class Fitness:
    def __init__(self, X, y, seed):
        self.X, self.y = X, y
        self.cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        self.cache, self.nfe = {}, 0

    def __call__(self, S):
        self.nfe += 1
        key = tuple(sorted(S))
        if not key:
            return 0.0
        if key not in self.cache:
            self.cache[key] = float(cross_val_score(SVC(kernel='linear', C=1.0), self.X[:, list(key)], self.y,
                                                    cv=self.cv).mean())
        return self.cache[key]


HIST = []


def sfsdpso(Xtr, ytr, seed, force_windows=None, tmax=TMAX):
    HIST.clear()
    rng = np.random.default_rng(seed)
    B = disc(Xtr)
    D = Xtr.shape[1]
    su_c = su_vec(B, ytr)
    fit = Fitness(Xtr, ytr, seed)
    clusters, reps = [], []          # clusters: list of lists of feature ids (order = position 1..|C|)
    x_sel = []                       # current selection per cluster (0 = none, a = a-th feature)
    reserve = []                     # (feature set, t_i, q)
    Q_prev, t, log = 0, 0, []
    for start in range(0, D, GSIZE):
        t += 1
        G = np.arange(start, min(start + GSIZE, D))
        # Stage I: online relevance analysis, Eq. (6)
        order = G[np.argsort(-su_c[G], kind='stable')]
        k = max(1, int(math.floor(len(G) / math.log(len(G))))) if len(G) > 2 else 1
        delta = su_c[order[k - 1]]
        Gp = [f for f in order if su_c[f] >= delta and su_c[f] > 0]
        # Stage II: clustering
        if not clusters:
            U0 = list(Gp)                               # already sorted by C-relevance
            if U0:
                svals = su_c[U0]
                dtmax = svals.max() - svals.min()
                rho1 = dtmax * math.log(len(U0)) / len(U0) if len(U0) > 1 else 0.0
            while len(U0) > 1:
                f1 = U0[0]
                U1 = [f for f in U0[1:] if abs(su_c[f1] - su_c[f]) <= rho1]
                cl = [f1]
                if U1:
                    s = su_vec(B[:, U1], B[:, f1])
                    cl += [f for f, v in zip(U1, s) if v >= min(su_c[f1], su_c[f])]
                clusters.append(cl); reps.append(f1); x_sel.append(0)
                cs = set(cl)
                U0 = [f for f in U0 if f not in cs]
            if len(U0) == 1:
                clusters.append([U0[0]]); reps.append(U0[0]); x_sel.append(0)
        else:
            for l, cl in enumerate(clusters):       # Alg. 3 line 7: reps from S_{t-1}
                reps[l] = cl[x_sel[l] - 1] if x_sel[l] > 0 else max(cl, key=lambda f: su_c[f])
            for f in Gp:
                d = su_vec(B[:, reps], B[:, f])
                placed = False
                for l in np.argsort(-d, kind='stable'):
                    if d[l] >= min(su_c[f], su_c[reps[l]]):
                        clusters[l].append(f); placed = True; break
                if not placed:
                    clusters.append([f]); reps.append(f); x_sel.append(0)
        Q = len(clusters)
        if Q == 0:
            continue
        sizes = np.array([len(c) for c in clusters])
        cvmax = np.array([su_c[c].max() for c in clusters]); pc = cvmax / cvmax.max()

        def dec(x):
            return [clusters[j][x[j] - 1] for j in range(Q) if x[j] > 0]

        def rel_dim(j):
            return int(rng.integers(1, sizes[j] + 1)) if rng.random() < pc[j] else 0

        # Stage III
        run_pso = (t in force_windows) if force_windows is not None else (Q - Q_prev) >= 1 + BETA * Q_prev
        if run_pso:
            pop = np.zeros((N, Q), dtype=np.int64)
            if reserve:
                iv = np.array([ALPHA_IV * math.exp(-0.1 * (t - ti)) + (1 - ALPHA_IV) * q for _, ti, q in reserve])
                prob = iv / iv.sum(); z = np.zeros(len(reserve), int)
                for i in range(N):
                    a = rng.choice(len(reserve), p=prob); z[a] += 1
                    Fa = reserve[a][0]
                    for j in range(Q):
                        if z[a] > 2 and rng.random() <= 0.5:
                            pop[i, j] = int(rng.integers(0, sizes[j] + 1)); continue
                        hits = [p for p, f in enumerate(clusters[j]) if f in Fa]
                        pop[i, j] = (max(hits, key=lambda p: su_c[clusters[j][p]]) + 1) if hits else rel_dim(j)
            else:
                for i in range(N):
                    pop[i] = [rel_dim(j) for j in range(Q)]
            fv = np.array([fit(dec(x)) for x in pop]); nf = (pop > 0).sum(1)
            pb, pbf, pbn = pop.copy(), fv.copy(), nf.copy()
            g = int(np.lexsort((pbn, -pbf))[0])
            for _ in range(tmax):
                gb = pb[g]
                mean = (pb + gb[None, :]) / 2.0
                new = np.floor(mean + rng.standard_normal(pb.shape) * np.abs(pb - gb[None, :])).astype(np.int64)
                mask = rng.random(pb.shape) > LAM
                pop = np.where(mask, new, pb)
                pop = np.clip(pop, 0, sizes[None, :])
                fv = np.array([fit(dec(x)) for x in pop]); nf = (pop > 0).sum(1)
                better = (fv > pbf) | ((fv == pbf) & (nf < pbn))
                pb[better], pbf[better], pbn[better] = pop[better], fv[better], nf[better]
                g = int(np.lexsort((pbn, -pbf))[0])
            x_sel = list(pb[g]); q = float(pbf[g])
        else:
            # fast selection: existing clusters keep their reps, each new cluster contributes its rep (position 1)
            x_sel = [min(v, s) for v, s in zip(x_sel, sizes)]
            for j in range(Q_prev, Q):
                x_sel[j] = 1
            q = fit(dec(x_sel))
        S = dec(x_sel)
        HIST.append((t, list(S)))
        reserve.append((set(S), t, q))
        log.append((t, Q, bool(run_pso), len(S)))
        Q_prev = Q
    return S, fit.nfe, log


def load_mat(name):
    import scipy.io
    m = scipy.io.loadmat(os.path.join(DATA, f'{name}.mat'))
    X = m['X'].astype(np.float64); _, y = np.unique(m['Y'].ravel(), return_inverse=True)
    return X, y


def load_any(name):
    if name in ('colon', 'leukemia', 'ALLAML', 'warpAR10P', 'warpPIE10P', 'lung'):
        return load_mat(name)
    import scipy.io, pandas as pd
    if name == 'SCADI':
        df = pd.read_csv(os.path.join(DATA, 'SCADI.csv'))
        _, y = np.unique(df['Classes'].values, return_inverse=True)
        return df.drop(columns=['Classes']).values.astype(np.float64), y
    if name == 'DBWorld':
        m = scipy.io.loadmat(os.path.join(DATA, 'dbworld_bodies.mat'))
        return m['inputs'].astype(np.float64), m['labels'].ravel().astype(int)
    if name == 'DrivFace':
        d = scipy.io.loadmat(os.path.join(DATA, 'DrivFace.mat'))['drivFaceD'][0, 0]
        _, y = np.unique(d['nlab'].ravel(), return_inverse=True)
        return d['data'].astype(np.float64), y
    if name == 'ovarian':
        z = np.load(os.path.join(DATA, 'ovarian.npz')); return z['X'], z['y']
    # MFD and SRBCT: CSV files, features in all columns but the last, class label in the last column, no header
    df = pd.read_csv(os.path.join(DATA, f'{name}.csv'), header=None)
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors='coerce').values.astype(np.float64)
    _, y = np.unique(df.iloc[:, -1].values, return_inverse=True)
    return X, y


def test_scores(Xtr, ytr, Xte, yte, S):
    from sklearn.metrics import balanced_accuracy_score
    if not S: return 0.0, 0.0
    p = SVC(kernel='linear', C=1.0).fit(Xtr[:, S], ytr).predict(Xte[:, S])
    return float(np.mean(p == yte)), float(balanced_accuracy_score(yte, p))


def split(X, y, run):
    """Stratified 70/30 split; classes with fewer than 2 samples (only SCADI) always go to the training set."""
    cnt = np.bincount(y)
    rare = np.isin(y, np.where(cnt < 2)[0])
    if not rare.any():
        return train_test_split(X, y, test_size=0.3, stratify=y, random_state=run)
    idx = np.where(~rare)[0]
    tr, te = train_test_split(idx, test_size=0.3, stratify=y[idx], random_state=run)
    tr = np.concatenate([tr, np.where(rare)[0]])
    return X[tr], X[te], y[tr], y[te]


def job(args):
    name, run = args
    X, y = load_any(name)
    Xtr, Xte, ytr, yte = split(X, y, run)
    lo, hi = Xtr.min(0), Xtr.max(0); r = np.where(hi > lo, hi - lo, 1)
    Xtr = (Xtr - lo) / r; Xte = np.clip((Xte - lo) / r, 0, 1)
    t0 = time.process_time()
    S, nfe, log = sfsdpso(Xtr, ytr, run)
    tm = time.process_time() - t0
    acc, bac = test_scores(Xtr, ytr, Xte, yte, S)
    return dict(ds=name, run=run, acc=acc, bacc=bac, d=len(S), nfe=nfe, time=tm, n_pso=sum(l[2] for l in log),
                n_win=len(log), Q=log[-1][1] if log else 0)


if __name__ == '__main__':
    from multiprocessing import Pool
    out, names, runs = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
    jobs = [(n, r) for n in names for r in range(runs)]
    with Pool(2) as p, open(out, 'a') as fo:
        for res in p.imap_unordered(job, jobs):
            fo.write(json.dumps(res) + '\n'); fo.flush()
            print(res, flush=True)
