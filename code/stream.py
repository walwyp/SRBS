"""Streaming (group-level) feature selection pilot.
Protocol: stratified 70/30 split per run (same splits as the static pilot); features are randomly
permuted (seed = run) and arrive in W equal groups. After each window a method outputs a subset S_t;
we record the test BACC of every S_t (1-NN) and report the final one. Methods:
  SAOLA       - Yu et al. (TKDD 2016) online pairwise redundancy analysis, SU instead of MI.
  SFS-DPSO    - Song et al. (TEVC 2025), re-implemented from the paper (simplified, see notes).
  SRBS-PSO    - proposed: streaming redundancy-aware bidirectional size-adaptive explicit PSO,
                particles carried across windows + injection of newly arrived features.
  SRBS-noHist - ablation: same search, population re-initialised every window."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sys, json, time, zlib
import numpy as np
from multiprocessing import Pool
from sklearn.model_selection import StratifiedShuffleSplit
from core import minmax, su_scores, bacc, test_eval, ALPHA

W = 10                  # number of arriving feature groups
POP, ITER = 20, 20      # SFS-DPSO setting (N = 20, tmax = 20); same per-window budget for SRBS
WIN_BUDGET = POP * ITER
BINS = 10


class SEval:
    """LOO 1-NN BACC cache; fitness uses the number of features seen so far (D_seen)."""
    def __init__(self, Xtr, ytr):
        self.X = np.ascontiguousarray(Xtr, dtype=np.float32); self.y = ytr
        self.c = int(ytr.max()) + 1; self.cache = {}; self.nfe = 0; self.D = 1

    def b(self, S):
        key = S.tobytes()
        if key not in self.cache:
            Xs = self.X[:, S]; sq = (Xs * Xs).sum(1)
            Dm = sq[:, None] + sq[None, :] - 2 * Xs @ Xs.T
            np.fill_diagonal(Dm, np.inf)
            self.cache[key] = bacc(self.y, self.y[np.argmin(Dm, 1)], self.c)
        return self.cache[key]

    def __call__(self, S):
        self.nfe += 1
        S = np.unique(np.asarray(list(S), dtype=np.int64))
        if S.size == 0: return 1.0
        return ALPHA * (1 - self.b(S)) + (1 - ALPHA) * S.size / self.D

    def rescore(self, S):
        S = np.unique(np.asarray(list(S), dtype=np.int64))
        if S.size == 0: return 1.0
        return ALPHA * (1 - self.b(S)) + (1 - ALPHA) * S.size / self.D


def su_pair(b_f, B_R):
    """SU between one discretised feature (n,) and many (n, k)."""
    n, k = B_R.shape
    if k == 0: return np.zeros(0)
    flat = (np.arange(k)[None, :] * BINS * BINS + b_f[:, None] * BINS + B_R).ravel()
    J = np.bincount(flat, minlength=k * BINS * BINS).reshape(k, BINS, BINS) / n
    pf, pr = J.sum(2), J.sum(1)
    ent = lambda p, ax: -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0).sum(ax)
    hf, hr, hj = ent(pf, 1), ent(pr, 1), ent(J, (1, 2))
    den = hf + hr
    return np.where(den > 0, 2 * (hf + hr - hj) / den, 0)


def relevant(group, su):
    """Eq. (6) of SFS-DPSO: keep features whose SU >= SU of the floor(|G|/ln|G|)-th best."""
    g = group[su[group] > 0]
    if g.size <= 1: return g
    k = max(1, int(np.floor(g.size / np.log(g.size))))
    thr = np.sort(su[g])[::-1][min(k, g.size) - 1]
    return g[su[g] >= thr]


# ------------------------------------------------------------------ SAOLA
def saola(ctx, rng):
    B, su = ctx['B'], ctx['su']
    sel = []
    for t, G in enumerate(ctx['groups']):
        for f in G[np.argsort(-su[G])]:
            if su[f] <= 0: continue
            if sel:
                S = np.array(sel); r = su_pair(B[:, f], B[:, S])
                if np.any((su[S] > su[f]) & (r >= su[f])): continue
                sel = [s for s, rr in zip(sel, r) if not (su[f] > su[s] and rr >= su[s])]
            sel.append(int(f))
        yield np.array(sel, dtype=np.int64), 0


# ------------------------------------------------------------------ SFS-DPSO (re-implementation)
def sfsdpso(ctx, rng, beta=0.1, alpha_iv=0.5, rand_frac=0.2):
    B, su, ev = ctx['B'], ctx['su'], ctx['ev']
    clusters, reps = [], []                      # clusters: list of lists (insertion order)
    M1 = []                                      # reserve set: (subset, t, q)
    S_prev = np.array([], np.int64); Dseen = 0
    w, c1, c2 = 0.7298, 1.49618, 1.49618
    for t, G in enumerate(ctx['groups']):
        Dseen += G.size; ev.D = Dseen
        Q_prev = len(clusters)
        if t > 0:                                # representatives follow S_{t-1}
            sprev = set(S_prev.tolist())
            reps = [next((f for f in cl if f in sprev), max(cl, key=lambda f: su[f])) for cl in clusters]
        Gr = relevant(G, su); Gr = Gr[np.argsort(-su[Gr])]
        for f in Gr:                             # Algorithm 3
            if reps:
                R = np.array(reps); d = su_pair(B[:, f], B[:, R])
                ok = d >= np.minimum(su[f], su[R])
                if ok.any():
                    k = np.flatnonzero(ok)[np.argmax(d[ok])]; clusters[k].append(int(f)); continue
            clusters.append([int(f)]); reps.append(int(f))
        Q = len(clusters)
        if Q == 0:
            yield S_prev, ev.nfe; continue
        if t == 0 or Q - Q_prev >= 1 + beta * Q_prev:          # start-up condition, Eq. (11)
            size = np.array([len(cl) for cl in clusters])
            best_su = np.array([int(np.argmax(su[cl])) + 1 for cl in clusters])
            prel = np.array([su[cl].max() for cl in clusters]); prel = prel / prel.max()

            def rel_init():
                x = np.where(rng.random(Q) < prel, best_su, 0); return x

            iv = np.array([alpha_iv * np.exp(-0.1 * (t - ti)) + (1 - alpha_iv) * q for _, ti, q in M1]) if M1 else None
            pos = {f: (j, i + 1) for j, cl in enumerate(clusters) for i, f in enumerate(cl)}
            X = np.zeros((POP, Q))
            for i in range(POP):
                if M1 and rng.random() >= rand_frac:
                    Fa = M1[rng.choice(len(M1), p=iv / iv.sum())][0]
                    x = rel_init()
                    best = {}
                    for f in Fa:
                        if f in pos:
                            j, p = pos[f]
                            if j not in best or su[f] > su[clusters[j][best[j] - 1]]: best[j] = p
                    for j, p in best.items(): x[j] = p
                    X[i] = x
                else:
                    X[i] = rel_init() if rng.random() < 0.5 else rng.integers(0, size + 1)
            V = np.zeros((POP, Q))

            def dec(x):
                return np.array([clusters[j][int(v) - 1] for j, v in enumerate(x) if v >= 1], np.int64)

            PF = np.array([ev(dec(x)) for x in X]); P = X.copy()
            g = int(np.argmin(PF)); G_x, G_F = P[g].copy(), PF[g]
            for _ in range(ITER - 1):
                r1, r2 = rng.random((POP, Q)), rng.random((POP, Q))
                V = w * V + c1 * r1 * (P - X) + c2 * r2 * (G_x - X)
                X = np.clip(np.round(X + V), 0, size)
                for i in range(POP):
                    F = ev(dec(X[i]))
                    if F <= PF[i]: PF[i], P[i] = F, X[i].copy()
                    if F < G_F or (F == G_F and (X[i] > 0).sum() < (G_x > 0).sum()): G_F, G_x = F, X[i].copy()
            S_t = dec(G_x)
        else:                                                    # fast selection strategy
            S_t = np.unique(np.concatenate([S_prev, [int(cl[int(np.argmax(su[cl]))]) for cl in clusters[Q_prev:]]])).astype(np.int64)
        if S_t.size:
            M1.append((S_t.tolist(), t, ev.b(np.unique(S_t))))
        S_prev = S_t
        yield S_t, ev.nfe


# ------------------------------------------------------------------ proposed: streaming RBS-PSO
def srbs(ctx, rng, history=True, tau=0.9, a_drop=0.3, a_add=0.4, p_mut=0.3, n_ls=2, lam=5,
         l_cap=100, l_min=10, red_w=0.2, r0=10, zpow=2.0, p_inj=0.5, renew_frac=0.25, search_at=None,
         mode=None, n_elite=2, k_prior=3.0, val_avg=False, val_reserve=15, val_k=3, val_m=3,
         fast_k=0, fast_cond=False):
    # mode (history used across searches, each search still starts from a fresh population):
    #   None      -> 'carry' if history else 'restart' (original behaviour)
    #   'elite'   -> fresh population, n_elite particles seeded from the previous best subset + newly arrived features
    #   'prior'   -> fresh population, sampling weights boosted for features that were in earlier best subsets
    #   'elite+prior'
    if mode is None: mode = 'carry' if history else 'restart'
    use_elite, use_prior = 'elite' in mode, 'prior' in mode
    freq, n_search, newG, prev_best, archive = {}, 0, [], None, []
    Z, su, ev = ctx['Z'], ctx['su'], ctx['ev']
    pool, clus, leaders = [], {}, []
    parts, PB, PF = None, None, None
    gpart, gF = None, np.inf
    Dseen = 0

    def weights(cands, present):
        order = np.argsort(np.argsort(-su[cands]))          # rank of each candidate within cands
        w = 1.0 / (order + r0) ** zpow
        if use_prior and n_search:
            w = w * (1.0 + k_prior * np.array([freq.get(int(f), 0.0) for f in cands]) / n_search)
        if present:
            pc = {clus[f] for f in present}
            w = w * np.array([red_w if clus[f] in pc else 1.0 for f in cands])
            w[np.isin(cands, list(present))] = 0
        return w

    def add_from(x, cands, n):
        x = set(x)
        for _ in range(n):
            w = weights(cands, x)
            if w.sum() <= 0: break
            x.add(int(cands[rng.choice(cands.size, p=w / w.sum())]))
        return x

    def fresh(P):
        Lmax = int(min(P.size, l_cap)); lo = min(l_min, Lmax)
        L = int(np.clip(np.round(np.exp(rng.uniform(np.log(lo), np.log(Lmax)))), lo, Lmax))
        return add_from(set(), P, L)

    fast_add = set()
    for t, G in enumerate(ctx['groups']):
        Dseen += G.size; ev.D = Dseen
        if ctx.get('pool_sets') is not None:
            # candidate pool given from outside (e.g. SAOLA-MI's current selection after window t);
            # features new to the pool are clustered like relevant features
            cur = np.array(sorted(ctx['pool_sets'][t]), np.int64)
            Gr = np.array([f for f in cur if int(f) not in clus], np.int64)
            Gr = Gr[np.argsort(-su[Gr])] if Gr.size else Gr
        else:
            Gr = relevant(G, su); Gr = Gr[np.argsort(-su[Gr])]
        n_lead0 = len(leaders)
        for f in Gr:                                           # soft clusters, Pearson vs leaders
            if leaders:
                r = np.abs(Z[:, leaders].T @ Z[:, f])
                k = int(np.argmax(r))
                if r[k] >= tau: clus[int(f)] = clus[leaders[k]]; pool.append(int(f)); continue
            clus[int(f)] = len(leaders); leaders.append(int(f)); pool.append(int(f))
        P = cur if ctx.get('pool_sets') is not None else np.array(pool, np.int64)
        newG.extend(int(f) for f in Gr)
        if P.size == 0:
            yield np.array([], np.int64), ev.nfe; continue
        if search_at is not None and (t + 1) not in search_at:     # no search in this window: keep S_{t-1}
            if fast_k and gpart:
                # evaluation-free fast update: add this window's strongest new cluster leaders (by SU);
                # with fast_cond, only those at least as relevant as the median feature of the current subset
                new_lead = sorted(leaders[n_lead0:], key=lambda f: -su[f])[:fast_k]
                thr = np.median(su[list(gpart)]) if fast_cond else -np.inf
                fast_add.update(int(f) for f in new_lead if su[f] >= thr)
            out = (gpart | fast_add) if gpart else set()
            yield (np.array(sorted(out), np.int64) if out else np.array([], np.int64)), ev.nfe; continue
        fast_add = set()
        start_nfe = ev.nfe
        budget = ev.nfe + WIN_BUDGET - (val_reserve if val_avg else 0)
        refolded = bool(ctx.get('refold')) and n_search > 0
        if refolded:
            ctx['refold'](n_search)                            # new CV partition for this search
        if mode != 'carry' or parts is None:
            parts = [fresh(P) for _ in range(POP)]
            if use_elite and prev_best:
                NG = np.array(newG, np.int64)
                for i in range(min(n_elite, POP)):
                    seed = set(prev_best)
                    parts[i] = add_from(seed, NG, int(rng.integers(1, 4))) if (NG.size and i > 0) else seed
            newG = []
            PB, PF = [set(p) for p in parts], np.array([ev(p) for p in parts])
            gpart, gF = None, np.inf
        else:
            if refolded:                                       # old bests must re-earn their fitness on the new folds
                PF = np.array([ev(p) for p in PB]); gF = ev(gpart)
            else:
                PF = np.array([ev.rescore(p) for p in PB])      # D_seen changed: no new FE
                gF = ev.rescore(gpart)
            for i in range(POP):
                if Gr.size and rng.random() < p_inj:
                    parts[i] = add_from(parts[i], Gr, int(rng.integers(1, 4)))
            for i in np.argsort(PF)[-int(POP * renew_frac):]:
                parts[i] = fresh(P)
            for i in range(POP):
                F = ev(parts[i])
                if F < PF[i]: PF[i], PB[i] = F, set(parts[i])
        for i in range(POP):
            if PF[i] < gF or (PF[i] == gF and gpart is not None and len(PB[i]) < len(gpart)):
                gF, gpart = PF[i], set(PB[i])
        stall = 0
        while ev.nfe < budget:
            g_before = gF
            for i in range(POP):
                if ev.nfe >= budget: break
                r = rng.random()
                if r < 0.4: e = PB[i]
                elif r < 0.8: e = gpart
                else:
                    j1, j2 = rng.choice(POP, 2, replace=False); e = PB[j1] if PF[j1] < PF[j2] else PB[j2]
                x = parts[i]
                y = {f for f in x if f in e or rng.random() >= a_drop}
                y |= {f for f in e if f not in x and rng.random() < a_add}
                if rng.random() < p_mut:
                    op = rng.integers(3)
                    if op == 0: y = add_from(y, P, 1)
                    elif op == 1 and len(y) > 1: y.discard(list(y)[rng.integers(len(y))])
                    elif y:
                        f = list(y)[rng.integers(len(y))]
                        sib = [h for h in pool if clus[h] == clus[f] and h != f]
                        if sib: y.discard(f); y.add(sib[rng.integers(len(sib))])
                if not y: y = add_from(y, P, 1)
                parts[i] = y
                F = ev(y)
                if F < PF[i] or (F == PF[i] and len(y) < len(PB[i])): PF[i], PB[i] = F, set(y)
                if F < gF or (F == gF and len(y) < len(gpart)): gF, gpart = F, set(y)
            for _ in range(n_ls):
                if ev.nfe >= budget: break
                cand = set(gpart)
                if rng.random() < 0.5 and len(cand) > 1:
                    ks = np.array(list(cand)); wv = 1 / (su[ks] + 1e-9)
                    cand.discard(int(ks[rng.choice(ks.size, p=wv / wv.sum())]))
                else:
                    src = Gr if (Gr.size and rng.random() < 0.5) else P
                    cand = add_from(cand, src, 1)
                F = ev(cand)
                if F < gF or (F == gF and len(cand) < len(gpart)): gF, gpart = F, cand
            stall = 0 if gF < g_before else stall + 1
            if stall >= lam:
                stall = 0
                for i in np.argsort(PF)[-POP // 3:]:
                    parts[i] = add_from({f for f in gpart if rng.random() < 0.7}, P, int(rng.integers(1, 4)))
        if val_avg:
            # choose the output among this search's top pbests (+ the archive of earlier outputs when history is used)
            # by the mean fitness over the last val_m fold sets, which damps the winner's curse of a single CV split
            cands = []
            for i in np.argsort(PF):
                if PB[i] not in cands: cands.append(set(PB[i]))
                if len(cands) >= val_k: break
            if gpart not in cands: cands.insert(0, set(gpart))
            if mode != 'restart':
                for a in archive:
                    if a not in cands: cands.append(a)
            ks = list(range(max(0, ev.fk - val_m + 1), ev.fk + 1))
            sc = []
            for c in cands:
                vals = []
                for k in ks:
                    if ev.nfe >= start_nfe + WIN_BUDGET and (k != ev.fk): continue
                    vals.append(ev.score_on(c, k))
                sc.append(np.mean(vals))
            order = sorted(range(len(cands)), key=lambda j: (sc[j], len(cands[j])))
            gpart = cands[order[0]]
            archive = [cands[j] for j in order[:val_k]]
        n_search += 1; prev_best = set(gpart)
        if use_prior:
            for f in gpart: freq[f] = freq.get(f, 0.0) + 1.0
            for i in np.argsort(PF)[:5]:
                for f in PB[i]: freq[f] = freq.get(f, 0.0) + 0.2
        yield np.array(sorted(gpart), np.int64), ev.nfe


METHODS = {'SAOLA': saola, 'SFS-DPSO': sfsdpso, 'SRBS-PSO': srbs,
           'SRBS-noHist': lambda ctx, rng: srbs(ctx, rng, history=False),
           'SFS-DPSO-eq': lambda ctx, rng: sfsdpso(ctx, rng, beta=-1.0),
           'SRBS-r75': lambda ctx, rng: srbs(ctx, rng, renew_frac=0.75),
           'SRBS-r50': lambda ctx, rng: srbs(ctx, rng, renew_frac=0.5)}
_data = {}


def job(args):
    name, run, method = args
    if name not in _data:
        from sfsdpso_faithful import load_any
        _data[name] = load_any(name)
    X, y = _data[name]
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.3, random_state=run).split(X, y))
    Xtr, Xte = minmax(X[tr], X[te]); ytr, yte = y[tr], y[te]
    D = X.shape[1]
    perm = np.random.default_rng(10_000 + run).permutation(D)
    Z = Xtr.astype(np.float32) - Xtr.mean(0); nz = np.linalg.norm(Z, axis=0); nz[nz == 0] = 1; Z /= nz
    ctx = dict(groups=np.array_split(perm, min(W, D)), su=su_scores(Xtr, ytr),
               B=np.minimum((Xtr * BINS).astype(np.int64), BINS - 1), Z=Z, ev=SEval(Xtr, ytr))
    rng = np.random.default_rng(run * 1000 + zlib.crc32(method.encode()) % 997)
    t0 = time.time(); curve = []; S = np.array([], np.int64); nfe = 0
    for S, nfe in METHODS[method](ctx, rng):
        curve.append(test_eval(Xtr, ytr, Xte, yte, S)[0] if S.size else 0.0)
    sec = time.time() - t0
    b, a = test_eval(Xtr, ytr, Xte, yte, S) if S.size else (0.0, 0.0)
    return dict(ds=name, run=run, method=method, test_bacc=b, test_acc=a, size=int(S.size),
                time=sec, nfe=int(nfe), D=int(D), curve=curve)


if __name__ == '__main__':
    out = sys.argv[1]
    datasets = sys.argv[2].split(',')
    runs = [int(r) for r in sys.argv[3].split(',')] if ',' in sys.argv[3] else list(range(int(sys.argv[3])))
    methods = sys.argv[4].split(',') if len(sys.argv) > 4 else list(METHODS)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line); done.add((r['ds'], r['run'], r['method']))
    jobs = [(d, r, m) for d in datasets for r in runs for m in methods if (d, r, m) not in done]
    print(len(jobs), 'jobs', flush=True)
    with Pool(int(os.environ.get('NPROC', 2))) as pool, open(out, 'a') as f:
        for res in pool.imap_unordered(job, jobs):
            f.write(json.dumps(res) + '\n'); f.flush()
            print(f"{res['ds']:12s} r{res['run']} {res['method']:11s} bacc={res['test_bacc']:.4f} "
                  f"size={res['size']:5d} t={res['time']:.1f}s nfe={res['nfe']}", flush=True)
