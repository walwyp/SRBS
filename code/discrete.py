"""Three-state discretisation (mRMR style) and a Python port of LOFS saola_mi.m (SAOLA with symmetric uncertainty)."""
import numpy as np


def three_state(Xtr):
    """1/2/3 for below mean - sd/2, in between, above mean + sd/2 (mean and sd from the training set)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    return np.where(Xtr < mu - sd / 2, 1, np.where(Xtr > mu + sd / 2, 3, 2)).astype(np.int64)


def _h(a):
    p = np.bincount(a) / a.size
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def su_disc(a, b):
    ha, hb = _h(a), _h(b)
    if ha + hb == 0: return 0.0
    k = int(b.max()) + 1
    hab = _h(a * k + b)
    return 2 * (ha + hb - hab) / (ha + hb)


def su_vs_class(B, y):
    return np.array([su_disc(B[:, i], y) for i in range(B.shape[1])])


def saola_mi_stream(B, y, groups, threshold=0.0):
    """Feature-by-feature SAOLA-MI as in LOFS saola_mi.m; yields the selected set after each group."""
    dep = su_vs_class(B, y)
    cur = []
    cache = {}

    def su_ij(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache: cache[key] = su_disc(B[:, i], B[:, j])
        return cache[key]

    for G in groups:
        for i in G:
            i = int(i)
            if dep[i] <= threshold: continue
            cur.append(i)
            others = [f for f in cur if f != i]
            for j in others:
                d = su_ij(i, j)
                if d <= threshold: continue
                if dep[j] > dep[i] and d > dep[i]:
                    cur = [f for f in cur if f != i]; break
                if dep[i] > dep[j] and d > dep[j]:
                    cur = [f for f in cur if f != j]
        yield list(cur)
