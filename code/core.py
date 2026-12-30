"""Shared evaluation framework: preprocessing, SU ranking, LOO 1-NN fitness, test evaluation."""
import numpy as np

ALPHA = 0.9  # fitness = ALPHA*(1-BACC_LOO) + (1-ALPHA)*|S|/D  (minimised, same for every wrapper)


def minmax(Xtr, Xte):
    lo, hi = Xtr.min(0), Xtr.max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    return (Xtr - lo) / rng, np.clip((Xte - lo) / rng, 0, 1)


def su_scores(X, y, bins=10):
    """Symmetric uncertainty of every feature with the class (X already scaled to [0,1])."""
    n, d = X.shape
    c = int(y.max()) + 1
    B = np.minimum((X * bins).astype(np.int64), bins - 1)
    py = np.bincount(y, minlength=c) / n
    hy = -(py[py > 0] * np.log2(py[py > 0])).sum()
    su = np.zeros(d)
    step = max(1, 2_000_000 // max(n, 1))
    for s in range(0, d, step):
        Bb = B[:, s:s + step]
        k = Bb.shape[1]
        flat = (np.arange(k)[None, :] * bins * c + Bb * c + y[:, None]).ravel()
        joint = np.bincount(flat, minlength=k * bins * c).reshape(k, bins, c) / n
        px = joint.sum(2)
        with np.errstate(divide='ignore', invalid='ignore'):
            hx = -np.nansum(np.where(px > 0, px * np.log2(px), 0), 1)
            hxy = -np.nansum(np.where(joint > 0, joint * np.log2(joint), 0), (1, 2))
        ig = hx + hy - hxy
        den = hx + hy
        su[s:s + k] = np.where(den > 0, 2 * ig / den, 0)
    return np.clip(su, 0, 1)


def bacc(y, p, c):
    rec = [np.mean(p[y == k] == k) for k in range(c) if np.any(y == k)]
    return float(np.mean(rec))


class Evaluator:
    """Leave-one-out 1-NN balanced accuracy on the training set, with a cache.
    Every call counts as one function evaluation (cached or not), so budgets are equal."""

    def __init__(self, Xtr, ytr):
        self.X = np.ascontiguousarray(Xtr, dtype=np.float32)
        self.y = ytr
        self.c = int(ytr.max()) + 1
        self.D = Xtr.shape[1]
        self.cache = {}
        self.nfe = 0

    def bacc_loo(self, S):
        Xs = self.X[:, S]
        sq = (Xs * Xs).sum(1)
        G = Xs @ Xs.T
        Dm = sq[:, None] + sq[None, :] - 2 * G
        np.fill_diagonal(Dm, np.inf)
        p = self.y[np.argmin(Dm, 1)]
        return bacc(self.y, p, self.c)

    def __call__(self, S):
        self.nfe += 1
        S = np.unique(np.asarray(S, dtype=np.int64))
        if S.size == 0:
            return 1.0, 0.0
        key = S.tobytes()
        if key in self.cache:
            return self.cache[key]
        b = self.bacc_loo(S)
        F = ALPHA * (1 - b) + (1 - ALPHA) * S.size / self.D
        self.cache[key] = (F, b)
        return F, b


def test_eval(Xtr, ytr, Xte, yte, S):
    S = np.unique(np.asarray(S, dtype=np.int64))
    c = int(max(ytr.max(), yte.max())) + 1
    A = Xtr[:, S].astype(np.float32)
    B = Xte[:, S].astype(np.float32)
    Dm = (B * B).sum(1)[:, None] + (A * A).sum(1)[None, :] - 2 * B @ A.T
    p = ytr[np.argmin(Dm, 1)]
    return bacc(yte, p, c), float(np.mean(p == yte))
