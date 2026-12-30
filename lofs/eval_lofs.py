"""Evaluate subsets from the official LOFS code (Octave) with the same linear SVM / test split."""
import glob, json, sys, numpy as np, warnings
warnings.filterwarnings('ignore')
import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'code'))
import sfsdpso_faithful as F
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
PAT, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('lofs_out_[!d]*.txt', 'lofs_results.jsonl')
cache, out = {}, open(OUT, 'w')
for f in sorted(glob.glob(PAT)):
    for line in open(f):
        p = line.rstrip('\n').split('\t')
        name, run, m, tm = p[0], int(p[1]), p[2], float(p[3])
        S = [int(v) - 1 for v in p[4].split()] if len(p) > 4 and p[4].strip() else []
        if name not in cache: cache[name] = F.load_any(name)
        X, y = cache[name]
        Xtr, Xte, ytr, yte = F.split(X, y, run)
        lo, hi = Xtr.min(0), Xtr.max(0); r = np.where(hi > lo, hi - lo, 1)
        Xtr = (Xtr - lo) / r; Xte = np.clip((Xte - lo) / r, 0, 1)
        acc, bac = F.test_scores(Xtr, ytr, Xte, yte, S)
        out.write(json.dumps(dict(ds=name, run=run, method=m, acc=acc, bacc=bac, d=len(S), nfe=0, time=tm)) + '\n')
