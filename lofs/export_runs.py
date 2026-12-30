import sys, numpy as np, scipy.io
import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'code'))
import sfsdpso_faithful as F
from sklearn.model_selection import train_test_split
for name in sys.argv[1].split(','):
    X, y = F.load_any(name)
    for run in range(int(sys.argv[2])):
        Xtr, Xte, ytr, yte = F.split(X, y, run)
        lo, hi = Xtr.min(0), Xtr.max(0); r = np.where(hi > lo, hi - lo, 1)
        Xtr = (Xtr - lo) / r
        scipy.io.savemat(f'lofs_runs/{name}_{run}.mat', {'data': np.hstack([Xtr, (ytr + 1)[:, None]])})
