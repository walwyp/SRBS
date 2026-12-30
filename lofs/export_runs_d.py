"""Training splits for the discrete LOFS variants: three states per feature as in mRMR (Peng et al. 2005):
below mean - sd/2 -> 1, above mean + sd/2 -> 3, else 2; mean and sd from the training set."""
import sys, numpy as np, scipy.io
import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'code'))
import sfsdpso_faithful as F
for name in sys.argv[1].split(','):
    X, y = F.load_any(name)
    for run in range(int(sys.argv[2])):
        Xtr, Xte, ytr, yte = F.split(X, y, run)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        B = np.where(Xtr < mu - sd / 2, 1, np.where(Xtr > mu + sd / 2, 3, 2))
        scipy.io.savemat(f'lofs_runs_d/{name}_{run}.mat', {'data': np.hstack([B, (ytr + 1)[:, None]]).astype(np.float64)})
