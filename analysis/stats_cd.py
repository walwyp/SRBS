"""Friedman test, Holm post-hoc vs control and Nemenyi critical difference (Demsar, JMLR 2006)
on mean test accuracy per dataset."""
import json, collections, sys, numpy as np
from scipy.stats import friedmanchisquare, norm, rankdata

DS = ['SCADI', 'MFD', 'colon', 'SRBCT', 'warpAR10P', 'warpPIE10P', 'lung', 'DBWorld', 'DrivFace',
      'leukemia', 'ALLAML', 'ovarian']
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load(files):
    R = collections.defaultdict(dict)
    for fn in files:
        for l in open(fn):
            r = json.loads(l); R[(r.get('method', 'SFS-DPSO'), r['ds'])][r['run']] = r
    return R


def analyse(R, M, control, ds=DS, metric='acc'):
    ds = [d for d in ds if all(len(R[(m, d)]) == 30 for m in M)]
    X = np.array([[np.mean([R[(m, d)][i][metric] for i in range(30)]) for m in M] for d in ds])
    N, k = X.shape
    ranks = np.array([rankdata(-row) for row in X]).mean(0)
    chi = friedmanchisquare(*X.T)
    se = np.sqrt(k * (k + 1) / (6 * N))
    c = M.index(control)
    others = [j for j in range(k) if j != c]
    p = {j: 2 * (1 - norm.cdf(abs(ranks[j] - ranks[c]) / se)) for j in others}
    order = sorted(others, key=lambda j: p[j])
    holm, adj_prev = {}, 0
    for i, j in enumerate(order):
        adj = min(1.0, max(adj_prev, (len(others) - i) * p[j])); holm[j] = adj; adj_prev = adj
    cd = Q05[k] * se
    return dict(datasets=ds, N=N, k=k, ranks=dict(zip(M, ranks.round(3))), friedman_p=float(chi.pvalue),
                friedman_stat=float(chi.statistic), cd=float(cd),
                holm={M[j]: dict(p=float(p[j]), p_holm=float(holm[j])) for j in others})


if __name__ == '__main__':
    R = load(['faithful.jsonl', 'proto2.jsonl', 'lofs_results.jsonl'])
    out = {}
    out['main'] = analyse(R, ['Fast-OSFS', 'SAOLA', 'Group-SAOLA', 'SFS-DPSO', 'SRBS-500'], 'SRBS-500')
    out['with_eq'] = analyse(R, ['Fast-OSFS', 'SAOLA', 'Group-SAOLA', 'SFS-DPSO', 'SFS-DPSO-eq', 'SRBS-500'],
                             'SRBS-500')
    json.dump(out, open('stats_cd.json', 'w'), indent=1, ensure_ascii=False)
    for k, v in out.items():
        print(k, 'N', v['N'], 'k', v['k'], 'Friedman p', f"{v['friedman_p']:.2e}", 'CD', round(v['cd'], 3))
        print('  ranks', v['ranks'])
        for m, h in v['holm'].items(): print(f"  {m:12s} p={h['p']:.4f} Holm={h['p_holm']:.4f}")
