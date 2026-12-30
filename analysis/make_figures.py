"""Redraw the paper's three figures and the graphical abstract from the files in ../results.

Usage (from this folder):  python make_figures.py
Writes fig1_cd_diagram.pdf, fig2_anytime.pdf, fig3_gap_inherit.pdf and graphical_abstract.pdf here.
"""
import collections
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
BLUE = '#1F4E9C'
COLS = {'SRBS': BLUE, 'SAOLA-MI': '#a98261', 'SFS-DPSO': '#476a47'}
DS = ['SCADI', 'MFD', 'colon', 'SRBCT', 'warpAR10P', 'warpPIE10P', 'lung', 'DBWorld', 'DrivFace',
      'leukemia', 'ALLAML', 'ovarian']


def style(sizes=(9, 8, 7)):
    base, mid, small = sizes
    plt.rcParams.update({
        'font.size': base, 'axes.labelsize': base, 'axes.titlesize': base, 'legend.fontsize': mid,
        'xtick.labelsize': small, 'ytick.labelsize': small, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.direction': 'out',
        'ytick.direction': 'out', 'legend.frameon': False, 'axes.titleweight': 'normal',
        'axes.titlelocation': 'left', 'pdf.fonttype': 42, 'ps.fonttype': 42})


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')


def fig1():
    """Critical-difference diagram (Nemenyi, k = 7 methods, N = 12 datasets)."""
    R = json.load(open(os.path.join(RES, 'ranks_fixed.json')))['acc']['ranks']
    M = list(R); k, N = 7, 12; cd = 2.949 * np.sqrt(k * (k + 1) / (6 * N))
    order = sorted(M, key=R.get)
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    lo, hi = 1, k
    ax.set_xlim(lo - 3.0, hi + 3.0); ax.set_ylim(-3.0, 1.45)
    ax.hlines(0, lo, hi, color='black', lw=0.8)
    for v in range(lo, hi + 1):
        ax.vlines(v, 0, 0.12, color='black', lw=0.8); ax.text(v, 0.22, str(v), ha='center', va='bottom', fontsize=7)
    ax.hlines(0.95, lo, lo + cd, color='black', lw=1.0)
    for x in (lo, lo + cd): ax.vlines(x, 0.88, 1.02, color='black', lw=1.0)
    ax.text(lo + cd / 2, 1.06, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=7)
    left, right = order[:3], order[3:][::-1]
    for i, m in enumerate(left):
        y = -0.95 - 0.5 * i; r = R[m]
        ax.plot([r, r, lo - 0.05], [0, y, y], color='black', lw=0.7)
        ax.text(lo - 0.12, y, m, ha='right', va='center', fontsize=7, fontweight='bold' if m == 'SRBS' else 'normal')
    for i, m in enumerate(right):
        y = -0.95 - 0.5 * i; r = R[m]
        ax.plot([r, r, hi + 0.05], [0, y, y], color='black', lw=0.7)
        ax.text(hi + 0.12, y, m, ha='left', va='center', fontsize=7)
    rs = [R[m] for m in order]; cl = []
    for i in range(len(order)):
        j = max(jj for jj in range(i, len(order)) if rs[jj] - rs[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in cl): cl.append((i, j))
    for n, (i, j) in enumerate(cl):
        ax.hlines(-0.3 - 0.17 * n, rs[i] - 0.04, rs[j] + 0.04, color='#6B6B6B', lw=2.0)
    ax.text((lo + hi) / 2, -2.8, 'Average rank over 12 datasets (1 = best)', ha='center', va='center', fontsize=7)
    ax.axis('off')
    fig.savefig('fig1_cd_diagram.pdf'); plt.close(fig)


def anytime_means():
    F = [0.2, 0.4, 0.6, 0.8, 1.0]
    name = {'SRBS-500-noLS-F2': 'SRBS', 'SFS-DPSO': 'SFS-DPSO'}
    v = collections.defaultdict(list)
    for line in open(os.path.join(RES, 'panytime.jsonl')):
        r = json.loads(line)
        if r['method'] not in name or r['run'] > 29: continue
        for p in r['anytime']: v[(name[r['method']], r['ds'], p['frac'])].append(100 * p['acc'])
    off = json.load(open(os.path.join(RES, 'panytime_saola_official.json')))
    for d in DS:
        for r in range(30):
            for f in F: v[('SAOLA-MI', d, f)].append(100 * off[d][str(r)][str(f)]['acc'])
    dm = {key: np.mean(val) for key, val in v.items()}
    meth = ['SRBS', 'SAOLA-MI', 'SFS-DPSO']
    meanline = {m: [np.mean([dm[(m, d, f)] for d in DS]) for f in F] for m in meth}
    diff = {f: np.array([dm[('SRBS', d, f)] - dm[('SAOLA-MI', d, f)] for d in DS]) for f in F}
    return F, meanline, diff


def fig2():
    """Anytime accuracy: (a) mean over datasets, (b) per-dataset SRBS - SAOLA-MI."""
    F, meanline, diff = anytime_means(); X = [20, 40, 60, 80, 100]
    mk = {'SRBS': 'o', 'SAOLA-MI': 's', 'SFS-DPSO': '^'}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.08, 2.6), layout='constrained')
    for m in meanline:
        a.plot(X, meanline[m], marker=mk[m], color=COLS[m], lw=2.0 if m == 'SRBS' else 1.2,
               ms=5 if m == 'SRBS' else 4, zorder=3 if m == 'SRBS' else 2)
    dy = {'SRBS': 0.9, 'SAOLA-MI': -0.9, 'SFS-DPSO': 0}
    for m in meanline:
        a.text(104, meanline[m][-1] + dy[m], m, color=COLS[m] if m != 'SAOLA-MI' else '#7A5230',
               va='center', ha='left', fontsize=8)
    a.set_xticks(X); a.set_xlim(14, 128); a.set_ylim(75, 94)
    a.set_xlabel('Share of the feature stream received (%)'); a.set_ylabel('Mean test accuracy (%)')
    a.set_title('Mean over 12 datasets')
    a.yaxis.grid(True, color='#E6E6E6', lw=0.6); a.set_axisbelow(True)
    offx = np.linspace(-6, 6, len(DS))
    for x, f in zip(X, F):
        b.scatter(x + offx, np.sort(diff[f]), s=12, color=BLUE, alpha=0.75, lw=0, zorder=3)
        b.hlines(np.median(diff[f]), x - 8, x + 8, color='black', lw=1.6, zorder=4)
    b.axhline(0, color='#6B6B6B', lw=0.8, zorder=1)
    b.set_xticks(X); b.set_xlim(8, 112)
    b.set_xlabel('Share of the feature stream received (%)'); b.set_ylabel('SRBS \u2212 SAOLA-MI (pp)')
    b.set_title('Per-dataset difference (dots); median (bar)')
    b.yaxis.grid(True, color='#E6E6E6', lw=0.6); b.set_axisbelow(True)
    b.text(0.98, 0.97, '\u2191 higher = SRBS better', transform=b.transAxes, ha='right', va='top', fontsize=7, color='#6B6B6B')
    letter(a, 'a'); letter(b, 'b')
    fig.savefig('fig2_anytime.pdf', bbox_inches='tight'); plt.close(fig)


def gaps():
    g = collections.defaultdict(list)
    for line in open(os.path.join(RES, 'pform.jsonl')):
        r = json.loads(line)
        if r['method'] in ('SRBS-500', 'SRBS-500-Hcarry'):
            g[(r['method'], r['ds'])].append(100 * (r['cv'] - r['acc']))
    ds = sorted({d for _, d in g})
    return {m: {d: np.mean(g[(m, d)]) for d in ds} for m in ('SRBS-500', 'SRBS-500-Hcarry')}


def fig3():
    """Generalization gap (training CV - test accuracy), Restart vs Inherit."""
    gap = gaps()
    NM = {'colon': 'Colon', 'leukemia': 'Leukemia', 'lung': 'Lung', 'ovarian': 'Ovarian'}
    order = sorted(gap['SRBS-500'], key=lambda x: -gap['SRBS-500'][x])
    r = np.array([gap['SRBS-500'][x] for x in order]); h = np.array([gap['SRBS-500-Hcarry'][x] for x in order]); ch = h - r
    y = np.arange(len(order))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.08, 3.2), layout='constrained',
                               gridspec_kw={'width_ratios': [2.2, 1]}, sharey=True)
    a.hlines(y, r, h, color='#B0B0B0', lw=1.2, zorder=1)
    a.scatter(r, y, s=30, facecolor='white', edgecolor='#6B6B6B', lw=1.2, zorder=3, label='Restart')
    a.scatter(h, y, s=30, color=BLUE, zorder=4, label='Inherit')
    a.set_yticks(y); a.set_yticklabels([NM.get(x, x) for x in order])
    a.set_xlabel('Generalization gap: CV \u2212 test accuracy (pp)')
    a.set_xlim(-0.5, 20); a.xaxis.grid(True, color='#E6E6E6', lw=0.6); a.set_axisbelow(True)
    a.legend(loc='lower right')
    a.set_title('Gap per dataset (SRBS-LS, mean of 30 runs)')
    b.barh(y, ch, color=['#B23A3A' if c < 0 else BLUE for c in ch], height=0.6)
    b.axvline(0, color='#6B6B6B', lw=0.8)
    for yi, c in zip(y, ch):
        b.text(c + (0.08 if c >= 0 else -0.08), yi, f'{c:+.2f}', va='center', ha='left' if c >= 0 else 'right', fontsize=7)
    b.set_xlim(-1.2, 5.2); b.set_xlabel('Inherit \u2212 Restart (pp)')
    b.set_title('Change in gap'); b.tick_params(axis='y', length=0)
    letter(a, 'a'); letter(b, 'b')
    fig.savefig('fig3_gap_inherit.pdf', bbox_inches='tight'); plt.close(fig)


def graphical_abstract():
    _, meanline, _ = anytime_means(); gap = gaps()
    rest = float(np.mean(list(gap['SRBS-500'].values()))); inh = float(np.mean(list(gap['SRBS-500-Hcarry'].values())))
    nwider = sum(gap['SRBS-500-Hcarry'][d] > gap['SRBS-500'][d] for d in gap['SRBS-500'])
    fig = plt.figure(figsize=(5.12, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 0.72], left=0.005, right=0.985, top=0.87, bottom=0.25, wspace=0.42)
    s = fig.add_subplot(gs[0]); s.axis('off')
    s.set_title('SRBS: a subset after every group', fontsize=8)
    steps = ['Feature groups arrive\nG\u2081 \u2192 G\u2082 \u2192 \u2026 \u2192 G\u209c', 'SU filter + soft\nredundancy clusters',
             'Rank-biased\ncandidate pool', 'Set-based PSO at\n5 checkpoints; free\nfast update in between']
    hs = [0.19, 0.19, 0.19, 0.27]; tops = [1.0, 0.74, 0.48, 0.22]
    for i, (t, top, hgt) in enumerate(zip(steps, tops, hs)):
        last = i == len(steps) - 1; bot = top - hgt
        s.add_patch(FancyBboxPatch((0.02, bot), 0.96, hgt, boxstyle='round,pad=0.0,rounding_size=0.03',
                                   fc=BLUE if last else '#EEF2F8', ec=BLUE, lw=0.8))
        s.text(0.5, (top + bot) / 2, t, ha='center', va='center', fontsize=7, color='white' if last else 'black')
        if not last:
            s.add_patch(FancyArrowPatch((0.5, bot), (0.5, tops[i + 1]), arrowstyle='-|>', mutation_scale=7, color='#444444', lw=0.8))
    s.set_xlim(0, 1); s.set_ylim(-0.06, 1.0)
    a = fig.add_subplot(gs[1]); X = [20, 40, 60, 80, 100]
    sty = {'SRBS': (BLUE, 'o', 1.8), 'SAOLA-MI': ('#8C6D4F', 's', 1.0), 'SFS-DPSO': ('#7A7A7A', '^', 1.0)}
    for m in ['SFS-DPSO', 'SAOLA-MI', 'SRBS']:
        c, mk, lw = sty[m]; a.plot(X, meanline[m], color=c, marker=mk, ms=3.2, lw=lw, zorder=3 if m == 'SRBS' else 2)
    a.text(60, meanline['SRBS'][2] + 1.2, 'SRBS', color=BLUE, fontsize=7, ha='center', va='bottom')
    a.text(42, meanline['SAOLA-MI'][1] - 1.4, 'SAOLA-MI', color='#7A5230', fontsize=7, ha='left', va='top')
    a.text(42, meanline['SFS-DPSO'][1] - 1.2, 'SFS-DPSO', color='#5E5E5E', fontsize=7, ha='left', va='top')
    a.set_xticks(X); a.set_xlim(14, 106); a.set_ylim(74, 96)
    a.set_xlabel('Stream received (%)'); a.set_ylabel('Test accuracy (%)')
    a.set_title('Accurate early in the stream', fontsize=8)
    a.yaxis.grid(True, color='#E6E6E6', lw=0.5); a.set_axisbelow(True)
    b = fig.add_subplot(gs[2])
    b.bar([0, 1], [rest, inh], color=['white', BLUE], edgecolor=['#6B6B6B', BLUE], lw=1.0, width=0.62)
    for x, v in zip([0, 1], [rest, inh]): b.text(x, v + 0.15, f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    b.set_xticks([0, 1]); b.set_xticklabels(['Restart', 'Reuse\nswarm'])
    b.set_ylim(0, 9.5); b.set_ylabel('CV \u2212 test gap (pp)')
    b.set_title('Reuse overfits', fontsize=8)
    b.text(0.5, 9.3, f'wider on {nwider}/12\ndatasets', ha='center', va='top', fontsize=7)
    fig.text(0.005, 0.02, '12 high-dimensional datasets, 30 splits each; values are means over datasets.', fontsize=7, color='#6B6B6B')
    fig.savefig('graphical_abstract.pdf'); plt.close(fig)


if __name__ == '__main__':
    style((9, 8, 7)); fig1(); fig2(); fig3()
    style((8, 7, 7)); graphical_abstract()
    print('wrote fig1_cd_diagram.pdf, fig2_anytime.pdf, fig3_gap_inherit.pdf, graphical_abstract.pdf')
