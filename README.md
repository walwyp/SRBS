# SRBS: rank-biased set search for group streaming feature selection

Code and results for the paper

> Yaopei Wang, Changhong Li, Dongfeng Yuan, Yufeng Wang. *Rank-biased set search for group streaming feature
> selection and an analysis of cross-validation overfitting from historical reuse.* Submitted to Applied Soft Computing.

This repository holds the exact code that produced every number in the paper, the per-run results, and the
scripts that turn them into the tables and figures. Running the code below on the same data reproduces the
recorded results exactly; we checked this on Colon, SRBCT and SCADI (split 0).

## Layout

| Folder | Contents |
|---|---|
| `code/` | SRBS, the re-implemented SFS-DPSO, the experiment drivers |
| `lofs/` | Scripts that run the official LOFS baselines (Fast-OSFS, SAOLA, Group-SAOLA) in GNU Octave |
| `results/` | One JSON line per dataset, split and method, for every experiment in the paper |
| `analysis/` | Statistics, figure script, and the full analysis notebook |
| `data/` | Where the 12 datasets go (not included; see `data/README.md`) |

## Setup

```bash
pip install -r requirements.txt          # Python 3.10 or later; the paper used 3.13
# put the datasets in data/ as described in data/README.md
```

## Running the experiments

All drivers take: output file, comma-separated datasets, number of splits (or a range `a-b`), comma-separated
methods. They append to the output file and skip runs already in it. Split `r` is a stratified 70/30 split with
`random_state = r`; the paper uses splits 0–29.

```bash
cd code
# SRBS (final method: 5 checkpoints x 100 fitness evaluations, no local search)
python proto2.py ../my_results.jsonl colon,SRBCT 30 SRBS-500-XnoLS
# Re-implemented SFS-DPSO (Section 5.3)
python sfsdpso_faithful.py ../my_sfsdpso.jsonl colon,SRBCT 30
# Anytime accuracy at 20/40/60/80/100% of the stream (Table 6, Fig. 2)
python anytime.py ../my_anytime.jsonl colon,SRBCT 30 SRBS-500-noLS-F2,SFS-DPSO
```

Method names in `proto2.py` used in the paper:

| Name | Meaning |
|---|---|
| `SRBS-500-XnoLS` | SRBS as reported (Tables 3–5) |
| `SRBS-500` | SRBS with local search (SRBS-LS, Sections 7–8) |
| `SRBS-500-Xnorank`, `-Xnoredund`, `-Xonesearch`; `SRBS-N-norank`, `-noredund`, `-onesearch`, `-SP` | Component ablations (Section 7.1) |
| `SRBS-500-a80n100`, `-a90n100`, `-a95n100` | Size-penalty variants: alpha and size term (Section 7.3) |
| `SRBS-N-D3`, `SRBS-N-D3SP`, `SAOLA-MI-py` | Discretization and candidate-pool variants (Section 7.4) |
| `SRBS-500-Hcarry`, `-Helite`, `-Hprior`, `-Hcarry-refold`, `-Helite-refold`, ... | Historical reuse: inherit the swarm, elites, priors; `-refold` re-draws the CV folds (Section 8) |
| `SRBS-noHist`, `SFS-DPSO-eq` | Equal-budget comparison with SFS-DPSO (Section 7.2) |

`SRBS-500-noLS-F2` in `anytime.py` is the same method as `SRBS-500-XnoLS`, run so that the fast update between
checkpoints (top-2 new leaders) is recorded; its output after the last group equals that of `SRBS-500-XnoLS`.

## LOFS baselines (GNU Octave)

Download LOFS from https://github.com/kuiy/LOFS and set `LOFS_DIR` to its top folder. `lofs/patch/` replaces four
LOFS Octave functions with versions that avoid an Octave error on empty sets (the MATLAB logic, unchanged);
`lofs/mi/` holds MIToolbox, compiled for Octave once:

```bash
cd lofs/mi && mkoctfile --mex MIToolboxMex.c MutualInformation.c Entropy.c CalculateProbability.c ArrayOperations.c -o MIToolboxMex && cd ..
mkdir -p lofs_runs lofs_runs_d
python export_runs.py colon 30          # training splits, min-max scaled (Z-test versions)
python export_runs_d.py colon 30        # training splits, three states as in mRMR (MI versions)
LOFS_DIR=/path/to/LOFS-master octave-cli run_lofs_z.m colon "0:29" "Fast-OSFS,SAOLA,Group-SAOLA"
LOFS_DIR=/path/to/LOFS-master octave-cli run_lofs_d.m colon "0:29" "Fast-OSFS-d,SAOLA-mi,Group-SAOLA-mi"
LOFS_DIR=/path/to/LOFS-master octave-cli run_saola_anytime.m colon "0:29" "[400 800 1200 1600 2000]"   # anytime SAOLA-MI: feature counts after 20..100% of the groups
python eval_lofs.py 'lofs_out_[!d]*.txt' lofs_results.jsonl      # test accuracy with the same SVM and splits
python eval_lofs.py 'lofs_out_d_*.txt' lofs_results_d.jsonl
```

The raw Octave outputs of the paper's runs are in `results/lofs_raw/`.

## Results files

Each line holds `ds`, `run` (split), `method`, test accuracy `acc`, balanced accuracy `bacc`, training 5-fold CV
accuracy of the final subset `cv` (SRBS variants), subset size `d`, fitness evaluations `nfe` and CPU time `time`.

| File | Used for |
|---|---|
| `pablate.jsonl` | SRBS (`SRBS-500-XnoLS`, Tables 3–5) and the `SRBS-500-X*` ablations (Section 7.1) |
| `pfinal2.jsonl`, `pfinal3.jsonl` | `SRBS-N-*` variants of the final method on 30 splits, incl. the SAOLA-MI candidate pool (`SRBS-N-SP`) |
| `proto2.jsonl`, `proto2_mfd.jsonl` | Size-penalty variants, equal-budget comparison, MFD high budget (Sections 7.2–7.3) |
| `ptune2.jsonl` | Discretization and candidate-pool variants on 6 splits per dataset |
| `pform.jsonl` | Restart vs. Inherit vs. Elite + re-fold, 30 splits (Table 11, Fig. 3) |
| `ptune.jsonl`, `atune.jsonl`, `pcv.jsonl` | Tuning and exploratory runs on 6 splits per dataset |
| `faithful.jsonl`, `faithful_b.jsonl` | Re-implemented SFS-DPSO (`_b` adds balanced accuracy; same runs) |
| `lofs_results.jsonl`, `lofs_results_d.jsonl` | LOFS baselines, Z-test and mutual-information versions |
| `panytime.jsonl`, `panytime_saola_official.json` | Anytime accuracy (Table 6, Fig. 2); SAOLA-MI from the official LOFS code |
| `panytime_saola.jsonl` | Anytime SAOLA-MI from our Python port (superseded by the official values) |
| `fullfeat_runs.json`, `fullfeat.json` | Linear SVM on all features |
| `ranks_fixed.json`, `stats_cd.json` | Average ranks, Friedman and Holm tests (Fig. 1, Section 6.2) |

## Analysis

- `analysis/make_figures.py` redraws Figs. 1–3 and the graphical abstract from `results/`.
- `analysis/stats_cd.py` computes average ranks, the Friedman test and Holm-adjusted comparisons.
- `analysis/srbs_analysis_record.ipynb` is the complete record of the analysis as it was run, cell by cell with
  its outputs, including the per-dataset Wilcoxon signed-rank tests (differences rounded to 9 decimals; a dataset
  with all 30 differences zero counts as a tie) and every table. Paths in it point to the original working folder.

## Notes

- Fitness: 0.9 x (1 − 5-fold CV accuracy of a linear SVM, C = 1) + 0.1 x |S| / D_t, on the training split only.
- Running time is process CPU time, single-threaded; LOFS times are Octave wall-clock (`tic`/`toc`).
- The code for the experiments, the statistical tests and the figures was written with the assistance of a
  generative AI tool (Claude, Anthropic) and checked by the authors; see Section 5.6 of the paper.

## License

GNU General Public License v3.0 (see `LICENSE`). `lofs/patch/` is derived from LOFS (GPL-3.0, Kui Yu, Wei Ding
and Xindong Wu); `lofs/mi/` is MIToolbox by Adam Pocock, under its own license as stated in its source files.
