"""
WFPV-GA on PPG-DaLiA with subject-wise cross-validated parameter choice (the previously reported PPG-DaLiA number).

  * 3 folds of 5 subjects (np.random.RandomState(0).permutation of S1..S15). For each fold the setting
    with the lowest mean per-subject MAE WITHOUT rejection on the other 10 subjects is chosen and applied
    unchanged to the 5 held-out subjects, so every subject is scored once with settings it was not tuned on.
  * Objective = no-rejection MAE, so tuning cannot win by rejecting more; the rejection gate is not tuned.
  * Grid (36): pre-filter low cut 0.5/0.65/0.8 Hz x HR floor 40/60 BPM x gait SD 0.3/0.5/0.8 m/s^2
    x HMM gait kernel (up, down) (3.0, 0.7) main / (2.0, 1.5); spectrum window 12 s.
  * Labels: label i <-> algorithm window centred at 2i+4 s. Metric: mean over subjects of per-subject MAE.

usage: python scripts/tune_dalia.py --workers N      (after scripts/prepare_data.py dalia)
writes results/tuning_dalia/*.csv|txt|json
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from wfpvga import algorithm as bl, paths  # noqa: E402
from wfpvga.datasets import dalia  # noqa: E402

CACHE = paths.DALIA_CACHE
OUT = paths.TUNING
SUBJECTS = dalia.SUBJECTS
N_FOLDS = 3
GRID = dict(pre_lo=[0.5, 0.65, 0.8], hr_lo=[40, 60], gait_sd=[0.3, 0.5, 0.8],
            hmm=[(3.0, 0.7), (2.0, 1.5)], spec_win=[12])


def configs():
    return [dict(pre_lo=p, hr_lo=lo, gait_sd=sd, hmm_up=u, hmm_down=d, spec_win=sw)
            for p, lo, sd, (u, d), sw in itertools.product(*GRID.values())]


def folds():
    perm = np.random.RandomState(0).permutation(SUBJECTS)
    return [sorted(perm[k::N_FOLDS].tolist(), key=lambda s: int(s[1:])) for k in range(N_FOLDS)]


# ── cache: 25 Hz signal, labels, activity code at each label-window centre ──
def build_cache(sid):
    f = CACHE / f'{sid}.npz'
    if not f.exists():
        np.savez(f, **dalia.prepare(paths.DALIA_DIR / sid / f'{sid}.pkl'))
    return sid


def fingerprint():
    src = Path(bl.__file__).parent
    return {f: hashlib.md5((src / f).read_bytes()).hexdigest()
            for f in ('wfpv.py', 'gait.py', 'tracker.py', 'algorithm.py')}


_DATA = {}


def data(sid):
    if sid not in _DATA:
        z = np.load(CACHE / f'{sid}.npz')
        _DATA[sid] = (z['sig'], z['label'], z['act'])
    return _DATA[sid]


def on_labels(est, n):
    """label i <-> window 2i (window j is centred at j + 4 s)."""
    out = np.full(n, np.nan)
    idx = 2 * np.arange(n)
    ok = idx < len(est)
    out[ok] = est[idx[ok]]
    return out


def evaluate(args):
    """One (config, subject): per-activity sums of |error| and counts, raw and gated."""
    ci, cfg, sid = args
    sig, label, act = data(sid)
    r = bl.wfpv_ga(sig, keep_posterior=False, **cfg)
    n = len(label)
    rows = []
    for kind, est in (('raw', on_labels(r['hr_raw'], n)), ('gated', on_labels(r['hr'], n))):
        err = np.abs(est - label)
        ok = ~np.isnan(err)
        for a in np.unique(act):
            m = act == a
            rows.append((ci, sid, int(a), kind, float(err[m & ok].sum()), int((m & ok).sum()), int(m.sum())))
    return rows


def subject_metrics(long, kind):
    d = long[long.kind == kind]
    g = d.groupby(['cfg', 'subject'])[['abs_err_sum', 'n_est', 'n_ref']].sum()
    return pd.DataFrame({'MAE': g.abs_err_sum / g.n_est.replace(0, np.nan), 'coverage': 100 * g.n_est / g.n_ref})


def analyse(long, cfgs):
    raw, gated = subject_metrics(long, 'raw'), subject_metrics(long, 'gated')
    default = next(i for i, c in enumerate(cfgs) if c == bl.MAIN)
    floor40 = next(i for i, c in enumerate(cfgs) if c == {**bl.MAIN, 'hr_lo': 40})

    grid = pd.DataFrame({'raw_MAE': raw.MAE.groupby('cfg').mean(), 'gated_MAE': gated.MAE.groupby('cfg').mean(),
                         'gated_coverage': gated.coverage.groupby('cfg').mean()})
    grid = pd.read_csv(OUT / 'grid_configs.csv').set_index('cfg').join(grid).sort_values('raw_MAE')
    grid.to_csv(OUT / 'grid_all_subjects_in_sample.csv')

    chosen, per = [], []
    for k, test in enumerate(folds()):
        train = [s for s in SUBJECTS if s not in test]
        score = raw.MAE.unstack('subject')[train].mean(axis=1)
        best = int(score.idxmin())
        chosen.append(dict(fold=k + 1, test_subjects=' '.join(test), chosen_cfg=best, id=bl.cfg_id(cfgs[best]),
                           **cfgs[best], train_raw_MAE=score[best], train_raw_MAE_default=score[default]))
        for s in test:
            for name, ci in (('Main code (default)', default), ('Main code, floor 40', floor40),
                             ('Tuned (CV)', best)):
                per.append(dict(subject=s, fold=k + 1, method=name, cfg=ci,
                                raw_MAE=raw.MAE[(ci, s)], gated_MAE=gated.MAE[(ci, s)],
                                gated_coverage=gated.coverage[(ci, s)]))
    chosen, per = pd.DataFrame(chosen), pd.DataFrame(per)
    chosen.to_csv(OUT / 'cv_chosen_parameters.csv', index=False)
    per.to_csv(OUT / 'cv_test_metrics_per_subject.csv', index=False)
    summ = per.groupby('method')[['raw_MAE', 'gated_MAE', 'gated_coverage']].agg(['mean', 'std']).round(2)
    summ.to_csv(OUT / 'cv_test_summary.csv')

    act_rows = []
    for _, r in per.iterrows():
        d = long[(long.cfg == r.cfg) & (long.subject == r.subject)]
        for (a, kind), g in d.groupby(['act', 'kind']):
            if g.n_ref.sum():
                act_rows.append(dict(subject=r.subject, method=r.method, activity=dalia.ACTIVITIES.get(a, str(a)),
                                     kind=kind, MAE=g.abs_err_sum.sum() / g.n_est.sum() if g.n_est.sum() else np.nan,
                                     coverage=100 * g.n_est.sum() / g.n_ref.sum()))
    act = pd.DataFrame(act_rows)
    act.groupby(['activity', 'kind', 'method'])[['MAE', 'coverage']].mean().round(2).unstack('method') \
        .to_csv(OUT / 'cv_test_by_activity.csv')

    w = per.pivot(index='subject', columns='method', values=['raw_MAE', 'gated_MAE'])
    lines = []
    for m in ('raw_MAE', 'gated_MAE'):
        for ref in ('Main code (default)', 'Main code, floor 40'):
            d = w[m]['Tuned (CV)'] - w[m][ref]
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            lines.append(f'{m}: tuned better than {ref} in {(d < 0).sum()}/15 subjects, '
                         f'mean change {d.mean():+.2f} BPM, Wilcoxon p = {p:.3g}')
    (OUT / 'cv_tests.txt').write_text('\n'.join(lines) + '\n')

    pd.set_option('display.width', 220)
    print('\nChosen parameters per fold:\n', chosen.to_string(index=False))
    print('\nHeld-out test subjects (mean over 15):\n', summ.to_string())
    print('\n' + '\n'.join(lines))
    print('\nBest 10 configs in-sample (all 15 subjects, optimistic):\n', grid.head(10).round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(min(a.workers, 6)) as p:                       # DaLiA pickles are large
        p.map(build_cache, SUBJECTS)
    print(f'cache ready {time.time() - t0:.0f} s; folds: {folds()}', flush=True)

    check = bl.check_identical(data('S5')[0])
    print('wrapper reproduces the main code on S5:', check, flush=True)
    (OUT / 'identity_check_S5.json').write_text(json.dumps(check, indent=2))
    if not all(check.values()):
        sys.exit('wrapper does not reproduce the main code')

    cfgs = configs()
    pd.DataFrame([dict(cfg=i, id=bl.cfg_id(c), **c) for i, c in enumerate(cfgs)]).to_csv(
        OUT / 'grid_configs.csv', index=False)
    jobs = [(i, c, s) for i, c in enumerate(cfgs) for s in SUBJECTS]
    rows = []
    with Pool(a.workers) as p:
        for k, r in enumerate(p.imap_unordered(evaluate, jobs, chunksize=4), 1):
            rows += r
            if k % 90 == 0:
                print(f'{k}/{len(jobs)} runs  {time.time() - t0:.0f} s', flush=True)
    long = pd.DataFrame(rows, columns=['cfg', 'subject', 'act', 'kind', 'abs_err_sum', 'n_est', 'n_ref'])
    long.to_csv(OUT / 'grid_errors_long.csv', index=False)
    print(f'grid done {time.time() - t0:.0f} s', flush=True)
    analyse(long, cfgs)
    (OUT / 'run_meta.json').write_text(json.dumps({'algorithm_md5': fingerprint(),
                                                   'runtime_s': round(time.time() - t0, 1)}, indent=2))
    print(f'total {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
