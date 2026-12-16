"""
Per-window outputs of every method on PPG-DaLiA, IEEE SPC 2015 and GalaxyPPG.
Writes one row per (reference window, method) to results/windows_<dataset>.csv.

Methods
  ga_main       WFPV-GA, main setting (wfpvga.MAIN)
  ga_tuned      DaLiA: WFPV-GA with the setting chosen for the subject's CV fold (run tune_dalia.py first).
                IEEE SPC: the DaLiA-chosen setting applied unchanged (transfer check).
  nogait        WFPV v2 alone (gait module disabled), main setting
  hmm           WFPV-HMM (wfpvga.wfpv_hmm), frozen design, ACC delayed by the label-free PPG-ACC lag
  watch_native  GalaxyPPG only: the watch's own heart rate (hrStatus == 1), as logged

Reference windows
  PPG-DaLiA, IEEE SPC: the datasets' 8 s windows with a 2 s shift (label i <-> algorithm window 2i).
  GalaxyPPG: 1 Hz ECG reference grid (scripts/prepare_data.py galaxy), in-protocol seconds with a valid
             reference; estimates are interpolated onto it without bridging gaps > 1.5 s.

usage: python scripts/run_benchmarks.py {dalia,ieee,galaxy} --workers N
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
from wfpvga import algorithm as alg, wfpv_hmm as wh, paths  # noqa: E402
from wfpvga.datasets import dalia, ieee_spc  # noqa: E402
from wfpvga.datasets.galaxyppg import DEV, TEST  # noqa: E402
from wfpvga.datasets.galaxyppg.data_io import load_subject, FS_WATCH  # noqa: E402
from wfpvga.datasets.galaxyppg.reference import to_grid  # noqa: E402

OUT = paths.RESULTS
COLS = ('hr', 'hr_raw', 'gait', 'conf', 'conf_map', 'post_sd', 'hmm_hr')
LABEL_STEP_S = 2


def align_to_labels(out, n_labels):
    """Label i covers [2i, 2i+8] s; WFPV window j covers [j, j+8] s, so label i <-> j = 2i."""
    W = len(out['t'])
    idx = np.arange(n_labels) * LABEL_STEP_S
    ok = idx < W
    res = {}
    for k, v in out.items():
        col = np.full(n_labels, np.nan if v.dtype.kind == 'f' else False, dtype=v.dtype)
        col[ok] = v[idx[ok]]
        res[k] = col
    res['has_output'] = ok
    return res


def chosen_settings():
    """Fold-chosen settings from tune_dalia.py: {subject: cfg dict}."""
    ch = pd.read_csv(paths.TUNING / 'cv_chosen_parameters.csv')
    per_subject = {}
    for _, r in ch.iterrows():
        cfg = {k: (int(r[k]) if k in ('hr_lo', 'spec_win') else float(r[k])) for k in alg.MAIN}
        for s in r['test_subjects'].split():
            per_subject[s] = cfg
    return per_subject


def frame(out, label, meta):
    n = len(label)
    a = align_to_labels(out, n)
    df = pd.DataFrame({'win': np.arange(n), 't_start_s': np.arange(n) * 2.0, 'label': label})
    for k in COLS:
        df[k] = a[k] if k in a else (False if k == 'gait' else np.nan)
    for k, v in meta.items():
        df[k] = v
    return df


def run_methods(sig, label, meta, tuned_cfg, lag):
    dfs = [frame(alg.wfpv_ga(sig), label, {**meta, 'method': 'ga_main', 'cfg_id': alg.cfg_id(alg.MAIN)})]
    if tuned_cfg is not None:
        dfs.append(frame(alg.wfpv_ga(sig, **tuned_cfg), label,
                         {**meta, 'method': 'ga_tuned', 'cfg_id': alg.cfg_id({**alg.MAIN, **tuned_cfg})}))
    dfs.append(frame(alg.wfpv_nogait(sig), label, {**meta, 'method': 'nogait', 'cfg_id': 'wfpv_v2_main'}))
    dfs.append(frame(wh.run(sig, lag), label, {**meta, 'method': 'hmm', 'cfg_id': f'wfpv_hmm_lag{lag:+.2f}s'}))
    return pd.concat(dfs, ignore_index=True)


# ───────────── PPG-DaLiA ─────────────
def dalia_one(args):
    sid, cfg = args
    t0 = time.time()
    z = np.load(paths.DALIA_CACHE / f'{sid}.npz')
    sig, label, act = z['sig'], z['label'], z['act']
    lag, n_min = wh.lag_of([sig])
    split = 'hmm_dev' if sid in wh.DALIA_DEV else 'hmm_test'
    df = run_methods(sig, label, {'dataset': 'dalia', 'split': split, 'rec': sid}, cfg, lag)
    acts = np.array([dalia.ACTIVITIES.get(int(a), str(a)) for a in act])
    df['activity'] = np.tile(acts, df['method'].nunique())
    return df, {'rec': sid, 'n_labels': len(label), 'acc_unit': str(z['acc_unit']), 'tuned_cfg': alg.cfg_id(cfg),
                'lag_s': lag, 'moving_minutes': n_min, 'seconds': round(time.time() - t0, 1)}


def run_dalia(workers):
    per_subject = chosen_settings()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(dalia_one, [(s, per_subject[s]) for s in dalia.SUBJECTS]))
    for _, info in res:
        print(info, flush=True)
    return pd.concat([r[0] for r in res], ignore_index=True), [r[1] for r in res]


# ───────────── IEEE SPC 2015 ─────────────
def ieee_one(args):
    sig125, label, split, rec, cfg = args
    sig = ieee_spc.to_25hz(sig125, 'mean')
    lag, n_min = wh.lag_of([sig])
    df = run_methods(sig, label, {'dataset': 'ieee', 'split': split, 'rec': rec}, cfg, lag)
    df['activity'] = 'protocol'
    return df, {'rec': rec, 'lag_s': lag, 'moving_minutes': n_min}


def run_ieee(workers):
    cfgs = {alg.cfg_id(c): c for c in chosen_settings().values()}
    transfer = next(iter(cfgs.values())) if len(cfgs) == 1 else None    # only if every fold agreed
    jobs, infos = [], []
    for split, X, recs in ieee_spc.recordings(paths.IEEE_DIR):
        print(f'{split}: {len(X)} windows -> {len(recs)} recordings, lengths', [len(r[1]) for r in recs], flush=True)
        infos.append({'split': split, 'n_windows': int(len(X)), 'n_recordings': len(recs),
                      'labels_per_recording': [len(r[1]) for r in recs],
                      'acc_axis_median_abs_g': float(np.median(np.abs(X[:, 2:5])))})
        for r, (sig, lab, _) in enumerate(recs):
            jobs.append((sig, lab, split, f'{split}_{r + 1:02d}', transfer))
    infos.append({'dalia_tuned_setting_applied': alg.cfg_id(transfer) if transfer else None})
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(ieee_one, jobs))
    infos.append({'lags': [r[1] for r in res]})
    return pd.concat([r[0] for r in res], ignore_index=True), infos


# ───────────── GalaxyPPG ─────────────
def galaxy_one(sid):
    t0 = time.time()
    ref = pd.read_csv(paths.GALAXY_CACHE / f'{sid}_reference_1hz.csv', low_memory=False)
    grid = ref['t_unix'].to_numpy(float)
    segs = [s for s in load_subject(paths.GALAXY_DIR, sid).segments if len(s.sig) >= 3 * 201 + 1]
    lag, n_min = wh.lag_of([s.sig for s in segs])
    runs = {'ga_main': (lambda x: alg.wfpv_ga(x), alg.cfg_id(alg.MAIN)),
            'nogait': (lambda x: alg.wfpv_nogait(x), 'wfpv_v2_main'),
            'hmm': (lambda x: wh.run(x, lag), f'wfpv_hmm_lag{lag:+.2f}s')}
    keep = (ref['in_protocol'].astype(bool) & ref['ecg_hr_valid'].astype(bool)).to_numpy()

    def base():
        df = pd.DataFrame({'win': np.arange(keep.sum()), 't_start_s': grid[keep],
                           'label': ref['ecg_hr'].to_numpy(float)[keep]})
        return df

    def tail(df, meth, cid):
        df['dataset'], df['split'], df['rec'], df['method'], df['cfg_id'] = 'galaxy', ref['split'].iloc[0], sid, meth, cid
        df['activity'] = ref['category'].to_numpy()[keep]
        df['session'] = ref['session'].to_numpy()[keep]
        df['treadmill'] = ref['treadmill_label'].astype(bool).to_numpy()[keep]
        return df

    dfs = []
    for meth, (fn, cid) in runs.items():
        acc = {k: [] for k in ('t',) + COLS}
        for seg in segs:
            r = fn(seg.sig)
            acc['t'].append(seg.t0 + r['t'] - 0.5 / FS_WATCH)
            for k in COLS:
                v = r.get(k, np.full(len(r['t']), np.nan))
                acc[k].append(np.asarray(v, float)[:len(r['t'])])
        cat = {k: np.concatenate(v) if v else np.array([]) for k, v in acc.items()}
        g = {k: to_grid(cat['t'], cat[k], grid) for k in COLS}
        g['gait'] = g['gait'] > 0.5
        df = base()
        for k in COLS:
            df[k] = g[k][keep]
        dfs.append(tail(df, meth, cid))
    w = ref['watch_embedded_hr'].to_numpy(float)[keep]          # the watch's own HR, as logged
    df = base()
    for k in COLS:
        df[k] = w if k in ('hr', 'hr_raw') else (False if k == 'gait' else np.nan)
    dfs.append(tail(df, 'watch_native', 'galaxy_watch_hrStatus1'))
    return pd.concat(dfs, ignore_index=True), {'rec': sid, 'lag_s': lag, 'moving_minutes': n_min,
                                               'n_seconds': int(keep.sum()), 'seconds': round(time.time() - t0, 1)}


def run_galaxy(workers):
    sids = [s for s in DEV + TEST if (paths.GALAXY_CACHE / f'{s}_reference_1hz.csv').exists()]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(galaxy_one, sids))
    for _, info in res:
        print(info, flush=True)
    return pd.concat([r[0] for r in res], ignore_index=True), [r[1] for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['dalia', 'ieee', 'galaxy'])
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, infos = {'dalia': run_dalia, 'ieee': run_ieee, 'galaxy': run_galaxy}[a.dataset](a.workers)
    df.to_csv(OUT / f'windows_{a.dataset}.csv', index=False)
    meta = {'dataset': a.dataset, 'inputs': infos, 'runtime_s': round(time.time() - t0, 1)}
    if a.dataset == 'ieee':
        sig, _, _ = next(ieee_spc.recordings(paths.IEEE_DIR))[2][0]
        meta['identity_check_train_01'] = alg.check_identical(ieee_spc.to_25hz(sig, 'mean'))
        print('identity check:', meta['identity_check_train_01'], flush=True)
    if a.dataset == 'dalia':
        z = np.load(paths.DALIA_CACHE / 'S5.npz')
        meta['identity_check_S5'] = alg.check_identical(z['sig'])
        print('identity check:', meta['identity_check_S5'], flush=True)
    (OUT / f'run_meta_{a.dataset}.json').write_text(json.dumps(meta, indent=2, default=str))
    print(f'wrote {len(df)} rows in {meta["runtime_s"]} s', flush=True)


if __name__ == '__main__':
    main()
