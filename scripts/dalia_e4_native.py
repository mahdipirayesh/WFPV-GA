"""
PPG-DaLiA: WFPV-GA against the Empatica E4's own heart rate (HR.csv in each subject's SX_E4.zip).

Alignment. HR.csv and BVP.csv start with a UTC timestamp; the pickle's BVP is a slice of BVP.csv. The
slice start is found by matching the pickle BVP against BVP.csv sample for sample, which puts HR.csv on
the pickle's time axis (label window i covers [2i, 2i + 8] s). The E4 value for window i is HR.csv
linearly interpolated at the window centre 2i + 4 s (lag 0). Because the E4's own averaging window is not
documented, the error is also given for every lag from -30 to +60 s, and for the lag that suits the E4
best (an optimistic bound for the E4).

Writes results/tables/dalia_e4_{alignment,lag_sweep,per_subject,summary,by_activity}.csv.
usage: python scripts/dalia_e4_native.py
"""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from wfpvga import paths  # noqa: E402
from wfpvga.benchmark import load_windows, TAU  # noqa: E402
from wfpvga.datasets.dalia import load, SUBJECTS  # noqa: E402
from wfpvga.evaluation import bootstrap_ci  # noqa: E402

LAGS = np.arange(-30, 61)


def read_e4(zpath, name):
    with zipfile.ZipFile(zpath) as z:
        raw = z.read(name).decode()
    lines = raw.splitlines()
    t0, fs = float(lines[0].split(',')[0]), float(lines[1].split(',')[0])
    x = np.loadtxt(io.StringIO('\n'.join(lines[2:])), delimiter=',', ndmin=1)
    return t0, fs, x


def _find(a, chunk):
    cand = np.flatnonzero(a[:len(a) - len(chunk)] == chunk[0])
    hits = [k for k in cand if np.array_equal(a[k:k + len(chunk)], chunk)]
    return hits[0] if len(hits) == 1 else None


def align(sub):
    """Offset (s) between pickle time and BVP.csv time, measured every 5 min of the pickle by exact
    matching of 10 s of BVP; a straight line through the matches absorbs the slow drift (a few dropped
    samples, at most 1.5 s over a recording) seen in 5 subjects (S3, S5, S9, S10, S14)."""
    folder = paths.DALIA_DIR / sub
    b = np.round(load(folder / f'{sub}.pkl')[0], 2)
    tb, fsb, bvp_csv = read_e4(folder / f'{sub}_E4.zip', 'BVP.csv')
    th, fsh, hr = read_e4(folder / f'{sub}_E4.zip', 'HR.csv')
    a = np.round(bvp_csv, 2)
    pts = [(p / fsb, (k - p) / fsb) for p in range(0, len(b) - 640, int(fsb * 300))
           if (k := _find(a, b[p:p + 640])) is not None]
    tp, off = np.array(pts).T
    slope, icpt = np.polyfit(tp, off, 1) if len(tp) > 1 else (0.0, off[0])
    resid = float(np.max(np.abs(off - (icpt + slope * tp))))
    t_csv = (th - tb) + np.arange(len(hr)) / fsh        # HR.csv on BVP.csv's time axis
    t_hr = (t_csv - icpt) / (1 + slope)                 # ... on the pickle's time axis
    return t_hr, hr, {'subject': sub, 'offset_start_s': icpt, 'drift_s_per_hour': slope * 3600,
                      'matched_chunks': f'{len(tp)}/{len(range(0, len(b) - 640, int(fsb * 300)))}',
                      'max_residual_s': resid, 'hr_start_after_bvp_s': th - tb, 'hr_seconds': len(hr)}


def e4_at(t_hr, hr, t):
    return np.interp(t, t_hr, hr, left=np.nan, right=np.nan)


def pair(a, b):
    """per-subject MAE b vs a: mean difference, CI, subjects where b < a, Wilcoxon p."""
    j = pd.concat({'a': a, 'b': b}, axis=1).dropna()
    d = (j['b'] - j['a']).to_numpy()
    lo, hi = bootstrap_ci(d, seed=1)
    return d.mean(), lo, hi, int((d < 0).sum()), len(d), float(wilcoxon(d).pvalue)


def main():
    win = load_windows()['PPG-DaLiA']
    al, rows, sweep = [], [], []
    e4 = {}
    for sub in SUBJECTS:
        t_hr, hr, info = align(sub)
        al.append(info)
        e4[sub] = (t_hr, hr)
    al = pd.DataFrame(al)

    base = win[win.method == 'ga_tuned'][['rec', 't_start_s', 'label', 'activity']].reset_index(drop=True)
    for d in LAGS:
        est = np.concatenate([e4_at(*e4[s], g['t_start_s'].to_numpy() + 4 + d) for s, g in base.groupby('rec', sort=False)])
        err = np.abs(est - base['label'].to_numpy())
        per = pd.Series(err).groupby(base['rec'].to_numpy()).mean()
        sweep.append({'lag_s': int(d), 'mae_mean': per.mean(), 'mae_sd': per.std(),
                      'pooled_mae': np.nanmean(err), 'coverage': np.mean(~np.isnan(est))})
    sweep = pd.DataFrame(sweep)
    best = int(sweep.loc[sweep.mae_mean.idxmin(), 'lag_s'])

    # per-window table: every method on the same label windows
    def frame(meth):
        x = win[win.method == meth].set_index(['rec', 't_start_s'])
        return x
    keys = base.set_index(['rec', 't_start_s'])
    W = keys.copy()
    for lag, col in ((0, 'e4_lag0'), (best, 'e4_best')):
        W[col] = np.concatenate([e4_at(*e4[s], g.index.get_level_values(1).to_numpy() + 4 + lag)
                                 for s, g in keys.groupby(level=0, sort=False)])
    for meth, short in (('ga_tuned', 'ga'), ('ga_main', 'gamain'), ('nogait', 'v2'), ('hmm', 'hmm')):
        f = frame(meth).reindex(W.index)
        W[f'{short}_raw'] = f['hr_raw']
        W[f'{short}_gate'] = f['hr']
        if short in ('ga', 'gamain'):
            W[f'{short}_gc'] = f['hr'].where(f['conf'].fillna(-1) >= TAU)
    W = W.reset_index()
    lab = W['label']

    # policies: (name, estimate column, windows counted)
    gc = W['ga_gc'].notna()
    pols = [('Empatica E4 HR (lag 0)', 'e4_lag0', None),
            (f'Empatica E4 HR (best lag, {best:+d} s)', 'e4_best', None),
            ('WFPV v2, every window', 'v2_raw', None),
            ('WFPV-HMM, every window', 'hmm_raw', None),
            ('WFPV-GA main setting, every window', 'gamain_raw', None),
            ('WFPV-GA, every window', 'ga_raw', None),
            ('WFPV-GA, gate', 'ga_gate', None),
            ('WFPV-GA, gate + conf >= 0.5', 'ga_gc', None),
            ('Empatica E4 HR (lag 0), on the windows WFPV-GA gate + conf reports', 'e4_lag0', gc),
            ('Empatica E4 HR (best lag), on the windows WFPV-GA gate + conf reports', 'e4_best', gc)]
    per, summ = {}, []
    for name, col, mask in pols:
        e = W[col].where(mask) if mask is not None else W[col]
        err = (e - lab).abs()
        g = pd.DataFrame({'rec': W['rec'], 'err': err, 'rep': e.notna()}).groupby('rec')
        p = pd.DataFrame({'mae': g['err'].mean(), 'coverage': g['rep'].mean(),
                          'useful10': g.apply(lambda h: (h['err'] <= 10).mean(), include_groups=False)})
        per[name] = p
        lo, hi = bootstrap_ci(p['mae'].to_numpy(), seed=0)
        summ.append({'method': name, 'mae_mean': p.mae.mean(), 'mae_sd': p.mae.std(), 'ci_lo': lo, 'ci_hi': hi,
                     'mae_median': p.mae.median(), 'coverage': p.coverage.mean(), 'useful10': p.useful10.mean(),
                     'pooled_mae': err.mean(), 'bias': (e - lab).mean()})
    summ = pd.DataFrame(summ)

    E0, EB = 'Empatica E4 HR (lag 0)', f'Empatica E4 HR (best lag, {best:+d} s)'
    tests = []
    for a, b in ((E0, 'WFPV-GA, every window'), (EB, 'WFPV-GA, every window'),
                 (E0, 'WFPV-GA main setting, every window'), (E0, 'WFPV-HMM, every window'),
                 (E0, 'WFPV v2, every window'),
                 ('Empatica E4 HR (lag 0), on the windows WFPV-GA gate + conf reports', 'WFPV-GA, gate + conf >= 0.5'),
                 ('Empatica E4 HR (best lag), on the windows WFPV-GA gate + conf reports', 'WFPV-GA, gate + conf >= 0.5')):
        m, lo, hi, better, n, pv = pair(per[a]['mae'], per[b]['mae'])
        tests.append({'reference': a, 'compared': b, 'mae_change': m, 'ci_lo': lo, 'ci_hi': hi,
                      'subjects_better': f'{better}/{n}', 'wilcoxon_p': pv})
    tests = pd.DataFrame(tests)

    act = []
    for a_name, g in W.groupby('activity'):
        row = {'activity': a_name, 'share': len(g) / len(W)}
        for name, col in (('E4 lag 0', 'e4_lag0'), ('E4 best lag', 'e4_best'), ('GA every', 'ga_raw'),
                          ('GA gate', 'ga_gate'), ('GA gate+conf', 'ga_gc')):
            pr = (g[col] - g['label']).abs().groupby(g['rec']).mean()
            row[name] = pr.mean()
        row['GA gate+conf coverage'] = g['ga_gc'].notna().mean()
        g2 = g[g['ga_gc'].notna()]
        row['E4 lag 0, same windows as GA gate+conf'] = (g2['e4_lag0'] - g2['label']).abs().groupby(g2['rec']).mean().mean()
        act.append(row)
    act = pd.DataFrame(act).sort_values('share', ascending=False)

    ps = pd.concat({k: v for k, v in per.items()}, axis=1)
    T = paths.TABLES
    al.to_csv(T / 'dalia_e4_alignment.csv', index=False)
    sweep.to_csv(T / 'dalia_e4_lag_sweep.csv', index=False)
    ps.to_csv(T / 'dalia_e4_per_subject.csv')
    summ.to_csv(T / 'dalia_e4_summary.csv', index=False)
    tests.to_csv(T / 'dalia_e4_tests.csv', index=False)
    act.to_csv(T / 'dalia_e4_by_activity.csv', index=False)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.float_format', lambda v: f'{v:.3f}')
    print(al.to_string(index=False))
    print('\nlag sweep (selected)\n', sweep[sweep.lag_s.isin([-30, -20, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60])].to_string(index=False))
    print('best lag', best)
    print('\n', summ.to_string(index=False))
    print('\n', tests.to_string(index=False))
    print('\n', act.to_string(index=False))
    print('\nper subject MAE\n', ps.xs('mae', axis=1, level=1)[[E0, EB, 'WFPV-GA, every window', 'WFPV-GA, gate + conf >= 0.5']].to_string())


if __name__ == '__main__':
    main()
