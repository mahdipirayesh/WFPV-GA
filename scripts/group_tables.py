"""
Per-group results (mean +- SD over subjects/recordings) for every method, a paired WFPV-GA vs
WFPV-HMM comparison, and a check against the GalaxyPPG tables of the WFPV-GA technical report.

Groups
  GalaxyPPG: treadmill vs non-treadmill seconds (dataset labels), each split into the design subjects
             (P02-P12) and the held-out test subjects (P13-P24).
  IEEE SPC:  train = treadmill walk/run protocol (12 recordings), test = arm-exercise sessions (10).
  PPG-DaLiA (no treadmill): walking + stairs vs other activities, each activity, and the 8 subjects
             held out from WFPV-HMM's design (S2 S4 S5 S7 S8 S11 S13 S15).
  All: windows the gait detector flags as gait vs not.
Policies: every window; rejection gate; confidence at the gate's coverage; gate AND confidence >= 0.5;
          confidence >= 0.895 (WFPV-HMM's frozen threshold). The watch reports what it reports.

usage: python scripts/group_tables.py      (after analyze.py)
writes results/tables/group_summary.csv, tracker_comparison.csv, reported_galaxyppg_check.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from wfpvga import paths  # noqa: E402
from wfpvga.benchmark import load_windows, HEADLINE, METHOD_NAMES, THR_HMM  # noqa: E402
from wfpvga.evaluation import keep_top_fraction  # noqa: E402
from wfpvga.wfpv_hmm import DALIA_TEST  # noqa: E402

TAB = paths.TABLES
MIN_WINDOWS = 10          # a subject enters a group's mean only with >= 10 labelled windows in it

# GalaxyPPG numbers of the WFPV-GA technical report (2026; treadmill and ablation tables, 1 decimal)
REPORTED_GALAXY = [
    # group, method, policy, mean, sd, coverage %
    ('treadmill, test P13-P24', 'ga_main', 'rejection gate', 9.4, 7.9, 83),
    ('treadmill, design P02-P12', 'ga_main', 'rejection gate', 4.5, 4.0, None),
    ('treadmill, test P13-P24', 'ga_main', 'every window', 13.2, 10.1, 100),
    ('treadmill, test P13-P24', 'nogait', 'rejection gate', 40.2, 25.9, 79),
    ('treadmill, test P13-P24', 'nogait', 'every window', 38.6, 22.3, 100),
    ('non-treadmill, test P13-P24', 'ga_main', 'rejection gate', 2.1, 1.1, None),
    ('non-treadmill, test P13-P24', 'nogait', 'rejection gate', 2.8, 1.6, None),
    ('non-treadmill, test P13-P24', 'ga_main', 'every window', 4.0, 2.4, None),
    ('non-treadmill, test P13-P24', 'nogait', 'every window', 4.5, 2.6, None),
    ('treadmill, test P13-P24', 'watch_native', 'native', 12.6, 14.2, 37),
    ('treadmill, design P02-P12', 'watch_native', 'native', 7.7, 10.0, None),
]


def methods_for(cohort):
    m = [HEADLINE[cohort]] + (['ga_main'] if cohort == 'PPG-DaLiA' else []) + ['nogait', 'hmm']
    return m + (['watch_native'] if cohort == 'GalaxyPPG' else [])


def groups_for(cohort, d):
    g = {'all windows': pd.Series(True, index=d.index),
         'gait detected': d['gait'], 'no gait detected': ~d['gait']}
    if cohort == 'GalaxyPPG':
        test, tm = d['split'] == 'test', d['treadmill']
        g['treadmill'] = tm
        g['non-treadmill'] = ~tm
        g['all, test P13-P24'] = test
        g['treadmill, test P13-P24'] = tm & test
        g['non-treadmill, test P13-P24'] = ~tm & test
        g['all, design P02-P12'] = ~test
        g['treadmill, design P02-P12'] = tm & ~test
        g['non-treadmill, design P02-P12'] = ~tm & ~test
        for s in ('walking', 'jogging', 'running'):
            g[f'{s}, test P13-P24'] = (d['session'] == s) & test
        for a in sorted(d['activity'].unique()):
            g[f'category: {a}'] = d['activity'] == a
    if cohort == 'PPG-DaLiA':
        walk = d['activity'].isin(['walking', 'stairs'])
        g['held-out 8 (not used to design WFPV-HMM)'] = d['rec'].isin(DALIA_TEST)
        g['walking + stairs'] = walk
        g['other activities'] = ~walk
        for a in sorted(d['activity'].unique()):
            g[f'activity: {a}'] = d['activity'] == a
    return g


def policies(d, meth):
    if meth == 'watch_native':
        return {'native': ('hr', d['hr'].notna())}
    gate = d['hr'].notna()
    pols = {'every window': ('hr_raw', pd.Series(True, index=d.index)), 'rejection gate': ('hr', gate)}
    if meth == 'nogait':
        return pols
    conf = d['conf'].fillna(-1)
    m, _ = keep_top_fraction(d, float(gate.mean()))
    pols.update({'confidence, gate coverage': ('hr_raw', m),
                 'gate AND conf>=0.5': ('hr', gate & (conf >= 0.5)),
                 f'conf>={THR_HMM}': ('hr_raw', conf >= THR_HMM)})
    return pols


def per_rec(d, mask, est, keep):
    out = {}
    for rec, h in d[mask].groupby('rec'):
        if len(h) < MIN_WINDOWS:
            continue
        e = h[est].to_numpy()
        k = keep.loc[h.index].to_numpy() & ~np.isnan(e)
        err = np.abs(e - h['label'].to_numpy())
        out[rec] = (err[k].mean() if k.any() else np.nan, k.mean(), (k & (err <= 10)).mean())
    return out


def main():
    rows, permae = [], {}
    for cohort, dd in load_windows().items():
        for meth in methods_for(cohort):
            d = dd[dd.method == meth].reset_index(drop=True)
            pols = policies(d, meth)
            for gname, gmask in groups_for(cohort, d).items():
                for pname, (est, keep) in pols.items():
                    pr = per_rec(d, gmask, est, keep)
                    permae[(cohort, meth, gname, pname)] = {k: v[0] for k, v in pr.items()}
                    per = np.array(list(pr.values()), float).reshape(-1, 3)
                    rows.append({'cohort': cohort, 'method': METHOD_NAMES[meth], 'method_key': meth, 'group': gname,
                                 'policy': pname, 'n_records': int(np.isfinite(per[:, 0]).sum()),
                                 'share_of_windows': float(gmask.mean()),
                                 'mae_mean': np.nanmean(per[:, 0]) if len(per) else np.nan,
                                 'mae_sd': np.nanstd(per[:, 0], ddof=1) if len(per) > 1 else np.nan,
                                 'mae_median': np.nanmedian(per[:, 0]) if len(per) else np.nan,
                                 'coverage_mean': per[:, 1].mean() if len(per) else np.nan,
                                 'useful10_mean': per[:, 2].mean() if len(per) else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / 'group_summary.csv', index=False)

    # paired comparison: WFPV-GA (headline, its best rule = gate AND conf>=0.5) vs WFPV-HMM
    comp = []
    pairs = [('every window', 'every window'), ('rejection gate', 'rejection gate'),
             ('gate AND conf>=0.5', f'conf>={THR_HMM}'), ('gate AND conf>=0.5', 'gate AND conf>=0.5')]
    for (cohort, meth, gname, pname), ga in permae.items():
        if meth != HEADLINE[cohort]:
            continue
        for pa, pb in pairs:
            if pname != pa or (cohort, 'hmm', gname, pb) not in permae:
                continue
            hm = permae[(cohort, 'hmm', gname, pb)]
            keys = sorted(set(ga) & set(hm))
            a = np.array([ga[k] for k in keys])
            b = np.array([hm[k] for k in keys])
            ok = ~np.isnan(a) & ~np.isnan(b)
            dlt = b[ok] - a[ok]
            p = wilcoxon(dlt).pvalue if ok.sum() > 5 and (dlt != 0).any() else np.nan

            def sel(m, pol):
                return out[(out.cohort == cohort) & (out.method_key == m) & (out.group == gname)
                           & (out.policy == pol)].iloc[0]
            ra, rb = sel(meth, pa), sel('hmm', pb)
            comp.append({'cohort': cohort, 'group': gname, 'wfpv_ga_rule': pa, 'wfpv_hmm_rule': pb,
                         'wfpv_ga_mae': ra.mae_mean, 'wfpv_ga_sd': ra.mae_sd, 'wfpv_ga_cov': ra.coverage_mean,
                         'wfpv_hmm_mae': rb.mae_mean, 'wfpv_hmm_sd': rb.mae_sd, 'wfpv_hmm_cov': rb.coverage_mean,
                         'hmm_better_in': f'{int((dlt < 0).sum())}/{int(ok.sum())}', 'p_wilcoxon': p})
    comp = pd.DataFrame(comp)
    comp.to_csv(TAB / 'tracker_comparison.csv', index=False)

    qe = []
    for grp, meth, pol, mean, sd, cov in REPORTED_GALAXY:
        r = out[(out.cohort == 'GalaxyPPG') & (out.method_key == meth) & (out.group == grp) & (out.policy == pol)]
        r = r.iloc[0]
        qe.append({'group': grp, 'method': METHOD_NAMES[meth], 'policy': pol, 'reported_mean': mean, 'reported_sd': sd,
                   'reported_coverage_pct': cov, 'new_mean': round(r.mae_mean, 2), 'new_sd': round(r.mae_sd, 2),
                   'new_coverage_pct': round(100 * r.coverage_mean, 1), 'new_useful10_pct': round(100 * r.useful10_mean, 1),
                   'match_1dp': bool(round(r.mae_mean, 1) == mean and round(r.mae_sd, 1) == sd)})
    qe = pd.DataFrame(qe)
    qe.to_csv(TAB / 'reported_galaxyppg_check.csv', index=False)

    pd.set_option('display.width', 260)
    pd.set_option('display.max_rows', 800)
    pd.set_option('display.max_colwidth', 40)
    for (c, m), g in out.groupby(['cohort', 'method'], sort=False):
        print(f'\n=== {c} | {m} ===')
        t = g.assign(v=lambda x: x.mae_mean.round(2).astype(str) + ' ± ' + x.mae_sd.round(2).astype(str)
                     + ' (' + (100 * x.coverage_mean).round(0).astype('Int64').astype(str) + '%)')
        print(t.pivot_table(index=['group'], columns='policy', values='v', aggfunc='first', sort=False)
              .join(g.groupby('group')[['n_records']].first()).to_string())
    print('\n=== Tracker comparison (paired per subject) ===')
    print(comp.round(3).to_string(index=False))
    print('\n=== Technical report, GalaxyPPG ===')
    print(qe.to_string(index=False))


if __name__ == '__main__':
    main()
