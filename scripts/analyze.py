"""
Benchmark tables, a check against the numbers reported before this repository, and the confidence-based
rejection analysis for WFPV-GA and WFPV-HMM on PPG-DaLiA, IEEE SPC 2015 and GalaxyPPG.

Reads results/windows_{dalia,ieee,galaxy}.csv (run_benchmarks.py). Writes results/tables/*.csv,
results/figures/{risk_coverage,calibration}.{png,pdf}, results/summary.json.

Metric convention (as in the PPG-DaLiA / IEEE SPC literature): MAE per subject / recording, then mean +- SD over subjects.
"Reported windows" = windows that pass WFPV v2's causal rejection gate; "every window" = the
estimate before the gate (hr_raw).

Confidence: WFPV-GA's HMM posterior mass within +-5 BPM of the reported estimate, i.e. the
model's own probability that the true heart rate is within 5 BPM of what it reports.

usage: python scripts/analyze.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from wfpvga import paths  # noqa: E402
from wfpvga.benchmark import THR_HMM, METHOD_NAMES, HEADLINE, load_windows  # noqa: E402
from wfpvga.evaluation import (per_record, summarize, all_true, score, risk_coverage,  # noqa: E402,F401
                               keep_top_fraction, auroc, calibration, paired)

ROOT = paths.RESULTS
TAB, FIG = paths.TABLES, paths.FIGURES
TAU_FIXED = (0.3, 0.5, 0.7)
C1, C2, C3 = '#257de0', '#f47230', '#00b894'   # validated categorical slots 1-3 (light surface)
INK, INK2, GRID_C = '#191919', '#666666', '#e5e5e5'

# Numbers reported for WFPV-GA and WFPV-HMM before this repository (Nov 2026).
# in_thesis_proposal = quoted in the thesis proposal (Dec 2026).
TARGETS = [
    # cohort, method, kind, mean, sd, coverage %, source, in_thesis_proposal
    ('PPG-DaLiA', 'ga_tuned', 'gate', 5.81, 2.37, 72.47, 'earlier PPG-DaLiA CV run', True),
    ('PPG-DaLiA', 'ga_tuned', 'all', 8.91, 3.65, None, 'earlier PPG-DaLiA CV run (proposal: 8.9)', True),
    ('PPG-DaLiA', 'ga_main', 'gate', 6.82, 2.26, 71.67, 'earlier PPG-DaLiA CV run', False),
    ('PPG-DaLiA', 'ga_main', 'all', 9.98, 3.23, None, 'earlier PPG-DaLiA CV run', False),
    ('PPG-DaLiA', 'nogait', 'gate', 8.0, 3.3, 69.0, 'earlier PPG-DaLiA run (1 decimal)', False),
    ('PPG-DaLiA', 'nogait', 'all', 11.3, 4.4, None, 'earlier PPG-DaLiA run (1 decimal)', False),
    ('IEEE SPC train', 'ga_main', 'gate', 2.11, 1.08, None, 'earlier IEEE SPC run; thesis proposal', True),
    ('IEEE SPC train', 'ga_main', 'all', 3.20, None, None, 'earlier IEEE SPC run', False),
    ('IEEE SPC test', 'ga_main', 'gate', 3.06, 1.53, 68.7, 'earlier IEEE SPC run; thesis proposal', True),
    ('IEEE SPC test', 'ga_main', 'all', 9.06, None, None, 'earlier IEEE SPC run (proposal: 9.1)', True),
    ('IEEE SPC test', 'ga_tuned', 'gate', 2.39, None, 70.6, 'earlier IEEE SPC run, DaLiA CV setting', False),
    ('IEEE SPC test', 'ga_tuned', 'all', 7.70, None, None, 'earlier IEEE SPC run, DaLiA CV setting', False),
    ('PPG-DaLiA', 'hmm', 'all', 7.75, 2.86, None, 'earlier WFPV-HMM run (all 15)', False),
    ('PPG-DaLiA', 'hmm', 'gate', 7.14, 2.63, 92.85, 'earlier WFPV-HMM run (all 15)', False),
    ('PPG-DaLiA', 'hmm', 'conf', 6.02, 2.72, 70.70, 'earlier WFPV-HMM run (all 15)', False),
    ('IEEE SPC train', 'hmm', 'all', 2.21, None, None, 'earlier WFPV-HMM run', False),
    ('IEEE SPC train', 'hmm', 'conf', 1.93, None, 93.0, 'earlier WFPV-HMM run', False),
    ('IEEE SPC test', 'hmm', 'all', 6.28, None, None, 'earlier WFPV-HMM run', False),
    ('IEEE SPC test', 'hmm', 'conf', 3.78, None, 75.94, 'earlier WFPV-HMM run', False),
    ('GalaxyPPG', 'ga_main', 'all', 4.32, None, None, 'earlier GalaxyPPG run', False),
    ('GalaxyPPG', 'ga_main', 'gate', 2.57, None, 87.52, 'earlier GalaxyPPG run', False),
    ('GalaxyPPG', 'hmm', 'all', 6.52, None, None, 'earlier WFPV-HMM run', False),
    ('GalaxyPPG', 'hmm', 'conf', 4.51, None, 77.41, 'earlier WFPV-HMM run', False),
]


def rejection_analysis(name, d):
    d = d.reset_index(drop=True)
    gate = d['hr'].notna()
    cov_gate = float(gate.mean())
    c = d['conf'].fillna(-1)
    m, tau_m = keep_top_fraction(d, cov_gate)
    pol = {'No rejection': ('hr_raw', all_true(d)),
           'Rejection gate (current)': ('hr', gate),
           'Confidence, same coverage as gate': ('hr_raw', m)}
    for t in TAU_FIXED:
        pol[f'Confidence >= {t}'] = ('hr_raw', c >= t)
    pol[f'Confidence >= {THR_HMM} (frozen HMM threshold)'] = ('hr_raw', c >= THR_HMM)
    pol['Gate AND confidence >= 0.5'] = ('hr', gate & (c >= 0.5))
    pol['Gate OR confidence >= 0.7'] = ('hr_raw', gate | (c >= 0.7))
    rows, pers = [], {}
    for k, (est, keep) in pol.items():
        s, pr = summarize(d, est, keep, k)
        rows.append({'cohort': name, **s})
        pers[k] = pr
    g = pers['Rejection gate (current)']
    tests = {}
    for k in ('Confidence, same coverage as gate', 'Gate AND confidence >= 0.5', 'Gate OR confidence >= 0.7'):
        p, better, n = paired(g, pers[k])
        tests[k] = {'p_wilcoxon_vs_gate': p, 'records_better_than_gate': better, 'n_records': n}
    for r in rows:
        r.update(tests.get(r['policy'], {}))

    v = d['hr_raw'].notna()
    err = np.abs(d.loc[v, 'hr_raw'] - d.loc[v, 'label']).to_numpy()
    disc = {}
    for t in (5, 10, 20):
        bad = err > t
        disc[f'auroc_conf_err>{t}'] = auroc(score(d)[v].to_numpy(), bad)
        disc[f'auroc_confmap_err>{t}'] = auroc(score(d, 'conf_map')[v].to_numpy(), bad)
        disc[f'auroc_postsd_err>{t}'] = auroc(-d.loc[v, 'post_sd'].fillna(1e3).to_numpy(), bad)
        disc[f'auroc_gate_err>{t}'] = auroc(gate[v].to_numpy().astype(float), bad)
    cov, rc = risk_coverage(d)
    _, rc_sd = risk_coverage(d, by=-d['post_sd'].fillna(1e3))
    _, rc_or = risk_coverage(d, by=-np.abs(d['hr_raw'] - d['label']).fillna(1e9))
    cal, ece = calibration(d)
    extra = {'cohort': name, 'gate_coverage': cov_gate, 'tau_same_coverage': tau_m,
             'aurc_conf': float(rc.mean()), 'aurc_postsd': float(rc_sd.mean()), 'aurc_oracle': float(rc_or.mean()),
             'e_aurc_conf': float(rc.mean() - rc_or.mean()),
             'mae_no_rejection_pooled': float(rc[-1]), 'ece_within5': ece,
             'mean_conf': float(d['conf'].mean()), 'observed_within5': float((err <= 5).mean()),
             'share_gait_windows': float(d['gait'].mean()), **disc}
    sweep = []
    for t in np.round(np.arange(0, 1.0, 0.05), 2):
        s, _ = summarize(d, 'hr_raw', c >= t, f'conf>={t}')
        s2, _ = summarize(d, 'hr', gate & (c >= t), f'gate&conf>={t}')
        sweep.append({'cohort': name, 'tau': t, 'conf_mae_mean': s['mae_mean'], 'conf_coverage': s['coverage_mean'],
                      'conf_useful10': s['useful10_mean'], 'gate_and_conf_mae_mean': s2['mae_mean'],
                      'gate_and_conf_coverage': s2['coverage_mean']})
    return rows, pers, extra, cal, pd.DataFrame(sweep)


def group_breakdown(name, d, by_activity):
    d = d.reset_index(drop=True)
    gate = d['hr'].notna()
    m, _ = keep_top_fraction(d, float(gate.mean()))
    c = d['conf'].fillna(-1)
    d = d.assign(seg=np.where(d['gait'], 'gait windows', 'non-gait windows'))
    rows = []
    for col in (['activity', 'seg'] if by_activity else ['seg']):
        for key, g in d.groupby(col):
            for pol, est, keep in (('no rejection', 'hr_raw', pd.Series(True, index=g.index)),
                                   ('gate', 'hr', gate.loc[g.index]),
                                   ('confidence, same coverage', 'hr_raw', m.loc[g.index]),
                                   ('gate AND conf>=0.5', 'hr', gate.loc[g.index] & (c.loc[g.index] >= 0.5))):
                e = g[est].to_numpy()
                k = keep.to_numpy() & ~np.isnan(e)
                err = np.abs(e - g['label'].to_numpy())
                rows.append({'cohort': name, 'group_by': col, 'group': key, 'policy': pol, 'n': len(g),
                             'coverage': k.mean(), 'mae_pooled': err[k].mean() if k.any() else np.nan,
                             'mean_conf': g['conf'].mean()})
    return pd.DataFrame(rows)


# ───────────────────────── figures ─────────────────────────
def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#999999')
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID_C, lw=0.8)
    ax.set_axisbelow(True)


def fig_risk_coverage(cohorts):
    """cohorts: list of (name, headline WFPV-GA frame, WFPV-HMM frame)."""
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
    for ax, (name, d, h) in zip(axes.ravel(), cohorts):
        d, h = d.reset_index(drop=True), h.reset_index(drop=True)
        gate = d['hr'].notna()
        cov, rc = risk_coverage(d)
        cov2, rc2 = risk_coverage(d, est='hr', base_keep=gate)
        cov4, rc4 = risk_coverage(h)
        cov3, rc3 = risk_coverage(d, by=-np.abs(d['hr_raw'] - d['label']).fillna(1e9))
        gmae = np.abs(d.loc[gate, 'hr'] - d.loc[gate, 'label']).mean()
        top = max(rc[-1], rc4[-1], gmae)
        s1, s2, s4 = cov >= 0.01, cov2 >= 0.01, cov4 >= 0.01   # the first 1 % is too few windows to show
        ax.plot(cov3 * 100, rc3, color='#9a9a9a', lw=1.5, ls='--', label='oracle (ranked by true error)')
        ax.plot(cov[s1] * 100, rc[s1], color=C1, lw=2, label='WFPV-GA, ranked by confidence')
        ax.plot(cov2[s2] * 100, rc2[s2], color=C2, lw=2, label='WFPV-GA, gate then confidence')
        ax.plot(cov4[s4] * 100, rc4[s4], color=C3, lw=2, label='WFPV-HMM, ranked by its confidence')
        ax.plot([gate.mean() * 100], [gmae], 'o', ms=8, color=INK, mec='white', mew=1.5, zorder=5,
                label='WFPV-GA, rejection gate')
        ax.set_xlim(0, 101)
        ax.set_ylim(0, top * 1.25)
        ax.set_title(f'{name}: {METHOD_NAMES[HEADLINE[name]]}', fontsize=10, color=INK, loc='left')
        ax.set_xlabel('Windows reported (%)', fontsize=9, color=INK2)
        ax.set_ylabel('MAE of reported windows (BPM, pooled)', fontsize=9, color=INK2)
        _style(ax)
        ax.annotate(f'gate: {gmae:.2f} BPM at {100 * gate.mean():.0f}%', (gate.mean() * 100, gmae),
                    xytext=(0.98, 0.05), textcoords='axes fraction', fontsize=7.5, color=INK, ha='right',
                    arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8, shrinkA=2, shrinkB=5))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'risk_coverage.{ext}', dpi=200)
    plt.close(fig)


def fig_calibration(cals):
    """cals: list of (cohort, WFPV-GA calibration table, WFPV-HMM calibration table)."""
    fig, axes = plt.subplots(1, len(cals), figsize=(3.0 * len(cals), 3.3), sharey=True)
    for ax, (name, ga, hm) in zip(axes, cals):
        ax.plot([0, 1], [0, 1], color='#bdbdbd', lw=1, ls='--')
        for cal, c, mk, lab in ((ga, C1, 'o', 'WFPV-GA'), (hm, C3, 's', 'WFPV-HMM')):
            cal = cal[cal['n'] >= 20]                      # bins with < 20 windows are noise
            ax.plot(cal['mean_conf'], cal['frac_within_5'], color=c, lw=2, marker=mk, ms=5,
                    mec='white', mew=1.0, label=lab)
        ax.set_title(name, fontsize=10, color=INK, loc='left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Confidence', fontsize=9, color=INK2)
        _style(ax)
    axes[0].set_ylabel('Observed share within 5 BPM', fontsize=9, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[-1].text(0.98, 0.03, 'dashed: perfect', transform=axes[-1].transAxes, fontsize=7.5, color=INK2, ha='right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'calibration.{ext}', dpi=200)
    plt.close(fig)


# ───────────────────────── main ─────────────────────────
def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    # results/tables/ also holds the Empatica E4 tables of dalia_e4_native.py (needs the raw data), so this
    # script overwrites its own files and deletes nothing.
    data = load_windows()

    bench, per_rows = [], []
    for name, d in data.items():
        for meth, g in d.groupby('method', sort=False):
            g = g.reset_index(drop=True)
            if meth == 'watch_native':
                kinds = [('native', 'hr', g['hr'].notna(), 'seconds the watch reports')]
            else:
                kinds = [('gate', 'hr', g['hr'].notna(), 'reported windows (gate)'),
                         ('all', 'hr_raw', all_true(g), 'every window')]
            if meth == 'hmm':
                kinds.append(('conf', 'hr_raw', g['conf'].fillna(-1) >= THR_HMM, f'confidence >= {THR_HMM}'))
            for kind, est, keep, lab in kinds:
                s, pr = summarize(g, est, keep, lab)
                bench.append({'cohort': name, 'method': meth, 'method_name': METHOD_NAMES[meth], 'kind': kind, **s})
                per_rows.append(pr.assign(cohort=name, method=meth, kind=kind))
    bench = pd.DataFrame(bench)
    bench.to_csv(TAB / 'benchmark_summary.csv', index=False)
    pd.concat(per_rows).to_csv(TAB / 'benchmark_per_record.csv', index=False)

    rep = []
    for cohort, meth, kind, mean, sd, cov, src, qe in TARGETS:
        b = bench[(bench.cohort == cohort) & (bench.method == meth) & (bench.kind == kind)].iloc[0]
        dec = 1 if 'decimal' in src else 2
        ok = round(b.mae_mean, dec) == round(mean, dec) and (sd is None or round(b.mae_sd, dec) == round(sd, dec))
        rep.append({'cohort': cohort, 'method': METHOD_NAMES[meth], 'kind': kind, 'in_thesis_proposal': qe,
                    'old_mean': mean, 'old_sd': sd, 'old_coverage_pct': cov,
                    'new_mean': round(b.mae_mean, 2), 'new_sd': round(b.mae_sd, 2),
                    'new_coverage_pct': round(100 * b.coverage_mean, 2), 'match': bool(ok), 'source': src})
    rep = pd.DataFrame(rep)
    rep.to_csv(TAB / 'replication_check.csv', index=False)

    rej, extras, cals, sweeps, groups, rc_cohorts = [], [], [], [], [], []
    for name, d in data.items():
        for meth in ([HEADLINE[name]] + (['ga_main'] if name == 'PPG-DaLiA' else []) + ['hmm']):
            g = d[d.method == meth].reset_index(drop=True)
            label = name if meth == HEADLINE[name] else f'{name} [{meth}]'
            rows, pers, ex, cal, sw = rejection_analysis(label, g)
            rej += [{**r, 'method': meth} for r in rows]
            extras.append({**ex, 'method': meth})
            sweeps.append(sw.assign(method=meth))
            pd.concat([p.assign(policy=k) for k, p in pers.items()]).assign(cohort=label, method=meth).to_csv(
                TAB / f'rejection_per_record_{label.replace(" ", "_").replace("[", "").replace("]", "")}.csv',
                index=False)
            groups.append(group_breakdown(label, g, by_activity=name in ('PPG-DaLiA', 'GalaxyPPG')).assign(method=meth))
            cal.assign(cohort=name, method=meth).to_csv(TAB / f'calibration_{name.replace(" ", "_")}_{meth}.csv',
                                                        index=False)
            if meth == HEADLINE[name]:
                cal_ga, g_ga = cal, g
            if meth == 'hmm':
                cals.append((name, cal_ga, cal))
                rc_cohorts.append((name, g_ga, g))
    rej, extras = pd.DataFrame(rej), pd.DataFrame(extras)
    rej.to_csv(TAB / 'rejection_summary.csv', index=False)
    extras.to_csv(TAB / 'rejection_extras.csv', index=False)
    pd.concat(sweeps).to_csv(TAB / 'rejection_tau_sweep.csv', index=False)
    pd.concat(groups).to_csv(TAB / 'rejection_by_group.csv', index=False)
    fig_risk_coverage(rc_cohorts)
    fig_calibration(cals)
    (ROOT / 'summary.json').write_text(json.dumps(
        {'replication': rep.to_dict('records'), 'benchmark': bench.to_dict('records'),
         'rejection': rej.to_dict('records'), 'extras': extras.to_dict('records')}, indent=2, default=float))

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_colwidth', 45)
    print('=== Check against previously reported numbers (old) ===')
    print(rep.drop(columns='source').to_string(index=False))
    print('\n=== Benchmark ===')
    print(bench[['cohort', 'method', 'kind', 'mae_mean', 'mae_sd', 'mae_median', 'coverage_mean', 'useful10_mean',
                 'pooled_mae', 'pooled_rmse', 'pearson_r', 'bias']].round(3).to_string(index=False))
    print('\n=== Rejection policies ===')
    print(rej[['cohort', 'policy', 'mae_mean', 'mae_sd', 'coverage_mean', 'useful10_mean', 'pooled_mae',
               'p_wilcoxon_vs_gate', 'records_better_than_gate', 'n_records']].round(3).to_string(index=False))
    print('\n=== Discrimination / calibration ===')
    print(extras.set_index('cohort').round(3).T.to_string())
    g = pd.concat(groups)
    print('\n=== By group (pooled MAE / coverage) ===')
    print(g.pivot_table(index=['cohort', 'group_by', 'group'], columns='policy',
                        values=['mae_pooled', 'coverage']).round(2).to_string())


if __name__ == '__main__':
    main()
