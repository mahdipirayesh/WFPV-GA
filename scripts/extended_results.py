"""
The extended results: every table and figure of the full analysis, built from the per-window results.
The arXiv paper uses a subset of these numbers; its own figures and tables come from scripts/paper_results.py,
which runs after this script.

Reads results/windows_*.csv, results/tables/{group_summary,tracker_comparison}.csv,
results/tuning_dalia/*, results/tables/dalia_e4_*.csv, paper_inputs/literature.csv.
Writes results/extended/tables/T*.{csv,md,tex}, results/extended/figures/F*.{pdf,png},
results/extended/headline_numbers.json (checked by scripts/verify.py).

Cohorts of the paper
  PPG-DaLiA (15 subjects)         WFPV-GA with the setting chosen by 3-fold subject-wise CV
  IEEE SPC train (12 recordings)  main setting, never tuned on this dataset
  IEEE SPC test (10 recordings)   main setting, never tuned on this dataset
  GalaxyPPG held-out (P13-P24)    main setting; P02-P12 were used to design WFPV-GA
Secondary rows: PPG-DaLiA with the main setting (no tuning on DaLiA at all) and GalaxyPPG all 23.

usage: python scripts/extended_results.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import matplotlib         # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from wfpvga import paths  # noqa: E402
from wfpvga.benchmark import load_windows, TAU, THR_HMM  # noqa: E402
from wfpvga.datasets.galaxyppg import TEST as GAL_TEST  # noqa: E402
from wfpvga.evaluation import (summarize, all_true, keep_top_fraction, risk_coverage, auroc,  # noqa: E402
                               calibration, bootstrap_ci, holm, score)

OUT = paths.EXTENDED
TABD, FIGD = OUT / 'tables', OUT / 'figures'

# palette: validated categorical slots 1-3 + neutrals; one meaning per colour across all figures
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'   # WFPV-GA (gate) | WFPV-GA gate+confidence | WFPV-HMM
GREY, INK, INK2, GRID_C = '#9a9a9a', '#191919', '#5c5c5c', '#e6e6e6'
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8, 'axes.titlesize': 8.5,
                     'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'savefig.dpi': 300})
DOUBLE = 7.16          # IEEE double-column width (inches)

COHORTS = [  # key, label, source cohort, WFPV-GA method, subjects (None = all)
    ('dalia', 'PPG-DaLiA', 'PPG-DaLiA', 'ga_tuned', None),
    ('ieee_train', 'IEEE SPC train', 'IEEE SPC train', 'ga_main', None),
    ('ieee_test', 'IEEE SPC test', 'IEEE SPC test', 'ga_main', None),
    ('galaxy_test', 'GalaxyPPG, held-out P13-P24', 'GalaxyPPG', 'ga_main', GAL_TEST),
]
SECONDARY = [
    ('dalia_main', 'PPG-DaLiA, main setting', 'PPG-DaLiA', 'ga_main', None),
    ('galaxy_all', 'GalaxyPPG, all 23', 'GalaxyPPG', 'ga_main', None),
]


# ───────────────────────── helpers ─────────────────────────
def pm(m, s, cov=None, tex=False, dec=2):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return '-'
    t = f'{m:.{dec}f}' + ((r' $\pm$ ' if tex else ' ± ') + f'{s:.{dec}f}' if s is not None and not np.isnan(s) else '')
    if cov is not None and not np.isnan(cov):
        t += f' ({100 * cov:.0f}' + (r'\%)' if tex else '%)')
    return t


def fmt_p(p):
    if p is None or np.isnan(p):
        return '-'
    return f'{p:.1e}' if p < 1e-3 else f'{p:.3f}'


class Table:
    """Writes the same table as CSV (raw numbers), Markdown and a LaTeX booktabs table."""

    def __init__(self, name, caption, label, notes=''):
        self.name, self.caption, self.label, self.notes = name, caption, label, notes

    def write(self, raw, show_md, show_tex, colspec=None, wide=True):
        raw.to_csv(TABD / f'{self.name}.csv', index=False)
        md = [f'**{self.name}.** {self.caption}', '', '| ' + ' | '.join(show_md.columns) + ' |',
              '|' + '|'.join(['---'] * len(show_md.columns)) + '|']
        md += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in show_md.itertuples(index=False)]
        if self.notes:
            md += ['', self.notes]
        (TABD / f'{self.name}.md').write_text('\n'.join(md) + '\n')
        env = 'table*' if wide else 'table'
        colspec = colspec or ('l' + 'c' * (len(show_tex.columns) - 1))
        n_spec = len(re.findall(r'p\{[^}]*\}|[lcr]', re.sub(r'p\{[^}]*\}', 'p{}', colspec)))
        if n_spec != len(show_tex.columns):
            raise ValueError(f'{self.name}: colspec has {n_spec} columns, table has {len(show_tex.columns)}')
        esc = tex_escape
        tex = [f'\\begin{{{env}}}[t]', r'\centering\footnotesize',
               f'\\caption{{{self.caption}}}', f'\\label{{{self.label}}}', f'\\begin{{tabular}}{{{colspec}}}',
               r'\toprule', ' & '.join(esc(c) for c in show_tex.columns) + r' \\', r'\midrule']
        tex += [' & '.join(esc(v) for v in r) + r' \\' for r in show_tex.itertuples(index=False)]
        tex += [r'\bottomrule', r'\end{tabular}']
        if self.notes:
            tex += [f'\\\\[2pt]\\parbox{{0.97\\linewidth}}{{\\scriptsize {esc(self.notes)}}}']
        tex += [f'\\end{{{env}}}']
        (TABD / f'{self.name}.tex').write_text('\n'.join(tex) + '\n')


def tex_escape(v):
    """Escape % & _ # outside $...$ math; leave math and already-escaped characters alone."""
    parts = str(v).split('$')
    for i in range(0, len(parts), 2):                  # even parts are text, odd parts are math
        t = re.sub(r'(?<!\\)([%&_#])', r'\\\1', parts[i])
        for old, new in (('>=', r'$\geq$'), ('<=', r'$\leq$'), ('->', r'$\rightarrow$'), ('+-', r'$\pm$')):
            t = t.replace(old, new)
        t = re.sub(r'(?<![\w.])-(?=\d)', r'$-$', t)        # a minus sign, not a hyphen
        parts[i] = re.sub(r'(?<!\$)([<>|])(?!\$)', r'$\1$', t)
    return '$'.join(parts)


def style(ax, grid_axis='both'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#a0a0a0')
    ax.tick_params(colors=INK2, length=3)
    ax.grid(True, axis=grid_axis, color=GRID_C, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(FIGD / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ───────────────────────── per-cohort computation ─────────────────────────
def subset(data, src, meth, subjects):
    d = data[src]
    d = d[d.method == meth]
    if subjects is not None:
        d = d[d.rec.isin(subjects)]
    return d.reset_index(drop=True)


def policies(d):
    gate = d['hr'].notna()
    conf = d['conf'].fillna(-1)
    same, _ = keep_top_fraction(d, float(gate.mean()))
    return {'every': ('hr_raw', all_true(d)), 'gate': ('hr', gate), 'conf_same_cov': ('hr_raw', same),
            'gate_conf': ('hr', gate & (conf >= TAU)), 'conf_thr_hmm': ('hr_raw', conf >= THR_HMM)}


def stats(d, est, keep, seed=0):
    s, pr = summarize(d, est, keep, '')
    lo, hi = bootstrap_ci(pr['mae'], seed=seed)
    s.update({'ci_lo': lo, 'ci_hi': hi})
    return s, pr.set_index('rec')


def paired_test(pa, pb):
    """b vs a per record: mean difference, bootstrap CI, records where b < a, Wilcoxon p."""
    j = pd.concat({'a': pa['mae'], 'b': pb['mae']}, axis=1)
    dlt = (j['b'] - j['a']).dropna().to_numpy()
    p = float(wilcoxon(dlt).pvalue) if len(dlt) > 5 and (dlt != 0).any() else np.nan
    lo, hi = bootstrap_ci(dlt, seed=1)
    return {'delta': float(dlt.mean()), 'delta_lo': lo, 'delta_hi': hi, 'better': int((dlt < 0).sum()),
            'n': int(len(dlt)), 'p': p}


def uncertainty_quality(d):
    v = d['hr_raw'].notna()
    err = np.abs(d.loc[v, 'hr_raw'] - d.loc[v, 'label']).to_numpy()
    gate = d['hr'].notna()
    cov, rc = risk_coverage(d)
    _, rc_or = risk_coverage(d, by=-np.abs(d['hr_raw'] - d['label']).fillna(1e9))
    cal, ece = calibration(d)
    return {'aurc': float(rc.mean()), 'aurc_oracle': float(rc_or.mean()), 'e_aurc': float(rc.mean() - rc_or.mean()),
            'auroc_conf_err10': auroc(score(d)[v].to_numpy(), err > 10),
            'auroc_gate_err10': auroc(gate[v].to_numpy().astype(float), err > 10),
            'auroc_conf_err5': auroc(score(d)[v].to_numpy(), err > 5),
            'ece': ece, 'mean_conf': float(d['conf'].mean()), 'observed_within5': float((err <= 5).mean())}, cal


def tau_sweep(d):
    """Mean-over-subjects MAE and coverage of 'gate AND conf >= t' and 'conf >= t' for t = 0..0.99."""
    gate = d['hr'].notna()
    conf = d['conf'].fillna(-1)
    rows = []
    for t in np.round(np.arange(0, 1.0, 0.01), 2):
        for fam, est, keep in (('gate_conf', 'hr', gate & (conf >= t)), ('conf', 'hr_raw', conf >= t)):
            s, _ = summarize(d, est, keep, '')
            rows.append({'tau': t, 'family': fam, 'mae_mean': s['mae_mean'], 'coverage_mean': s['coverage_mean'],
                         'pooled_mae': s['pooled_mae']})
    return pd.DataFrame(rows)


def compute(data, spec):
    key, label, src, meth, subs = spec
    ga = subset(data, src, meth, subs)
    v2 = subset(data, src, 'nogait', subs)
    hm = subset(data, src, 'hmm', subs)
    pol = policies(ga)
    res = {'key': key, 'label': label, 'method': meth, 'n_records': ga.rec.nunique(), 'frames': (ga, hm)}
    per = {}
    for k, (est, keep) in pol.items():
        res[k], per[k] = stats(ga, est, keep)
    res['v2_every'], _ = stats(v2, 'hr_raw', all_true(v2))
    res['v2_gate'], _ = stats(v2, 'hr', v2['hr'].notna())
    res['hmm_every'], per['hmm_every'] = stats(hm, 'hr_raw', all_true(hm))
    res['hmm_conf'], per['hmm_conf'] = stats(hm, 'hr_raw', hm['conf'].fillna(-1) >= THR_HMM)
    res['test_gate_conf'] = paired_test(per['gate'], per['gate_conf'])
    res['test_same_cov'] = paired_test(per['gate'], per['conf_same_cov'])
    res['test_hmm_vs_ga_every'] = paired_test(per['every'], per['hmm_every'])
    res['test_hmm_vs_ga_best'] = paired_test(per['gate_conf'], per['hmm_conf'])
    res['uq'], res['cal'] = uncertainty_quality(ga)
    res['uq_hmm'], res['cal_hmm'] = uncertainty_quality(hm)
    res['per'] = per
    res['sweep'] = tau_sweep(ga)
    return res


# ───────────────────────── tables ─────────────────────────
def t1_datasets(data, R):
    info = {
        'PPG-DaLiA': ('Empatica E4 (wrist)', '15 subjects', 'daily life: sitting, stairs, table soccer, cycling, '
                      'driving, lunch, walking, working', 'chest ECG, 8 s windows / 2 s'),
        'IEEE SPC train': ('wrist PPG x2 + ACC', '12 recordings', 'treadmill walking and running',
                           'chest ECG, 8 s windows / 2 s'),
        'IEEE SPC test': ('wrist PPG x2 + ACC', '10 recordings', 'forearm and upper-arm exercise sessions',
                          'chest ECG, 8 s windows / 2 s'),
        'GalaxyPPG, held-out P13-P24': ('Galaxy Watch 5', '12 subjects (of 23)', 'rest, stress tasks, typing, standing, '
                                        'treadmill walking / jogging / running', 'Polar H10 ECG, 1 s'),
    }
    rows = []
    for r in R:
        ga = r['frames'][0]
        step = 1.0 if r['key'].startswith('galaxy') else 2.0
        dev, n, act, ref = info[r['label']]
        rows.append({'Cohort': r['label'], 'Device': dev, 'Records': n, 'Activities': act, 'Reference': ref,
                     'Reference windows': f'{len(ga):,}', 'Hours': f'{len(ga) * step / 3600:.1f}'})
    df = pd.DataFrame(rows)
    T = Table('T1_datasets', 'Cohorts. Hours = labelled time evaluated (GalaxyPPG: in-protocol seconds with a valid '
              'ECG reference).', 'tab:datasets')
    T.write(df, df, df, colspec='p{2.6cm}p{2.2cm}p{1.8cm}p{4.4cm}p{2.4cm}rr')


def t2_main(R):
    rows, md, tex = [], [], []
    for r in R:
        line = {'Cohort': r['label']}
        for k, name in (('v2_every', 'WFPV v2, every window'), ('v2_gate', 'WFPV v2, gate'),
                        ('every', 'WFPV-GA, every window'), ('gate', 'WFPV-GA, gate'),
                        ('gate_conf', 'WFPV-GA, gate + conf'), ('hmm_every', 'WFPV-HMM, every window')):
            s = r[k]
            rows.append({'cohort': r['label'], 'column': name, 'mae_mean': s['mae_mean'], 'mae_sd': s['mae_sd'],
                         'mae_median': s['mae_median'], 'ci_lo': s['ci_lo'], 'ci_hi': s['ci_hi'],
                         'coverage': s['coverage_mean'], 'useful10': s['useful10_mean'],
                         'pearson_r': s['pearson_r'], 'pooled_mae': s['pooled_mae'], 'bias': s['bias']})
            cov = None if 'every' in k else s['coverage_mean']
            line[name] = (s['mae_mean'], s['mae_sd'], cov)
        md.append({k: (pm(*v) if isinstance(v, tuple) else v) for k, v in line.items()})
        tex.append({k: (pm(*v, tex=True) if isinstance(v, tuple) else v) for k, v in line.items()})
    T = Table('T2_main_results', 'Heart-rate error (BPM) per cohort: mean $\\pm$ SD over subjects of the per-subject '
              'MAE; share of reference windows reported in parentheses. Gate = WFPV v2 causal rejection gate; '
              'gate + conf = gate AND confidence $\\geq$ 0.5. Every-window columns report 100\\%.', 'tab:main',
              notes='PPG-DaLiA: WFPV-GA setting chosen by 3-fold subject-wise CV (each subject scored with a setting '
                    'not tuned on it). IEEE SPC and GalaxyPPG: main setting, designed on GalaxyPPG P02-P12. WFPV v2 is '
                    'WFPV-GA with the gait module disabled. WFPV-HMM: alternative probabilistic tracker (Sec. ...).')
    T.write(pd.DataFrame(rows), pd.DataFrame(md), pd.DataFrame(tex), colspec='p{2.4cm}cccccc')


def t3_selective(R):
    rows, md, tex = [], [], []
    pv = holm([r['test_gate_conf']['p'] for r in R])
    for r, ph in zip(R, pv):
        g, gc, sc = r['gate'], r['gate_conf'], r['conf_same_cov']
        t, ts = r['test_gate_conf'], r['test_same_cov']
        rows.append({'cohort': r['label'], 'gate_mae': g['mae_mean'], 'gate_sd': g['mae_sd'], 'gate_cov': g['coverage_mean'],
                     'gate_useful10': g['useful10_mean'], 'same_cov_mae': sc['mae_mean'], 'same_cov_sd': sc['mae_sd'],
                     'same_cov_cov': sc['coverage_mean'], 'same_cov_better': ts['better'], 'same_cov_p': ts['p'],
                     'gate_conf_mae': gc['mae_mean'], 'gate_conf_sd': gc['mae_sd'], 'gate_conf_cov': gc['coverage_mean'],
                     'gate_conf_useful10': gc['useful10_mean'], 'delta': t['delta'], 'delta_lo': t['delta_lo'],
                     'delta_hi': t['delta_hi'], 'better': t['better'], 'n': t['n'], 'p': t['p'], 'p_holm': ph})
        common = {'Cohort': r['label']}
        for out, tx in ((md, False), (tex, True)):
            out.append({**common,
                        'Gate': pm(g['mae_mean'], g['mae_sd'], g['coverage_mean'], tex=tx),
                        'Confidence only, same coverage': pm(sc['mae_mean'], sc['mae_sd'], sc['coverage_mean'], tex=tx)
                        + f" [{ts['better']}/{ts['n']}]",
                        'Gate + conf >= 0.5': pm(gc['mae_mean'], gc['mae_sd'], gc['coverage_mean'], tex=tx),
                        'Change vs gate [95% CI]': f"{t['delta']:+.2f} [{t['delta_lo']:+.2f}, {t['delta_hi']:+.2f}]",
                        'Subjects better': f"{t['better']}/{t['n']}",
                        'p (Holm)': f"{fmt_p(t['p'])} ({fmt_p(ph)})",
                        'Useful output, gate -> gate + conf': f"{100 * g['useful10_mean']:.1f}% -> "
                                                              f"{100 * gc['useful10_mean']:.1f}%"})
    T = Table('T3_selective_reporting', 'Adding the confidence to the rejection gate. MAE (BPM) mean $\\pm$ SD over '
              'subjects (share reported). Confidence only: the same share of windows chosen by confidence alone '
              '[subjects better than the gate]. Change: mean per-subject MAE change vs the gate with a subject '
              'bootstrap 95\\% CI; p: two-sided Wilcoxon signed-rank, Holm-adjusted over the four cohorts. Useful output: '
              'share of all windows reported within 10 BPM of the reference.', 'tab:selective',
              notes='The threshold 0.5 was fixed before any result was computed and is the same on every cohort.')
    T.write(pd.DataFrame(rows), pd.DataFrame(md), pd.DataFrame(tex), colspec='p{2.3cm}ccccccc')


def t4_uncertainty(R):
    rows = []
    for r in R:
        for meth, uq in (('WFPV-GA', r['uq']), ('WFPV-HMM', r['uq_hmm'])):
            rows.append({'cohort': r['label'], 'method': meth, **uq})
    df = pd.DataFrame(rows)
    show = pd.DataFrame({'Cohort': df.cohort, 'Method': df.method,
                         'AURC': df.aurc.map('{:.2f}'.format), 'E-AURC': df.e_aurc.map('{:.2f}'.format),
                         'AUROC conf (err > 10)': df.auroc_conf_err10.map('{:.3f}'.format),
                         'AUROC gate (err > 10)': df.auroc_gate_err10.map('{:.3f}'.format),
                         'Mean conf': df.mean_conf.map('{:.2f}'.format),
                         'Observed within 5 BPM': df.observed_within5.map('{:.2f}'.format),
                         'ECE': df.ece.map('{:.3f}'.format)})
    T = Table('T4_uncertainty_quality', 'Quality of the confidence score (every window, before the gate). AURC: area '
              'under the risk-coverage curve (pooled MAE in BPM, windows ranked by confidence); E-AURC: AURC minus that '
              'of an oracle ranking by true error. AUROC: probability that a window with error $\\leq$ 10 BPM is ranked '
              'above one with error $>$ 10 BPM. ECE: expected calibration error of the confidence read as '
              'P(error $\\leq$ 5 BPM), 10 bins.', 'tab:uq')
    T.write(df, show, show, colspec='p{2.6cm}lccccccc')


def t5_galaxy(gs):
    rows, md, tex = [], [], []
    spec = [('Galaxy Watch native HR', 'watch_native', 'native'),
            ('WFPV v2, every window', 'nogait', 'every window'), ('WFPV v2, gate', 'nogait', 'rejection gate'),
            ('WFPV-GA, every window', 'ga_main', 'every window'), ('WFPV-GA, gate', 'ga_main', 'rejection gate'),
            ('WFPV-GA, gate + conf', 'ga_main', 'gate AND conf>=0.5'),
            ('WFPV-HMM, every window', 'hmm', 'every window'), (f'WFPV-HMM, conf >= {THR_HMM}', 'hmm', f'conf>={THR_HMM}')]
    groups = [('Treadmill, held-out', 'treadmill, test P13-P24'), ('Outside treadmill, held-out', 'non-treadmill, test P13-P24'),
              ('Treadmill, design', 'treadmill, design P02-P12'), ('Outside treadmill, design', 'non-treadmill, design P02-P12')]
    g = gs[gs.cohort == 'GalaxyPPG']
    for name, meth, pol in spec:
        lm, lt = {'Method': name}, {'Method': name.replace('>=', '$\\geq$')}
        for gl, gk in groups:
            x = g[(g.method_key == meth) & (g.group == gk) & (g.policy == pol)].iloc[0]
            rows.append({'method': name, 'group': gl, 'mae_mean': x.mae_mean, 'mae_sd': x.mae_sd, 'mae_median': x.mae_median,
                         'coverage': x.coverage_mean, 'useful10': x.useful10_mean, 'n_records': x.n_records})
            cov = x.coverage_mean
            lm[gl] = f"{pm(x.mae_mean, x.mae_sd)} ({x.mae_median:.1f}); {100 * cov:.0f}%, {100 * x.useful10_mean:.0f}%"
            lt[gl] = f"{pm(x.mae_mean, x.mae_sd, tex=True)} ({x.mae_median:.1f}); {100 * cov:.0f}\\%, {100 * x.useful10_mean:.0f}\\%"
        md.append(lm)
        tex.append(lt)
    T = Table('T5_galaxyppg', 'GalaxyPPG by protocol part and subject split: MAE (BPM) mean $\\pm$ SD (median) over '
              'subjects; mean coverage; mean useful output (share of all seconds reported within 10 BPM of ECG). Design '
              '= P02-P12 (used to design WFPV-GA), held-out = P13-P24.', 'tab:galaxy',
              notes='The watch reports its own HR only for part of the time; its native output was not recorded for P07 '
                    'and P08. WFPV v2 and WFPV-GA reproduce the earlier technical report (results/tables/reported_galaxyppg_check.csv).')
    T.write(pd.DataFrame(rows), pd.DataFrame(md), pd.DataFrame(tex), colspec='p{2.9cm}cccc')


def t6_activity(gs):
    rows, md, tex = [], [], []
    spec = [('PPG-DaLiA', 'activity: ', ['sitting', 'working', 'driving', 'lunch', 'cycling', 'table_soccer', 'stairs',
                                         'walking', 'transient'], 'ga_tuned'),
            ('GalaxyPPG', 'category: ', ['Rest', 'Stress/Cognitive', 'Typing', 'Standing', 'Transition'], 'ga_main'),
            ('GalaxyPPG', '', ['walking, test P13-P24', 'jogging, test P13-P24', 'running, test P13-P24'], 'ga_main')]
    for coh, prefix, items, meth in spec:
        g = gs[gs.cohort == coh]
        for it in items:
            grp = prefix + it
            sel = lambda m, p: g[(g.method_key == m) & (g.group == grp) & (g.policy == p)]
            if sel(meth, 'rejection gate').empty:
                continue
            a, b, c = sel('nogait', 'rejection gate').iloc[0], sel(meth, 'rejection gate').iloc[0], \
                sel(meth, 'gate AND conf>=0.5').iloc[0]
            lab = f"{coh}: {it.replace('_', ' ')}"
            rows.append({'group': lab, 'share_of_windows': a.share_of_windows,
                         'v2_gate_mae': a.mae_mean, 'v2_gate_sd': a.mae_sd, 'v2_gate_cov': a.coverage_mean,
                         'ga_gate_mae': b.mae_mean, 'ga_gate_sd': b.mae_sd, 'ga_gate_cov': b.coverage_mean,
                         'ga_gate_conf_mae': c.mae_mean, 'ga_gate_conf_sd': c.mae_sd, 'ga_gate_conf_cov': c.coverage_mean,
                         'n_records': b.n_records})
            for out, tx in ((md, False), (tex, True)):
                out.append({'Group': lab, 'Share of time': f"{100 * a.share_of_windows:.0f}" + ('\\%' if tx else '%'),
                            'WFPV v2, gate': pm(a.mae_mean, a.mae_sd, a.coverage_mean, tex=tx),
                            'WFPV-GA, gate': pm(b.mae_mean, b.mae_sd, b.coverage_mean, tex=tx),
                            'WFPV-GA, gate + conf': pm(c.mae_mean, c.mae_sd, c.coverage_mean, tex=tx),
                            'Subjects': int(b.n_records)})
    T = Table('T6_by_activity', 'Error by activity: MAE (BPM) mean $\\pm$ SD over subjects with at least 10 windows of '
              'the activity (share reported). GalaxyPPG categories pool all 23 subjects; treadmill sessions are the '
              'held-out subjects only.', 'tab:activity')
    T.write(pd.DataFrame(rows), pd.DataFrame(md), pd.DataFrame(tex), colspec='p{3.3cm}ccccc')


def t7_trackers(R, tc):
    rows, md, tex = [], [], []
    extra = [('PPG-DaLiA', 'held-out 8 (not used to design WFPV-HMM)', 'PPG-DaLiA, 8 subjects not used for WFPV-HMM'),
             ('GalaxyPPG', 'treadmill, test P13-P24', 'GalaxyPPG treadmill, held-out')]
    for r in R:
        a, b = r['test_hmm_vs_ga_every'], r['test_hmm_vs_ga_best']
        rows.append({'cohort': r['label'], 'ga_every': r['every']['mae_mean'], 'hmm_every': r['hmm_every']['mae_mean'],
                     'hmm_better_every': f"{a['better']}/{a['n']}", 'p_every': a['p'],
                     'ga_best': r['gate_conf']['mae_mean'], 'ga_best_cov': r['gate_conf']['coverage_mean'],
                     'hmm_best': r['hmm_conf']['mae_mean'], 'hmm_best_cov': r['hmm_conf']['coverage_mean'],
                     'hmm_better_best': f"{b['better']}/{b['n']}", 'p_best': b['p']})
    for coh, grp, lab in extra:
        x = tc[(tc.cohort == coh) & (tc.group == grp)]
        e = x[x.wfpv_ga_rule == 'every window'].iloc[0]
        s = x[(x.wfpv_ga_rule == 'gate AND conf>=0.5') & (x.wfpv_hmm_rule == f'conf>={THR_HMM}')].iloc[0]
        rows.append({'cohort': lab, 'ga_every': e.wfpv_ga_mae, 'hmm_every': e.wfpv_hmm_mae, 'hmm_better_every': e.hmm_better_in,
                     'p_every': e.p_wilcoxon, 'ga_best': s.wfpv_ga_mae, 'ga_best_cov': s.wfpv_ga_cov,
                     'hmm_best': s.wfpv_hmm_mae, 'hmm_best_cov': s.wfpv_hmm_cov, 'hmm_better_best': s.hmm_better_in,
                     'p_best': s.p_wilcoxon})
    for x in rows:
        for out, tx in ((md, False), (tex, True)):
            pct = '\\%' if tx else '%'
            out.append({'Cohort': x['cohort'], 'WFPV-GA, every window': f"{x['ga_every']:.2f}",
                        'WFPV-HMM, every window': f"{x['hmm_every']:.2f} [{x['hmm_better_every']}, p {fmt_p(x['p_every'])}]",
                        'WFPV-GA, gate + conf': f"{x['ga_best']:.2f} ({100 * x['ga_best_cov']:.0f}{pct})",
                        'WFPV-HMM, conf >= 0.895' if not tx else 'WFPV-HMM, conf $\\geq$ 0.895':
                            f"{x['hmm_best']:.2f} ({100 * x['hmm_best_cov']:.0f}{pct}) [{x['hmm_better_best']}, "
                            f"p {fmt_p(x['p_best'])}]"})
    T = Table('T7_tracker_comparison', 'WFPV-GA against WFPV-HMM, a probabilistic tracker on the WFPV Wiener spectrum '
              'designed on 7 PPG-DaLiA subjects. MAE (BPM), mean over subjects (share reported); [subjects where '
              'WFPV-HMM is better, Wilcoxon p].', 'tab:trackers')
    T.write(pd.DataFrame(rows), pd.DataFrame(md), pd.DataFrame(tex), colspec='p{3.6cm}cccc')


def t8_literature(R):
    lit = pd.read_csv(paths.REPO / 'paper_inputs' / 'literature.csv')
    by = {r['label']: r for r in R}
    target = {'PPG-DaLiA': 'PPG-DaLiA', 'IEEE SPC train': 'IEEE SPC train', 'IEEE SPC test': 'IEEE SPC test'}
    rows = []
    for ds, lab in target.items():
        r = by[lab]
        sw = r['sweep']
        ours = [('WFPV-GA (ours), every window', r['every'], 1.0), ('WFPV-GA (ours), gate', r['gate'], None),
                ('WFPV-GA (ours), gate + conf >= 0.5', r['gate_conf'], None),
                ('WFPV-HMM (ours), every window', r['hmm_every'], 1.0)]
        for name, s, cov in ours:
            rows.append({'dataset': ds, 'method': name, 'family': 'this work', 'year': '', 'mae': s['mae_mean'],
                         'sd': s['mae_sd'], 'coverage': cov if cov else s['coverage_mean'],
                         'wfpv_ga_coverage_at_this_mae': np.nan, 'source': 'this work', 'verify_note': ''})
        for _, x in lit[lit.dataset == ds].iterrows():
            ok = sw[sw.mae_mean <= x.mae]
            reach = ok.coverage_mean.max() if len(ok) else np.nan
            rows.append({'dataset': ds, 'method': x.method, 'family': x.family, 'year': x.year, 'mae': x.mae, 'sd': x.sd,
                         'coverage': x.reported, 'wfpv_ga_coverage_at_this_mae': reach, 'source': x.source,
                         'verify_note': x.note if isinstance(x.note, str) else ''})
    df = pd.DataFrame(rows)
    md, tex = [], []
    for _, x in df.iterrows():
        for out, tx in ((md, False), (tex, True)):
            pct = '\\%' if tx else '%'
            cov = f"{100 * x.coverage:.0f}{pct}"
            reach = (f"{100 * x.wfpv_ga_coverage_at_this_mae:.0f}{pct}" if not np.isnan(x.wfpv_ga_coverage_at_this_mae)
                     else ('-' if x.family == 'this work' else 'not reached'))
            name = x.method.replace('>=', '$\\geq$') if tx else x.method
            out.append({'Dataset': x.dataset, 'Method': name + (f' ({x.year})' if x.year else ''), 'Family': x.family,
                        'MAE': pm(x.mae, x.sd if not np.isnan(x.sd) else None, tex=tx), 'Windows reported': cov,
                        'WFPV-GA share at this MAE': reach})
    T = Table('T8_literature', 'Comparison with published results, as reported in each paper (the values of Table IV of '
              'the arXiv paper, paper_inputs/literature.csv). Published methods report every window except KID-PPG '
              '(84%); the last column gives the largest share of windows WFPV-GA can report (gate AND '
              'confidence $\\geq$ t, or confidence $\\geq$ t, t swept) with a mean per-subject MAE no higher than the '
              "method's.", 'tab:literature')
    T.write(df, pd.DataFrame(md), pd.DataFrame(tex), colspec='llllcc')


def t9_parameters():
    rows = [
        ('WFPV path', 'pre-filter; band-pass', 'FIR(201) 0.8-4 Hz; FIR(201) 0.4-4 Hz', 'same'),
        ('WFPV path', 'window / step; FFT; spectral history', '8 s / 1 s; 1024; 15 windows', 'same'),
        ('WFPV path', 'HR search range', '60-180 BPM', '40-180 BPM'),
        ('Rejection gate', 'max change over 1 / 2 / 3 s', '5 / 10 / 15 BPM', 'same'),
        ('Gait detection', 'window; cadence band; |acc| SD threshold; line concentration',
         '8 s; 70-220 /min; 0.5 m/s^2; 30% within 6 /min', 'SD threshold 0.3 m/s^2'),
        ('Gait phase', 'demodulation smoothing', '1 s', 'same'),
        ('Cancellation', 'harmonics of the step phase; LMS rates', '1/2, 1, 3/2, 2; 0.08, 0.005, 0.02, 0.02', 'same'),
        ('Contrast emission', 'window; FFT; grid; low cut; neighbourhood', '12 s Hann; 2048; 40-220 BPM by 1; 48 BPM; +-15 BPM', 'same'),
        ('Tracker (HMM)', 'symmetric scale; gait rise / fall scales', '2; 3 / 0.7 BPM per s', 'gait rise / fall 2.0 / 1.5'),
        ('Tracker (HMM)', 'jump probability (rest / gait); emission floor', '1e-3 / 1e-5; 0.02', 'same'),
        ('Confidence', 'definition; reporting threshold', 'posterior mass within +-5 BPM of the output; 0.5', 'same'),
    ]
    df = pd.DataFrame(rows, columns=['Stage', 'Parameter', 'Main setting', 'PPG-DaLiA CV setting'])
    tex = df.copy()
    tex['Main setting'] = tex['Main setting'].str.replace('m/s^2', 'm/s$^2$', regex=False).str.replace('+-', '$\\pm$', regex=False)
    tex['PPG-DaLiA CV setting'] = tex['PPG-DaLiA CV setting'].str.replace('m/s^2', 'm/s$^2$', regex=False)
    T = Table('T9_parameters', 'Parameters of WFPV-GA. The main setting was designed on GalaxyPPG P02-P12; the '
              'PPG-DaLiA setting was chosen by 3-fold subject-wise cross-validation over 36 settings (all folds chose it).',
              'tab:params')
    T.write(df, df, tex, colspec='p{2.2cm}p{4.6cm}p{5.6cm}p{2.8cm}')


def t11_dalia_e4():
    """PPG-DaLiA head-to-head with the Empatica E4's own HR (scripts/dalia_e4_native.py)."""
    summ = pd.read_csv(paths.TABLES / 'dalia_e4_summary.csv')
    tests = pd.read_csv(paths.TABLES / 'dalia_e4_tests.csv')
    best = int(pd.read_csv(paths.TABLES / 'dalia_e4_lag_sweep.csv').set_index('lag_s')['mae_mean'].idxmin())
    E0 = 'Empatica E4 HR (lag 0)'
    EB = f'Empatica E4 HR (best lag, {best:+d} s)'
    S0 = 'Empatica E4 HR (lag 0), on the windows WFPV-GA gate + conf reports'
    SB = 'Empatica E4 HR (best lag), on the windows WFPV-GA gate + conf reports'
    order = [(E0, 'Empatica E4 HR, device timestamps', None, None),
             (EB, f'Empatica E4 HR, best shift ({best:+d} s) *', None, None),
             ('WFPV v2, every window', 'WFPV v2, every window', E0, 'WFPV v2, every window'),
             ('WFPV-GA main setting, every window', 'WFPV-GA, main setting, every window', E0,
              'WFPV-GA main setting, every window'),
             ('WFPV-GA, every window', 'WFPV-GA, every window', E0, 'WFPV-GA, every window'),
             ('WFPV-HMM, every window', 'WFPV-HMM, every window', E0, 'WFPV-HMM, every window'),
             (S0, 'Empatica E4 HR, device timestamps, same windows as next row', None, None),
             (SB, 'Empatica E4 HR, best shift *, same windows as next row', None, None),
             ('WFPV-GA, gate + conf >= 0.5', 'WFPV-GA, gate + conf >= 0.5', S0, 'WFPV-GA, gate + conf >= 0.5')]
    rows, md = [], []
    for key, label, ref, comp in order:
        r = summ[summ.method == key].iloc[0]
        t = tests[(tests.reference == ref) & (tests.compared == comp)].iloc[0] if ref else None
        extra = {}
        if key == 'WFPV-GA, every window':                 # also against the E4 at its best shift
            tb = tests[(tests.reference == EB) & (tests.compared == comp)].iloc[0]
            extra = {'vs_best_shift': tb}
        if key == 'WFPV-GA, gate + conf >= 0.5':
            extra = {'vs_best_shift': tests[(tests.reference == SB) & (tests.compared == comp)].iloc[0]}
        rows.append({'method': label, **{k: r[k] for k in ('mae_mean', 'mae_sd', 'ci_lo', 'ci_hi', 'mae_median',
                                                            'coverage', 'useful10', 'pooled_mae', 'bias')},
                     'change_vs_e4': t.mae_change if t is not None else np.nan,
                     'change_lo': t.ci_lo if t is not None else np.nan, 'change_hi': t.ci_hi if t is not None else np.nan,
                     'better': t.subjects_better if t is not None else '', 'p': t.wilcoxon_p if t is not None else np.nan})
        vs = (f"{t.mae_change:+.2f} [{t.ci_lo:+.2f}, {t.ci_hi:+.2f}]; {t.subjects_better}; p {fmt_p(t.wilcoxon_p)}"
              if t is not None else '-')
        if extra:
            tb = extra['vs_best_shift']
            vs += f" (vs best shift: {tb.mae_change:+.2f}; {tb.subjects_better}; p {fmt_p(tb.wilcoxon_p)})"
        md.append({'Method': label, 'MAE': pm(r.mae_mean, r.mae_sd), 'Median': f'{r.mae_median:.2f}',
                   'Reported': f'{100 * r.coverage:.0f}%', 'Within 10 BPM': f'{100 * r.useful10:.0f}%',
                   'Change vs E4 [95% CI]; better; p': vs})
    tex = [{k: v.replace('±', '$\\pm$') for k, v in m.items()} for m in md]
    T = Table('T11_dalia_e4', 'PPG-DaLiA: WFPV-GA against the heart rate the Empatica E4 computes itself (HR.csv), '
              'on the same 8 s ECG windows. MAE (BPM) mean $\\pm$ SD and median over the 15 subjects; Within 10 BPM: '
              'share of all windows reported within 10 BPM of ECG. Change: mean per-subject MAE difference to the E4 '
              'row the method is compared with (negative = lower error than the E4), subject bootstrap 95\\% CI, '
              'subjects with lower MAE than the E4, two-sided Wilcoxon signed-rank p.', 'tab:dalia_e4',
              notes=f'E4 HR is placed on the PPG-DaLiA time axis by matching its raw BVP sample for sample to the '
                    f'dataset BVP; each window takes the E4 value at its centre. * The E4 output lags the ECG: its error is '
                    f'lowest when it is shifted {best} s earlier, a shift chosen with the reference and therefore an '
                    f'optimistic bound for the E4. WFPV-GA uses the PPG-DaLiA CV setting unless marked main setting.')
    T.write(pd.DataFrame(rows), pd.DataFrame(md), pd.DataFrame(tex), colspec='p{4.2cm}ccccp{5.2cm}')
    return best


def t12_dalia_e4_activity():
    a = pd.read_csv(paths.TABLES / 'dalia_e4_by_activity.csv')
    md = []
    for r in a.itertuples(index=False):
        md.append({'Activity': r.activity.replace('_', ' '), 'Share of time': f'{100 * r.share:.0f}%',
                   'E4, device timestamps': f'{r[2]:.2f}', 'E4, best shift': f'{r[3]:.2f}',
                   'WFPV-GA, every window': f'{r[4]:.2f}', 'WFPV-GA, gate': f'{r[5]:.2f}',
                   'WFPV-GA, gate + conf': f'{r[6]:.2f} ({100 * r[7]:.0f}%)',
                   'E4 on the same windows': f'{r[8]:.2f}'})
    T = Table('T12_dalia_e4_by_activity', 'PPG-DaLiA by activity: MAE (BPM), mean over subjects, of the Empatica '
              'E4 heart rate and WFPV-GA (CV setting). Gate + conf: share reported in parentheses; the last column '
              'is the E4 (device timestamps) on the windows that WFPV-GA gate + conf reports.', 'tab:dalia_e4_activity')
    T.write(a, pd.DataFrame(md), pd.DataFrame(md), colspec='lccccccc')


def t10_dalia_cv():
    ch = pd.read_csv(paths.TUNING / 'cv_chosen_parameters.csv')
    per = pd.read_csv(paths.TUNING / 'cv_test_metrics_per_subject.csv')
    rows = []
    for m in ('Main code (default)', 'Main code, floor 40', 'Tuned (CV)'):
        x = per[per.method == m]
        rows.append({'Setting': {'Main code (default)': 'Main setting (no tuning on DaLiA)',
                                 'Main code, floor 40': 'Main setting, HR floor 40 BPM',
                                 'Tuned (CV)': 'CV-chosen setting (each fold)'}[m],
                     'Every window': pm(x.raw_MAE.mean(), x.raw_MAE.std(ddof=1)),
                     'Gate': pm(x.gated_MAE.mean(), x.gated_MAE.std(ddof=1), x.gated_coverage.mean() / 100)})
    df = pd.DataFrame(rows)
    tex = df.copy()
    for c in ('Every window', 'Gate'):
        tex[c] = tex[c].str.replace('±', '$\\pm$', regex=False).str.replace('%', '\\%', regex=False)
    note = '; '.join(f"fold {r.fold}: test {r.test_subjects} -> {r.id}" for r in ch.itertuples())
    T = Table('T10_dalia_cv', 'PPG-DaLiA, 3-fold subject-wise cross-validation of six WFPV-GA constants (36 settings, '
              'objective = every-window MAE on the 10 training subjects). MAE (BPM) on the held-out subjects, mean '
              '$\\pm$ SD over the 15 subjects.', 'tab:dalia_cv', notes=note)
    T.write(df, df, tex, colspec='lcc', wide=False)


# ───────────────────────── figures ─────────────────────────
def f1_risk_coverage(R):
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.7), sharey=False)
    for ax, r in zip(axes, R):
        d, h = r['frames']
        gate = d['hr'].notna()
        cov, rc = risk_coverage(d)
        cov2, rc2 = risk_coverage(d, est='hr', base_keep=gate)
        cov4, rc4 = risk_coverage(h)
        cov3, rc3 = risk_coverage(d, by=-np.abs(d['hr_raw'] - d['label']).fillna(1e9))
        gmae = np.abs(d.loc[gate, 'hr'] - d.loc[gate, 'label']).mean()
        k = gate & (d['conf'].fillna(-1) >= TAU)
        gcm = np.abs(d.loc[k, 'hr'] - d.loc[k, 'label']).mean()
        top = max(rc[-1], rc4[-1], gmae)
        m = lambda c: c >= 0.02                      # the first 2% is too few windows to show
        ax.plot(cov3 * 100, rc3, color=GREY, lw=1.0, ls='--', label='oracle (ranked by true error)')
        ax.plot(cov4[m(cov4)] * 100, rc4[m(cov4)], color=GREEN, lw=1.4, label='WFPV-HMM, ranked by its confidence')
        ax.plot(cov[m(cov)] * 100, rc[m(cov)], color=BLUE, lw=1.4, label='WFPV-GA, ranked by confidence')
        ax.plot(cov2[m(cov2)] * 100, rc2[m(cov2)], color=ORANGE, lw=1.4, label='WFPV-GA, gate, then ranked by confidence')
        ax.plot([gate.mean() * 100], [gmae], 'o', ms=5, color=BLUE, mec='white', mew=0.8, zorder=5,
                label='WFPV-GA, gate')
        ax.plot([k.mean() * 100], [gcm], 'D', ms=4.5, color=ORANGE, mec='white', mew=0.8, zorder=6,
                label='WFPV-GA, gate + confidence $\\geq$ 0.5')
        ax.set_xlim(0, 101)
        ax.set_ylim(0, top * 1.15)
        ax.set_title(r['label'].replace(', held-out', '\nheld-out'), loc='left', color=INK)
        ax.set_xlabel('Windows reported (%)', color=INK2)
        style(ax)
    axes[0].set_ylabel('Pooled MAE of\nreported windows (BPM)', color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.87))
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=1.8)
    save(fig, 'F1_risk_coverage')


def f2_paired(R):
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.3))
    for ax, r in zip(axes, R):
        a, b = r['per']['gate'], r['per']['gate_conf']
        j = pd.concat({'mae_g': a['mae'], 'mae_c': b['mae']}, axis=1).sort_values('mae_g')
        y = np.arange(len(j))
        for yi, (g, c) in zip(y, j[['mae_g', 'mae_c']].to_numpy()):
            ax.plot([g, c], [yi, yi], color='#c8c8c8', lw=1.0, zorder=1)
        ax.scatter(j.mae_g, y, s=14, color=BLUE, zorder=2, label='gate', edgecolor='white', linewidth=0.5)
        ax.scatter(j.mae_c, y, s=14, color=ORANGE, marker='D', zorder=3, label='gate + confidence $\\geq$ 0.5',
                   edgecolor='white', linewidth=0.5)
        t = r['test_gate_conf']
        ax.set_title(r['label'].replace(', held-out', '\nheld-out'), loc='left', color=INK)
        ax.text(0.98, 0.03, f"better in {t['better']}/{t['n']}\np = {fmt_p(t['p'])}", transform=ax.transAxes,
                ha='right', va='bottom', fontsize=7, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(j.index, fontsize=6)
        ax.set_xlim(0, 1.08 * float(np.nanmax(j[['mae_g', 'mae_c']].to_numpy())))
        ax.set_ylim(-0.7, len(j) - 0.3)
        ax.set_xlabel('MAE (BPM)', color=INK2)
        style(ax, 'x')
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.92))
    fig.legend(h, lab, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, 'F2_per_subject')


def f3_calibration(R):
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.45), sharey=True)
    for ax, r in zip(axes, R):
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls='--', label='perfect calibration')
        for cal, c, mk, lab in ((r['cal'], BLUE, 'o', 'WFPV-GA'), (r['cal_hmm'], GREEN, 's', 'WFPV-HMM')):
            cal = cal[cal['n'] >= 20]                      # bins with < 20 windows are noise
            ax.plot(cal['mean_conf'], cal['frac_within_5'], color=c, lw=1.3, marker=mk, ms=3.5, mec='white',
                    mew=0.6, label=lab)
        ax.text(0.03, 0.97, f"ECE, WFPV-GA {r['uq']['ece']:.2f}\nECE, WFPV-HMM {r['uq_hmm']['ece']:.2f}",
                transform=ax.transAxes, ha='left', va='top', fontsize=6.3, color=INK)
        ax.set_title(r['label'].replace(', held-out', '\nheld-out'), loc='left', color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel('Confidence', color=INK2)
        style(ax)
    axes[0].set_ylabel('Share within\n5 BPM of ECG', color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.91))
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, 'F3_calibration')


def f4_activity(gs):
    panels = [('PPG-DaLiA', 'ga_tuned', [('activity: sitting', 'sitting'), ('activity: working', 'working'),
                                         ('activity: driving', 'driving'), ('activity: lunch', 'lunch'),
                                         ('activity: table_soccer', 'table soccer'), ('activity: cycling', 'cycling'),
                                         ('activity: stairs', 'stairs'), ('activity: walking', 'walking')]),
              ('GalaxyPPG', 'ga_main', [('category: Rest', 'rest'), ('category: Stress/Cognitive', 'stress / cognitive'),
                                        ('category: Typing', 'typing'), ('category: Standing', 'standing'),
                                        ('walking, test P13-P24', 'treadmill walking*'),
                                        ('jogging, test P13-P24', 'treadmill jogging*'),
                                        ('running, test P13-P24', 'treadmill running*')])]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.7), gridspec_kw={'width_ratios': [2.2, 1, 2.2, 1]})
    for (coh, meth, items), ax_m, ax_c in zip(panels, axes[0::2], axes[1::2]):
        g = gs[gs.cohort == coh]
        y = np.arange(len(items))[::-1]
        series = [('WFPV v2, gate', 'nogait', 'rejection gate', GREY, 's'),
                  ('WFPV-GA, gate', meth, 'rejection gate', BLUE, 'o'),
                  ('WFPV-GA, gate + confidence $\\geq$ 0.5', meth, 'gate AND conf>=0.5', ORANGE, 'D')]
        for k, (lab, m, p, col, mk) in enumerate(series):
            vals = [g[(g.method_key == m) & (g.group == gk) & (g.policy == p)].iloc[0] for gk, _ in items]
            off = (k - 1) * 0.22
            ax_m.scatter([v.mae_mean for v in vals], y + off, s=16, color=col, marker=mk, label=lab, zorder=3,
                         edgecolor='white', linewidth=0.5)
            ax_c.scatter([100 * v.coverage_mean for v in vals], y + off, s=16, color=col, marker=mk, zorder=3,
                         edgecolor='white', linewidth=0.5)
        ax_m.set_yticks(y)
        ax_m.set_yticklabels([n for _, n in items])
        ax_c.set_yticks(y)
        ax_c.set_yticklabels([])
        ax_m.set_xlim(left=0)
        ax_c.set_xlim(20, 104)
        ax_c.set_xticks([20, 60, 100])
        ax_m.set_title(coh, loc='left', color=INK)
        ax_m.set_xlabel('MAE (BPM), mean over subjects', color=INK2)
        ax_c.set_xlabel('Reported (%)', color=INK2)
        style(ax_m, 'x')
        style(ax_c, 'x')
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.5, rect=(0, 0.03, 1, 0.92))
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.0, '* treadmill rows: held-out subjects P13-P24 only', ha='right', fontsize=6.5, color=INK2)
    save(fig, 'F4_activity')


def pick_example(d):
    """The 10-minute stretch outside gait with the most windows the gate passes but the confidence
    withholds while the estimate is > 15 BPM off (stable wrong locks the gate cannot see)."""
    best = None
    for rec, g in d.groupby('rec'):
        g = g.sort_values('win')
        bad = (g['hr'].notna() & (g['conf'].fillna(-1) < TAU) & ((g['hr'] - g['label']).abs() > 15)
               & ~g['gait']).astype(int).to_numpy()
        if len(bad) < 300:
            continue
        cs = np.convolve(bad, np.ones(300, int), 'valid')
        i = int(np.argmax(cs))
        if best is None or cs[i] > best[0]:
            best = (cs[i], rec, i)
    return best


def f5_example(data):
    d = subset(data, 'PPG-DaLiA', 'ga_tuned', None)
    n, rec, i0 = pick_example(d)
    g = d[d.rec == rec].sort_values('win').iloc[i0:i0 + 300]
    t = (g['t_start_s'].to_numpy() + 4 - g['t_start_s'].iloc[0]) / 60
    gate = g['hr'].notna().to_numpy()
    conf = g['conf'].to_numpy()
    keep = gate & (np.nan_to_num(conf, nan=-1) >= TAU)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(DOUBLE, 3.2), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]})
    a1.plot(t, g['label'], color=INK, lw=1.3, label='ECG reference')
    a1.plot(t, 2 * g['label'], color=INK, lw=0.7, ls=':', label='2 x ECG (second harmonic)')
    a1.scatter(t[keep], g['hr_raw'].to_numpy()[keep], s=7, color=BLUE, zorder=3, label='WFPV-GA, reported')
    a1.scatter(t[gate & ~keep], g['hr_raw'].to_numpy()[gate & ~keep], s=9, color=ORANGE, marker='D', zorder=4,
               label='passed the gate, withheld by confidence')
    a1.scatter(t[~gate], g['hr_raw'].to_numpy()[~gate], s=7, color=GREY, marker='x', lw=0.7, zorder=2,
               label='withheld by the gate')
    a1.set_ylabel('Heart rate (BPM)', color=INK2)
    act = g['activity'].mode().iloc[0].replace('_', ' ')
    a1.set_title(f'PPG-DaLiA {rec}, 10 minutes ({act})', loc='left', color=INK)
    style(a1)
    a2.plot(t, conf, color=BLUE, lw=1.1)
    a2.axhline(TAU, color=ORANGE, lw=0.9, ls='--')
    a2.text(1.005, TAU, 'threshold\n0.5', transform=blended_transform_factory(a2.transAxes, a2.transData),
            ha='left', va='center', fontsize=6.5, color=INK2)
    a2.set_ylim(0, 1.02)
    a2.set_ylabel('Confidence', color=INK2)
    a2.set_xlabel('Time (min)', color=INK2)
    style(a2)
    h, lab = a1.get_legend_handles_labels()
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.89))
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    save(fig, 'F5_example_wrong_lock')
    return {'subject': rec, 'start_window': int(g['win'].iloc[0]), 'activity': act,
            'windows_caught_by_confidence_only': int(n)}


# ───────────────────────── main ─────────────────────────
def main():
    for p in (TABD, FIGD):
        p.mkdir(parents=True, exist_ok=True)
    data = load_windows()
    gs = pd.read_csv(paths.TABLES / 'group_summary.csv')
    tc = pd.read_csv(paths.TABLES / 'tracker_comparison.csv')
    R = [compute(data, s) for s in COHORTS]
    S = [compute(data, s) for s in SECONDARY]

    t1_datasets(data, R)
    t2_main(R + S)
    t3_selective(R)
    t4_uncertainty(R)
    t5_galaxy(gs)
    t6_activity(gs)
    t7_trackers(R, tc)
    t8_literature(R)
    t9_parameters()
    t10_dalia_cv()
    e4_best = t11_dalia_e4()
    t12_dalia_e4_activity()
    pd.concat([r['sweep'].assign(cohort=r['label']) for r in R + S]).to_csv(TABD / 'S1_tau_sweep.csv', index=False)

    f1_risk_coverage(R)
    f2_paired(R)
    f3_calibration(R)
    f4_activity(gs)
    ex = f5_example(data)

    keys = ('every', 'gate', 'gate_conf', 'conf_same_cov', 'v2_every', 'v2_gate', 'hmm_every', 'hmm_conf')
    head = {r['label']: {**{k: {m: (float(r[k][m]) if r[k][m] is not None else None)
                                for m in ('mae_mean', 'mae_sd', 'mae_median', 'ci_lo', 'ci_hi', 'coverage_mean',
                                          'useful10_mean', 'pooled_mae', 'pearson_r', 'bias')} for k in keys},
                         'gate_conf_vs_gate': r['test_gate_conf'], 'conf_same_cov_vs_gate': r['test_same_cov'],
                         'hmm_vs_ga_every': r['test_hmm_vs_ga_every'], 'hmm_vs_ga_best': r['test_hmm_vs_ga_best'],
                         'uncertainty': r['uq'], 'uncertainty_hmm': r['uq_hmm'], 'n_records': int(r['n_records'])}
            for r in R + S}
    head['_example_figure'] = ex
    e4 = pd.read_csv(paths.TABLES / 'dalia_e4_summary.csv').set_index('method')
    head['_dalia_e4'] = {'best_shift_s': e4_best,
                         **{m: {k: float(e4.loc[m, k]) for k in ('mae_mean', 'mae_sd', 'mae_median', 'coverage',
                                                                   'useful10', 'pooled_mae', 'bias')} for m in e4.index},
                         'tests': pd.read_csv(paths.TABLES / 'dalia_e4_tests.csv').to_dict('records')}
    (OUT / 'headline_numbers.json').write_text(json.dumps(head, indent=2, default=float))

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    for f in sorted(TABD.glob('T*.md')):
        print('\n' + f.read_text())
    print('example figure:', ex)


if __name__ == '__main__':
    main()
