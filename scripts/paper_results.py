"""
The figures and tables of the arXiv paper (arXiv:2612.26273), built from the committed results.

Throughout, "WFPV-GA" is the final model: it reports an estimate only if it passes the rejection gate AND its
confidence is >= 0.5. "WFPV" is WFPV-GA with the gait module off (method nogait; "WFPV v2" in the extended
results). The Galaxy Watch is its own HR stream (method watch_native).

Reads   results/windows_galaxy.csv(.gz)                  every second of every GalaxyPPG recording
        results/extended/headline_numbers.json          Table I, Table IV (ours)
        results/extended/tables/S1_tau_sweep.csv        Fig. 5
        results/extended/figures/F5_example_wrong_lock  Fig. 4 (copied)
        results/tables/dalia_e4_per_subject.csv         Table III
        paper_inputs/literature.csv                     Table IV (published methods)
Writes  results/paper/figures/fig{2,3,4,5}_*.{pdf,png}
        results/paper/tables/table{1,2,3,4}_*.{csv,md}
        results/paper/paper_numbers.json                every number of the above; checked by scripts/verify.py
Fig. 1 (the block diagram) is drawn in LaTeX: results/paper/figures/fig1_overview.tex.

usage: python scripts/paper_results.py          (after scripts/extended_results.py; about 30 s, no raw data)
"""
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import matplotlib         # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # Helvetica Neue falls back to DejaVu Sans

from wfpvga import paths  # noqa: E402
from wfpvga.benchmark import load_windows, TAU  # noqa: E402
from wfpvga.datasets.galaxyppg import TEST  # noqa: E402

OUT = paths.PAPER
TABD, FIGD = OUT / 'tables', OUT / 'figures'
MIN_WIN = 10          # a participant enters a row with at least 10 labelled seconds (or shared seconds)

INK, INK2, GRIDC = '#1b1e24', '#565b66', '#e4e7eb'
ECG_C, GA_C, W_C, SHADE = '#1b1e24', '#2a78d6', '#1baf7a', '#f3e9d2'
plt.rcParams.update({'font.family': ['Helvetica Neue', 'DejaVu Sans'], 'font.size': 8, 'axes.titlesize': 8.5,
                     'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.edgecolor': '#a0a0a0', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'pdf.fonttype': 42, 'savefig.facecolor': 'white'})

COHORTS = [('GalaxyPPG, held-out P13-P24', 'GalaxyPPG test (12)'), ('PPG-DaLiA', 'PPG-DaLiA (15)'),
           ('IEEE SPC train', 'IEEE SPC training (12)'), ('IEEE SPC test', 'IEEE SPC test (10)')]
NUM = {}              # everything that goes into paper_numbers.json


# ───────────────────────── helpers ─────────────────────────
def pm(m, s, dec=2):
    return '-' if m is None or np.isnan(m) else f'{m:.{dec}f} ± {s:.{dec}f}' if s is not None and not np.isnan(s) \
        else f'{m:.{dec}f}'


def pct(x):
    return '' if x is None or np.isnan(x) else f'{100 * x:.0f}%'


def fmt_p(p):
    return '-' if p is None or np.isnan(p) else f'{p:.1e}' if p < 1e-3 else f'{p:.3f}'


def write_table(name, title, df, notes=''):
    df.to_csv(TABD / f'{name}.csv', index=False)
    md = [f'**{title}**', '', '| ' + ' | '.join(df.columns) + ' |', '|' + '|'.join(['---'] * len(df.columns)) + '|']
    md += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    if notes:
        md += ['', notes]
    (TABD / f'{name}.md').write_text('\n'.join(md) + '\n')


def save(fig, name):
    fig.savefig(FIGD / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(FIGD / f'{name}.png', bbox_inches='tight', pad_inches=0.04, dpi=200)
    plt.close(fig)


def per_participant(sel, ok, rep, err):
    """Per participant: MAE on reported seconds, share reported, useful output (share of all seconds with a
    reported value within 10 BPM of the ECG) and correct (share of reported values within 10 BPM)."""
    rows = {}
    for r, idx in sel[sel & ok].groupby(level=0).groups.items():
        if len(idx) < MIN_WIN:
            continue
        rp, e = rep.loc[idx], err.loc[idx]
        rows[r] = dict(mae=e[rp].mean() if rp.any() else np.nan, rep=rp.mean(), use=(rp & (e <= 10)).mean(),
                       correct=(rp & (e <= 10)).sum() / rp.sum() if rp.any() else np.nan)
    return pd.DataFrame(rows).T


# ───────────────────────── Table I: the final model and its variants ─────────────────────────
def table1(head):
    variants = [('WFPV', 'no', 'none', 'v2_every'), ('WFPV', 'no', 'gate', 'v2_gate'),
                ('WFPV-HMM', 'single HMM', 'none', 'hmm_every'),
                ('WFPV-HMM', 'single HMM', 'confidence ≥ 0.895', 'hmm_conf'),
                ('WFPV-GA', 'yes', 'none', 'every'), ('WFPV-GA', 'yes', 'gate', 'gate'),
                ('**WFPV-GA, final model**', '**yes**', '**gate and confidence ≥ 0.5**', 'gate_conf')]
    rows, num = [], {}
    for name, gait, rej, k in variants:
        row = {'Variant': name, 'Gait module': gait, 'Rejection': rej}
        for coh, lab in COHORTS:
            s = head[coh][k]
            cell = f"{pm(s['mae_mean'], s['mae_sd'])} ({pct(s['coverage_mean'])})"
            row[lab] = f'**{cell}**' if k == 'gate_conf' else cell
            num.setdefault(coh, {})[k] = {'mae_mean': s['mae_mean'], 'mae_sd': s['mae_sd'],
                                          'reported': s['coverage_mean'], 'ci_lo': s['ci_lo'], 'ci_hi': s['ci_hi']}
        rows.append(row)
    main = head['PPG-DaLiA, main setting']['gate_conf']
    num['PPG-DaLiA, main setting'] = {'gate_conf': {'mae_mean': main['mae_mean'], 'mae_sd': main['mae_sd'],
                                                    'reported': main['coverage_mean']}}
    NUM['table1_variants'] = num
    write_table('table1_variants', 'Table I. The final model and its variants: MAE in BPM, mean ± SD over '
                'participants, with the share of windows reported in parentheses.', pd.DataFrame(rows),
                'Gate: the WFPV rejection gate. Confidence: posterior confidence of at least 0.5 for WFPV-GA and at '
                'least 0.895 for WFPV-HMM (designed on seven of the 15 PPG-DaLiA participants). On PPG-DaLiA, '
                'WFPV-GA uses the setting chosen by cross validation (with the main setting, the final model gives '
                f"{pm(main['mae_mean'], main['mae_sd'])} BPM at {pct(main['coverage_mean'])}); everywhere else it "
                'uses the main setting designed on GalaxyPPG P02 to P12.')


# ───────────────────────── GalaxyPPG: WFPV-GA against the Galaxy Watch ─────────────────────────
def galaxy_frames(data):
    d = data['GalaxyPPG']
    key = ['rec', 'win']
    G = d[d.method == 'ga_main'].set_index(key)
    W = d[d.method == 'watch_native'].set_index(key).reindex(G.index)
    lab = G['label']
    ok = lab.notna()
    f = dict(G=G, W=W, ok=ok, rep_ga=G['hr'].notna() & (G['conf'].fillna(-1) >= TAU) & ok,
             rep_w=W['hr'].notna() & ok, err_ga=(G['hr'] - lab).abs(), err_w=(W['hr'] - lab).abs())
    recs = G.index.get_level_values(0)
    f['test'] = pd.Series(recs.isin(TEST), index=G.index)
    f['has_watch'] = pd.Series(recs.isin(W['hr'].dropna().index.get_level_values(0).unique()), index=G.index)
    return f


def shared(f, sel):
    """Per participant MAE of each source on the seconds where both report (participants with >= 10 of them)."""
    both = sel & f['rep_ga'] & f['rep_w']
    sg, sw = f['err_ga'][both].groupby(level=0).mean(), f['err_w'][both].groupby(level=0).mean()
    nb = both.groupby(level=0).sum()
    ks = [r for r in sg.index if nb.get(r, 0) >= MIN_WIN]
    share = (nb / (sel & f['ok']).groupby(level=0).sum()).loc[ks].mean() if ks else np.nan
    p = wilcoxon(sg.loc[ks], sw.loc[ks]).pvalue if len(ks) >= 6 else np.nan
    return dict(n=len(ks), share=share, ga=sg.loc[ks].mean(), ga_sd=sg.loc[ks].std(), watch=sw.loc[ks].mean(),
                watch_sd=sw.loc[ks].std(), ga_better=int((sg.loc[ks] < sw.loc[ks]).sum()), p=p)


def table2(f):
    G, sel_t = f['G'], f['test']
    groups = [('Rest', G.activity == 'Rest'), ('Stress and cognitive tasks', G.activity == 'Stress/Cognitive'),
              ('Typing', G.activity == 'Typing'), ('Standing', G.activity == 'Standing'),
              ('Between sessions', G.activity == 'Transition'), ('All outside the treadmill', ~G.treadmill),
              ('Treadmill: walking, jogging and running', G.treadmill),
              ('Whole protocol', pd.Series(True, index=G.index))]
    n_all = (sel_t & f['ok']).sum()
    rows, num = [], {}
    for name, g in groups:
        sel = sel_t & g
        a = per_participant(sel, f['ok'], f['rep_ga'], f['err_ga'])
        b = per_participant(sel, f['ok'], f['rep_w'], f['err_w'])
        s = shared(f, sel)
        k = a.index.intersection(b.index)
        num[name] = {'time': (sel & f['ok']).sum() / n_all,
                     'ga': {'mae_mean': a.mae.mean(), 'mae_sd': a.mae.std(), 'reported': a.rep.mean(),
                            'useful': a.use.mean(), 'correct': a.correct.mean()},
                     'watch': {'mae_mean': b.mae.mean(), 'mae_sd': b.mae.std(), 'reported': b.rep.mean(),
                               'useful': b.use.mean(), 'correct': b.correct.mean()},
                     'useful_ga_better': int((a.use.loc[k] > b.use.loc[k]).sum()),
                     'useful_p': wilcoxon(a.use.loc[k], b.use.loc[k]).pvalue, 'shared': s}
        rows.append({'Activity': name, 'Time': pct(num[name]['time']),
                     'WFPV-GA MAE': f'**{pm(a.mae.mean(), a.mae.std())}**', 'WFPV-GA rep.': pct(a.rep.mean()),
                     'WFPV-GA useful': pct(a.use.mean()),
                     'Watch MAE': pm(b.mae.mean(), b.mae.std()), 'Watch rep.': pct(b.rep.mean()),
                     'Watch useful': pct(b.use.mean()),
                     'Both report: WFPV-GA': f"**{s['ga']:.2f}**", 'Both report: watch': f"{s['watch']:.2f}",
                     'WFPV-GA better': f"{s['ga_better']} of {s['n']} (p = {fmt_p(s['p'])})"})
    NUM['table2_galaxy_watch'] = num
    # all participants with watch data (design and test), seconds where both report
    NUM['galaxy_watch_all_participants'] = {'whole protocol': shared(f, f['has_watch']),
                                            'treadmill': shared(f, f['has_watch'] & G.treadmill)}
    write_table('table2_galaxy_watch', "Table II. WFPV-GA against the Galaxy Watch's own heart rate by activity, "
                '12 GalaxyPPG test participants (P13 to P24).', pd.DataFrame(rows),
                'Mean over participants (± SD for the MAE, in BPM). Time: share of the labelled test seconds. Rep.: '
                'share of seconds reported. Useful: share of all seconds that received a value within 10 BPM of the '
                'ECG. Both report: MAE of each on the seconds where both gave a value, the number of participants for '
                'whom WFPV-GA had the lower error, and the Wilcoxon signed rank p value.')


def fig3_treadmill_speed(f):
    G, sel_t = f['G'], f['test']
    pooled = []
    for s in ('walking', 'jogging', 'running'):
        sel = sel_t & (G.session == s) & f['ok']
        row = {'speed': s.capitalize(), 'n': int(sel.sum())}
        for tag, rp, e in (('ga', f['rep_ga'], f['err_ga']), ('w', f['rep_w'], f['err_w'])):
            r = rp & sel
            row[f'{tag}_mae'] = e[r].mean() if r.any() else np.nan
            row[f'{tag}_rep'] = 100 * r.sum() / sel.sum()
            row[f'{tag}_use'] = 100 * (r & (e <= 10)).sum() / sel.sum()
            row[f'{tag}_n'] = int(r.sum())
        pooled.append(row)
    P = pd.DataFrame(pooled)
    NUM['fig3_treadmill_speed'] = P.set_index('speed').to_dict('index')

    with plt.rc_context({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'xtick.labelsize': 8.5,
                         'ytick.labelsize': 8, 'legend.fontsize': 8.5}):
        _fig3(P)


def _fig3(P):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75))
    x, w = np.arange(3), 0.36
    for ax, met, ttl, yl, top in [(axes[0], 'mae', 'a  Error on reported seconds', 'MAE (BPM)', 18.5),
                                  (axes[1], 'rep', 'b  Seconds reported', 'Seconds reported (%)', 108),
                                  (axes[2], 'use', 'c  Useful output', 'Seconds within 10 BPM of ECG (%)', 108)]:
        for k, (tag, c, mk, labl) in enumerate([('ga', GA_C, '*', 'WFPV-GA'), ('w', W_C, 'D', 'Galaxy Watch own HR')]):
            v = P[f'{tag}_{met}'].to_numpy()
            xs = x + (k - 0.5) * w
            ax.bar(xs, v, width=w * 0.9, color=c, label=labl, zorder=3)
            ax.plot(xs, v, ls='none', marker=mk, ms=7 if mk == '*' else 4.5, mfc='white' if mk == 'D' else c,
                    mec='white' if mk == '*' else c, mew=1.0 if mk == 'D' else 0.6, zorder=4)
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + top * 0.035, f'{vi:.1f}' if met == 'mae' else f'{vi:.0f}', ha='center',
                        va='bottom', fontsize=7.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(P['speed'])
        ax.set_ylim(0, top)
        ax.set_ylabel(yl)
        ax.set_title(ttl, loc='left', color=INK, fontweight='bold')
        ax.grid(axis='y', color=GRIDC, lw=0.6, zorder=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper left', ncol=2, bbox_to_anchor=(0.06, 1.07))
    fig.tight_layout(w_pad=1.6)
    save(fig, 'fig3_treadmill_speed')


def fig2_p24(f):
    G, W, rep_ga = f['G'], f['W'], f['rep_ga']
    p = G.loc['P24'].copy()
    p['w_hr'] = W.loc['P24', 'hr'].to_numpy()
    p['ga_rep'] = rep_ga.loc['P24'].to_numpy()
    p['t'] = p['t_start_s'] - p['t_start_s'].iloc[0]
    t0 = p.loc[p.session == 'walking', 't'].min() - 90
    t1 = p.loc[p.session == 'running', 't'].max() + 20
    q = p[(p.t >= t0) & (p.t <= t1)].copy()
    q['m'] = (q.t - t0) / 60
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.16, 3.0), sharex=True,
                               gridspec_kw={'height_ratios': [3.2, 1], 'hspace': 0.12})
    for s in ('walking', 'jogging', 'running'):
        m = q.loc[q.session == s, 'm']
        a.axvspan(m.min(), m.max(), color=SHADE, zorder=0, lw=0)
        a.text((m.min() + m.max()) / 2, 1.01, s.capitalize(), transform=a.get_xaxis_transform(), ha='center',
               va='bottom', fontsize=7.5, color=INK, fontweight='bold')
    ga = q['hr'].where(q['ga_rep'])
    a.plot(q.m, q.label, color=ECG_C, lw=1.0, zorder=3, label='ECG reference')
    a.plot(q.m, ga, color=GA_C, lw=1.0, zorder=4)
    a.plot(q.m[::6], ga[::6], ls='none', marker='*', ms=5.5, color=GA_C, zorder=5, label='WFPV-GA')
    a.plot(q.m, q.w_hr, color=W_C, lw=1.0, zorder=4)
    a.plot(q.m[::6], q.w_hr[::6], ls='none', marker='D', ms=3.0, color=W_C, zorder=5, label='Galaxy Watch own HR')
    a.set_ylabel('Heart rate (BPM)')
    a.grid(axis='y', color=GRIDC, lw=0.6)
    a.legend(loc='upper left', ncol=3, bbox_to_anchor=(0.0, 1.0))
    for yi, (mask, c) in enumerate([(q.w_hr.notna() & q.label.notna(), W_C), (q.ga_rep, GA_C),
                                    (q.label.notna(), '#44474e')]):
        mm = q.m[mask.to_numpy()].to_numpy()
        b.plot(mm, np.full(len(mm), yi), ls='none', marker='|', ms=7, mew=1.6, color=c)
    b.set_yticks([0, 1, 2])
    b.set_yticklabels(['Watch', 'WFPV-GA', 'ECG'])
    b.set_ylim(-0.6, 2.6)
    b.spines['left'].set_visible(False)
    b.tick_params(axis='y', length=0)
    b.set_xlabel('Minutes from 90 s before walking onset')
    save(fig, 'fig2_p24_treadmill')
    num = {}
    for s in ('walking', 'jogging', 'running'):
        lb = (q.session == s) & q.label.notna()
        num[s] = {'ga_reported': (q.ga_rep & lb).sum() / lb.sum(), 'ga_mae': (ga - q.label).abs()[lb].mean(),
                  'watch_reported': (q.w_hr.notna() & lb).sum() / lb.sum()}
    NUM['fig2_p24'] = num


# ───────────────────────── PPG-DaLiA: WFPV-GA against the Empatica E4 ─────────────────────────
def table3():
    E = pd.read_csv(paths.TABLES / 'dalia_e4_per_subject.csv', header=[0, 1], index_col=0)
    E = E[E.index != 'rec'].astype(float)
    ga = 'WFPV-GA, gate + conf >= 0.5'
    rows_def = [('**WFPV-GA**', ga), ('Empatica E4 own HR', 'Empatica E4 HR (lag 0)'),
                ('Empatica E4 own HR, shifted 41 s *', 'Empatica E4 HR (best lag, +41 s)'),
                ('*On the windows WFPV-GA reports:* Empatica E4 own HR',
                 'Empatica E4 HR (lag 0), on the windows WFPV-GA gate + conf reports'),
                ('*On the windows WFPV-GA reports:* Empatica E4 own HR, shifted 41 s *',
                 'Empatica E4 HR (best lag), on the windows WFPV-GA gate + conf reports')]
    rows, num = [], {}
    for label, m in rows_def:
        mae, rep, use = E[(m, 'mae')], E[(m, 'coverage')], E[(m, 'useful10')]
        correct = use / rep
        num[m] = {'mae_mean': mae.mean(), 'mae_sd': mae.std(), 'reported': rep.mean(), 'correct': correct.mean(),
                  'useful': use.mean()}
        bold = (lambda t: f'**{t}**') if m == ga else (lambda t: t)
        rows.append({'Method': label, 'Rep.': pct(rep.mean()), 'MAE (BPM)': bold(pm(mae.mean(), mae.std())),
                     'Correct': bold(pct(correct.mean())), 'Useful': pct(use.mean())})
    on = 'Empatica E4 HR (lag 0), on the windows WFPV-GA gate + conf reports'
    on_best = 'Empatica E4 HR (best lag), on the windows WFPV-GA gate + conf reports'
    c_ga = E[(ga, 'useful10')] / E[(ga, 'coverage')]
    c_e4 = E[('Empatica E4 HR (lag 0)', 'useful10')] / E[('Empatica E4 HR (lag 0)', 'coverage')]
    num['tests'] = {
        'mae_ga_vs_e4_same_windows': {'ga_better': int((E[(ga, 'mae')] < E[(on, 'mae')]).sum()),
                                      'diff_mean': (E[(on, 'mae')] - E[(ga, 'mae')]).mean(),
                                      'p': wilcoxon(E[(ga, 'mae')], E[(on, 'mae')]).pvalue},
        'mae_ga_vs_e4_shifted_same_windows': {'ga_better': int((E[(ga, 'mae')] < E[(on_best, 'mae')]).sum()),
                                              'p': wilcoxon(E[(ga, 'mae')], E[(on_best, 'mae')]).pvalue},
        'correct_ga_vs_e4': {'ga_better': int((c_ga > c_e4).sum()), 'p': wilcoxon(c_ga, c_e4).pvalue}}
    NUM['table3_empatica_e4'] = num
    t = num['tests']
    write_table('table3_empatica_e4', "Table III. WFPV-GA against the Empatica E4's own heart rate, PPG-DaLiA "
                '(15 participants).', pd.DataFrame(rows),
                'Mean over participants (± SD for the MAE). Rep.: share of windows reported. Correct: share of reported '
                'values within 10 BPM of the ECG. Useful: share of all windows that received a value within 10 BPM of '
                'the ECG. * The shift was chosen with the reference and is an optimistic bound for the E4. On the same '
                f"windows WFPV-GA had the lower MAE for {t['mae_ga_vs_e4_same_windows']['ga_better']} of 15 "
                f"participants (p = {fmt_p(t['mae_ga_vs_e4_same_windows']['p'])}), "
                f"{t['mae_ga_vs_e4_shifted_same_windows']['ga_better']} of 15 against the shifted E4 "
                f"(p = {fmt_p(t['mae_ga_vs_e4_shifted_same_windows']['p'])}); a higher share correct for "
                f"{t['correct_ga_vs_e4']['ga_better']} of 15 (p = {fmt_p(t['correct_ga_vs_e4']['p'])}).")


# ───────────────────────── Table IV: published methods ─────────────────────────
def table4(head):
    lit = pd.read_csv(paths.REPO / 'paper_inputs' / 'literature.csv', dtype={'mae': str, 'sd': str})
    sets = [('PPG-DaLiA', 'PPG-DaLiA'), ('IEEE SPC train', 'IEEE SPC training'), ('IEEE SPC test', 'IEEE SPC test')]
    ours = {'Method': '**WFPV-GA (ours)**', 'Type': 'SP', 'Parameters': 'one setting'}
    for coh, lab in sets:
        s = head[coh]['gate_conf']
        ours[f'{lab} MAE'] = f"**{pm(s['mae_mean'], s['mae_sd'])}**"
        ours[f'{lab} rep.'] = pct(s['coverage_mean'])
    rows = [ours]
    for method, g in lit.groupby('method', sort=False):
        x = g.iloc[0]
        row = {'Method': method, 'Type': 'SP' if x.family == 'signal processing' else 'DL', 'Parameters': x.parameters}
        for coh, lab in sets:
            r = g[g.dataset == coh]
            if len(r):
                r = r.iloc[0]
                row[f'{lab} MAE'] = r.mae + (f' ± {r.sd}' if isinstance(r.sd, str) else '')   # as published
                row[f'{lab} rep.'] = pct(r.reported)
            else:
                row[f'{lab} MAE'] = row[f'{lab} rep.'] = ''
        rows.append(row)
    write_table('table4_literature', 'Table IV. WFPV-GA against published results: MAE in BPM, with the share of '
                'windows reported.', pd.DataFrame(rows),
                'MAE as published (mean, ± SD where available); values and sources in paper_inputs/literature.csv. '
                'SP: signal processing. DL: deep learning. LOSO: each participant left out in turn. 4 folds: fourfold '
                'cross validation across participants. Empty cells: not reported. The PPG-DaLiA value of WFPV is the '
                'public WFPV code run by Huang and Selvaraj; the other WFPV values are Temko\'s own. KID-PPG gives '
                '3.70 ± 2.09 BPM on all windows.')


# ───────────────────────── Fig. 4 and Fig. 5 ─────────────────────────
def fig4_copy():
    for ext in ('pdf', 'png'):
        shutil.copyfile(paths.EXTENDED / 'figures' / f'F5_example_wrong_lock.{ext}',
                        FIGD / f'fig4_harmonic_lock.{ext}')


def fig5_threshold():
    S = pd.read_csv(paths.EXTENDED / 'tables' / 'S1_tau_sweep.csv')
    S = S[S.family == 'gate_conf']
    grid = np.round(np.arange(0, 0.91, 0.1), 2)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    num = {}
    for coh, c, labl in [('GalaxyPPG, held-out P13-P24', GA_C, 'GalaxyPPG test'), ('PPG-DaLiA', '#d1495b', 'PPG-DaLiA'),
                         ('IEEE SPC train', '#7a5195', 'IEEE SPC training'), ('IEEE SPC test', '#ef8a17', 'IEEE SPC test')]:
        s = S[S.cohort == coh].copy()
        s = s[np.isclose(s.tau.to_numpy()[:, None], grid[None, :]).any(axis=1)].sort_values('tau')
        ax.plot(100 * s.coverage_mean, s.mae_mean, color=c, lw=1.2, marker='o', ms=2.2, label=labl)
        for tau, mk, ms in ((0.0, 'o', 4.2), (0.5, 'D', 5.0)):
            r = s.iloc[(s.tau - tau).abs().argmin()]
            ax.plot(100 * r.coverage_mean, r.mae_mean, marker=mk, ms=ms, color=c, mec='white' if tau else c,
                    mfc=c if tau else 'white', mew=1.0, zorder=5)
        num[coh] = {f'{t:.1f}': {'mae_mean': s.iloc[(s.tau - t).abs().argmin()].mae_mean,
                                 'reported': s.iloc[(s.tau - t).abs().argmin()].coverage_mean} for t in grid}
    ax.set_xlabel('Windows reported (%)')
    ax.set_ylabel('MAE of reported windows (BPM)')
    ax.set_ylim(0, 6.6)
    ax.set_xlim(48, 100)
    ax.grid(color=GRIDC, lw=0.6)
    ax.legend(loc='lower center', ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.0))
    ax.text(0.99, 0.03, 'open circle: threshold 0 (gate only)\ndiamond: threshold 0.5 (final model)\n'
            'left end of each line: threshold 0.9', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.0,
            color=INK2)
    fig.tight_layout()
    save(fig, 'fig5_threshold')
    NUM['fig5_threshold'] = num


# ───────────────────────── main ─────────────────────────
def to_float(x):
    if isinstance(x, dict):
        return {str(k): to_float(v) for k, v in x.items()}
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    return x


def main():
    for p in (TABD, FIGD):
        p.mkdir(parents=True, exist_ok=True)
    head = json.loads((paths.EXTENDED / 'headline_numbers.json').read_text())
    data = load_windows()
    f = galaxy_frames(data)

    table1(head)
    table2(f)
    table3()
    table4(head)
    fig2_p24(f)
    fig3_treadmill_speed(f)
    fig4_copy()
    fig5_threshold()
    (OUT / 'paper_numbers.json').write_text(json.dumps(to_float(NUM), indent=2))

    for t in sorted(TABD.glob('table*.md')):
        print('\n' + t.read_text())
    print('Fig. 3 (seconds pooled over the test participants):')
    print(pd.DataFrame(NUM['fig3_treadmill_speed']).T.round(1).to_string())
    print('Fig. 2, P24:', {k: {m: round(v, 2) for m, v in d.items()} for k, d in NUM['fig2_p24'].items()})
    print('All participants with watch data:', {k: {m: round(v, 4) if isinstance(v, float) else v
                                                    for m, v in d.items()}
                                                for k, d in NUM['galaxy_watch_all_participants'].items()})


if __name__ == '__main__':
    main()
