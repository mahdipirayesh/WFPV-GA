"""
Metrics for heart-rate estimators that may withhold estimates (selective prediction).

Conventions
  * Every frame passed here has one row per reference window (8 s label window on PPG-DaLiA and
    IEEE SPC, 1 s on GalaxyPPG) with columns rec, label, hr (gated estimate, NaN = withheld),
    hr_raw (estimate before the gate) and conf (confidence in [0, 1], NaN where undefined).
  * Headline MAE = mean over subjects/recordings of the per-subject MAE on the windows a method
    reports, with the SD over subjects (the convention of the literature on these datasets).
  * Coverage = share of reference windows that receive an estimate; useful output = share of ALL
    reference windows that receive an estimate within 10 BPM of the reference. MAE must always be
    read with coverage; useful output combines the two.
  * Risk-coverage curves rank windows by confidence and report the pooled MAE of the k most
    confident windows against k / N. AURC = mean of that curve; E-AURC = AURC - oracle AURC.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, pearsonr, rankdata


# ───────────────────────── basic metrics ─────────────────────────
def per_record(df, est, keep):
    """Per-recording MAE on kept windows, coverage, useful output (kept and within 10 BPM)."""
    rows = []
    for rec, g in df.groupby('rec', sort=False):
        e = g[est].to_numpy()
        k = keep.loc[g.index].to_numpy() & ~np.isnan(e)
        err = np.abs(e - g['label'].to_numpy())
        rows.append({'rec': rec, 'n': len(g), 'kept': int(k.sum()),
                     'mae': float(err[k].mean()) if k.any() else np.nan,
                     'coverage': float(k.mean()), 'useful10': float((k & (err <= 10)).mean())})
    return pd.DataFrame(rows)


def pooled(df, est, keep):
    e = df[est].to_numpy()
    k = keep.to_numpy() & ~np.isnan(e)
    lab = df['label'].to_numpy()[k]
    err = e[k] - lab
    r = pearsonr(e[k], lab)[0] if k.sum() > 2 else np.nan
    sd = err.std(ddof=1) if k.sum() > 2 else np.nan
    return {'pooled_mae': float(np.abs(err).mean()), 'pooled_rmse': float(np.sqrt((err ** 2).mean())),
            'pearson_r': float(r), 'bias': float(err.mean()),
            'loa_low': float(err.mean() - 1.96 * sd), 'loa_high': float(err.mean() + 1.96 * sd),
            'pooled_coverage': float(k.mean()), 'n_windows': int(len(df))}


def summarize(df, est, keep, name):
    pr = per_record(df, est, keep)
    s = {'policy': name, 'n_records': len(pr),
         'mae_mean': pr['mae'].mean(), 'mae_sd': pr['mae'].std(ddof=1), 'mae_median': pr['mae'].median(),
         'coverage_mean': pr['coverage'].mean(), 'useful10_mean': pr['useful10'].mean()}
    s.update(pooled(df, est, keep))
    return s, pr


def all_true(df):
    return pd.Series(True, index=df.index)


# ───────────────────────── selective prediction ─────────────────────────
def score(df, col='conf'):
    return df[col].fillna(-1.0)          # edge windows without a 12 s spectrum rank last


def risk_coverage(df, est='hr_raw', base_keep=None, by=None):
    """Pooled MAE of the top-k windows ranked by `by` (default conf), k = 1..N; coverage over ALL windows."""
    N = len(df)
    e = df[est].to_numpy()
    ok = ~np.isnan(e)
    if base_keep is not None:
        ok &= base_keep.to_numpy()
    err = np.abs(e - df['label'].to_numpy())
    s = (score(df) if by is None else by).to_numpy()
    idx = np.where(ok)[0]
    idx = idx[np.argsort(-s[idx], kind='stable')]
    return np.arange(1, len(idx) + 1) / N, np.cumsum(err[idx]) / np.arange(1, len(idx) + 1)


def mae_at_coverage(cov, risk, c):
    """Risk of a risk-coverage curve at coverage c (NaN if the curve does not reach c)."""
    if len(cov) == 0 or c > cov[-1] + 1e-12:
        return np.nan
    return float(risk[min(np.searchsorted(cov, c), len(risk) - 1)])


def coverage_at_mae(cov, risk, target, min_cov=0.05):
    """Largest coverage (>= min_cov) at which the pooled MAE of the most confident windows is <= target."""
    ok = (risk <= target) & (cov >= min_cov)
    return float(cov[ok].max()) if ok.any() else np.nan


def keep_top_fraction(df, frac, est='hr_raw'):
    """Label-free: keep the `frac` most confident windows (fraction of all windows)."""
    e = df[est].to_numpy()
    s = score(df).to_numpy()
    idx = np.where(~np.isnan(e))[0]
    idx = idx[np.argsort(-s[idx], kind='stable')][:int(round(frac * len(df)))]
    m = np.zeros(len(df), bool)
    m[idx] = True
    return pd.Series(m, index=df.index), float(s[idx].min()) if len(idx) else np.nan


def auroc(score_v, bad):
    """P(score of a good window > score of a bad window)."""
    r = rankdata(score_v)
    n1, n0 = (~bad).sum(), bad.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((r[~bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration(df, bins=np.linspace(0, 1, 11)):
    """Reliability table of conf as P(|hr_raw - label| <= 5 BPM), and the expected calibration error."""
    d = df[df['conf'].notna() & df['hr_raw'].notna()]
    hit = (np.abs(d['hr_raw'] - d['label']) <= 5).to_numpy()
    c = d['conf'].to_numpy()
    b = np.clip(np.digitize(c, bins) - 1, 0, len(bins) - 2)
    rows = []
    for j in range(len(bins) - 1):
        m = b == j
        if m.sum():
            rows.append({'bin_lo': bins[j], 'bin_hi': bins[j + 1], 'n': int(m.sum()),
                         'mean_conf': float(c[m].mean()), 'frac_within_5': float(hit[m].mean())})
    cal = pd.DataFrame(rows)
    ece = float((cal['n'] * (cal['mean_conf'] - cal['frac_within_5']).abs()).sum() / cal['n'].sum())
    return cal, ece


# ───────────────────────── statistics ─────────────────────────
def paired(pa, pb):
    """Wilcoxon signed-rank test of per-record MAE, b vs a. Returns (p, records where b < a, n)."""
    a, b = pa['mae'].to_numpy(), pb['mae'].to_numpy()
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = b[ok] - a[ok]
    p = float(wilcoxon(d).pvalue) if ok.sum() > 5 and (d != 0).any() else np.nan
    return p, int((d < 0).sum()), int(ok.sum())


def bootstrap_ci(x, n_boot=10000, seed=0, alpha=0.05):
    """Percentile CI of the mean of x (subjects resampled with replacement)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaN entries are left as NaN)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        out[i] = running
    return out
