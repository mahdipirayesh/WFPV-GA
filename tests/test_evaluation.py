"""Metric sanity checks on toy data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wfpvga.evaluation import (auroc, holm, risk_coverage, summarize, all_true,  # noqa: E402
                               coverage_at_mae, bootstrap_ci)


def toy():
    rng = np.random.default_rng(0)
    n = 1000
    err = np.abs(rng.normal(0, 8, n))
    conf = 1 / (1 + err / 5) + 0.05 * rng.random(n)           # more confident when the error is small
    hr = 80 + err
    label = 80.0 + rng.normal(0, 5, n)
    hr = label + err
    return pd.DataFrame({'rec': np.repeat(['a', 'b'], n // 2), 'label': label, 'hr_raw': hr,
                         'hr': np.where(err < 15, hr, np.nan), 'conf': conf})


def test_auroc():
    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([False, False, True, True])) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([False, False, True, True])) == 0.0


def test_risk_coverage_ranks_good_windows_first():
    d = toy()
    cov, risk = risk_coverage(d)
    assert np.isclose(cov[-1], 1.0) and risk[0] < risk[-1]
    assert np.isclose(risk[-1], np.abs(d.hr_raw - d.label).mean())
    assert coverage_at_mae(cov, risk, risk[-1] + 1e-9) == 1.0


def test_summarize():
    d = toy()
    s, pr = summarize(d, 'hr', d['hr'].notna(), 'gate')
    assert len(pr) == 2 and 0 < s['coverage_mean'] < 1
    s2, _ = summarize(d, 'hr_raw', all_true(d), 'all')
    assert np.isclose(s2['coverage_mean'], 1.0) and s2['mae_mean'] > s['mae_mean']


def test_holm_and_bootstrap():
    p = holm([0.01, 0.04, np.nan, 0.03])
    assert np.isclose(p[0], 0.03) and np.isclose(p[3], 0.06) and np.isclose(p[1], 0.06) and np.isnan(p[2])
    lo, hi = bootstrap_ci(np.arange(10.0))
    assert lo < 4.5 < hi


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('passed', name)
