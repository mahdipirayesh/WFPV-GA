"""Algorithm tests on a synthetic recording (no dataset needed).

  * the package's WFPV-GA equals the original research entry point (seed_mode='free'), and the
    no-gait variant equals WFPV v2;
  * outputs match the stored golden file to 1e-6 (regenerate only on purpose: python tests/test_algorithm.py --regenerate);
  * WFPV-GA tracks the synthetic heart rate through running, where WFPV v2 locks onto the arm swing.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))
from wfpvga import wfpv_ga, wfpv_nogait, select       # noqa: E402
from wfpvga.algorithm import check_identical          # noqa: E402
from synthetic import synthetic                       # noqa: E402

GOLDEN = HERE / 'golden_synthetic.npz'
KEYS = ('hr', 'hr_raw', 'gait', 'conf', 'conf_map', 'post_sd', 'hmm_hr')


def _truth(out, hr):
    centre = (out['t'] * 25).astype(int)            # window centres in samples
    return hr[np.clip(centre, 0, len(hr) - 1)]


def test_identical_to_original():
    sig, _ = synthetic()
    chk = check_identical(sig)
    assert all(chk.values()), chk


def test_golden():
    sig, _ = synthetic()
    out = wfpv_ga(sig)
    ref = np.load(GOLDEN)
    for k in KEYS:
        assert np.allclose(np.asarray(out[k], float), ref[k], atol=1e-6, equal_nan=True), k


def test_tracks_running_where_wfpv_v2_fails():
    sig, hr = synthetic()
    ga, v2 = wfpv_ga(sig), wfpv_nogait(sig)
    truth = _truth(ga, hr)
    running = (ga['t'] > 200) & (ga['t'] < 470)
    err_ga = np.nanmedian(np.abs(ga['hr_raw'] - truth)[running])
    err_v2 = np.nanmedian(np.abs(v2['hr_raw'] - truth)[running])
    assert ga['gait'][running].mean() > 0.9
    assert err_ga < 5, err_ga
    assert err_v2 > 2 * err_ga, (err_v2, err_ga)


def test_confidence_and_select():
    sig, hr = synthetic()
    out = wfpv_ga(sig)
    c = out['conf'][~np.isnan(out['conf'])]
    assert c.min() >= 0 and c.max() <= 1 + 1e-9
    kept = select(out)
    assert np.isnan(kept).sum() >= np.isnan(out['hr']).sum()


def regenerate():
    sig, _ = synthetic()
    out = wfpv_ga(sig)
    np.savez(GOLDEN, **{k: np.asarray(out[k], float) for k in KEYS})
    print('wrote', GOLDEN)


if __name__ == '__main__':
    if '--regenerate' in sys.argv:
        regenerate()
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('passed', name)
