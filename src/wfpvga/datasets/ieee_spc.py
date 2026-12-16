"""IEEE Signal Processing Cup 2015 as distributed in the Monash TSER archive ('IEEEPPG',
Zenodo 10.5281/zenodo.3902710, CC BY 4.0).

Each .ts row is one 8 s window (5 channels at 125 Hz: PPG1, PPG2, AccX, AccY, AccZ in g) with
its ECG heart rate; consecutive windows overlap by 6 s. The continuous recordings are rebuilt
by stitching (train: 12 treadmill recordings, test: 10 recordings of the arm-exercise sessions).
PPG = mean of the two channels; resampled 125 -> 25 Hz; ACC converted to m/s^2.
"""
import numpy as np
from scipy.signal import resample_poly

G = 9.80665
FILES = {'train': 'IEEEPPG_TRAIN.ts', 'test': 'IEEEPPG_TEST.ts'}


def load_ts(path):
    X, y = [], []
    with open(path) as f:
        for line in f:
            if line.strip().lower() == '@data':
                break
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(':')
            X.append(np.stack([np.array(p.split(','), float) for p in parts[:-1]]))
            y.append(float(parts[-1]))
    return np.stack(X), np.array(y)


def stitch_windows(X, y, hop=250):
    """Rebuild continuous recordings from 8 s windows with a 2 s hop (125 Hz -> 250 samples).
    A new recording starts wherever a window does not continue the previous one."""
    L = X.shape[2]
    groups, cur = [], [0]
    for k in range(1, len(X)):
        if np.array_equal(X[k][:, :L - hop], X[k - 1][:, hop:]):
            cur.append(k)
        else:
            groups.append(cur)
            cur = [k]
    groups.append(cur)
    recs = []
    for g in groups:
        sig = np.concatenate([X[g[0]]] + [X[k][:, L - hop:] for k in g[1:]], axis=1)
        recs.append((sig, y[g], g))
    return recs


def to_25hz(sig125, ppg_mode='mean'):
    """sig125: (5, N) [PPG1, PPG2, AccX, AccY, AccZ (g)] at 125 Hz."""
    if ppg_mode == 'ch1':
        ppg = sig125[0]
    elif ppg_mode == 'ch2':
        ppg = sig125[1]
    elif ppg_mode == 'mean':
        ppg = 0.5 * (sig125[0] + sig125[1])
    else:
        raise ValueError(ppg_mode)
    s = np.column_stack([ppg, sig125[2:5].T * G])
    return resample_poly(s, 1, 5, axis=0)


def recordings(ieee_dir):
    """Yields (split, X, [(sig125, labels, window indices), ...])."""
    for split, fn in FILES.items():
        X, y = load_ts(ieee_dir / fn)
        yield split, X, stitch_windows(X, y)
