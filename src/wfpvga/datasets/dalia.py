"""PPG-DaLiA (Reiss et al., Sensors 2019; UCI id 495, CC BY 4.0).

Wrist (Empatica E4) BVP at 64 Hz and ACC at 32 Hz; reference = ECG heart rate on 8 s windows
with a 2 s shift; activity codes at 4 Hz. Signals are resampled to 25 Hz, ACC converted to m/s^2.
The pickles are read with a restricted unpickler that can only rebuild numpy arrays.
"""
import pickle

import numpy as np
from scipy.signal import resample_poly

G = 9.80665
SUBJECTS = [f'S{i}' for i in range(1, 16)]
ACTIVITIES = {0: 'transient', 1: 'sitting', 2: 'stairs', 3: 'table_soccer', 4: 'cycling',
              5: 'driving', 6: 'lunch', 7: 'walking', 8: 'working'}


class _SafeUnpickler(pickle.Unpickler):
    """Only numpy arrays and plain containers may be reconstructed (no arbitrary code)."""
    ALLOWED = {
        ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
        ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
        ('numpy', 'ndarray'), ('numpy', 'dtype'),
        ('copy_reg', '_reconstructor'), ('copyreg', '_reconstructor'),
        ('__builtin__', 'object'), ('builtins', 'object'),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def load(pkl_path):
    """Returns bvp (64 Hz), acc (32 Hz, m/s^2), label (BPM per 8 s window), activity (4 Hz), acc unit."""
    with open(pkl_path, 'rb') as f:
        d = _SafeUnpickler(f, encoding='latin1').load()
    wrist = d['signal']['wrist']
    bvp = np.asarray(wrist['BVP'], float).ravel()
    acc = np.asarray(wrist['ACC'], float)
    label = np.asarray(d['label'], float).ravel()
    activity = np.asarray(d['activity'], float).ravel()
    acc_unit = 'raw/64'
    if np.median(np.linalg.norm(acc, axis=1)) > 20:           # E4 raw unit is 1/64 g
        acc = acc / 64.0
    else:
        acc_unit = 'g'
    return bvp, acc * G, label, activity, acc_unit


def to_25hz(bvp, acc_ms2):
    p = resample_poly(bvp, 25, 64)
    a = resample_poly(acc_ms2, 25, 32, axis=0)
    n = min(len(p), len(a))
    return np.column_stack([p[:n], a[:n]])


def prepare(pkl_path):
    """25 Hz signal, labels, and the activity code at the centre (2i + 4 s) of each label window."""
    bvp, acc, label, act, unit = load(pkl_path)
    sig = to_25hz(bvp, acc)
    centre = np.clip(((2 * np.arange(len(label)) + 4) * 4).astype(int), 0, len(act) - 1)
    return dict(sig=sig, label=label, act=act[centre].astype(int), acc_unit=unit)
