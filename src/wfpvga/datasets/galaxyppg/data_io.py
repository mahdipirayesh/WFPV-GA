"""
GalaxyPPG loading + timestamp handling.

Clock conventions (all verified on the data, see README in Results/):
  * Galaxy Watch PPG/ACC/HR `timestamp`  : Unix ms (UTC), recording time.
  * Event.csv `timestamp`                : Unix ms (UTC), same clock as watch.
  * Polar H10 `phoneTimestamp`           : Unix ms shifted to UTC+9 (KST),
                                           i.e. exactly +9 h vs. the watch.
    -> we subtract 9 h, then remove a small residual phone-to-phone clock
       offset (typically 0-3 s) estimated by cross-correlating chest (Polar)
       and wrist (Watch) motion envelopes (see alignment.py).
  * Watch PPG & ACC rows share identical timestamps in every subject.
  * PPG rows with status != 0 (e.g. -999 = higher-priority sensor active) are
    treated as missing.
  * Recording gaps (> GAP_S) split the watch stream into independent
    contiguous segments; each segment is resampled onto an exact 25 Hz grid.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

POLAR_TZ_OFFSET_MS = 9 * 3600 * 1000
FS_WATCH = 25.0
GAP_S = 0.5


@dataclass
class Segment:
    t0: float              # absolute start time (s, Unix, watch clock)
    sig: np.ndarray        # (N,4) [PPG, AccX, AccY, AccZ] on exact 25 Hz grid

    @property
    def t(self):
        return self.t0 + np.arange(len(self.sig)) / FS_WATCH


@dataclass
class Subject:
    sid: str
    segments: list
    watch_acc_t: np.ndarray            # s, raw watch ACC timestamps (valid rows)
    watch_acc: np.ndarray              # (N,3) m/s^2
    ecg_t: np.ndarray                  # s, watch clock after 9 h removal (lag not yet applied)
    ecg: np.ndarray                    # uV
    polar_acc_t: np.ndarray
    polar_acc: np.ndarray              # (N,3) mg
    polar_hr: pd.DataFrame             # columns t, hr (Polar device HR)
    watch_hr: pd.DataFrame | None      # columns t, hr (Samsung embedded, hrStatus==1)
    events: pd.DataFrame | None        # columns session, start, end (s)
    meta: dict = field(default_factory=dict)


def list_subjects(dataset_dir):
    d = Path(dataset_dir)
    return sorted(p.name for p in d.iterdir()
                  if p.is_dir() and p.name.startswith('P'))


def _segments_from_watch(ts_ms, sig):
    """Split at gaps, resample each contiguous run to an exact 25 Hz grid."""
    t = ts_ms / 1000.0
    breaks = np.where(np.diff(t) > GAP_S)[0] + 1
    segs = []
    for idx in np.split(np.arange(len(t)), breaks):
        if len(idx) < 2:
            continue
        ts = t[idx]
        grid = np.arange(ts[0], ts[-1], 1 / FS_WATCH)
        res = np.column_stack([np.interp(grid, ts, sig[idx, k]) for k in range(sig.shape[1])])
        segs.append(Segment(t0=float(grid[0]), sig=res))
    return segs


def load_events(path):
    if not Path(path).exists():
        return None
    ev = pd.read_csv(path)
    rows = []
    for sess, g in ev.groupby('session', sort=False):
        enter = g.loc[g.status == 'ENTER', 'timestamp']
        exit_ = g.loc[g.status == 'EXIT', 'timestamp']
        if len(enter) and len(exit_):
            rows.append((sess, enter.iloc[0] / 1e3, exit_.iloc[-1] / 1e3))
    return pd.DataFrame(rows, columns=['session', 'start', 'end']).sort_values('start').reset_index(drop=True)


def load_subject(dataset_dir, sid):
    d = Path(dataset_dir) / sid
    gw = d / 'GalaxyWatch'
    if not (gw / 'PPG.csv').exists():
        return None
    meta = {}

    # ---- Galaxy Watch PPG + ACC (identical timestamps -> merge on timestamp)
    ppg = pd.read_csv(gw / 'PPG.csv')
    acc = pd.read_csv(gw / 'ACC.csv')
    m = ppg.merge(acc[['timestamp', 'x', 'y', 'z']], on='timestamp', how='inner')
    m = m.drop_duplicates('timestamp').sort_values('timestamp')
    meta['ppg_rows'] = len(ppg)
    meta['ppg_status_invalid'] = int((m.status != 0).sum())
    m = m[m.status == 0]
    sig = m[['ppg', 'x', 'y', 'z']].to_numpy(float)
    segs = _segments_from_watch(m.timestamp.to_numpy(float), sig)
    meta['n_segments'] = len(segs)
    meta['segment_durations_s'] = [round(len(s.sig) / FS_WATCH, 1) for s in segs]

    # ---- Polar H10 ECG / ACC / HR  (phone clock is UTC+9)
    ecg = pd.read_csv(d / 'PolarH10' / 'ECG.csv')
    ecg_t = (ecg.phoneTimestamp.to_numpy(float) - POLAR_TZ_OFFSET_MS) / 1e3
    # phoneTimestamp is derived from sensorTimestamp here (diff < 2 ms over
    # the whole recording), so it is a regular, monotonic clock.
    pacc = pd.read_csv(d / 'PolarH10' / 'ACC.csv')
    pacc_t = (pacc.phoneTimestamp.to_numpy(float) - POLAR_TZ_OFFSET_MS) / 1e3
    phr = pd.read_csv(d / 'PolarH10' / 'HR.csv')
    polar_hr = pd.DataFrame({'t': (phr.phoneTimestamp.to_numpy(float) - POLAR_TZ_OFFSET_MS) / 1e3,
                             'hr': phr.hr.to_numpy(float)})

    # ---- Samsung embedded HR (baseline); missing for P07/P08 per README
    whr = None
    if (gw / 'HR.csv').exists():
        h = pd.read_csv(gw / 'HR.csv')
        h = h[(h.hrStatus == 1) & (h.hr > 0)]
        if len(h) > 10:
            whr = pd.DataFrame({'t': h.timestamp.to_numpy(float) / 1e3, 'hr': h.hr.to_numpy(float)})

    return Subject(
        sid=sid, segments=segs,
        watch_acc_t=m.timestamp.to_numpy(float) / 1e3, watch_acc=m[['x', 'y', 'z']].to_numpy(float),
        ecg_t=ecg_t, ecg=ecg.ecg.to_numpy(float),
        polar_acc_t=pacc_t, polar_acc=pacc[['X', 'Y', 'Z']].to_numpy(float),
        polar_hr=polar_hr, watch_hr=whr,
        events=load_events(d / 'Event.csv'), meta=meta)
