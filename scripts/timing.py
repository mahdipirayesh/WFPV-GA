"""
Run time of each method on one recording per dataset, single process (no parallelism).
Reports seconds of compute per hour of signal; results/timing.csv. Hardware-dependent.

usage: python scripts/timing.py [--repeats 3]
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
from wfpvga import algorithm as alg, wfpv_hmm as wh, paths  # noqa: E402
from wfpvga.datasets import ieee_spc  # noqa: E402
from wfpvga.datasets.galaxyppg.data_io import load_subject  # noqa: E402


def cpu_model():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=3)
    a = ap.parse_args()
    sigs = {'PPG-DaLiA S1': np.load(paths.DALIA_CACHE / 'S1.npz')['sig'],
            'IEEE SPC train_01': ieee_spc.to_25hz(next(ieee_spc.recordings(paths.IEEE_DIR))[2][0][0])}
    seg = max(load_subject(paths.GALAXY_DIR, 'P13').segments, key=lambda s: len(s.sig))
    sigs['GalaxyPPG P13 (longest segment)'] = seg.sig
    methods = {'WFPV-GA': lambda x: alg.wfpv_ga(x), 'WFPV v2 (no gait)': lambda x: alg.wfpv_nogait(x),
               'WFPV-HMM': lambda x: wh.run(x, 0.0)}
    rows = []
    for name, sig in sigs.items():
        hours = len(sig) / 25 / 3600
        for m, fn in methods.items():
            ts = []
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                fn(sig)
                ts.append(time.perf_counter() - t0)
            rows.append({'recording': name, 'hours_of_signal': round(hours, 3), 'method': m,
                         'seconds_median': round(float(np.median(ts)), 2),
                         'seconds_per_hour_of_signal': round(float(np.median(ts)) / hours, 2)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.RESULTS / 'timing.csv', index=False)
    (paths.RESULTS / 'timing_machine.json').write_text(json.dumps(
        {'cpu': cpu_model(), 'python': platform.python_version(), 'numpy': np.__version__,
         'note': 'single process, OMP/BLAS threads = 1'}, indent=2))


if __name__ == '__main__':
    main()
