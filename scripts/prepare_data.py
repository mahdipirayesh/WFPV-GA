"""
Derived inputs for the benchmarks (run once after downloading the data).

  dalia      cache/dalia/S*.npz: 25 Hz [PPG, ACC m/s^2], labels, activity at each label-window centre
  galaxy     cache/galaxyppg/P*_reference_1hz.csv: ECG heart rate, Polar and watch HR, protocol labels
             on a 1 Hz grid (needs neurokit2), plus P*_reference_meta.json
  checksums  results/data_checksums.sha256 for every raw input file, compared with
             expected/data_checksums.sha256 when that file exists

usage: python scripts/prepare_data.py {dalia,galaxy,checksums,all} [--workers N]
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np                       # noqa: E402
from wfpvga import paths                 # noqa: E402
from wfpvga.datasets import dalia, ieee_spc  # noqa: E402


def _dalia_one(sid):
    f = paths.DALIA_CACHE / f'{sid}.npz'
    if not f.exists():
        np.savez(f, **dalia.prepare(paths.DALIA_DIR / sid / f'{sid}.pkl'))
    return sid


def prepare_dalia(workers):
    paths.DALIA_CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(workers, 6)) as ex:      # each pickle needs ~1.5 GB while loading
        print('DaLiA cache:', list(ex.map(_dalia_one, dalia.SUBJECTS)), flush=True)


def _galaxy_one(sid):
    from wfpvga.datasets.galaxyppg import reference
    df, meta = reference.build(paths.GALAXY_DIR, sid)
    if df is None:
        return sid, None
    df.to_csv(paths.GALAXY_CACHE / f'{sid}_reference_1hz.csv', index=False, float_format='%.3f')
    (paths.GALAXY_CACHE / f'{sid}_reference_meta.json').write_text(json.dumps(meta, indent=2, default=str))
    return sid, {'n_s': len(df), 'valid_in_protocol_s': int((df.in_protocol & df.ecg_hr_valid).sum()),
                 'polar_offset_s': meta['polar_offset_s']}


def prepare_galaxy(workers):
    paths.GALAXY_CACHE.mkdir(parents=True, exist_ok=True)
    sids = sorted(p.name for p in paths.GALAXY_DIR.iterdir() if p.is_dir() and p.name.startswith('P'))
    with ProcessPoolExecutor(workers) as ex:
        for sid, info in ex.map(_galaxy_one, sids):
            print(sid, info if info else 'no Galaxy Watch data - skipped', flush=True)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def raw_files():
    files = [paths.DALIA_DIR / s / f'{s}.pkl' for s in dalia.SUBJECTS]
    files += [paths.DALIA_DIR / s / f'{s}_E4.zip' for s in dalia.SUBJECTS]   # the E4's own HR (dalia_e4_native.py)
    files += [paths.IEEE_DIR / f for f in ieee_spc.FILES.values()]
    files += sorted(p for p in paths.GALAXY_DIR.rglob('*.csv'))
    return files


def checksums(workers):
    files = raw_files()
    with ProcessPoolExecutor(workers) as ex:
        digests = list(ex.map(_sha256, files))
    lines = [f'{d}  {f.relative_to(paths.DATA).as_posix()}' for d, f in zip(digests, files)]
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    out = paths.RESULTS / 'data_checksums.sha256'
    out.write_text('\n'.join(lines) + '\n')
    print(f'{len(lines)} files hashed -> {out}')
    ref = paths.REPO / 'expected' / 'data_checksums.sha256'
    if ref.exists():
        exp = dict(reversed(l.split('  ', 1)) for l in ref.read_text().splitlines() if l.strip())
        got = dict(reversed(l.split('  ', 1)) for l in lines)
        bad = sorted(k for k in exp if got.get(k) != exp[k])
        missing = sorted(k for k in exp if k not in got)
        print('checksums match expected/data_checksums.sha256' if not bad else
              f'{len(bad)} files differ from expected (first: {bad[:5]}); missing: {missing[:5]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['dalia', 'galaxy', 'checksums', 'all'])
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    if a.what in ('dalia', 'all'):
        prepare_dalia(a.workers)
    if a.what in ('galaxy', 'all'):
        prepare_galaxy(a.workers)
    if a.what in ('checksums', 'all'):
        checksums(a.workers)


if __name__ == '__main__':
    main()
