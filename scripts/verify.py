"""
Checks a fresh run against the published numbers.

  1. results/extended/headline_numbers.json vs expected/headline_numbers.json (every number, |diff| <= --tol)
  2. results/tables/replication_check.csv: numbers reported before this repository (2 decimals; 1 where only 1 was)
  3. results/tables/reported_galaxyppg_check.csv: the GalaxyPPG tables of the WFPV-GA technical report (1 decimal)
  4. identity checks in results/run_meta_{dalia,ieee}.json: the package equals the original research code
  5. results/paper/paper_numbers.json vs expected/paper_numbers.json: every number in the arXiv paper's
     figures and tables (|diff| <= --tol)

usage: python scripts/verify.py [--tol 0.005]      exit status 1 if anything differs
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd       # noqa: E402
from wfpvga import paths  # noqa: E402

# the one published value that cannot match: an SD of 3.25 that the source rounded to 3.3 (one decimal)
KNOWN = {('PPG-DaLiA', 'WFPV v2 (gait module disabled)', 'gate')}
# GalaxyPPG design set, treadmill: the report gives 4.5 +- 4.0; this run gives 4.49 +- 4.07. Only P02 differs
# (MAE 12.69 vs 12.54, 285 vs 284 reported seconds): the report's run kept a few seconds of P02's PPG as
# missing that the released loader keeps. The report's own per-subject file gives 4.47 +- 4.04, so 4.0 was
# rounded from 4.04 and the SD moves by 0.03 through that one subject. See docs/PROVENANCE.md.
KNOWN_REPORT = {('treadmill, design P02-P12', 'WFPV-GA (main setting)', 'rejection gate')}


def leaves(x, prefix=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f'{prefix}/{k}')
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield prefix, float(x)


def compare(step, name, got_file, tol):
    """Every number of expected/<name> against the fresh run; True if all agree within tol."""
    ref = paths.REPO / 'expected' / name
    if not ref.exists():
        print(f'{step}. {ref} not found: not compared')
        return True
    got = dict(leaves(json.loads(got_file.read_text())))
    exp = dict(leaves(json.loads(ref.read_text())))
    diff = [(k, exp[k], got.get(k)) for k in exp
            if got.get(k) is None or not (abs(got[k] - exp[k]) <= tol or (got[k] != got[k] and exp[k] != exp[k]))]
    print(f'{step}. {got_file.relative_to(paths.REPO)}: {len(exp) - len(diff)}/{len(exp)} within {tol}')
    for k, e, g in diff[:20]:
        print(f'   {k}: expected {e}, got {g}')
    return not diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tol', type=float, default=0.005)
    a = ap.parse_args()
    ok = compare(1, 'headline_numbers.json', paths.EXTENDED / 'headline_numbers.json', a.tol)

    rep = pd.read_csv(paths.TABLES / 'replication_check.csv')
    bad = rep[~rep['match'] & ~rep.apply(lambda r: (r.cohort, r.method, r.kind) in KNOWN, axis=1)]
    print(f'2. previously reported numbers reproduced: {int(rep["match"].sum())}/{len(rep)} '
          f'(known one-decimal rounding case: {len(rep) - int(rep["match"].sum()) - len(bad)})')
    if len(bad):
        print(bad.to_string(index=False))
    ok &= bad.empty

    qe = pd.read_csv(paths.TABLES / 'reported_galaxyppg_check.csv')
    known = qe.apply(lambda r: (r.group, r.method, r.policy) in KNOWN_REPORT, axis=1)
    bad = qe[~qe['match_1dp'] & ~known]
    print(f'3. technical report GalaxyPPG tables reproduced: {int(qe["match_1dp"].sum())}/{len(qe)} '
          f'(known P02 case: {int((~qe["match_1dp"] & known).sum())})')
    if len(bad):
        print(bad.to_string(index=False))
    ok &= bad.empty

    for ds, key in (('dalia', 'identity_check_S5'), ('ieee', 'identity_check_train_01')):
        chk = json.loads((paths.RESULTS / f'run_meta_{ds}.json').read_text()).get(key, {})
        good = bool(chk) and all(chk.values())
        print(f'4. {key}: {"all identical" if good else chk}')
        ok &= good

    ok &= compare(5, 'paper_numbers.json', paths.PAPER / 'paper_numbers.json', a.tol)

    print('\nVERIFIED: the run reproduces the published results.' if ok else '\nDIFFERENCES FOUND (see above).')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
