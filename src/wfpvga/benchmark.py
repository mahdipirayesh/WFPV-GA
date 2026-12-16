"""Definitions shared by the benchmark scripts: methods, cohorts and the per-window result files."""
import pandas as pd

from . import paths

THR_HMM = 0.895          # WFPV-HMM's rejection threshold, frozen on 7 PPG-DaLiA design subjects
TAU = 0.5                # confidence threshold of the recommended rule, fixed before any result was seen

METHOD_NAMES = {
    'ga_main': 'WFPV-GA (main setting)',
    'ga_tuned': 'WFPV-GA (DaLiA CV setting)',
    'nogait': 'WFPV v2 (gait module disabled)',
    'hmm': 'WFPV-HMM',
    'watch_native': 'Galaxy Watch native HR',
}
# Headline WFPV-GA setting per cohort. DaLiA: the setting chosen by subject-wise CV for each fold
# (the previously reported number); everywhere else the main setting designed on GalaxyPPG P02-P12.
HEADLINE = {'PPG-DaLiA': 'ga_tuned', 'IEEE SPC train': 'ga_main', 'IEEE SPC test': 'ga_main',
            'GalaxyPPG': 'ga_main'}
COHORTS = list(HEADLINE)


def _bool(s):
    return s.astype(str).str.lower().eq('true')


def load_windows(results=None):
    """{cohort: per-window frame} from results/windows_{dalia,ieee,galaxy}.csv(.gz)."""
    root = paths.RESULTS if results is None else results

    def read(name):
        for suffix in ('.csv', '.csv.gz'):
            f = root / f'windows_{name}{suffix}'
            if f.exists():
                d = pd.read_csv(f, low_memory=False)
                d['gait'] = _bool(d['gait'])
                if 'treadmill' in d:
                    d['treadmill'] = _bool(d['treadmill'])
                return d
        raise FileNotFoundError(root / f'windows_{name}.csv')

    dal, ieee, gal = read('dalia'), read('ieee'), read('galaxy')
    return {'PPG-DaLiA': dal, 'IEEE SPC train': ieee[ieee.split == 'train'],
            'IEEE SPC test': ieee[ieee.split == 'test'], 'GalaxyPPG': gal}
