"""Where data, intermediate files and results live. Override with environment variables.

  WFPVGA_DATA     raw datasets (default <repo>/data), laid out as
                    PPG_DaLiA/PPG_FieldStudy/S1/S1.pkl ... S15
                    IEEEPPG/IEEEPPG_TRAIN.ts, IEEEPPG/IEEEPPG_TEST.ts
                    GalaxyPPG/Dataset/P01 ... P24
  WFPVGA_CACHE    derived inputs: 25 Hz DaLiA signals, GalaxyPPG 1 Hz ECG reference (default <repo>/cache)
  WFPVGA_RESULTS  outputs (default <repo>/results)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('WFPVGA_DATA', REPO / 'data'))
CACHE = Path(os.environ.get('WFPVGA_CACHE', REPO / 'cache'))
RESULTS = Path(os.environ.get('WFPVGA_RESULTS', REPO / 'results'))

DALIA_DIR = DATA / 'PPG_DaLiA' / 'PPG_FieldStudy'
IEEE_DIR = DATA / 'IEEEPPG'
GALAXY_DIR = DATA / 'GalaxyPPG' / 'Dataset'

DALIA_CACHE = CACHE / 'dalia'
GALAXY_CACHE = CACHE / 'galaxyppg'

TABLES = RESULTS / 'tables'
FIGURES = RESULTS / 'figures'
TUNING = RESULTS / 'tuning_dalia'
PAPER = RESULTS / 'paper'          # the arXiv paper's figures and tables (scripts/paper_results.py)
EXTENDED = RESULTS / 'extended'    # the extended tables and figures (scripts/extended_results.py)
