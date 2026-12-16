#!/usr/bin/env bash
# Creates .venv with the exact package versions used for the published results (Python 3.14.5).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -c "import wfpvga, numpy, scipy, pandas, neurokit2; print('ok: wfpvga', wfpvga.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__, '| neurokit2', neurokit2.__version__)"
