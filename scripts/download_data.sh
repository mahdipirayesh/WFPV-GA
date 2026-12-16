#!/usr/bin/env bash
# Downloads the three public datasets (about 3.4 GB in total) into data/ (or $WFPVGA_DATA)
# and checks the published MD5 sums. All three are CC BY 4.0.
#   PPG-DaLiA       UCI Machine Learning Repository id 495, doi:10.24432/C53890
#   IEEE SPC 2015   Monash TSER archive "IEEEPPG", doi:10.5281/zenodo.3902710
#   GalaxyPPG       Park et al., Sci. Data 2025, doi:10.5281/zenodo.14635823
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${WFPVGA_DATA:-data}
mkdir -p "$DATA/PPG_DaLiA" "$DATA/IEEEPPG" "$DATA/GalaxyPPG"

get() {  # url, output file
  [ -s "$2" ] || curl -L --fail --retry 3 -o "$2" "$1"
}
check_md5() {  # file, expected md5
  local got
  got=$(md5sum "$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] || { echo "MD5 mismatch for $1: $got (expected $2)" >&2; exit 1; }
}

# PPG-DaLiA: the UCI zip wraps data.zip, which holds PPG_FieldStudy/S1..S15/S*.pkl
get "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip" "$DATA/PPG_DaLiA/ppg_dalia.zip"
unzip -q -o "$DATA/PPG_DaLiA/ppg_dalia.zip" -d "$DATA/PPG_DaLiA"
unzip -q -o "$DATA/PPG_DaLiA/data.zip" -d "$DATA/PPG_DaLiA"

# IEEE SPC 2015 (TSER "IEEEPPG"): two .ts files
get "https://zenodo.org/api/records/3902710/files/IEEEPPG_TRAIN.ts/content" "$DATA/IEEEPPG/IEEEPPG_TRAIN.ts"
get "https://zenodo.org/api/records/3902710/files/IEEEPPG_TEST.ts/content" "$DATA/IEEEPPG/IEEEPPG_TEST.ts"
check_md5 "$DATA/IEEEPPG/IEEEPPG_TRAIN.ts" 9e6a90b3ee7d58278ba4d99e542b755a
check_md5 "$DATA/IEEEPPG/IEEEPPG_TEST.ts" 723ba838cf50f0f07085fdc05130f094

# GalaxyPPG: the zip holds Dataset/Meta.csv and Dataset/P01..P24
get "https://zenodo.org/api/records/14635823/files/GalaxyPPG.zip/content" "$DATA/GalaxyPPG/GalaxyPPG.zip"
check_md5 "$DATA/GalaxyPPG/GalaxyPPG.zip" d9a48bfcd07928fb22b96dc40cf2e7d4
unzip -q -o "$DATA/GalaxyPPG/GalaxyPPG.zip" -d "$DATA/GalaxyPPG"

ls "$DATA/PPG_DaLiA/PPG_FieldStudy" "$DATA/IEEEPPG" "$DATA/GalaxyPPG/Dataset" | head -50
echo "Done. Next: python scripts/prepare_data.py all  (it also checks every file against expected/data_checksums.sha256)"
