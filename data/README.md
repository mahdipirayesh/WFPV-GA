# Data

Raw datasets are not part of the repository. `scripts/download_data.sh` fetches them (about 3.4 GB) into this
folder, or into `$WFPVGA_DATA`, with this layout:

```
data/
  PPG_DaLiA/PPG_FieldStudy/S1/S1.pkl ... S15/S15.pkl
  IEEEPPG/IEEEPPG_TRAIN.ts, IEEEPPG_TEST.ts
  GalaxyPPG/Dataset/Meta.csv, P01/ ... P24/
```

`scripts/prepare_data.py checksums` hashes every input file and compares it with `expected/data_checksums.sha256`,
so you can confirm that you have the same data the published results were computed from.

| Dataset | Source | Licence |
|---|---|---|
| PPG-DaLiA (Reiss et al., Sensors 2019) | UCI id 495, doi:10.24432/C53890 | CC BY 4.0 |
| IEEE Signal Processing Cup 2015, as "IEEEPPG" in the Monash TSER archive | doi:10.5281/zenodo.3902710 | CC BY 4.0 |
| GalaxyPPG (Park et al., Sci. Data 2025) | doi:10.5281/zenodo.14635823 | CC BY 4.0 |
