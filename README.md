<h1 align="center">WFPV-GA</h1>

<p align="center">
  <b>Gait-Aware Signal Processing Approach to Wrist PPG Heart Rate Estimation with Per-Second Confidence</b>
</p>

<p align="center">
  Mahdi Pirayesh Shirazi Nejad, MohammadNavid Tarighat, Ning Miao, Zequan Liang, Edwin Kay, Houman Homayoun<br>
  <sub>University of California, Davis</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.26273"><img src="https://img.shields.io/badge/arXiv-2612.26273-b31b1b.svg" alt="arXiv 2612.26273"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2a78d6.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab.svg" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/dependencies-numpy%20%7C%20scipy-6b7280.svg" alt="numpy and scipy only">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.26273"><b>Paper</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#reproduce-every-number"><b>Reproduce</b></a> ·
  <a href="#citation"><b>Citation</b></a>
</p>

<p align="center">
  <img src="results/paper/figures/fig2_p24_treadmill.png" width="100%" alt="Treadmill block of participant P24: ECG, WFPV-GA and the Galaxy Watch's own heart rate">
</p>
<p align="center"><sub><b>Treadmill walking, jogging and running of a held-out participant (paper Fig. 2).</b> The Galaxy Watch
stops reporting soon after jogging begins. WFPV-GA follows the ECG from about 100 to 175 BPM and reports 93% to 100%
of the seconds at every speed. The bars below show the seconds in which each source gave a value.</sub></p>

WFPV-GA estimates heart rate once per second from a wrist PPG and a 3-axis accelerometer. **It needs no training
data.** It extends the Wiener filter and phase vocoder method (WFPV) with three parts:

- a **gait module** that cancels the PPG components locked to the arm swing and the foot strikes;
- a **hidden Markov model** that tracks the heart rate through what is left;
- a **per-second confidence** taken from the model's posterior.

WFPV-GA reports a value only when it passes the WFPV rejection gate **and** its confidence is at least 0.5. Otherwise
it reports nothing for that second. Here and in the paper, "WFPV-GA" always means this final model.

## Highlights

One parameter setting was designed on 11 GalaxyPPG participants and then tested against ECG on data it had never
seen.

| Test cohort | Device | MAE (BPM), mean ± SD | Windows reported |
|---|---|:---:|:---:|
| GalaxyPPG, 12 held-out participants | Samsung Galaxy Watch 5 | **2.19 ± 1.10** | 81% |
| IEEE SPC 2015 training, 12 recordings | wrist band, treadmill | **2.05 ± 1.05** | 94% |
| IEEE SPC 2015 test, 10 recordings | wrist band, arm exercise | **2.47 ± 0.70** | 63% |
| PPG-DaLiA, 15 participants | Empatica E4, daily life | **5.06 ± 2.35** | 67% |

- **More accurate than the Galaxy Watch's own heart rate.** On the seconds where both reported, the error was
  1.68 vs. 3.22 BPM, and WFPV-GA was more accurate for all 12 test participants. On the treadmill, 66% of its
  seconds were within 10 BPM of the ECG, against 26% for the watch.
- **More accurate than the Empatica E4's own heart rate.** On the same windows the error was 5.06 vs. 9.14 BPM,
  better for 14 of 15 participants. Of the values WFPV-GA reported, 88% were within 10 BPM of the ECG, against
  69% for the E4.
- **It says when not to trust it.** The confidence separates errors above 10 BPM with an AUROC of 0.79 to 0.85.
  Raising the threshold gives fewer but more accurate values.
- **It is cheap.** It needs about 1 s of one CPU core per hour of signal and no GPU, and every parameter has a
  physical meaning.

## How it works

<p align="center">
  <img src="results/paper/figures/fig1_overview.png" width="100%" alt="Block diagram of WFPV-GA">
</p>
<p align="center"><sub><b>Structure of WFPV-GA (paper Fig. 1).</b> Grey: the WFPV path. Blue: the gait module.
Orange: the confidence and the reporting rule.</sub></p>

1. **WFPV path (grey).** It builds 8 s spectra and applies Wiener gains with the accelerometer as the noise
   estimate. It then searches for the peak around the last estimate and refines it with a phase vocoder. A
   rejection gate withholds sudden jumps. Outside gait, this path sets the output.
2. **Gait module (blue).** It detects rhythmic walking or running and the gait phase from the accelerometer. An
   LMS canceller then removes the PPG components at ½, 1, 3⁄2 and 2 times the step rate. Each has its own notch
   width, so the heartbeat survives even when it sits a few BPM from the cadence.
3. **HMM with an exercise prior.** During gait, the prior lets heart rate rise faster than it falls. This keeps the
   track from sliding into gait lines or clutter. During gait the HMM's estimate replaces the WFPV estimate.
4. **Confidence and reporting rule (orange).** The confidence is the posterior mass within ±5 BPM of the value
   being reported. The gate catches fast jumps, and the confidence catches slow, smooth locks on a wrong line that
   the gate cannot see.

The full method, with every parameter, is in [`docs/METHOD.md`](docs/METHOD.md).

## Results

All numbers below are rebuilt by [`scripts/paper_results.py`](scripts/paper_results.py) from the committed
per-window outputs. The tables are in [`results/paper/tables/`](results/paper/tables/).

### Against the Galaxy Watch on the treadmill

<p align="center">
  <img src="results/paper/figures/fig3_treadmill_speed.png" width="100%" alt="WFPV-GA against the Galaxy Watch by treadmill speed">
</p>
<p align="center"><sub><b>Treadmill walking (4 to 6 km/h), jogging (6 to 8 km/h) and running (8 to 10 km/h), seconds
pooled over the 12 GalaxyPPG test participants (paper Fig. 3).</b> (a) MAE on the seconds each reported. (b) Share
of seconds reported. (c) Useful output: the share of all seconds that received a value within 10 BPM of the ECG.
The watch reported only 22 of 1,213 running seconds.</sub></p>

<details>
<summary><b>Table II: by activity over the whole protocol (12 GalaxyPPG test participants)</b></summary>

| Activity | Time | WFPV-GA MAE (reported) | Watch MAE (reported) | Both report: WFPV-GA vs. watch | WFPV-GA better |
|---|:---:|:---:|:---:|:---:|:---:|
| Rest | 47% | **1.20 ± 0.68** (87%) | 3.07 ± 1.05 (96%) | **1.14** vs. 2.70 | 12 of 12 |
| Stress and cognitive tasks | 17% | **1.45 ± 0.97** (85%) | 3.10 ± 1.14 (92%) | **1.32** vs. 2.78 | 12 of 12 |
| Typing | 10% | **1.73 ± 1.10** (75%) | 3.68 ± 2.18 (88%) | **1.39** vs. 2.87 | 11 of 12 |
| Standing | 5% | **1.10 ± 0.70** (78%) | 3.70 ± 2.56 (87%) | **0.95** vs. 3.37 | 12 of 12 |
| Between sessions | 13% | **4.91 ± 3.95** (65%) | 6.27 ± 3.21 (86%) | **3.88** vs. 5.34 | 10 of 12 |
| Treadmill | 9% | **9.21 ± 8.06** (81%) | 12.57 ± 14.21 (37%) | **8.75** vs. 12.37 | 7 of 12 |
| **Whole protocol** | 100% | **2.19 ± 1.10** (81%) | 3.79 ± 1.36 (87%) | **1.68** vs. 3.22 | **12 of 12** |

MAE in BPM, mean ± SD over participants. "Both report" compares the two on exactly the seconds where both gave a
value. The full table, with useful output and p values, is
[`table2_galaxy_watch.md`](results/paper/tables/table2_galaxy_watch.md).

</details>

### Against the Empatica E4 in daily life (PPG-DaLiA, Table III)

| Method | Windows reported | MAE (BPM) | Correct | Useful |
|---|:---:|:---:|:---:|:---:|
| **WFPV-GA** | 67% | **5.06 ± 2.35** | **88%** | 60% |
| Empatica E4 own HR | 100% | 9.65 ± 3.23 | 69% | 69% |
| Empatica E4 own HR, on the windows WFPV-GA reports | 67% | 9.14 ± 3.34 | 72% | 49% |
| Empatica E4 own HR, shifted 41 s,* on the windows WFPV-GA reports | 67% | 7.47 ± 3.16 | 81% | 55% |

Correct: the share of reported values within 10 BPM of the ECG. Useful: the share of all windows that received
such a value. \*The E4's output lags the ECG. The shift that minimises its error was chosen using the reference,
so it is an optimistic bound for the E4. On the same windows, WFPV-GA was more accurate for 14 of 15 participants
(p = 1.8e-4), and for 13 of 15 against the shifted E4.

### What the confidence catches

<p align="center">
  <img src="results/paper/figures/fig4_harmonic_lock.png" width="100%" alt="A harmonic lock that the gate passes and the confidence withholds">
</p>
<p align="center"><sub><b>Ten minutes of sitting, PPG-DaLiA S12 (paper Fig. 4).</b> The estimate locks onto twice the
heart rate and changes slowly, so the gate passes it (orange). The HMM tracking in parallel puts almost no
probability there, so the confidence stays near zero and WFPV-GA withholds it. Blue: the values reported.</sub></p>

<table>
<tr>
<td width="46%"><img src="results/paper/figures/fig5_threshold.png" width="100%" alt="Error against windows reported as the threshold rises"></td>
<td>

<b>The threshold is an operating point (paper Fig. 5).</b> As the confidence threshold rises from 0 to 0.9 (the
gate is always applied), the error falls on every cohort, while fewer windows are reported.

| Threshold | GalaxyPPG test | PPG-DaLiA |
|:---:|:---:|:---:|
| 0 (gate only) | 2.68 (86%) | 5.80 (72%) |
| **0.5 (final)** | **2.19 (81%)** | **5.06 (67%)** |
| 0.9 | 1.56 (69%) | 4.26 (53%) |

The threshold of 0.5 was fixed before any evaluation result was computed.

</td>
</tr>
</table>

<details>
<summary><b>Table I: the final model and its variants</b></summary>

MAE in BPM, mean ± SD over participants, with the share of windows reported in parentheses.

| Variant | Gait module | Rejection | GalaxyPPG test (12) | PPG-DaLiA (15) | IEEE SPC training (12) | IEEE SPC test (10) |
|---|---|---|:---:|:---:|:---:|:---:|
| WFPV | no | none | 7.64 ± 3.88 (100%) | 11.32 ± 4.42 (100%) | 1.59 ± 1.27 (100%) | 8.16 ± 8.93 (100%) |
| WFPV | no | gate | 5.84 ± 3.18 (87%) | 7.97 ± 3.25 (69%) | 1.49 ± 1.15 (99%) | 6.98 ± 8.49 (84%) |
| WFPV-HMM | single HMM | none | 7.19 ± 4.74 (100%) | 7.75 ± 2.86 (100%) | 2.21 ± 0.75 (100%) | 6.28 ± 4.53 (100%) |
| WFPV-HMM | single HMM | confidence ≥ 0.895 | 5.20 ± 3.91 (79%) | 6.02 ± 2.72 (71%) | 1.93 ± 0.49 (93%) | 3.78 ± 2.69 (76%) |
| WFPV-GA | yes | none | 4.88 ± 2.79 (100%) | 8.91 ± 3.65 (100%) | 3.20 ± 2.40 (100%) | 9.06 ± 5.81 (100%) |
| WFPV-GA | yes | gate | 2.68 ± 1.45 (86%) | 5.81 ± 2.37 (72%) | 2.11 ± 1.08 (97%) | 3.06 ± 1.53 (69%) |
| **WFPV-GA, final model** | **yes** | **gate and confidence ≥ 0.5** | **2.19 ± 1.10 (81%)** | **5.06 ± 2.35 (67%)** | **2.05 ± 1.05 (94%)** | **2.47 ± 0.70 (63%)** |

On PPG-DaLiA, WFPV-GA uses the setting chosen by threefold cross validation across participants. With the main
setting and no tuning on PPG-DaLiA at all, the final model gives 5.02 ± 2.23 BPM at 63%. WFPV-HMM is an alternative
design of ours, designed on seven PPG-DaLiA participants.

</details>

<details>
<summary><b>Table IV: against published methods</b></summary>

MAE in BPM as published, with the share of windows reported. Every published method reports every window, except
KID-PPG.

| Method | Type | Parameters | PPG-DaLiA | IEEE SPC training | IEEE SPC test |
|---|:---:|---|:---:|:---:|:---:|
| **WFPV-GA (ours)** | SP | one setting | **5.06 ± 2.35** (67%) | **2.05 ± 1.05** (94%) | **2.47 ± 0.70** (63%) |
| WFPV, published | SP | tuned on SPC | 10.7 ± 3.8 | 1.02 | 2.95 |
| SpaMaPlus | SP | cross validated | 11.06 ± 4.8 | 4.25 ± 5.9 | 12.31 ± 15.5 |
| CurToSS | SP | tuned on data | 5.04 ± 2.81 | 2.2 | 4.5 |
| TAPIR | SP | tuned on data | 4.57 ± 1.44 | 2.5 ± 1.2 | 5.9 ± 3.5 |
| Crepaldi et al. | SP | one setting | 6.2 ± 2.0 | 6.5 ± 3.6 | 10.8 ± 9.6 |
| Deep PPG | DL | LOSO | 7.65 ± 4.2 | 4.0 ± 5.4 | 16.51 ± 16.1 |
| MH Conv-LSTM | DL | LOSO | 6.28 ± 3.5 | | |
| Q-PPG | DL | 4 folds | 4.36 | | |
| PULSE | DL | 4 folds | 4.03 | | |
| BeliefPPG | DL | LOSO | 3.57 ± 1.4 | 1.75 ± 0.8 | 3.78 ± 2.2 |
| EnhancePPG | DL | 4 folds | 3.54 | | |
| KID-PPG | DL | LOSO | 2.85 ± 1.07 (84%) | | |

SP: signal processing. DL: deep learning. LOSO: each participant left out in turn. The values and their sources
are in [`paper_inputs/literature.csv`](paper_inputs/literature.csv).

</details>

**Limits.**

- On the clean SPC training recordings, WFPV with the gate alone is more accurate (1.49 vs. 2.05 BPM).
- On PPG-DaLiA, recent deep learning models are more accurate. Without rejection, WFPV-GA gives 8.91 BPM there.
- The low errors on the SPC test set come partly from withholding 37% of the windows.
- The confidence ranks errors well everywhere. It is over-confident on PPG-DaLiA and the SPC test set
  (ECE 0.15 and 0.11), so recalibrate it before reading it as a probability on a new device.

## Quick start

```bash
git clone https://github.com/mahdipirayesh/WFPV-GA.git && cd WFPV-GA
pip install -e .          # the algorithm needs numpy and scipy only
```

```python
import numpy as np
from wfpvga import wfpv_ga, select, DALIA_CV

# sig: (N, 4) array [PPG, AccX, AccY, AccZ] at 25 Hz, contiguous, acceleration in m/s^2
out = wfpv_ga(sig)        # main setting; wfpv_ga(sig, **DALIA_CV) for the PPG-DaLiA setting
out['t']                  # window start (s); window j covers [j, j + 8] s
out['hr_raw']             # estimate for every window (BPM)
out['conf']               # confidence: P(true HR within 5 BPM of the estimate), from the HMM posterior
hr = select(out)          # the final model: gate AND conf >= 0.5; NaN = withheld
```

Resample other sampling rates to 25 Hz first. [`src/wfpvga/datasets/`](src/wfpvga/datasets/) shows how this is
done for each dataset. To trade coverage for accuracy, use `select(out, tau=0.9)`.

## Reproduce every number

The pipeline is deterministic. `verify.py` compares a fresh run with every number in the paper and in the extended
analysis.

```bash
bash scripts/setup_env.sh && source .venv/bin/activate   # exact package versions (requirements.txt)
bash scripts/download_data.sh                            # about 3.4 GB, checks the published MD5s
bash scripts/run_all.sh                                  # about 25 min on 8 cores
python scripts/verify.py                                 # prints VERIFIED or lists every difference
```

On a Slurm cluster, run `sbatch slurm/run_all.sbatch` after setting the account and partition.

**Without the raw data.** The per-window outputs of every method are committed (`results/windows_*.csv.gz`). The
paper's tables and figures can be rebuilt from them in about a minute:

```bash
python scripts/analyze.py && python scripts/group_tables.py \
  && python scripts/extended_results.py && python scripts/paper_results.py && python scripts/verify.py
```

| In the paper | File | Made by |
|---|---|---|
| Fig. 1, block diagram | [`fig1_overview.png`](results/paper/figures/fig1_overview.png) | [`fig1_overview.tex`](results/paper/figures/fig1_overview.tex) (LaTeX) |
| Fig. 2, P24 on the treadmill | [`fig2_p24_treadmill`](results/paper/figures/fig2_p24_treadmill.png) | `scripts/paper_results.py` |
| Fig. 3, treadmill by speed | [`fig3_treadmill_speed`](results/paper/figures/fig3_treadmill_speed.png) | `scripts/paper_results.py` |
| Fig. 4, a harmonic lock | [`fig4_harmonic_lock`](results/paper/figures/fig4_harmonic_lock.png) | `scripts/extended_results.py` |
| Fig. 5, threshold sweep | [`fig5_threshold`](results/paper/figures/fig5_threshold.png) | `scripts/paper_results.py` |
| Tables I to IV | [`results/paper/tables/`](results/paper/tables/) | `scripts/paper_results.py` |
| Every number above | [`paper_numbers.json`](results/paper/paper_numbers.json) | checked against [`expected/`](expected/) by `verify.py` |

Details, run times and what `verify.py` checks are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository layout

```
src/wfpvga/              the package
  algorithm.py             entry point wfpv_ga(), settings, confidence, reporting rule select()
  wfpv.py                  WFPV path and rejection gate ("WFPV v2" in the code = "WFPV" in the paper)
  gait.py tracker.py       gait detection and cancellation; HMM tracker with the exercise prior
  wfpv_hmm.py              WFPV-HMM, the alternative design in Table I
  original.py              the original research entry point, kept for the identity checks
  evaluation.py            metrics, risk-coverage, calibration, paired tests, bootstrap
  datasets/                loaders for PPG-DaLiA, IEEE SPC 2015 and GalaxyPPG (including the ECG reference)
scripts/                 download -> prepare -> tune -> run -> analyse -> paper -> verify
results/
  paper/                   the arXiv paper: Fig. 1-5, Tables I-IV, paper_numbers.json
  extended/                the full analysis: tables T1-T12 and S1, figures F1-F5, headline_numbers.json
  windows_*.csv.gz         every method's output for every second of every recording
  tables/ figures/         intermediate tables and diagnostic figures
  tuning_dalia/            the PPG-DaLiA cross validation
expected/                reference numbers that verify.py compares against
paper_inputs/            published results of other methods (Table IV)
tests/                   unit tests, including identity with the original code on a synthetic signal
docs/                    method, datasets, evaluation protocol, reproduction, provenance
slurm/                   example batch script
```

## Datasets

The datasets are not redistributed. `scripts/download_data.sh` fetches them from the original sources. All three
are released under CC BY 4.0. Please cite the original papers when you use them.

| Dataset | Source | Used as |
|---|---|---|
| GalaxyPPG (Park, Zheng and Lee, 2025) | [Zenodo 14635823](https://doi.org/10.5281/zenodo.14635823) | 23 participants: P02-P12 for design, P13-P24 held out |
| IEEE Signal Processing Cup 2015 (Zhang et al., 2015), as "IEEEPPG" in the Monash TSER archive | [Zenodo 3902710](https://doi.org/10.5281/zenodo.3902710) | 12 training and 10 test recordings, never used for design |
| PPG-DaLiA (Reiss et al., 2019) | [UCI ML Repository 495](https://doi.org/10.24432/C53890) | 15 participants, daily life activities |

Preprocessing, references and labels are described in [`docs/DATASETS.md`](docs/DATASETS.md).

## Documentation

- [`docs/METHOD.md`](docs/METHOD.md): the algorithm, every parameter, and the comparison methods.
- [`docs/DATASETS.md`](docs/DATASETS.md): data, references, resampling and activity labels.
- [`docs/EVALUATION.md`](docs/EVALUATION.md): metrics, reporting policies, statistics, and what was tuned on what.
- [`docs/REPRODUCE.md`](docs/REPRODUCE.md): environment, data, run, verification.
- [`docs/PROVENANCE.md`](docs/PROVENANCE.md): how the code relates to the research code, and known differences
  from earlier reported numbers.

## Citation

If you use this code or these results, please cite:

```bibtex
@article{pirayesh2026wfpvga,
  title   = {Gait-Aware Signal Processing Approach to Wrist {PPG} Heart Rate Estimation with Per-Second Confidence},
  author  = {Pirayesh Shirazi Nejad, Mahdi and Tarighat, MohammadNavid and Miao, Ning and Liang, Zequan and
             Kay, Edwin and Homayoun, Houman},
  journal = {arXiv preprint arXiv:2612.26273},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.26273}
}
```

[`CITATION.cff`](CITATION.cff) has the same information in machine-readable form. GitHub's "Cite this repository"
button uses it.

## License

The code is released under the [MIT License](LICENSE). The datasets are not included and keep their own licences
(see [`docs/DATASETS.md`](docs/DATASETS.md)).
