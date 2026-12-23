# AFDM pre-chirp selection

Reproducibility materials for *Pre-chirp selection for AFDM by rank transfer and certified peak screening*.

A transmitter selects one of 128 pre-chirps. Each full waveform has 640 samples. The main benchmark uses eight adjacent active tones out of 64. The scripts regenerate simulated symbols, compute and verify grid peaks, replay trained ranking models, check changes of tone allocation and draw the figures. No external data service is required.

## Start with a numerical check

Use a clean copy of this directory. Python 3.12 with NumPy 2.3.5 was used for the analytical calculations. Run from the repository root.

```sh
python -m pip install -r requirements-analysis.txt
python verify.py --integrity
```

This checks the files, the numerical model states and the study totals. It prints paired intervals and rebuilds a rare miss at seed 8195, block 756. It also compares the nested algorithm against direct synthesis on three allocations. To rerun without the checksum step, use `python verify.py`. Leave Python assertions enabled.

## Rebuild the experiments

Use separate environments to match the recorded results. For the analytical stage, point `python` to the environment above. For the model stage, use Python 3.10 with NumPy 1.26.4, PyTorch 2.6.0 (CPU) and Matplotlib 3.10.0. The Python code is cross-platform. Commands below use a new directory under the repository so the reference files remain intact. Reserve about 1 GB for intermediate arrays and figures, excluding libraries.

### 1. Analytical stage

```sh
mkdir runs
cd runs
python ../archive.py --save
python ../direct.py
python ../transfer.py --lists
python ../fresh.py --save
python ../geometry.py
python ../stress.py
python ../nested.py
```

The two save options retain the per-block reference grids used by transfer and network replay. The fresh files use the paired training seed in their names. The CSVs identify the actual test seed. The nested script independently synthesizes every reference waveform after its pruning decision.

### 2. Model stage

Switch to the Python 3.10 environment and stay in the same runs directory.

```sh
python -m pip install -r ../requirements.txt
python ../train.py --smoke
python ../replay.py
python ../timing.py --models
```

The smoke test compares six forward passes against an independent inference implementation and performs two small training epochs. To fit a new model, run `python ../train.py --seed 8192 --variant main`. This compact reimplementation saves a new numerical state under the current directory. Reported results use the supplied checkpoints. Historical fitting used another PyTorch release and GPU, so new optimization runs can differ. The parameterization supports main, Full, OneStep, NoAFDM, NoCircular and NoMHA. The separate matched runs and the main checkpoints must be distinguished when interpreting the ablations.

### 3. Compare and plot

Return to the repository root. The comparison relies on the completed analytical and model stages. CPU timing and historical reconstruction diagnostics are excluded from equality tests. Backend-dependent rank changes near a tie may require inspecting the first reported discrepancy.

```sh
cd ..
python verify.py --compare runs
python figures.py
python extra_figures.py
python supplement.py
```

The plots use the frozen inputs in `data/` and `results/` and write vector PDFs to `source/` and PNG previews to `preview/`. To recalculate the attention maps, run `python model_trace.py` in a working copy before drawing the figures. It replaces the packaged trace with the local numerical replay. Check file hashes before doing this.

## What the files represent

| Evidence | Location | How to regenerate |
|---|---|---|
| Original benchmark | `reference/seed_*.npz`, `results/overall.csv`, `conditions.csv`, `validation.csv` | archive.py |
| Derivative, moment and peak screens | `results/direct.csv`, `valleys.csv`, `exceptions.csv`, `certificates.csv` | direct.py and archive.py |
| Allocation identity and shortlist transfer | `results/transfer.csv`, `transfer_lists.csv`, `permutation.csv` | transfer.py and geometry.py |
| Fresh samples, model variants and pairing | `results/fresh_*.csv`, `network_audit.csv`, `weights/*.npz` | fresh.py and replay.py |
| Contiguous and irregular supports | `results/geometry.csv`, `stress.csv` | geometry.py and stress.py |
| Nested refinement | `results/nested.csv` | nested.py |
| CPU timing | `results/timing.csv` | timing.py --models |
| Archived plot inputs and network trace | `data/ch*.csv`, `data/model_trace.npz` | figures.py and model_trace.py |

Each of five PCG64 streams (8192–8196) draws 10,000 training, 2,000 validation and 5,000 test blocks per class, in that order. Within each split the row order is complex Gaussian, square 64-QAM, then rectangular 128-QAM. Gaussian and QAM draws are specified in `direct.draws`. The class indicator comes from the known modulation schedule. Each fresh stream (1208192–1208196) starts directly at 5,000 blocks per class. No fresh block enters fitting. The benchmark and the new streams both have 75,000 test blocks. The geometry experiment uses the same 4,096 source vectors across allocations.

The archived data retain neural score arrays and derivative ranks as well as validation ranks. Original per-block labels are regenerated from the stated seeds. The historical comparison against stored labels is recorded in `full_audit.csv` and the last column of `audit.csv`. Recomputed totals use the regenerated labels. Replaying the CPU model changed one archived neural top-eight list at the cutoff on the reference machine. The archived and replayed results are identified separately. Model files contain numeric NumPy arrays, readable with `allow_pickle=False`.

## Reading the results

- A hit means the designated minimizer is retained. An optimal selection includes ties within the stated numerical tolerance. A certificate requires the verified PAPR plus a guard of 1e-9 dB to be strictly below the smallest excluded bound. Failure to certify does not imply a selection error.
- The 32-point screen with eight full checks retained 74,998 benchmark minimizers and certified 74,997 decisions. The fresh counts were 75,000 and 74,999. The same fixed budget gave zero certificates on the irregular eight-tone test. The sampled-grid results make no claim about a continuous pre-chirp search.
- The mean tail statistic averages three within-class 0.999 quantiles for each seed before averaging over seeds. The validation sweep pools validation blocks. Positive paired differences favor fusion. Hit differences are percentage points. Regret differences are the competitor minus fusion in dB.
- Output counts measure computed transform samples. Timing depends on the machine. The older component measurements in `data/ch17.csv` and the one-thread comparisons in `results/timing.csv` have distinct protocols. The auxiliary `speed.csv` is a separate diagnostic.
- `nested.py` uses levels 16, 32, 64, 128 and 640. After each level it compares each lower bound to the best upper bound. On the stride-nine allocation, the mapped and direct versions use the same physical samples and different degree bounds. The narrower bound follows from permutation on every grid used here. Other allocations require their own justification.

## Figure files

The main-figure order is 01+02, 06, 03, 04, 05, 09, 13, 07+08, 10, 14+15, 16, 11+12, 18+19, 21, 22, 20, 23, 17+24. Each number corresponds to a PDF with the prefix F. S01 shows the nested study. The original training curves, coefficient tables and illustrated score examples are recorded inputs. The heatmaps use the main model for seed 8192 and zero-based Gaussian row 30.

## Method sources and disclosure

The derivative comparison adapts [Cao and Shao, Algorithm 1](https://arxiv.org/abs/2512.14424v1) to a finite grid. The CSM example adapts [Li et al., Eq. (43)](https://www.eurecom.fr/publication/8431/download/comsys-publi-8431.pdf) to the common load. The sampling argument uses the [trigonometric crest-factor inequality](https://www.mathematik.uni-marburg.de/~pfander/pubs/crestfactor.pdf). OpenAI Codex assisted with the additional simulations, independent replay code, mathematical checks, documentation and reproducible plotting. Observations and trained parameters are numerical research outputs.

This distribution contains simulation data, numerical states and research software. The repository contains no manuscript drafts or correspondence records.
