# Virtual 19-Channel Readouts & Cross-Channel Linear EEG ↔ MEG Alignment for Meta’s Universal Brain

Minimal code, verified per-subject JSON results, figures, and full write-up for two zero-training inference properties of frozen Meta FAIR **Universal Brain** (`universal-brain-base`, 85M params), evaluated across **62 unseen humans (`8,393` simultaneous MEG + EEG trials)** on three independent OpenNeuro datasets (`ds000117`, `ds006629`, and held-out confirmatory `ds008861`).

📄 **Full Technical Post:** [post/blog_post.md](post/blog_post.md)

![Three-Dataset Validation Across 62 Unseen Humans](figures/fig1_three_dataset_validation.png)

---

## Core Findings

| Finding | Result *(N = 62 Unseen Humans, 3 Simultaneous MEG+EEG Datasets)* | Key Caveats |
|---|---|---|
| **1. Virtual 19-Ch Coordinate Readout** *(zero alignment, zero retraining)* | Appending 19 silent (`0.000 V`) EEG tokens at canonical International 10–20 scalp coordinates beats Meta’s standard mean-pooling on **5 of 6 same-device cohorts** (`WH16 EEG 0.664 → 0.757`, `16/16`, `p = 3.1e-5`; `SINGSING EEG 0.605 → 0.687`, `16/18`, `p = 7.6e-5`; `SINGSING 4D-MEG 0.543 → 0.743`, `17/18`, `p = 2.3e-5`; `ds008861 EEG 0.488 → 0.536`, `p = 5.3e-4`; `ds008861 MEG 0.500 → 0.577`, `p = 1.7e-5`) and beats time-only pooling on **4 of 6**. | Honest null on WH16 Elekta MEG (`p = 0.35`), SINGSING EEG full-vs-time (`p = 0.21`), and `ds008861` EEG Periodicity (`p = 0.90`); requires dense/clinical live sensors (`≥19` ch). |
| **2. Cross-Channel Linear `EEG ↔ MEG` Alignment (`V19 + W_emb`)** *(unsupervised, strict streaming)* | A single closed-form cross-channel dual Ridge map (`reg_mult = 0.1`, zero labels) over the 19 virtual channels recovers **`~85–100%` of the above-chance ceiling** on each dataset’s primary binary contrast across all 6 dataset × direction pairs (`WH16 ~100% / 92%`; `SINGSING 88% / ~100%`; held-out `ds008861` Vowelness `85% / 94%`) and outperforms **bidirectional `±20 ms` 9-lag FIR sensor-space Ridge** fit on the exact same simultaneous recordings (`p = 3.1e-5` to `0.0025` on 5/6; low-SNR `ds008861 MEG → EEG` directional at raw `p = 0.030`, 3-task `p_Holm = 0.090`). | SINGSING motivated `W_emb` (design-level in-sample); WH16 and held-out `ds008861` confirm generalization (`ds008861` win is on Vowelness only, Periodicity/4-class null or marginal vs. FIR Ridge); requires unlabeled simultaneous training pairs; biophysical MNE inverse → EEG forward baseline remains untested; 1-subject cross-lab transfer failed (`0.552`). |

---

## Repository Structure

```text
universal-brain-virtual-cap/
├── post/blog_post.md                 # Full technical post with tables, controls & exploratory clinical appendix
├── src/ub_virtual_cap/
│   ├── encoder.py                    # Frozen UBM wrapper: standard Mean-Pool & Virtual 19-ch readout (EEG/MEG)
│   ├── alignment.py                  # Orthogonal Procrustes Q, CORAL, Cross-Ch Dual Ridge W_emb, ±20 ms FIR Ridge
│   ├── stats.py                      # Across-subject Wilcoxon, paired t, bootstrap 95% CI, Holm-Bonferroni
│   └── datasets.py                   # OpenNeuro S3 fetcher & MNE/UBM preprocessor (ds000117, ds006629, ds008861)
├── scripts/
│   ├── verify_results.py             # Instant (<1s) offline audit of every headline number & p-value from results/
│   ├── make_figures.py               # Reproduces Figure 1 directly from results/*.json
│   ├── prepare_dataset.py            # Downloads & preprocesses wh16 / singsing / ds008861
│   └── run_benchmark.py              # Runs full frozen LOSO benchmark + Space-vs-Time + bidirectional FIR Ridge
├── results/                          # Complete per-subject verified JSON outputs for all experiments
└── figures/                          # Publication figures referenced by post/blog_post.md
```

---

## Quickstart

### 1. Install
```bash
pip install -e .
```
*(To re-run feature extraction from raw `.fif` files, also install Meta’s `universal_brain` package and set `export UBM_RELEASE_DIR=/path/to/universal-brain-base`.)*

### 2. Verify All Published Numbers & Reproduce Figure 1 Offline (< 2 seconds)
```bash
python scripts/verify_results.py
python scripts/make_figures.py
```

### 3. Re-Run Any Dataset From Scratch (OpenNeuro S3 → Frozen LOSO Benchmark)
```bash
# Example: held-out confirmatory dataset OpenNeuro ds008861 (N = 28 simultaneous humans)
python scripts/prepare_dataset.py --dataset ds008861 --data-dir ./data --release-dir $UBM_RELEASE_DIR
python scripts/run_benchmark.py   --dataset ds008861 --data-dir ./data --release-dir $UBM_RELEASE_DIR

# Also supported: --dataset wh16 (ds000117, N=16) and --dataset singsing (ds006629, N=18)
```

### Minimal Python API Example
```python
from ub_virtual_cap import load_ubm, encode_virtual_19, fit_apply_cross_channel_ridge

model = load_ubm("/path/to/universal-brain-base")

# Zero-training layout-independent spatial readout -> (N, 19, n_patches, 768)
eeg_v19 = encode_virtual_19(model, x_eeg, pos_eeg, modality="eeg")
meg_v19 = encode_virtual_19(model, x_meg, pos_meg, modality="meg")

# Unsupervised cross-channel linear alignment (strict single-trial streaming, zero labels)
meg_aligned_tr, meg_aligned_te = fit_apply_cross_channel_ridge(
    eeg_v19_tr_z, meg_v19_tr, meg_v19_te, reg_mult=0.1
)
```

---

## Datasets & License
- **Wakeman–Henson:** OpenNeuro [`ds000117`](https://openneuro.org/datasets/ds000117) (`N = 16`, Elekta 306-ch MEG + 70-ch EEG).
- **SINGSING:** OpenNeuro [`ds006629`](https://openneuro.org/datasets/ds006629) (`N = 18` valid subjects; `sub-06` excluded due to truncated 2.6 KB upstream `.fif`).
- **Speech-Like Vowels:** OpenNeuro [`ds008861`](https://openneuro.org/datasets/ds008861) (`N = 28` valid simultaneous subjects; `sub-G011` and `sub-G014` excluded upfront because `EEGChannelCount = 0`).
- **Code & Results License:** MIT (`LICENSE`).
