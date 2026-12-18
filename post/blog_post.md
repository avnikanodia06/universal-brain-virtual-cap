# Two Zero-Training Properties of Meta’s Universal Brain: Virtual 19-Channel Readouts and Cross-Channel Linear EEG ↔ MEG Alignment

*Validated across 62 unseen humans (`8,393` simultaneous MEG + EEG trials), three independent OpenNeuro datasets, two scanner manufacturers (Elekta 306-ch & 4D-Neuroimaging 241-mag), and three sensory paradigms—including a held-out 28-human confirmatory dataset analysed with a frozen pipeline and bidirectional `±20 ms` FIR time-lagged sensor-space Ridge baselines.*

---

## Summary of Findings

Meta FAIR’s **Universal Brain** (`base` = 85M params) is a self-supervised Transformer pretrained on unlabeled MEG, scalp EEG, and intracranial iEEG recordings. Like DINOv2 for images, it outputs 768-dimensional per-sensor token embeddings rather than task labels; users train lightweight linear probes on top for downstream tasks.

Evaluating frozen `universal-brain-base` across **three independent multi-subject simultaneous MEG + EEG datasets totaling `62` unseen humans (`8,393` trials)**:
- **Wakeman–Henson (`ds000117`, Cambridge UK, `N = 16`, `2,353` trials):** Elekta 306-ch MEG + 70-ch EEG, Visual Faces (`Famous / Unfamiliar / Scrambled`).
- **SINGSING (`ds006629`, Marseille France, `N = 18` valid subjects, `3,240` balanced trials; `sub-06` excluded due to a truncated 2.6 KB upstream `.fif` file on OpenNeuro):** 4D-Neuroimaging BTi 241-magnetometer MEG + 64-ch EEG, Auditory Oddball Pitch MMN (`Stand / Inter dev / Large dev`).
- **Speech-Like Vowels (`ds008861`, RSF, `N = 28` valid simultaneous subjects, `2,800` balanced trials; `sub-G011` & `sub-G014` excluded upfront because `EEGChannelCount = 0`):** Elekta 306-ch MEG + 57/60-ch EEG, Passive Synthetic Vowels (`Periodicity × Vowelness` 2×2 factorial)—used as a **held-out confirmatory dataset analysed with a frozen pipeline** to check generalization. *(Because passive vowel decoding sits at low single-trial SNR, `0.53–0.58` AUC, `ds008861` serves specifically as a generalization check rather than strong standalone evidence.)*

We establish two clean, reproducible zero-training properties of the frozen encoder:

1. **A 19-channel virtual coordinate readout beats standard mean-pooling across all three datasets (zero alignment, zero retraining)—and spatial tokens beat time-only pooling.** Appending 19 silent (`0.000 V`) EEG tokens at canonical International 10–20 scalp coordinates turns the frozen encoder into a layout-independent spatial readout (analogous to Perceiver IO queries). On strict Leave-One-Subject-Out (LOSO) decoding, this lifts:
   - **WH16 70-ch EEG (`N = 16`, Faces):** **`0.664 → 0.757` AUC** (`+0.093`, **16/16 humans**, Wilcoxon **`p = 3.1 × 10⁻⁵`**; beats time-only pooling `0.710` by `+0.047`, `14/16`, `p = 1.5 × 10⁻⁴`).
   - **SINGSING 64-ch EEG (`N = 18`, Oddball):** **`0.605 → 0.687` AUC** (`+0.082`, **16/18 humans**, Wilcoxon **`p = 7.6 × 10⁻⁵`**).
   - **SINGSING 241-mag 4D-MEG (`N = 18`, Oddball):** **`0.543 → 0.743` AUC** (**`+0.200`**, **17/18 humans**, Wilcoxon **`p = 2.3 × 10⁻⁵`**; beats time-only `0.568` by **`+0.175`**, `17/18`, `p = 1.5 × 10⁻⁵`) and 3-class accuracy from `36.5% → 47.0%`.
   - **Held-out `ds008861` (`N = 28`, passive synthetic vowels):** On **Vowelness**, **MEG `0.500 → 0.577`** (**27/28**, `p = 1.7 × 10⁻⁵`; beats time-only `0.525` on **`25/28`, `p = 1.1 × 10⁻⁵`**) and **EEG `0.488 → 0.536`** (**24/28**, `p = 5.3 × 10⁻⁴`; beats time-only `0.512` on `21/28`, `p = 0.017`). On **Periodicity**, MEG rises `0.507 → 0.539` (`p = 0.020`; vs. time-only `p = 0.031`), while EEG is null (`0.519 → 0.521`, `p = 0.90`). On **4-Class**, MEG rises `25.4% → 28.9%` (`p = 0.003`), while EEG is marginal (`25.2% → 26.9%`, `p = 0.085`). *(Honest null on WH16 Elekta MEG: `0.689 → 0.707`, `p = 0.35`.)*
2. **Unsupervised cross-channel linear alignment (`V19 + W_emb`) unlocks bidirectional `EEG ↔ MEG` transfer—recovering `~85–100%` of the above-chance ceiling on each dataset’s primary binary contrast and outperforming bidirectional `±20 ms` FIR sensor-space Ridge across all three datasets.**
   - **Development provenance (important):** Channel-local orthogonal alignment (`768 × 768` $Q$, no cross-channel mixing) worked on WH16 (`0.654` / `49.3%`) but collapsed to chance (`0.505`) on SINGSING `EEG → MEG`, consistent with the known ~90° orthogonality of EEG and pure-magnetometer topographies for tangential dipoles (Biot–Savart law / Sarvas formula; Sarvas 1987; Hämäläinen et al. 1993). That SINGSING failure motivated introducing **cross-channel linear alignment $W_{\text{emb}}$** (closed-form dual Ridge across the flattened `19 × 2 × 768` Virtual 19-ch embedding, fixed canonical $\lambda = 0.1 \cdot \text{tr}(K)/N$, zero labels, strict single-trial streaming). Consequently, SINGSING is **in-sample at the design level** for $W_{\text{emb}}$; **WH16 (`N = 16`)** provides an out-of-sample check (where `MEG → EEG` jumped `0.574 → 0.737` on `16/16` humans), and **`ds008861` (`N = 28`)** provides a **held-out confirmatory dataset analysed with the finished, frozen pipeline**.
   - **Share of above-chance ceiling `(score − chance) / (ceiling − chance)` & bidirectional FIR Ridge comparison:** Across all 6 dataset × direction pairs on each dataset’s primary binary contrast (`N = 62`), `V19 + W_emb` recovers **`~85–100%` of the above-chance margin** and beats bidirectional **`±20 ms` 9-lag FIR sensor-space Ridge** fit on the exact same simultaneous unlabeled training recordings (with the low-SNR `ds008861` reverse `MEG → EEG` comparison directional after 3-task Holm correction):
     - **WH16 (`N = 16`, out-of-sample):** `EEG → MEG` hits `0.716` (`~100%` of above-chance margin; `16/16` beat FIR Ridge `0.575`, `p = 3.1 × 10⁻⁵`) and `50.4%` 3-class (`94%` of margin; `16/16` beat FIR `36.0%`, `p = 3.1 × 10⁻⁵`). Reverse `MEG → EEG` hits `0.737` (`92%` of margin; `16/16` beat reverse FIR `0.544`, `p = 3.1 × 10⁻⁵`) and `42.9%` 3-class (`86%` of margin; `16/16` beat reverse FIR `34.5%`, `p = 3.1 × 10⁻⁵`).
     - **SINGSING (`N = 18`, design-motivating):** `EEG → MEG` hits `0.714` (`88%` of margin; `17/18` beat FIR `0.597`, `p = 1.5 × 10⁻⁵`) and `45.3%` 3-class (`88%` of margin; `15/18` beat FIR `37.8%`, `p = 1.9 × 10⁻⁴`). Reverse `MEG → EEG` hits `0.688` (`~100%` of margin; `17/18` beat reverse FIR `0.610`, `p = 5.3 × 10⁻⁴`) and `43.9%` 3-class (`~100%` of margin; `15/18` beat reverse FIR `39.5%`, `p = 5.3 × 10⁻⁴`).
     - **Held-out `ds008861` (`N = 28`, frozen-pipeline generalization check — all 3 planned tasks):**
       - **Vowelness:** `EEG → MEG` hits **`0.566` (`85%` of above-chance margin)**—beats FIR Ridge (`0.515`, `20/28`, `p = 0.0025`, 3-task `p_Holm = 0.0074`), `Local V19 + Q` (`0.497`, `23/28`, `p = 4.8 × 10⁻⁵`), and `Mean-Pool + Q` (`0.504`, `25/28`, `p = 6.7 × 10⁻⁵`). Reverse `MEG → EEG` hits **`0.533` (`94%` of above-chance margin)**—beats `Local V19 + Q` (`0.486`, `20/28`, `p = 0.012`) and `Mean-Pool + Q` (`0.503`, `19/28`, `p = 0.023`), and is **directional vs. reverse FIR Ridge** (`0.496`, `18/28`, raw `p = 0.030`, 3-task `p_Holm = 0.090`).
       - **Periodicity (low-SNR, near-chance ceiling `0.539` MEG / `0.521` EEG):** `EEG → MEG` reaches `0.545` (matches ceiling; beats `Local Q` `p = 0.010` and `Mean + Q` `p = 1.8 × 10⁻⁵`, but is **null vs. FIR Ridge** `0.524`, `p = 0.19`). Reverse `MEG → EEG` (`0.524`) is **null** against all baselines (`p = 0.080–0.65`).
       - **4-Class (`25%` chance, ceiling `28.9%` MEG / `26.9%` EEG):** `EEG → MEG` reaches `27.3%` (`59%` of above-chance margin; beats `Local Q` `p = 0.0058` and `Mean + Q` `p = 0.0024`, **marginal vs. FIR Ridge** `25.6%`, `p = 0.057`). Reverse `MEG → EEG` (`25.7%`) is **null** against all baselines (`p = 0.48–0.77`).

![Three-Dataset Validation Across 62 Unseen Humans: Space-vs-Time Ablation, SINGSING Per-Channel AUCs, and Bidirectional Cross-Channel Linear EEG-MEG Alignment](../figures/fig1_three_dataset_validation.png)

---

## 1. Finding #1: Zero-Training Virtual 19-Channel Readouts Beat Mean-Pooling Across 62 Unseen Humans

Standard linear probing on brain foundation models faces a layout dilemma:
- **Flattening** per-channel tokens preserves spatial topography (`81.3%` 4-class / `96.5%` Aud–Vis on 60-ch Boston EEG), *but* hard-codes the classifier to one exact cap.
- **Mean-pooling** across channels works on any cap, *but* discards left/right and front/back spatial structure (`39.1%` 4-class / `74.7%` Aud–Vis on Boston; `0.664` AUC on WH16 EEG; `0.543` on SINGSING 4D-MEG; and chance `0.488–0.500` on `ds008861` Vowelness). *(One hypothesis for why mean-pooling collapses so sharply on SINGSING 4D-MEG is that averaging across 241 magnetometers blurs opposite-polarity lobes of tangential auditory dipoles, though because pooling occurs over nonlinear Transformer token embeddings rather than raw sensor waveforms, this mechanism remains a hypothesis.)*

Because Universal Brain was pretrained with masked reconstruction conditioned on 3D sensor coordinates, appending **19 silent (`0.000 V`) EEG tokens** placed at fixed canonical **International 10–20** scalp positions (`Fp1..O2`) turns those 19 tokens into fixed spatial queries. Self-attention gathers activity from whichever real sensors are present onto the same 19 output coordinates—regardless of whether the input has 306 MEG channels, 241 magnetometers, 70, 64, 60, 57, or 19 EEG wires—and we discard the real sensor tokens at readout.

### Space-vs-Time Readout Ablation (Zero Training, Zero Alignment)
Because Meta’s standard `Mean-Pool` (`1 × 768`) collapses *both* sensors and the two `0.5 s` temporal patches inside each `1.0 s` epoch, a fair control separates **spatial** readout gains from **temporal** patch preservation across all six same-device cohorts (`N = 62` humans, strict LOSO):

| Cohort (`1.0 s` Epochs, Strict LOSO) | Meta Mean-Pool *(1×768)* | Time-Only *(2×768)* | Space-Only *(19×768)* | **Full Virtual 19-ch** *(19×2×768)* | **Full vs. Mean** *(Wilcoxon)* | **Full vs. Time-Only** *(Wilcoxon)* |
|---|---:|---:|---:|---:|---|---|
| **WH16 70-ch EEG** *(`N=16`, Faces)* | `0.664 ± 0.072` | `0.710 ± 0.064` | `0.732 ± 0.068` | **`0.757 ± 0.056`** | `+0.093` (`16/16`, `p=3.1e-5`) | **`+0.047` (`14/16`, `p=1.5e-4`)** |
| **SINGSING 64-ch EEG** *(`N=18`, Oddball)* | `0.605 ± 0.070` | `0.677 ± 0.082` | `0.662 ± 0.073` | **`0.687 ± 0.085`** | `+0.082` (`16/18`, `p=7.6e-5`) | `+0.009` (`14/18`, `p=0.21`, n.s.) |
| **SINGSING 241-mag MEG** *(`N=18`, Oddball)* | `0.543 ± 0.039` | `0.568 ± 0.050` | `0.691 ± 0.088` | **`0.743 ± 0.102`** | **`+0.200` (`17/18`, `p=2.3e-5`)** | **`+0.175` (`17/18`, `p=1.5e-5`)** |
| **`ds008861` 57/60-ch EEG** *(`N=28`, Vowel)* | `0.488 ± 0.058` | `0.512 ± 0.062` | `0.525 ± 0.055` | **`0.536 ± 0.064`** | **`+0.048` (`24/28`, `p=5.3e-4`)** | **`+0.024` (`21/28`, `p=0.017`)** |
| **`ds008861` 306-ch MEG** *(`N=28`, Vowel)* | `0.500 ± 0.057` | `0.525 ± 0.045` | `0.552 ± 0.046` | **`0.577 ± 0.047`** | **`+0.078` (`27/28`, `p=1.7e-5`)** | **`+0.053` (`25/28`, `p=1.1e-5`)** |
| **WH16 306-ch Elekta MEG** *(`N=16`, Faces)* | `0.689 ± 0.034` | `0.695 ± 0.039` | `0.704 ± 0.042` | `0.707 ± 0.064` | `+0.018` (`10/16`, `p=0.35`, n.s.) | `+0.012` (`9/16`, `p=0.46`, n.s.) |

- **Multiclass & Periodicity:** Virtual 19-ch also lifts multiclass balanced accuracy on WH16 EEG (`39.6% → 44.4%`, `p = 0.021`), SINGSING EEG (`40.0% → 43.2%`, `p = 0.016`), SINGSING 4D-MEG (`36.5% → 47.0%`, vs. time-only `p = 3.8 × 10⁻⁴`), and `ds008861` MEG 4-class (`25.4% → 28.9%`, `21/28`, `p = 0.003`; Periodicity `0.507 → 0.539`, vs. time-only `p = 0.031`), while `ds008861` EEG Periodicity (`0.519 → 0.521`, `p = 0.90`) and EEG 4-class (`25.2% → 26.9%`, `p = 0.085`) are null/marginal.
- **Boston `sample_audvis` Cross-Cap Swaps (`N = 1`, 289 trials, 5-fold CV, zero alignment):** Intact 60-ch: Mean-Pool `39.1%` 4-cls / `74.7%` AV → **Virtual 19-ch `59.5%` / `89.3%`** *(same-cap Flatten ceiling: `81.3%` / `96.5%`)*; Zero-Shot `60-ch → 19-ch`: `40.1% / 61.9%` → **`48.8% / 84.5%`**; Zero-Shot `19-ch → 60-ch`: `37.7% / 72.0%` → **`51.9% / 87.6%`**.

### Mechanism & Controls: How Silent Tokens Gather Spatial Signal
On Boston `sample_audvis` (`N = 1`), replacing the entire 27-electrode right hemisphere with `0.000 V` ghost tokens and decoding strictly from those dead tokens yields **`86.9%` Aud–Vis / `53.7%` 4-class** (dead-only control = `48.8%` / `24.2%`; trial-centered cosine against the real deleted right hemisphere = `0.077` vs. `0.000` shuffled).

To test *which* attention heads drive this routing—and rule out a layer-depth confound—we ablated 28 spatial/crosshair heads against **5 seeds of 28 random non-spatial heads matching the exact same layer histogram (`L01–L11`)**:
- **Intact:** Live Left `72.3%` | Ghost Right `53.7%` (`ctr_cos = 0.077`)
- **Same-Layer Random Control (5 seeds):** Live Left **`71.6 ± 1.4%`** | Ghost Right **`48.6 ± 2.2%`** (`ctr_cos = 0.079 ± 0.020`)
- **Cut 28 Spatial Heads:** Live Left **`56.1%`** (`-15.5 pp`) | Ghost Right **`40.8%`** (`-7.8 pp`, `ctr_cos = 0.043`)

Cutting the 28 spatial heads degrades both live and ghost channels far more than same-layer random heads, ruling out layer depth and pointing cleanly to **general early spatial routing heads** rather than a ghost-only circuit. Likewise, probing deep MNI centroids (`V1, A1, FFA, PFC`, including cross-modality virtual `iEEG` tokens) shows only a smooth `+0.05` Face AUC gradient (`V1 = 0.752` vs. `PFC = 0.701`) compared to `+0.211` on nearest real scalp electrodes (`0.806` vs. `0.595`)—confirming this is a **spatially biased global attention field**, not a biophysical inverse source localizer.

![Experiment 7: Half-Cap Ghost Electrodes and Head Ablations](../figures/fig3_ghost_electrode_ablation.png)

---

## 2. Finding #2: Cross-Channel Linear Alignment (`V19 + W_emb`) Unlocks Bidirectional `EEG ↔ MEG` Transfer

### Why Channel-Local $Q$ Failed on SINGSING—and How That Motivated $W_{\text{emb}}$
On Wakeman–Henson (`ds000117`, Elekta 306-ch MEG + 70-ch EEG), rotating each 768-D token independently with a single orthogonal Procrustes matrix $Q \in O(768)$ fit on unlabeled simultaneous pairs from the 15 training humans unlocked strong `EEG → MEG` decoding (`48.8%–49.3%` 3-class, `0.646–0.654` binary Faces), with `Mean-Pool + Q` tying `Local Virtual 19-ch + Q`.

When we ran the **exact same channel-local $Q$** on **SINGSING (`ds006629`, `N = 18`, 4D-BTi 241 pure magnetometers + 64-ch EEG)**, **`EEG → MEG` collapsed completely to chance**: `Mean-Pool + Q = 0.508` (`34.6%` 3-class) and `Local Virtual 19-ch + Q = 0.505` (`33.4%` 3-class).

Inspecting per-channel decoding AUCs across the 19 virtual electrodes on SINGSING (Figure 11B—note that these are **per-channel decoding AUCs, not raw electromagnetic field maps**) showed a pattern **consistent with** the well-known ~90° orthogonality of EEG and pure-magnetometer topographies for tangential cortical dipoles (from the Biot–Savart law / Sarvas formula; Sarvas 1987; Hämäläinen et al. 1993):
- On SINGSING’s pure-magnetometer array (zero planar gradiometers), single-channel EEG decoding is high along the midline (`Cz = 0.693`, `Fz = 0.665`), whereas 4D-MEG decoding drops to its minimum along the midline (`Fz = 0.544`, `Cz = 0.566`, `Pz = 0.566`) and concentrates on bilateral temporal-parietal flanks (`P3 = 0.677`, `C3 = 0.655`, `T8 = 0.632`, `C4 = 0.622`; per-channel EEG–MEG AUC correlation `r = 0.132`, vs. `r = 0.340` on Elekta Wakeman–Henson, which mixes 204 planar gradiometers with 102 magnetometers).
- Forcing virtual channel $c$ in MEG to align *only* with virtual channel $c$ in EEG therefore cannot bridge spatially rotated EEG and MEG topographies.

### The Method (`W_emb`), Its Capacity, and Its Evaluation Provenance
To allow spatial mixing across all 19 virtual channels and both temporal patches, we replaced channel-local $Q$ with a single closed-form **cross-channel linear map $W_{\text{emb}}$** across the flattened Virtual 19-ch vector (`19 × 2 × 768 = 29,184` dimensions). Although $W_{\text{emb}}$ parameterizes a dense `29,184 × 29,184` linear map, it is solved exactly in **dual (sample) form** via Cholesky on the unlabeled paired training trials of each LOSO fold—**`~2,206` paired trials/fold on WH16** (`15` training humans), **`3,060` paired trials/fold on SINGSING** (`17` training humans), and **`2,700` paired trials/fold on `ds008861`** (`27` training humans)—with heavy fixed canonical ridge shrinkage $\lambda = 0.1 \cdot \text{tr}(K)/N$ (matching our sensor-space Ridge baselines, zero hyperparameter tuning, zero task labels, zero test-subject statistics, strict single-trial streaming).

**Honest provenance split:**
1. **SINGSING (`ds006629`, `N = 18`):** Motivated $W_{\text{emb}}$ after channel-local $Q$ failed; its $W_{\text{emb}}$ numbers are therefore **in-sample at the method-design level** (though $\lambda = 0.1$ was never tuned, and even 10× stronger $\lambda = 1.0$ scores `0.697` / `45.1%`).
2. **Wakeman–Henson (`ds000117`, `N = 16`):** Out-of-sample generalization check applied *after* designing $W_{\text{emb}}$—where `MEG → EEG` jumped `0.574 → 0.737` on `16/16` humans and `EEG → MEG` jumped `0.654 → 0.716`.
3. **Speech-Like Vowels (`ds008861`, `N = 28`):** **Held-out confirmatory dataset analysed with a frozen pipeline.** All 28 simultaneous MEG+EEG subjects, the balanced `[25 pv, 25 nv, 25 pn, 25 nn]` epoching, all three planned tasks (`Vowelness`, `Periodicity`, `4-Class`), and the frozen `V19 + W_emb` (`reg_mult = 0.1`) + bidirectional `±20 ms` FIR sensor-ridge pipeline were fixed before inspecting any decoding scores on `ds008861`. Because single-trial decoding is modest (`0.53–0.58` AUC), we treat `ds008861` specifically as a generalization check rather than strong standalone evidence.

### Bidirectional Fair Baseline: Instantaneous AND `±20 ms` 9-Lag FIR Sensor-Space Ridge
Unpaired baselines (CORAL, Riemannian recentering) and mismatched-physics baselines (spherical-spline projection of magnetic fields onto electric potentials) fail by construction. To test whether Universal Brain’s embedding space adds value beyond direct raw signal regression in **both** directions, we compare $W_{\text{emb}}$ against **paired raw sensor-space Ridge** fit on the *exact same* unlabeled simultaneous training recordings—both instantaneous (`MEG → EEG`) and **bidirectional time-lagged FIR filters** spanning `±20 ms` (`lags = [-4, -3, -2, -1, 0, +1, +2, +3, +4]` at 200 Hz, fixed `reg_mult = 0.1`): `9 × C_meg → C_eeg` (for `EEG → MEG`) and `9 × C_eeg → C_meg` (for `MEG → EEG`), feeding the reconstructed synthetic waveforms straight into Meta’s frozen target encoder.

#### Table 1: Wakeman–Henson (`ds000117`, `N = 16`, Out-of-Sample Check, Visual Faces)
| Method *(Strict Single-Trial LOSO)* | Paired Data? | `EEG → MEG` Face AUC *(95% CI)* | `EEG → MEG` 3-Class *(chance `33.3%`)* | `MEG → EEG` Face AUC *(95% CI)* | `MEG → EEG` 3-Class |
|---|:---:|---:|---:|---:|---:|
| **Meta Frozen Unaligned** *(Mean / V19)* | No | `0.612` / `0.569` | `32.6%` / `33.2%` | `0.493` / `0.463` | `33.8%` / `32.9%` |
| **Unpaired CORAL** *(Mean / V19)* | No | `0.570` / `0.535` | `32.4%` / `31.1%` | `0.501` / `0.471` | `33.4%` / `32.6%` |
| **Paired Sensor Ridge — Instantaneous** *(Mean / V19; `r=0.279`)* | **Yes** | `0.548` / `0.581` | `34.2%` / `36.1%` | — | — |
| **Paired Sensor Ridge — `±20 ms` 9-Lag FIR** *(Mean / V19; `r=0.255 / 0.123`)* | **Yes** | `0.555` / `0.575` | `36.8%` / `36.0%` | `0.548` / `0.544` | `34.7%` / `34.5%` |
| **Embedding Mean-Pool + LOSO $Q$** | **Yes** | `0.646 ± 0.042` `[0.628, 0.666]` | `48.8% ± 6.2%` | `0.598 ± 0.062` `[0.568, 0.627]` | `37.3% ± 2.7%` |
| **Channel-Local Virtual 19-ch + LOSO $Q$** | **Yes** | `0.654 ± 0.056` `[0.629, 0.680]` | `49.3% ± 5.2%` | `0.574 ± 0.064` `[0.543, 0.605]` | `34.6% ± 5.1%` |
| **Cross-Channel Virtual 19-ch + $W_{\text{emb}}$** | **Yes** | **`0.716 ± 0.049`** `[0.694, 0.739]` | **`50.4% ± 4.6%`** | **`0.737 ± 0.064`** `[0.707, 0.767]` | **`42.9% ± 5.0%`** |
| *Frozen Oracle Same-Device Target (Mean / V19)* | *—* | *`0.689` / `0.706`* | *`51.3%` / `51.5%`* | *`0.664` / `0.757`* | *`39.6%` / `44.4%`* |
| *`W_emb` share of above-chance V19 ceiling* | *—* | *`~100%` (matches ceiling)* | *`94%`* | *`92%`* | *`86%`* |

#### Table 2: SINGSING (`ds006629`, `N = 18`, Design-Motivating Dataset, Auditory Oddball)
| Method *(Strict Single-Trial LOSO)* | Paired Data? | `EEG → MEG` LargeDev AUC *(95% CI)* | `EEG → MEG` 3-Class *(chance `33.3%`)* | `MEG → EEG` LargeDev AUC *(95% CI)* | `MEG → EEG` 3-Class |
|---|:---:|---:|---:|---:|---:|
| **Meta Frozen Unaligned** *(Mean / V19)* | No | `0.508` / `0.478` | `33.7%` / `32.4%` | `0.524` / `0.529` | `33.7%` / `34.5%` |
| **Unpaired CORAL** *(Mean / V19)* | No | `0.516` / `0.484` | `33.6%` / `32.9%` | `0.519` / `0.530` | `33.5%` / `34.4%` |
| **Paired Sensor Ridge — Instantaneous** *(Mean / V19; `r=0.438`)* | **Yes** | `0.497` / `0.556` | `33.2%` / `35.4%` | — | — |
| **Paired Sensor Ridge — `±20 ms` 9-Lag FIR** *(Mean / V19; `r=0.443 / 0.357`)* | **Yes** | `0.518` / `0.597` | `35.1%` / `37.8%` | `0.518` / `0.610` | `34.1%` / `39.5%` |
| **Embedding Mean-Pool + LOSO $Q$** | **Yes** | `0.508 ± 0.039` `[0.491, 0.526]` | `34.6% ± 2.9%` | `0.562 ± 0.051` `[0.539, 0.585]` | `36.7% ± 3.7%` |
| **Channel-Local Virtual 19-ch + LOSO $Q$** | **Yes** | `0.505 ± 0.047` `[0.483, 0.526]` | `33.4% ± 3.8%` | `0.537 ± 0.048` `[0.515, 0.558]` | `34.4% ± 3.1%` |
| **Cross-Channel Virtual 19-ch + $W_{\text{emb}}$** | **Yes** | **`0.714 ± 0.096`** `[0.669, 0.754]` | **`45.3% ± 7.4%`** | **`0.688 ± 0.087`** `[0.649, 0.727]` | **`43.9% ± 6.3%`** |
| *Frozen Oracle Same-Device Target (Mean / V19)* | *—* | *`0.543` / `0.743`* | *`36.5%` / `47.0%`* | *`0.605` / `0.687`* | *`40.0%` / `43.2%`* |
| *`W_emb` share of above-chance V19 ceiling* | *—* | *`88%`* | *`88%`* | *`~100%` (matches ceiling)* | *`~100%`* |

#### Table 3: Speech-Like Vowels (`ds008861`, `N = 28`, Held-Out Confirmatory Frozen Pipeline — All 3 Planned Tasks)
| Method *(Strict Single-Trial LOSO)* | `EEG → MEG` **Vowelness** *(95% CI)* | `EEG → MEG` **Periodicity** | `EEG → MEG` **4-Class** *(25% chance)* | `MEG → EEG` **Vowelness** *(95% CI)* | `MEG → EEG` **Periodicity** | `MEG → EEG` **4-Class** |
|---|---:|---:|---:|---:|---:|---:|
| **Meta Frozen Unaligned** *(Mean / V19)* | `0.512` / `0.503` | `0.511` / `0.483` | `25.0%` / `23.8%` | `0.515` / `0.502` | `0.509` / `0.488` | `26.5%` / `25.0%` |
| **Unpaired CORAL** *(Mean / V19)* | `0.508` / `0.500` | `0.516` / `0.479` | `26.1%` / `24.2%` | `0.513` / `0.495` | `0.510` / `0.488` | `26.6%` / `24.2%` |
| **Paired Sensor Ridge — `±20 ms` 9-Lag FIR** *(Mean / V19; `r=0.122 / 0.049`)* | `0.504` / `0.515` | `0.501` / `0.524` | `25.4%` / `25.6%` | `0.501` / `0.496` | `0.504` / `0.497` | `25.5%` / `24.7%` |
| **Embedding Mean-Pool + LOSO $Q$** | `0.504 ± 0.056` | `0.488 ± 0.057` | `24.6% ± 2.7%` | `0.503 ± 0.061` | `0.514 ± 0.065` | `25.0% ± 4.3%` |
| **Channel-Local Virtual 19-ch + LOSO $Q$** | `0.497 ± 0.055` | `0.501 ± 0.055` | `24.3% ± 4.0%` | `0.486 ± 0.068` | `0.506 ± 0.054` | `26.3% ± 4.3%` |
| **Cross-Channel Virtual 19-ch + $W_{\text{emb}}$** *(Frozen)* | **`0.566 ± 0.052`** `[0.547, 0.585]` | **`0.545 ± 0.060`** | **`27.3% ± 3.6%`** | **`0.533 ± 0.055`** `[0.513, 0.552]` | `0.524 ± 0.051` | `25.7% ± 4.2%` |
| *Frozen Oracle Same-Device Target (Mean / V19)* | *`0.500` / `0.577`* | *`0.507` / `0.539`* | *`25.4%` / `28.9%`* | *`0.488` / `0.536`* | *`0.519` / `0.521`* | *`25.2%` / `26.9%`* |
| *`W_emb` share of above-chance V19 ceiling* | *`85%`* | *`~100%` (low-SNR)* | *`59%`* | *`94%`* | *`~100%` (null vs base)* | *`37%` (null)* |

### What All Three Datasets Together Prove (and Their Exact Boundaries)
1. **Embedding-space `V19 + W_emb` outperforms bidirectional `±20 ms` FIR sensor-space Ridge on all 6 dataset × direction pairs for each dataset’s primary binary contrast (`N = 62` humans; 5/6 survive multiple-comparison correction and the low-SNR `ds008861` `MEG → EEG` contrast is directional).** Adding 9 time lags (`±20 ms`) genuinely improved raw sensor regression on SINGSING (`0.556 → 0.597` on `E→M`, and `0.610` / `39.5%` on reverse `M→E`), confirming that lagged sensor-space regression is a nontrivial baseline—yet `V19 + W_emb` outperforms FIR Sensor Ridge across all three datasets:
   - **WH16 (`N = 16`, out-of-sample):** `EEG → MEG` `+0.141` Faces AUC (**`16/16`, `p = 3.1 × 10⁻⁵`**) and `+14.5 pp` 3-class (**`16/16`, `p = 3.1 × 10⁻⁵`**); `MEG → EEG` `+0.193` Faces AUC (**`16/16`, `p = 3.1 × 10⁻⁵`**) and `+8.4 pp` 3-class (**`16/16`, `p = 3.1 × 10⁻⁵`**).
   - **SINGSING (`N = 18`, design-motivating):** `EEG → MEG` `+0.118` Oddball AUC (**`17/18`, `p = 1.5 × 10⁻⁵`**) and `+7.5 pp` 3-class (**`15/18`, `p = 1.9 × 10⁻⁴`**); `MEG → EEG` `+0.078` Oddball AUC (**`17/18`, `p = 5.3 × 10⁻⁴`**) and `+4.4 pp` 3-class (**`15/18`, `p = 5.3 × 10⁻⁴`**).
   - **Held-out `ds008861` (`N = 28`, frozen-pipeline generalization check):** On **Vowelness**, `V19 + W_emb` beats FIR Sensor Ridge on `EEG → MEG` (`+0.051`, **`20/28`, `p = 0.0025`, 3-task `p_Holm = 0.0074`**) and is **directional** on reverse `MEG → EEG` (`+0.037`, `18/28`, raw `p = 0.030`, 3-task `p_Holm = 0.090`—does not survive 3-task Holm correction). On **Periodicity** (`+0.021, p = 0.19` on `E→M`; `+0.026, p = 0.080` on `M→E`) and **4-Class** (`+1.7 pp, p = 0.057` on `E→M`; `+1.0 pp, p = 0.77` on `M→E`), comparisons against FIR Ridge are null or marginal at this low SNR (`0.52–0.54` / `27–29%` ceilings), though `V19 + W_emb` still beats `Local V19 + Q` and `Mean-Pool + Q` significantly on all three `EEG → MEG` tasks.
   - *Note on why `EEG → MEG` can exceed same-device EEG:* On both SINGSING (`0.714` vs. `0.687` EEG) and `ds008861` (`0.566` vs. `0.536` EEG), zero-shot `EEG → MEG` exceeds the EEG classifier’s own same-device score. That is expected whenever MEG has higher single-trial SNR than EEG (`0.743` and `0.577` MEG ceilings): projecting cleaner MEG trials into the EEG classifier’s decision space via $W_{\text{emb}}$ can outperform noisier native EEG trials. Likewise, where transfer numerically edges the same-device target ceiling (`0.716` vs. `0.706` on WH16 `E→M`; `0.688` vs. `0.687` on SINGSING `M→E`), the difference sits inside across-subject noise and simply indicates matching ceiling.
2. **Virtual 19-ch and cross-channel alignment are both needed.** Even on `ds008861` (an Elekta 306-ch system, not just 4D-BTi), both `Mean-Pool + Q` (`0.504`) and `Local V19 + Q` (`0.497`) sat at chance, whereas `Cross-Ch V19 + W_emb` recovered `85%` of the above-chance MEG ceiling (`0.566`, `23/28` vs. Local Q, `p = 4.8 × 10⁻⁵`).
3. **Important limitations:**
   - $W_{\text{emb}}$ requires unlabeled simultaneous MEG+EEG training recordings (`~2,200–3,060` trials across `15–27` humans here). A full biophysical source-space baseline (MNE inverse solution followed by an EEG forward model) remains untested.
   - *Cross-lab footnote:* Zero-calibration transfer of a linear map fitted on 1 Boston subject (`Boston Ridge W`) to all 16 Cambridge humans failed (`0.552 ± 0.053` Faces, `27.3%` 3-class)—showing that single-subject cross-lab calibration does not generalize across labs/tasks.

![Wakeman-Henson 16-Human Benchmarks, Paired Sensor Ridge, and Controls](../figures/fig2_wh16_and_baselines.png)

---

## Takeaways

| Finding | Concrete Result *(N = 62 Unseen Humans, 3 Datasets)* | Boundary / Caveat |
|---|---|---|
| **1. Virtual 19-ch Coordinate Readout** | Beats Meta Mean-Pool on **5 of 6 same-device cohorts** (`WH16 EEG 0.664→0.757`, `SINGSING EEG 0.605→0.687`, `SINGSING 4D-MEG 0.543→0.743`, `ds008861 EEG 0.488→0.536`, `ds008861 MEG 0.500→0.577`, all `p ≤ 5.3 × 10⁻⁴`) and beats time-only pooling on **4 of 6** (`p = 0.017` to `1.1 × 10⁻⁵`). | Honest null on WH16 Elekta MEG (`p = 0.35`), SINGSING EEG full-vs-time (`p = 0.21`), and `ds008861` EEG Periodicity (`p = 0.90`); requires dense/clinical live sensors (`≥19` ch). |
| **2. Cross-Channel Linear `EEG ↔ MEG` Alignment (`V19 + W_emb`)** | Recovers **`~85–100%` of the above-chance ceiling** on each dataset’s primary binary contrast across all 6 dataset × direction pairs (`WH16 ~100% / 92%`; `SINGSING 88% / ~100%`; held-out `ds008861` Vowelness `85% / 94%`) and outperforms **bidirectional `±20 ms` FIR sensor-space Ridge** on all 6 (`p = 3.1 × 10⁻⁵` to `0.0025` on 5/6; `ds008861 M→E` directional at raw `p = 0.030`, `p_Holm = 0.090`). | SINGSING motivated $W_{\text{emb}}$ (design-level in-sample); WH16 and held-out `ds008861` confirm generalization (`ds008861` win is on Vowelness only, with Periodicity/4-class null or marginal vs. FIR Ridge); requires unlabeled simultaneous training pairs; biophysical MNE inverse → EEG forward baseline untested; 1-subject cross-lab transfer failed (`0.552`). |

---

## Appendix: Exploratory Clinical Missing-Region & Wearable Notes (`NeuralBench`)

Separately from MEG↔EEG, we ran exploratory zero-shot missing-electrode tests on two official **NeuralBench** 19-ch clinical EEG datasets (`0%` subject/patient overlap verified across train/val/test windows):
- **`eeg/mental_arithmetic` (`Zyma2019`):** `21` train / `7` val / **`8` held-out test subjects** (binary ROC-AUC; **Intact 19-ch baseline:** Mean `0.850`, Spatial `0.857`).
- **`eeg/dementia_diagnosis` (`Miltiadous2023`, 3-class AD/FTD/HC):** `52` train / `18` val / **`18` held-out test patients** (**one-vs-rest macro ROC-AUC**; **Intact 19-ch baseline:** Mean `0.561`, Spatial `0.603`).

**Why this section is strictly exploratory:** With only `8` and `18` held-out individuals, AUC estimates are noisy enough that rankings across methods are unreliable—most clearly, several masked Dementia scores (`0.674–0.720`) fluctuate well *above* the intact 19-ch Dementia baseline (`0.561` Mean / `0.603` Spatial), and on Mental Math Missing Left Hemisphere the single comparison that survives Holm–Bonferroni correction against Perrin spherical splines (`Ghost-S 0.733 > Spline-S 0.625`, `p_Holm = 0.032`) still loses to simply dropping the missing channels (`DropMean = 0.812`). Comparing strictly within the same readout against all baselines including `DropMean`, `Ghost0V-Mean` beats `DropMean` on only 4/8 masks (and `Ghost0V-Spatial` beats `Spline-S` & `IDW-S` on 7/8 masks, 1/8 after Holm correction).

| Clinical Dataset & Contiguous Missing Region | Intact 19-ch *(M / S)* | Drop (`Mean`) | Perrin Spline *(M / S)* | IDW *(M / S)* | Implicit `0V` Ghost *(M / S)* | Raw / Holm $p$ *(Gh-S > Spl-S)* |
|---|---:|---:|---:|---:|---:|---:|
| **Mental Math** (`8` test) — Missing Left Hemi *(11 live)* | `0.850` / `0.857` | `0.812` | `0.691` / `0.625` | `0.719` / `0.647` | `0.813` / `0.733` | `0.004` / `0.032` |
| **Mental Math** — Missing Forehead *(4 live post.)* | `0.850` / `0.857` | `0.642` | `0.604` / `0.615` | `0.657` / `0.541` | `0.740` / `0.711` | `0.185` / `0.740` |
| **Mental Math** — Missing Right Hemi *(11 live)* | `0.850` / `0.857` | `0.842` | `0.848` / `0.888` | `0.826` / `0.807` | `0.844` / `0.904` | `0.732` / `1.000` |
| **Mental Math** — Missing Occipital *(5 live front.)* | `0.850` / `0.857` | `0.572` | `0.633` / `0.551` | `0.484` / `0.454` | `0.486` / `0.541` | `0.922` / `1.000` |
| **Dementia** (`18` test, OvR macro) — Missing Right Hemi | `0.561` / `0.603` | `0.625` | `0.527` / `0.584` | `0.586` / `0.583` | `0.569` / `0.720` | `0.044` / `0.310` |
| **Dementia** — Missing Forehead *(4 live post.)* | `0.561` / `0.603` | `0.558` | `0.418` / `0.468` | `0.488` / `0.500` | `0.691` / `0.674` | `0.070` / `0.417` |
| **Dementia** — Missing Left Hemi *(11 live)* | `0.561` / `0.603` | `0.579` | `0.522` / `0.570` | `0.526` / `0.585` | `0.552` / `0.690` | `0.084` / `0.418` |
| **Dementia** — Missing Occipital *(5 live front.)* | `0.561` / `0.603` | `0.572` | `0.530` / `0.508` | `0.533` / `0.540` | `0.463` / `0.550` | `0.710` / `1.000` |

*Wearable downgrade audit (`mental_arithmetic`, `8` test subjects):* Dropping missing wires (`DropMean`) outperforms zero-filling `11–15` ghost channels on `8-ch OpenBCI` / `4-ch Muse-2`. The pooled `8-ch` point estimate (`0.923`) exceeding intact `19-ch` (`0.850`) traces to one shorter outlier recording (`subj=31`, `n = 28` windows: `19-ch = 0.292` vs. `8-ch = 0.833`, ruled out as flipped labels because `8-ch` scores `0.833` on the exact same labels); across the 8 subjects, `19-ch` vs. `8-ch` shows no significant difference (`Wilcoxon p = 0.688`), and under 50–75% scattered interior dropout on Boston 60-ch EEG (`Exp 8B`), classical IDW still beats `0.000 V` ghost tokens (`66.1%` vs. `59.9%`; `54.2%` vs. `44.9%`).

![Experiment 8: Virtual Deep Probes and Broken-Cap Random Dropout Crossover](../figures/fig4_virtual_probes_and_dropout.png)

*All code (`src/ub_virtual_cap/`, `scripts/`), verified JSON results (`results/`), and figure generators are bundled in this repository.*
