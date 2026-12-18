"""Reproduce Figure 1 (Three-Dataset N=62 Validation) directly from bundled results/*.json."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RES = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"


def make_fig1() -> Path:
    d11 = json.loads((RES / "wh16_benchmark.json").read_text())
    d13 = json.loads((RES / "singsing18_benchmark.json").read_text())
    d14 = json.loads((RES / "cross_channel_and_ablation.json").read_text())
    d15 = json.loads((RES / "fir_sensor_ridge_e2m.json").read_text())
    d16 = json.loads((RES / "ds008861_confirmatory.json").read_text())
    d17 = json.loads((RES / "fir_sensor_ridge_m2e.json").read_text())

    C_BLUE, C_ORANGE, C_AQUA, C_VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
    C_GRAY_DK, C_GRAY_MD, C_GRAY_LT = "#666666", "#9c9c9c", "#cccccc"
    INK, SUBINK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.9,
        "xtick.color": SUBINK,
        "ytick.color": SUBINK,
        "text.color": INK,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 6.2), gridspec_kw={"width_ratios": [1.18, 0.80, 1.48]})
    plt.subplots_adjust(left=0.044, right=0.988, top=0.80, bottom=0.22, wspace=0.23)

    # Panel A: Space-vs-Time Same-Device Readout Ablation (All 3 Datasets)
    ax = axes[0]
    groups = [
        ("WH16\nEEG\n(N=16)", d14["WH16"]["space_vs_time_ablation"]["EEG"]["binary_auc"], 16, "vs Time\np=1.5e-4"),
        ("SINGSING\nEEG\n(N=18)", d14["SINGSING18"]["space_vs_time_ablation"]["EEG"]["binary_auc"], 18, "vs Mean\np=7.6e-5"),
        ("SINGSING\n4D-MEG\n(N=18)", d14["SINGSING18"]["space_vs_time_ablation"]["MEG"]["binary_auc"], 18, "vs Time\np=1.5e-5"),
        ("ds008861*\nEEG\n(N=28)", d16["space_vs_time_ablation"]["EEG"]["vowelness_auc"], 28, "vs Time\np=0.017"),
        ("ds008861*\nMEG\n(N=28)", d16["space_vs_time_ablation"]["MEG"]["vowelness_auc"], 28, "vs Time\np=1.1e-5"),
        ("WH16\nMEG\n(N=16)", d14["WH16"]["space_vs_time_ablation"]["MEG"]["binary_auc"], 16, "n.s.\n(p=0.46)"),
    ]
    keys = ["mean_1x768", "v19_time_only_2x768", "v19_space_only_19x768", "v19_full_19x2x768"]
    labels = ["Mean-Pool (1×768)", "Time-Only (2×768)", "Space-Only (19×768)", "Full Virtual 19-ch"]
    colors = [C_GRAY_LT, C_GRAY_MD, C_AQUA, C_BLUE]

    x = np.arange(len(groups))
    w = 0.19
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.50, color=AXIS, linewidth=1.0, zorder=1)
    for i, (k, lab, col) in enumerate(zip(keys, labels, colors)):
        vals = [g[1][k]["mean"] for g in groups]
        sems = [g[1][k]["sd"] / np.sqrt(g[2]) for g in groups]
        bars = ax.bar(
            x + (i - 1.5) * (w + 0.010), vals, width=w, color=col,
            edgecolor="#ffffff", linewidth=0.9, yerr=sems,
            error_kw={"ecolor": INK, "elinewidth": 0.9, "capsize": 1.8, "alpha": 0.7},
            label=lab, zorder=3,
        )
        if k == "v19_full_19x2x768":
            for gi_b, (bx, v, se) in enumerate(zip(bars, vals, sems)):
                ax.text(bx.get_x() + bx.get_width() / 2, v + se + 0.007, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
                ax.text(gi_b, v + se + 0.032, groups[gi_b][3], ha="center", va="bottom", fontsize=7.0,
                        fontweight="bold" if gi_b in (2, 4) else "normal", color=INK if gi_b in (2, 4) else SUBINK)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.8, color=INK)
    ax.set_ylim(0.45, 0.855)
    ax.set_ylabel("Same-Device Held-Out ROC-AUC (± SEM)", fontsize=9.0, color=INK)
    ax.set_title("A. Same-Device Readout: Space vs. Time (N = 62)", fontsize=10.1, fontweight="bold", loc="left", pad=10, color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="lower left", bbox_to_anchor=(0.0, -0.32))

    # Panel B: SINGSING Per-Channel Decoding AUCs
    ax = axes[1]
    topo = d14["SINGSING18"]["topography"]
    ch_map = {c: (e, m) for c, e, m in zip(topo["channels"], topo["eeg_mean_auc"], topo["meg_mean_auc"])}
    sel_chs = ["FZ", "CZ", "PZ", "O2", "O1", "T7", "C4", "P7", "T8", "C3", "P3"]
    eeg_vals = [ch_map[c][0] for c in sel_chs]
    meg_vals = [ch_map[c][1] for c in sel_chs]
    y_pos = np.arange(len(sel_chs))

    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(2.5, color=AXIS, linewidth=0.9, zorder=1)
    for yp, ev, mv in zip(y_pos, eeg_vals, meg_vals):
        ax.plot([mv, ev], [yp, yp], color=AXIS, linewidth=1.5, zorder=2)
    ax.scatter(eeg_vals, y_pos, s=52, color=C_AQUA, edgecolors="#ffffff", linewidth=1.1, label="64-ch EEG (per-ch AUC)", zorder=4)
    ax.scatter(meg_vals, y_pos, s=52, color=C_ORANGE, edgecolors="#ffffff", linewidth=1.1, label="241-mag 4D-MEG (per-ch AUC)", zorder=4)
    ax.text(0.510, 1.0, "Midline:\n4D-MEG\nminimum", fontsize=7.3, color=SUBINK, va="center", ha="left")
    ax.text(0.510, 6.2, "Bilateral\nflanks", fontsize=7.3, color=SUBINK, va="center", ha="left")
    ax.text(0.510, 9.7, f"Per-ch AUC corr:\nSINGSING r = {topo['spatial_corr_r']:.2f}\nElekta WH r = {d14['WH16']['topography']['spatial_corr_r']:.2f}",
            fontsize=7.2, color=INK, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#f9f9f9", edgecolor=AXIS, linewidth=0.8))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sel_chs, fontsize=8.0, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.502, 0.720)
    ax.set_xlabel("Single-Channel LargeDev AUC (N = 18)", fontsize=8.8, color=INK)
    ax.set_title("B. SINGSING Per-Ch AUCs (Consistent w/ 90° Shift)", fontsize=9.8, fontweight="bold", loc="left", pad=10, color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=1, loc="lower left", bbox_to_anchor=(0.0, -0.32))

    # Panel C: Bidirectional Cross-Device Transfer Across All 3 Datasets
    ax = axes[2]
    cd_groups = [
        ("WH16 (N=16)\nEEG → MEG\n(Out-of-sample)", {
            "un": d11["EEG_to_MEG"]["face_auc"]["meta_frozen_unaligned_mean"],
            "fir": d15["WH16"]["fir_sensor_ridge_v19"]["binary_auc"],
            "mq": d11["EEG_to_MEG"]["face_auc"]["mean_plus_loso_Q"],
            "lq": d11["EEG_to_MEG"]["face_auc"]["virtual19_plus_loso_Q"],
            "cc": d14["WH16"]["cross_channel_linear_W"]["EEG_to_MEG"]["binary_auc"],
            "ceil": d11["EEG_to_MEG"]["face_auc"]["oracle_same_target_v19"]["mean"],
            "n": 16, "sig": "16/16 vs FIR\np=3.1e-5",
        }),
        ("WH16 (N=16)\nMEG → EEG\n(Out-of-sample)", {
            "un": d11["MEG_to_EEG"]["face_auc"]["meta_frozen_unaligned_mean"],
            "fir": d17["WH16"]["fir_sensor_ridge_v19"]["binary_auc"],
            "mq": d11["MEG_to_EEG"]["face_auc"]["mean_plus_loso_Q"],
            "lq": d11["MEG_to_EEG"]["face_auc"]["virtual19_plus_loso_Q"],
            "cc": d14["WH16"]["cross_channel_linear_W"]["MEG_to_EEG"]["binary_auc"],
            "ceil": d11["MEG_to_EEG"]["face_auc"]["oracle_same_target_v19"]["mean"],
            "n": 16, "sig": "16/16 vs FIR\np=3.1e-5",
        }),
        ("SINGSING (N=18)\nEEG → MEG\n(Design-motiv.)", {
            "un": d13["EEG_to_MEG"]["large_vs_stand_auc"]["meta_frozen_unaligned_mean"],
            "fir": d15["SINGSING18"]["fir_sensor_ridge_v19"]["binary_auc"],
            "mq": d13["EEG_to_MEG"]["large_vs_stand_auc"]["mean_plus_loso_Q"],
            "lq": d13["EEG_to_MEG"]["large_vs_stand_auc"]["virtual19_plus_loso_Q"],
            "cc": d14["SINGSING18"]["cross_channel_linear_W"]["EEG_to_MEG"]["binary_auc"],
            "ceil": d13["EEG_to_MEG"]["large_vs_stand_auc"]["oracle_same_target_v19"]["mean"],
            "n": 18, "sig": "17/18 vs FIR\np=1.5e-5",
        }),
        ("SINGSING (N=18)\nMEG → EEG\n(Design-motiv.)", {
            "un": d13["MEG_to_EEG"]["large_vs_stand_auc"]["meta_frozen_unaligned_mean"],
            "fir": d17["SINGSING18"]["fir_sensor_ridge_v19"]["binary_auc"],
            "mq": d13["MEG_to_EEG"]["large_vs_stand_auc"]["mean_plus_loso_Q"],
            "lq": d13["MEG_to_EEG"]["large_vs_stand_auc"]["virtual19_plus_loso_Q"],
            "cc": d14["SINGSING18"]["cross_channel_linear_W"]["MEG_to_EEG"]["binary_auc"],
            "ceil": d13["MEG_to_EEG"]["large_vs_stand_auc"]["oracle_same_target_v19"]["mean"],
            "n": 18, "sig": "17/18 vs FIR\np=5.3e-4",
        }),
        ("ds008861*\nEEG → MEG\n(N=28, Conf.)", {
            "un": d16["EEG_to_MEG"]["vowelness_auc"]["meta_frozen_unaligned_mean"],
            "fir": d16["EEG_to_MEG"]["vowelness_auc"]["fir_sensor_ridge_ubm_v19"],
            "mq": d16["EEG_to_MEG"]["vowelness_auc"]["mean_plus_loso_Q"],
            "lq": d16["EEG_to_MEG"]["vowelness_auc"]["local_v19_plus_loso_Q"],
            "cc": d16["EEG_to_MEG"]["vowelness_auc"]["cross_ch_v19_plus_W_emb"],
            "ceil": d16["EEG_to_MEG"]["vowelness_auc"]["oracle_same_target_v19"]["mean"],
            "n": 28, "sig": "20/28 vs FIR\np_Holm=0.0074",
        }),
        ("ds008861*\nMEG → EEG\n(N=28, Conf.)", {
            "un": d16["MEG_to_EEG"]["vowelness_auc"]["meta_frozen_unaligned_mean"],
            "fir": d17["ds008861"]["fir_sensor_ridge_v19"]["vowelness_auc"],
            "mq": d16["MEG_to_EEG"]["vowelness_auc"]["mean_plus_loso_Q"],
            "lq": d16["MEG_to_EEG"]["vowelness_auc"]["local_v19_plus_loso_Q"],
            "cc": d16["MEG_to_EEG"]["vowelness_auc"]["cross_ch_v19_plus_W_emb"],
            "ceil": d16["MEG_to_EEG"]["vowelness_auc"]["oracle_same_target_v19"]["mean"],
            "n": 28, "sig": "18/28 vs FIR\np_Holm=0.090",
        }),
    ]
    m_spec = [
        ("un", "Meta Unaligned", C_GRAY_LT),
        ("fir", "±20ms FIR Sensor Ridge", C_VIOLET),
        ("mq", "Mean-Pool + Q", C_GRAY_DK),
        ("lq", "Local V19 + Q", C_ORANGE),
        ("cc", "Cross-Ch V19 + W_emb", C_BLUE),
    ]
    x = np.arange(len(cd_groups))
    w = 0.145
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.50, color=AXIS, linewidth=1.0, zorder=1)
    ax.axvspan(3.52, 5.48, color="#f3f7fd", zorder=0)

    for mi, (mk, mlab, mcol) in enumerate(m_spec):
        xs = [gi + (mi - 2.0) * (w + 0.008) for gi in range(len(cd_groups))]
        vals = [gd[mk]["mean"] for _, gd in cd_groups]
        sems = [gd[mk]["sd"] / np.sqrt(gd["n"]) for _, gd in cd_groups]
        bars = ax.bar(
            xs, vals, width=w, color=mcol, edgecolor="#ffffff", linewidth=0.9,
            yerr=sems, error_kw={"ecolor": INK, "elinewidth": 0.9, "capsize": 1.6, "alpha": 0.7},
            label=mlab, zorder=3,
        )
        if mk == "cc":
            for gi_b, (bx, v, se) in enumerate(zip(bars, vals, sems)):
                c_val = cd_groups[gi_b][1]["ceil"]
                y_txt = max(v + se, c_val) + 0.009
                ax.text(bx.get_x() + bx.get_width() / 2, y_txt, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
                ax.text(gi_b, y_txt + 0.028, cd_groups[gi_b][1]["sig"], ha="center", va="bottom", fontsize=6.9,
                        fontweight="bold" if gi_b in (0, 2, 4) else "normal", color=INK if gi_b in (0, 2, 4) else SUBINK)

    for gi, (_, gd) in enumerate(cd_groups):
        ax.plot([gi - 0.39, gi + 0.39], [gd["ceil"], gd["ceil"]], color=INK, linestyle="--", linewidth=1.2, zorder=4,
                label="Same-Device V19 Ceiling" if gi == 0 else None)

    ax.text(4.5, 0.850, "Held-Out Confirmatory\n(Frozen Pipeline)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in cd_groups], fontsize=7.4, color=INK)
    ax.set_ylim(0.45, 0.865)
    ax.set_ylabel("Zero-Shot Cross-Device ROC-AUC (± SEM)", fontsize=9.0, color=INK)
    ax.set_title("C. Cross-Device EEG ↔ MEG Across 3 Datasets (N = 62 Humans)", fontsize=10.1, fontweight="bold", loc="left", pad=10, color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.6, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, -0.32))

    fig.suptitle(
        "Three-Dataset Validation (N = 62 Unseen Humans, 8,393 Trials): Virtual 19-Ch Readouts & Cross-Channel Linear EEG ↔ MEG Alignment",
        fontsize=12.4, fontweight="bold", y=0.955, color=INK,
    )
    fig.text(
        0.5, 0.898,
        "WH16 Visual Faces (N = 16, Elekta)  ×  SINGSING Auditory Oddball (N = 18, 4D-BTi)  ×  *ds008861 Speech-Like Vowels Confirmatory (N = 28, Elekta)",
        ha="center", fontsize=9.1, color=SUBINK,
    )

    out_path = FIG_DIR / "fig1_three_dataset_validation.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


if __name__ == "__main__":
    make_fig1()
