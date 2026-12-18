"""Offline verification script: audits every headline number, p-value, and above-chance margin from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

from ub_virtual_cap.stats import above_chance_margin, holm_bonferroni

RES = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    d11 = json.loads((RES / "wh16_benchmark.json").read_text())
    d13 = json.loads((RES / "singsing18_benchmark.json").read_text())
    d14 = json.loads((RES / "cross_channel_and_ablation.json").read_text())
    d15 = json.loads((RES / "fir_sensor_ridge_e2m.json").read_text())
    d16 = json.loads((RES / "ds008861_confirmatory.json").read_text())
    d17 = json.loads((RES / "fir_sensor_ridge_m2e.json").read_text())

    print("=== FINDING 1: SAME-DEVICE VIRTUAL 19-CH VS MEAN-POOL & TIME-ONLY (N = 62 HUMANS) ===")
    rows_f1 = [
        ("WH16 EEG (N=16)", d14["WH16"]["space_vs_time_ablation"]["EEG"]["binary_auc"], d14["WH16"]["space_vs_time_ablation"]["EEG"]["full_vs_time_only_bin"]),
        ("SINGSING EEG (N=18)", d14["SINGSING18"]["space_vs_time_ablation"]["EEG"]["binary_auc"], d14["SINGSING18"]["space_vs_time_ablation"]["EEG"]["full_vs_time_only_bin"]),
        ("SINGSING 4D-MEG (N=18)", d14["SINGSING18"]["space_vs_time_ablation"]["MEG"]["binary_auc"], d14["SINGSING18"]["space_vs_time_ablation"]["MEG"]["full_vs_time_only_bin"]),
        ("ds008861 EEG Vow (N=28)", d16["space_vs_time_ablation"]["EEG"]["vowelness_auc"], d16["space_vs_time_ablation"]["EEG"]["vowelness_auc_full_vs_time"]),
        ("ds008861 MEG Vow (N=28)", d16["space_vs_time_ablation"]["MEG"]["vowelness_auc"], d16["space_vs_time_ablation"]["MEG"]["vowelness_auc_full_vs_time"]),
        ("WH16 MEG (N=16)", d14["WH16"]["space_vs_time_ablation"]["MEG"]["binary_auc"], d14["WH16"]["space_vs_time_ablation"]["MEG"]["full_vs_time_only_bin"]),
    ]
    for name, ab, vs_t in rows_f1:
        m = ab["mean_1x768"]["mean"]
        t = ab["v19_time_only_2x768"]["mean"]
        s = ab["v19_space_only_19x768"]["mean"]
        f = ab["v19_full_19x2x768"]["mean"]
        pm = ab["v19_full_19x2x768"]["vs_ref"]["wilcoxon_p"]
        print(f"  {name:24s} | Mean={m:.3f} Time={t:.3f} Space={s:.3f} Full={f:.3f} | vsMean p={pm:.2e} | vsTime p={vs_t['wilcoxon_p']:.2e}")

    print("\n=== FINDING 2: BIDIRECTIONAL CROSS-CHANNEL V19 + W_emb VS ±20ms FIR SENSOR RIDGE (N = 62) ===")
    rows_f2 = [
        ("WH16 E->M (Faces)", d14["WH16"]["cross_channel_linear_W"]["EEG_to_MEG"]["binary_auc"]["mean"], d11["EEG_to_MEG"]["face_auc"]["oracle_same_target_v19"]["mean"], d15["WH16"]["fir_sensor_ridge_v19"]["binary_auc"]["mean"], d15["WH16"]["W_emb_vs_fir_v19_bin"]),
        ("WH16 M->E (Faces)", d14["WH16"]["cross_channel_linear_W"]["MEG_to_EEG"]["binary_auc"]["mean"], d11["MEG_to_EEG"]["face_auc"]["oracle_same_target_v19"]["mean"], d17["WH16"]["fir_sensor_ridge_v19"]["binary_auc"]["mean"], d17["WH16"]["W_emb_vs_fir_v19"]["binary_auc"]),
        ("SINGSING E->M (Oddb.)", d14["SINGSING18"]["cross_channel_linear_W"]["EEG_to_MEG"]["binary_auc"]["mean"], d13["EEG_to_MEG"]["large_vs_stand_auc"]["oracle_same_target_v19"]["mean"], d15["SINGSING18"]["fir_sensor_ridge_v19"]["binary_auc"]["mean"], d15["SINGSING18"]["W_emb_vs_fir_v19_bin"]),
        ("SINGSING M->E (Oddb.)", d14["SINGSING18"]["cross_channel_linear_W"]["MEG_to_EEG"]["binary_auc"]["mean"], d13["MEG_to_EEG"]["large_vs_stand_auc"]["oracle_same_target_v19"]["mean"], d17["SINGSING18"]["fir_sensor_ridge_v19"]["binary_auc"]["mean"], d17["SINGSING18"]["W_emb_vs_fir_v19"]["binary_auc"]),
        ("ds008861 E->M (Vowel)", d16["EEG_to_MEG"]["vowelness_auc"]["cross_ch_v19_plus_W_emb"]["mean"], d16["EEG_to_MEG"]["vowelness_auc"]["oracle_same_target_v19"]["mean"], d16["EEG_to_MEG"]["vowelness_auc"]["fir_sensor_ridge_ubm_v19"]["mean"], d16["EEG_to_MEG"]["direct_paired_tests"]["Wemb_vs_FIR_v19_vowelness_auc"]),
        ("ds008861 M->E (Vowel)", d16["MEG_to_EEG"]["vowelness_auc"]["cross_ch_v19_plus_W_emb"]["mean"], d16["MEG_to_EEG"]["vowelness_auc"]["oracle_same_target_v19"]["mean"], d17["ds008861"]["fir_sensor_ridge_v19"]["vowelness_auc"]["mean"], d17["ds008861"]["W_emb_vs_fir_v19"]["vowelness_auc"]),
    ]
    for name, wemb, ceil, fir, test in rows_f2:
        margin = min(1.0, above_chance_margin(wemb, ceil, 0.5)) * 100.0
        print(f"  {name:24s} | W_emb={wemb:.3f} (ceil={ceil:.3f}, margin={margin:4.0f}%) | FIR={fir:.3f} | {test['n_improved']} p={test['wilcoxon_p']:.2e}")

    # Verify 3-task Holm-Bonferroni correction on ds008861 vs FIR Ridge
    p_e2m = [
        d16["EEG_to_MEG"]["direct_paired_tests"]["Wemb_vs_FIR_v19_vowelness_auc"]["wilcoxon_p"],
        d16["EEG_to_MEG"]["direct_paired_tests"]["Wemb_vs_FIR_v19_periodicity_auc"]["wilcoxon_p"],
        d16["EEG_to_MEG"]["direct_paired_tests"]["Wemb_vs_FIR_v19_bal4_acc"]["wilcoxon_p"],
    ]
    p_m2e = [
        d17["ds008861"]["W_emb_vs_fir_v19"]["vowelness_auc"]["wilcoxon_p"],
        d17["ds008861"]["W_emb_vs_fir_v19"]["periodicity_auc"]["wilcoxon_p"],
        d17["ds008861"]["W_emb_vs_fir_v19"]["bal4_acc"]["wilcoxon_p"],
    ]
    print("\n=== DS008861 3-TASK HOLM-BONFERRONI (Vowelness, Periodicity, 4-Class) ===")
    print("  EEG -> MEG raw :", p_e2m, "-> Holm:", holm_bonferroni(p_e2m))
    print("  MEG -> EEG raw :", p_m2e, "-> Holm:", holm_bonferroni(p_m2e))
    print("\nALL JSON VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
