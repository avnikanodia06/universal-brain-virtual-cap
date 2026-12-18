"""Unified LOSO benchmark runner for all 3 simultaneous MEG+EEG datasets (wh16, singsing, ds008861).

Runs the exact frozen pipeline:
  1. Per-subject feature extraction & caching (Meta Mean-Pool & Virtual 19-ch for both EEG and MEG)
  2. Bidirectional ±20 ms 9-lag FIR sensor-space Ridge baseline (MEG -> EEG and EEG -> MEG)
  3. Same-device 4-way Space-vs-Time readout ablation (Mean, Time-Only, Space-Only, Full Virtual 19-ch)
  4. Strict single-trial LOSO cross-device evaluation (EEG -> MEG and MEG -> EEG):
       Meta Unaligned, Unpaired CORAL, Bidirectional FIR Sensor Ridge,
       Mean-Pool + Q, Channel-Local V19 + Q, and Cross-Channel V19 + W_emb (fixed reg_mult=0.1).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ub_virtual_cap import (
    DEFAULT_FIR_LAGS,
    coral_align_stream,
    encode_mean,
    encode_virtual_19,
    fit_apply_cross_channel_ridge,
    fit_apply_fir_sensor_ridge,
    fit_orthogonal_q,
    load_ubm,
    summarize_across_subjects,
)
from ub_virtual_cap.alignment import align_sensors_to_template


def _task_labels(dataset: str, item: dict) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """Return {task_name: (y, mask, metric)} for a dataset item."""
    if dataset == "wh16":
        y_face = item["y_face"]
        y3 = item["y3"]
        return {
            "binary_auc": (y_face, np.ones(len(y_face), dtype=bool), "auc"),
            "bal3_acc": (y3, np.ones(len(y3), dtype=bool), "bal_acc"),
        }
    if dataset == "singsing":
        y3 = item["y3"]
        m_ls = y3 != 1
        return {
            "binary_auc": ((y3 == 2).astype(np.int64), m_ls, "auc"),
            "bal3_acc": (y3, np.ones(len(y3), dtype=bool), "bal_acc"),
        }
    if dataset == "ds008861":
        y4 = item["y4"]
        ones = np.ones(len(y4), dtype=bool)
        return {
            "vowelness_auc": (item["y_vowel"], ones, "auc"),
            "periodicity_auc": (item["y_periodic"], ones, "auc"),
            "bal4_acc": (y4, ones, "bal_acc"),
        }
    raise ValueError(f"Unknown dataset: {dataset}")


def extract_features(dataset: str, in_dir: Path, feat_dir: Path, release_dir: Path | None) -> list[str]:
    subs = sorted(p.stem for p in in_dir.glob("sub-*.pt"))
    if not subs:
        raise FileNotFoundError(f"No preprocessed sub-*.pt files in {in_dir}. Run scripts/prepare_dataset.py first.")
    feat_dir.mkdir(parents=True, exist_ok=True)
    missing = [s for s in subs if not (feat_dir / f"{s}.pt").exists()]
    if not missing:
        return subs

    model = load_ubm(release_dir)
    for s in missing:
        d = torch.load(in_dir / f"{s}.pt", map_location="cpu", weights_only=False)
        xe, pe = d["inputs"]["eeg"]["x"], d["inputs"]["eeg"]["channel_positions"]
        xm, pm = d["inputs"]["meg"]["x"], d["inputs"]["meg"]["channel_positions"]
        out = {
            "eeg_mean": encode_mean(model, xe, pe, "eeg"),
            "meg_mean": encode_mean(model, xm, pm, "meg"),
            "eeg_v19": encode_virtual_19(model, xe, pe, "eeg"),
            "meg_v19": encode_virtual_19(model, xm, pm, "meg"),
        }
        for k in ("y3", "y_face", "y_dev", "y4", "y_periodic", "y_vowel"):
            if k in d:
                out[k] = d[k].numpy()
        torch.save(out, feat_dir / f"{s}.pt")
        print(f"  [extracted] {dataset}/{s} (N={len(xe)})", flush=True)
    del model
    return subs


def compute_bidirectional_fir(
    dataset: str,
    subs: list[str],
    in_dir: Path,
    cache_dir: Path,
    release_dir: Path | None,
    direction: str,
) -> dict:
    """Compute ±20 ms 9-lag FIR sensor-space Ridge synthetic embeddings for direction ('MEG_to_EEG' or 'EEG_to_MEG')."""
    cache_pt = cache_dir / f"{dataset}_fir_{direction}.pt"
    if cache_pt.exists():
        return torch.load(cache_pt, map_location="cpu", weights_only=False)

    ref = torch.load(in_dir / f"{subs[0]}.pt", map_location="cpu", weights_only=False)
    ref_m = ref["inputs"]["meg"]["channel_positions"][0, :, :3].numpy()
    ref_e = ref["inputs"]["eeg"]["channel_positions"][0, :, :3].numpy()

    raw_m, raw_e, pos_m, pos_e = {}, {}, {}, {}
    for s in subs:
        d = torch.load(in_dir / f"{s}.pt", map_location="cpu", weights_only=False)
        xm = align_sensors_to_template(d["inputs"]["meg"]["x"].float().numpy(), d["inputs"]["meg"]["channel_positions"][0, :, :3].numpy(), ref_m)
        xe = align_sensors_to_template(d["inputs"]["eeg"]["x"].float().numpy(), d["inputs"]["eeg"]["channel_positions"][0, :, :3].numpy(), ref_e)
        raw_m[s] = xm - xm.mean(axis=-1, keepdims=True)
        raw_e[s] = xe - xe.mean(axis=-1, keepdims=True)
        pos_m[s] = ref["inputs"]["meg"]["channel_positions"][:1].expand(len(xm), -1, -1).contiguous()
        pos_e[s] = ref["inputs"]["eeg"]["channel_positions"][:1].expand(len(xe), -1, -1).contiguous()

    # For EEG_to_MEG transfer, we map held-out MEG waveforms -> synthetic EEG waveforms (and vice versa).
    src_is_meg = direction == "EEG_to_MEG"
    syn_mod = "eeg" if src_is_meg else "meg"
    model = load_ubm(release_dir)
    syn = {"mean": {}, "v19": {}, "recon_corr": {}}
    for te_s in subs:
        tr = [s for s in subs if s != te_s]
        x_tr = [raw_m[s] if src_is_meg else raw_e[s] for s in tr]
        y_tr = [raw_e[s] if src_is_meg else raw_m[s] for s in tr]
        x_te = raw_m[te_s] if src_is_meg else raw_e[te_s]
        y_te = raw_e[te_s] if src_is_meg else raw_m[te_s]

        y_hat = fit_apply_fir_sensor_ridge(x_tr, y_tr, x_te, lags=DEFAULT_FIR_LAGS, reg_mult=0.1)
        syn["recon_corr"][te_s] = round(float(np.corrcoef(y_hat.reshape(-1), y_te.reshape(-1))[0, 1]), 4)
        y_hat_n = (y_hat - y_hat.mean(axis=-1, keepdims=True)) / (y_hat.std(axis=-1, keepdims=True) + 1e-6)
        y_hat_t = torch.from_numpy(np.clip(y_hat_n, -20.0, 20.0).astype(np.float32))
        pos_t = pos_e[te_s] if src_is_meg else pos_m[te_s]
        syn["mean"][te_s] = encode_mean(model, y_hat_t, pos_t, syn_mod)
        syn["v19"][te_s] = encode_virtual_19(model, y_hat_t, pos_t, syn_mod)
        print(f"  [FIR {direction}] {dataset}/{te_s}: recon r={syn['recon_corr'][te_s]:.3f}", flush=True)
    del model
    torch.save(syn, cache_pt)
    return syn


def _fit_eval_tasks(dataset: str, data: dict, tr: list[str], te_s: str, z_tr: np.ndarray, z_te: np.ndarray) -> dict[str, float]:
    out = {}
    te_tasks = _task_labels(dataset, data[te_s])
    for tname, (y_te, m_te, metric) in te_tasks.items():
        y_tr = np.concatenate([_task_labels(dataset, data[s])[tname][0] for s in tr])
        m_tr = np.concatenate([_task_labels(dataset, data[s])[tname][1] for s in tr])
        clf = LogisticRegression(C=0.01, max_iter=300, tol=1e-3).fit(z_tr[m_tr], y_tr[m_tr])
        if metric == "auc":
            out[tname] = float(roc_auc_score(y_te[m_te], clf.predict_proba(z_te[m_te])[:, 1]))
        else:
            out[tname] = float(balanced_accuracy_score(y_te[m_te], clf.predict(z_te[m_te])))
    return out


def run_benchmark(dataset: str, data_dir: Path, release_dir: Path | None, out_json: Path, skip_fir: bool = False) -> dict:
    t0 = time.time()
    in_dir = data_dir / f"{dataset}_inputs"
    feat_dir = data_dir / f"{dataset}_feats"
    subs = extract_features(dataset, in_dir, feat_dir, release_dir)
    data = {s: torch.load(feat_dir / f"{s}.pt", map_location="cpu", weights_only=False) for s in subs}
    task_names = list(_task_labels(dataset, data[subs[0]]).keys())

    # 1. Same-device 4-way Space-vs-Time ablation
    ablation = {}
    for dev, km, kv in (("EEG", "eeg_mean", "eeg_v19"), ("MEG", "meg_mean", "meg_v19")):
        sc = {t: {m: {} for m in ("mean_1x768", "time_2x768", "space_19x768", "full_v19")} for t in task_names}
        for te_s in subs:
            tr = [s for s in subs if s != te_s]
            ftr = {
                "mean_1x768": np.concatenate([data[s][km] for s in tr]),
                "time_2x768": np.concatenate([data[s][kv].mean(axis=1).reshape(len(data[s][kv]), -1) for s in tr]),
                "space_19x768": np.concatenate([data[s][kv].mean(axis=2).reshape(len(data[s][kv]), -1) for s in tr]),
                "full_v19": np.concatenate([data[s][kv].reshape(len(data[s][kv]), -1) for s in tr]),
            }
            fte = {
                "mean_1x768": data[te_s][km],
                "time_2x768": data[te_s][kv].mean(axis=1).reshape(len(data[te_s][kv]), -1),
                "space_19x768": data[te_s][kv].mean(axis=2).reshape(len(data[te_s][kv]), -1),
                "full_v19": data[te_s][kv].reshape(len(data[te_s][kv]), -1),
            }
            for m in ftr:
                scaler = StandardScaler().fit(ftr[m])
                res = _fit_eval_tasks(dataset, data, tr, te_s, scaler.transform(ftr[m]), scaler.transform(fte[m]))
                for t, val in res.items():
                    sc[t][m][te_s] = val
        ablation[dev] = {
            t: {
                **{m: summarize_across_subjects(sc[t][m], None if m == "mean_1x768" else sc[t]["mean_1x768"]) for m in sc[t]},
                "full_vs_time": summarize_across_subjects(sc[t]["full_v19"], sc[t]["time_2x768"])["vs_ref"],
            }
            for t in task_names
        }

    # 2. Bidirectional Cross-Device LOSO
    cross_device = {}
    for direction, (k_sm, k_tm, k_sv, k_tv) in (
        ("EEG_to_MEG", ("eeg_mean", "meg_mean", "eeg_v19", "meg_v19")),
        ("MEG_to_EEG", ("meg_mean", "eeg_mean", "meg_v19", "eeg_v19")),
    ):
        syn_fir = None if skip_fir else compute_bidirectional_fir(dataset, subs, in_dir, data_dir, release_dir, direction)
        methods = [
            "oracle_same_target_mean",
            "oracle_same_target_v19",
            "meta_frozen_unaligned_mean",
            "meta_frozen_unaligned_v19",
            "unpaired_coral_mean",
            "unpaired_coral_v19",
            "mean_plus_loso_Q",
            "local_v19_plus_loso_Q",
            "cross_ch_v19_plus_W_emb",
        ]
        if syn_fir is not None:
            methods += ["fir_sensor_ridge_mean", "fir_sensor_ridge_v19"]

        scores = {t: {m: {} for m in methods} for t in task_names}
        for te_s in subs:
            tr = [s for s in subs if s != te_s]
            sm_tr = np.concatenate([data[s][k_sm] for s in tr])
            tm_tr, tm_te = np.concatenate([data[s][k_tm] for s in tr]), data[te_s][k_tm]
            sv_tr3 = np.concatenate([data[s][k_sv] for s in tr])
            tv_tr3, tv_te3 = np.concatenate([data[s][k_tv] for s in tr]), data[te_s][k_tv]
            sv_tr = sv_tr3.reshape(len(sv_tr3), -1)
            tv_tr, tv_te = tv_tr3.reshape(len(tv_tr3), -1), tv_te3.reshape(len(tv_te3), -1)

            def _record(mname: str, z_tr: np.ndarray, z_te: np.ndarray):
                for t, val in _fit_eval_tasks(dataset, data, tr, te_s, z_tr, z_te).items():
                    scores[t][mname][te_s] = val

            # Oracles
            sc_om = StandardScaler().fit(tm_tr)
            _record("oracle_same_target_mean", sc_om.transform(tm_tr), sc_om.transform(tm_te))
            sc_ov = StandardScaler().fit(tv_tr)
            _record("oracle_same_target_v19", sc_ov.transform(tv_tr), sc_ov.transform(tv_te))

            # Source scalers
            sc_sm = StandardScaler().fit(sm_tr)
            z_sm_tr = sc_sm.transform(sm_tr)
            sc_sv = StandardScaler().fit(sv_tr)
            z_sv_tr = sc_sv.transform(sv_tr)

            # Unaligned
            _record("meta_frozen_unaligned_mean", z_sm_tr, sc_sm.transform(tm_te))
            _record("meta_frozen_unaligned_v19", z_sv_tr, sc_sv.transform(tv_te))

            # CORAL
            tm_c_tr, tm_c_te = coral_align_stream(sm_tr, tm_tr, tm_te)
            _record("unpaired_coral_mean", z_sm_tr, StandardScaler().fit(tm_c_tr).transform(tm_c_te))
            tv_c_tr, tv_c_te = coral_align_stream(sv_tr3, tv_tr3, tv_te3)
            _record("unpaired_coral_v19", z_sv_tr, StandardScaler().fit(tv_c_tr.reshape(len(tv_c_tr), -1)).transform(tv_c_te.reshape(len(tv_c_te), -1)))

            # Mean-Pool + Q
            qm = fit_orthogonal_q(tm_tr, sm_tr)
            mu_tm = tm_tr.mean(0, keepdims=True)
            _record("mean_plus_loso_Q", z_sm_tr, StandardScaler().fit((tm_tr - mu_tm) @ qm).transform((tm_te - mu_tm) @ qm))

            # Local V19 + Q
            qv = fit_orthogonal_q(tv_tr3, sv_tr3)
            mu_tv3 = tv_tr3.mean(0, keepdims=True)
            fv_tr = ((tv_tr3 - mu_tv3) @ qv).reshape(len(tv_tr3), -1)
            fv_te = ((tv_te3 - mu_tv3) @ qv).reshape(len(tv_te3), -1)
            _record("local_v19_plus_loso_Q", z_sv_tr, StandardScaler().fit(fv_tr).transform(fv_te))

            # Cross-Channel V19 + W_emb (exact Cholesky dual Ridge, reg_mult=0.1)
            t_al_tr, t_al_te = fit_apply_cross_channel_ridge(z_sv_tr, tv_tr, tv_te, reg_mult=0.1)
            _record("cross_ch_v19_plus_W_emb", z_sv_tr, StandardScaler().fit(t_al_tr).transform(t_al_te))

            # Bidirectional ±20 ms FIR Sensor-Space Ridge
            if syn_fir is not None:
                syn_m_tr = np.concatenate([syn_fir["mean"][s] for s in tr])
                _record("fir_sensor_ridge_mean", z_sm_tr, StandardScaler().fit(syn_m_tr).transform(syn_fir["mean"][te_s]))
                syn_v_tr = np.concatenate([syn_fir["v19"][s].reshape(len(syn_fir["v19"][s]), -1) for s in tr])
                syn_v_te = syn_fir["v19"][te_s].reshape(len(syn_fir["v19"][te_s]), -1)
                _record("fir_sensor_ridge_v19", z_sv_tr, StandardScaler().fit(syn_v_tr).transform(syn_v_te))

        dir_out = {}
        for t in task_names:
            dir_out[t] = {
                m: summarize_across_subjects(scores[t][m], None if m == "meta_frozen_unaligned_mean" else scores[t]["meta_frozen_unaligned_mean"])
                for m in methods
            }
            dir_out[f"{t}_paired_tests"] = {
                "W_emb_vs_localQ": summarize_across_subjects(scores[t]["cross_ch_v19_plus_W_emb"], scores[t]["local_v19_plus_loso_Q"])["vs_ref"],
                "W_emb_vs_meanQ": summarize_across_subjects(scores[t]["cross_ch_v19_plus_W_emb"], scores[t]["mean_plus_loso_Q"])["vs_ref"],
                **({"W_emb_vs_FIR_v19": summarize_across_subjects(scores[t]["cross_ch_v19_plus_W_emb"], scores[t]["fir_sensor_ridge_v19"])["vs_ref"]} if syn_fir else {}),
            }
        cross_device[direction] = dir_out

    result = {
        "dataset": dataset,
        "n_subjects": len(subs),
        "subjects": subs,
        "space_vs_time_ablation": ablation,
        **cross_device,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(f"Saved {dataset} benchmark ({len(subs)} subjects) -> {out_json}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run frozen Virtual 19-ch + W_emb LOSO benchmark.")
    ap.add_argument("--dataset", required=True, choices=("wh16", "singsing", "ds008861"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--release-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-fir", action="store_true")
    args = ap.parse_args()
    out_path = args.out or Path("results") / f"{args.dataset}_reproduced.json"
    run_benchmark(args.dataset, args.data_dir, args.release_dir, out_path, skip_fir=args.skip_fir)


if __name__ == "__main__":
    main()
