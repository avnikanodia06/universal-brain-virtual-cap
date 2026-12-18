"""Unsupervised cross-device alignment methods and paired FIR sensor-space Ridge baseline."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg import svd as scipy_svd

DEFAULT_FIR_LAGS: list[int] = [-4, -3, -2, -1, 0, 1, 2, 3, 4]  # ±20 ms at 200 Hz


def fit_orthogonal_q(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Closed-form orthogonal Procrustes rotation Q in O(D) mapping target -> source (unsupervised)."""
    a = target.reshape(-1, target.shape[-1]).astype(np.float64)
    b = source.reshape(-1, source.shape[-1]).astype(np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    a = a / (np.sqrt(np.mean(a ** 2)) + 1e-8)
    b = b / (np.sqrt(np.mean(b ** 2)) + 1e-8)
    cov = np.nan_to_num((a.T @ b) / max(len(a), 1))
    u, _, vt = scipy_svd(cov, full_matrices=False, lapack_driver="gesvd")
    return (u @ vt).astype(np.float32)


def coral_align_stream(
    source_tr: np.ndarray,
    target_tr: np.ndarray,
    target_te: np.ndarray,
    reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpaired CORAL covariance alignment (strict single-trial streaming: zero test-subject stats)."""
    d = source_tr.shape[-1]
    sf = (source_tr - source_tr.mean(0, keepdims=True)).reshape(-1, d).astype(np.float64)
    tf = (target_tr - target_tr.mean(0, keepdims=True)).reshape(-1, d).astype(np.float64)
    cs = (sf.T @ sf) / len(sf) + reg * np.eye(d)
    ct = (tf.T @ tf) / len(tf) + reg * np.eye(d)
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    cs_half = (vs * np.sqrt(np.maximum(es, 1e-8))[None, :]) @ vs.T
    ct_invhalf = (vt * (1.0 / np.sqrt(np.maximum(et, 1e-8)))[None, :]) @ vt.T
    w = (ct_invhalf @ cs_half).astype(np.float32)
    mu_t = target_tr.mean(0, keepdims=True)
    return (target_tr - mu_t) @ w, (target_te - mu_t) @ w


def fit_apply_cross_channel_ridge(
    source_tr_norm: np.ndarray,
    target_tr: np.ndarray,
    target_te: np.ndarray,
    reg_mult: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised Cross-Channel Linear Alignment (W_emb) in exact dual form via Cholesky.

    Maps flattened target Virtual 19-ch embeddings (N, 29184) into normalized source space
    using unlabeled paired training trials only (strict single-trial streaming, zero labels).
    """
    t_tr = target_tr.reshape(len(target_tr), -1).astype(np.float32)
    t_te = target_te.reshape(len(target_te), -1).astype(np.float32)
    sn = source_tr_norm.astype(np.float32)

    mu_t = t_tr.mean(axis=0, keepdims=True)
    sd_t = t_tr.std(axis=0, keepdims=True) + 1e-6
    tn = (t_tr - mu_t) / sd_t
    tten = (t_te - mu_t) / sd_t

    k_tr = tn @ tn.T
    lam = np.float32(reg_mult * float(np.trace(k_tr) / len(k_tr)))
    k_tr[np.diag_indices_from(k_tr)] += lam
    c_fac = cho_factor(k_tr, overwrite_a=True, check_finite=False)
    alpha = cho_solve(c_fac, sn, check_finite=False)

    # Exact identity: K_tr @ alpha = (K_tr + lam*I) @ alpha - lam*alpha = sn - lam*alpha
    t_aligned_tr = sn - lam * alpha
    t_aligned_te = (tten @ tn.T) @ alpha
    return t_aligned_tr, t_aligned_te


def align_sensors_to_template(x_nct: np.ndarray, xyz: np.ndarray, template_xyz: np.ndarray) -> np.ndarray:
    """Nearest-neighbor 3D sensor alignment when subjects differ slightly in channel count."""
    if len(xyz) == len(template_xyz) and np.allclose(xyz, template_xyz, atol=1e-2):
        return x_nct
    idx = np.argmin(np.linalg.norm(template_xyz[:, None, :] - xyz[None, :, :], axis=-1), axis=1)
    return x_nct[:, idx, :]


def build_lagged_matrix(x_nct: np.ndarray, lags: list[int] = DEFAULT_FIR_LAGS) -> np.ndarray:
    """Build multi-lag FIR design matrix of shape (N * T_valid, len(lags) * C)."""
    n_trials, n_ch, n_t = x_nct.shape
    max_lag = max(abs(l) for l in lags)
    t_val = n_t - 2 * max_lag
    blocks = [
        x_nct[:, :, max_lag + l : max_lag + l + t_val].transpose(0, 2, 1).reshape(n_trials * t_val, n_ch)
        for l in lags
    ]
    return np.concatenate(blocks, axis=1).astype(np.float64)


def predict_lagged(x_nct: np.ndarray, w_fir: np.ndarray, lags: list[int] = DEFAULT_FIR_LAGS) -> np.ndarray:
    """Apply FIR filter W (len(lags)*C_in, C_out) to x_nct (N, C_in, T) with edge padding."""
    max_lag = max(abs(l) for l in lags)
    n_t = x_nct.shape[-1]
    x_pad = np.pad(x_nct, ((0, 0), (0, 0), (max_lag, max_lag)), mode="edge")
    blocks = [x_pad[:, :, max_lag + l : max_lag + l + n_t].transpose(0, 2, 1) for l in lags]
    x_lag = np.concatenate(blocks, axis=2).astype(np.float32)
    return np.einsum("ntd,de->net", x_lag, w_fir.astype(np.float32))


def fit_apply_fir_sensor_ridge(
    x_tr_list: list[np.ndarray],
    y_tr_list: list[np.ndarray],
    x_te: np.ndarray,
    lags: list[int] = DEFAULT_FIR_LAGS,
    reg_mult: float = 0.1,
) -> np.ndarray:
    """Fit ±20 ms multi-lag FIR Ridge from raw input waveforms -> raw target waveforms and predict x_te."""
    max_lag = max(abs(l) for l in lags)
    c_in = x_tr_list[0].shape[1]
    c_out = y_tr_list[0].shape[1]
    d_lag = len(lags) * c_in

    xtx = np.zeros((d_lag, d_lag), dtype=np.float64)
    xty = np.zeros((d_lag, c_out), dtype=np.float64)
    n_tot = 0
    for xm, ym in zip(x_tr_list, y_tr_list):
        xl = build_lagged_matrix(xm, lags)
        n_t = ym.shape[-1]
        yv = ym[:, :, max_lag : n_t - max_lag].transpose(0, 2, 1).reshape(-1, c_out).astype(np.float64)
        xtx += xl.T @ xl
        xty += xl.T @ yv
        n_tot += len(xl)

    cxx = xtx / n_tot
    cxy = xty / n_tot
    scale = float(np.trace(cxx) / d_lag)
    w_fir = np.linalg.solve(cxx + reg_mult * scale * np.eye(d_lag), cxy)
    return predict_lagged(x_te, w_fir, lags)
