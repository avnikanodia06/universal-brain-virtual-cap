"""Frozen Universal Brain wrapper: standard mean-pooling and zero-training Virtual 19-Channel readout."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

CANONICAL_19_NAMES: list[str] = [
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
    "T7", "C3", "CZ", "C4", "T8",
    "P7", "P3", "PZ", "P4", "P8",
    "O1", "O2",
]

# Standard International 10-20 scalp coordinates (meters, head RAS frame)
CANONICAL_19_POS: np.ndarray = np.array([
    [-0.027,  0.083, -0.003],
    [ 0.029,  0.084, -0.003],
    [-0.064,  0.044, -0.006],
    [-0.048,  0.059,  0.044],
    [ 0.000,  0.063,  0.061],
    [ 0.051,  0.060,  0.044],
    [ 0.068,  0.045, -0.006],
    [-0.081, -0.014, -0.008],
    [-0.065, -0.012,  0.064],
    [ 0.000, -0.011,  0.088],
    [ 0.067, -0.011,  0.064],
    [ 0.083, -0.013, -0.008],
    [-0.072, -0.066, -0.006],
    [-0.052, -0.075,  0.048],
    [ 0.000, -0.079,  0.069],
    [ 0.055, -0.075,  0.048],
    [ 0.074, -0.065, -0.006],
    [-0.029, -0.104,  0.006],
    [ 0.030, -0.104,  0.006],
], dtype=np.float32)


def load_ubm(release_dir: str | Path | None = None, modalities: tuple[str, ...] = ("meg", "eeg")):
    """Load frozen Meta FAIR universal-brain-base checkpoint from `release_dir` (or $UBM_RELEASE_DIR)."""
    from universal_brain.checkpoint import load_pretrained_model, resolve

    rel = Path(release_dir or os.environ.get("UBM_RELEASE_DIR", "")).expanduser()
    if not rel or not rel.exists():
        raise FileNotFoundError(
            "Universal Brain release directory not found. Pass --release-dir or set UBM_RELEASE_DIR."
        )
    ckpt, cfg = resolve(rel)
    model = load_pretrained_model(ckpt, cfg, modalities=modalities).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def embed_tokens(model, x: torch.Tensor, pos: torch.Tensor, modality: str) -> torch.Tensor:
    """Embed (B, C, T) signals + 3D sensor coordinates into packed encoder tokens (B, C*n_time, D)."""
    batch = {modality: x, "channel_positions": pos, f"{modality}_space_positions": pos}
    prep = model._embed(model._patchify_batch(batch))
    return model._prepare_encoder_sequence(prep).sequence


@torch.no_grad()
def encode_mean(
    model,
    x: torch.Tensor,
    pos: torch.Tensor,
    modality: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Meta standard mean-pool readout across all sensors and time patches -> (N, D)."""
    n_trials, n_ch, n_time_samples = x.shape
    n_patches = max(n_time_samples // 100, 1)
    dim = model.encoder_dim
    out = np.zeros((n_trials, dim), dtype=np.float32)
    for st in range(0, n_trials, batch_size):
        en = min(n_trials, st + batch_size)
        bsz = en - st
        seq = embed_tokens(model, x[st:en], pos[st:en], modality)
        h = model.encoder(model._append_register_tokens(seq), mask=None)
        if h.shape[0] == 1:
            h = h.reshape(bsz, -1, dim)
        out[st:en] = h[:, : n_ch * n_patches].mean(dim=1).float().cpu().numpy()
    return out


@torch.no_grad()
def encode_virtual_19(
    model,
    x: torch.Tensor,
    pos: torch.Tensor,
    modality: str,
    probe_xyz: np.ndarray = CANONICAL_19_POS,
    batch_size: int = 32,
) -> np.ndarray:
    """Zero-training Virtual 19-Channel readout -> (N, 19, n_patches, D).

    Appends 19 silent (0.000 V) EEG query tokens at canonical International 10-20 coordinates,
    runs one frozen forward pass, and returns only the 19 virtual readout token embeddings.
    Works identically for both live EEG and live MEG inputs of any sensor count/layout.
    """
    n_trials, n_ch, n_time_samples = x.shape
    n_patches = max(n_time_samples // 100, 1)
    n_probes = len(probe_xyz)
    dim = model.encoder_dim

    x_zero = torch.zeros((n_trials, n_probes, n_time_samples), dtype=torch.float32)
    p_probe = torch.from_numpy(probe_xyz).unsqueeze(0).expand(n_trials, -1, -1).contiguous()
    if modality == "eeg" and pos.shape[-1] > 3:
        pad = torch.zeros((n_trials, n_probes, pos.shape[-1] - 3), dtype=torch.float32)
        p_probe = torch.cat([p_probe, pad], dim=-1)

    out = np.zeros((n_trials, n_probes, n_patches, dim), dtype=np.float32)
    for st in range(0, n_trials, batch_size):
        en = min(n_trials, st + batch_size)
        bsz = en - st
        if modality == "eeg":
            x_cat = torch.cat([x[st:en], x_zero[st:en]], dim=1)
            p_cat = torch.cat([pos[st:en], p_probe[st:en]], dim=1)
            seq = embed_tokens(model, x_cat, p_cat, "eeg")
        else:
            seq_live = embed_tokens(model, x[st:en], pos[st:en], modality)
            seq_virt = embed_tokens(model, x_zero[st:en], p_probe[st:en], "eeg")
            seq = torch.cat([seq_live, seq_virt], dim=1)

        h = model.encoder(model._append_register_tokens(seq), mask=None)
        if h.shape[0] == 1:
            h = h.reshape(bsz, -1, dim)
        n_live_tok = n_ch * n_patches
        n_virt_tok = n_probes * n_patches
        out[st:en] = (
            h[:, n_live_tok : n_live_tok + n_virt_tok]
            .reshape(bsz, n_probes, n_patches, dim)
            .float()
            .cpu()
            .numpy()
        )
    return out
