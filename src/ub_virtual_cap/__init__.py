"""Minimal zero-training Virtual 19-Ch Readout & Cross-Channel Linear EEG <-> MEG Alignment for Universal Brain."""

from .alignment import (
    DEFAULT_FIR_LAGS,
    coral_align_stream,
    fit_apply_cross_channel_ridge,
    fit_apply_fir_sensor_ridge,
    fit_orthogonal_q,
)
from .encoder import (
    CANONICAL_19_NAMES,
    CANONICAL_19_POS,
    embed_tokens,
    encode_mean,
    encode_virtual_19,
    load_ubm,
)
from .stats import above_chance_margin, holm_bonferroni, summarize_across_subjects

__all__ = [
    "CANONICAL_19_NAMES",
    "CANONICAL_19_POS",
    "DEFAULT_FIR_LAGS",
    "above_chance_margin",
    "coral_align_stream",
    "embed_tokens",
    "encode_mean",
    "encode_virtual_19",
    "fit_apply_cross_channel_ridge",
    "fit_apply_fir_sensor_ridge",
    "fit_orthogonal_q",
    "holm_bonferroni",
    "load_ubm",
    "summarize_across_subjects",
]
