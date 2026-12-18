"""Unified OpenNeuro S3 fetcher and offline MNE/UBM preprocessor for all 3 simultaneous MEG+EEG datasets.

Datasets supported:
  - `wh16`     : OpenNeuro ds000117 (Wakeman-Henson, N=16, Elekta 306-ch MEG + 70-ch EEG, Visual Faces)
  - `singsing` : OpenNeuro ds006629 (SINGSING, N=18 valid, 4D-BTi 241-mag MEG + 64-ch EEG, Auditory Oddball)
  - `ds008861` : OpenNeuro ds008861 (Speech-Like Vowels, N=28 valid, Elekta 306-ch MEG + 57/60-ch EEG)
"""
from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import mne
import numpy as np
import torch

S3_ROOT = "https://s3.amazonaws.com/openneuro.org"

DATASET_SPECS: dict[str, dict] = {
    "wh16": {
        "openneuro_id": "ds000117",
        "subjects": [f"sub-{i:02d}" for i in range(1, 17)],
        "rel_prefix": lambda s: f"{s}/ses-meg/meg/{s}_ses-meg_task-facerecognition_run-01",
    },
    "singsing": {
        "openneuro_id": "ds006629",
        # sub-06 excluded upstream due to a truncated 2.6 KB .fif file on OpenNeuro
        "subjects": [
            "sub-01", "sub-02", "sub-04", "sub-05", "sub-07", "sub-08", "sub-09",
            "sub-10", "sub-11", "sub-12", "sub-14", "sub-15", "sub-16", "sub-17",
            "sub-18", "sub-19", "sub-20", "sub-21",
        ],
        "rel_prefix": lambda s: f"{s}/meg/{s}_task-MMNHCS_run-0",
    },
    "ds008861": {
        "openneuro_id": "ds008861",
        # sub-G011 and sub-G014 excluded upfront because EEGChannelCount == 0
        "subjects": [
            "sub-G002", "sub-G003", "sub-G004", "sub-G005", "sub-G006", "sub-G008", "sub-G009",
            "sub-G010", "sub-G012", "sub-G013", "sub-G015", "sub-G016", "sub-G017", "sub-G018",
            "sub-G020", "sub-G021", "sub-G022", "sub-G023", "sub-G024", "sub-G025", "sub-G026",
            "sub-G027", "sub-G028", "sub-G029", "sub-G030", "sub-G031", "sub-G032", "sub-G033",
        ],
        "rel_prefix": lambda s: f"{s}/ses-vowels/meg/{s}_ses-vowels_task-ignored_run-01",
    },
}

_WH_TRIAL_MAP = {
    "IniFF": (0, 1), "ImmFF": (0, 1), "DelFF": (0, 1),
    "IniUF": (1, 1), "ImmUF": (1, 1), "DelUF": (1, 1),
    "IniSF": (2, 0), "ImmSF": (2, 0), "DelSF": (2, 0),
}
_VOWEL_CLASS_MAP = {"pv": 0, "nv": 1, "pn": 2, "nn": 3}


def _uniform_subsample(arr: list[float], k: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) <= k:
        return a
    return a[np.linspace(0, len(a) - 1, k, dtype=int)]


def download_subject(dataset: str, sub: str, raw_dir: Path) -> tuple[Path, Path]:
    """Download one subject's raw `_events.tsv` and `_meg.fif` from OpenNeuro S3."""
    spec = DATASET_SPECS[dataset]
    prefix = f"{S3_ROOT}/{spec['openneuro_id']}/{spec['rel_prefix'](sub)}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("_events.tsv", "_meg.fif"):
        dst = raw_dir / f"{sub}{ext}"
        if not (dst.exists() and dst.stat().st_size > 0):
            tmp = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(prefix + ext, headers={"User-Agent": "ub-virtual-cap/0.1"})
            with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(4 * 1024 * 1024):
                    out.write(chunk)
            tmp.rename(dst)
        paths.append(dst)
    return paths[0], paths[1]


def parse_events(dataset: str, tsv_path: Path, max_t: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract balanced, contamination-free 1.0s trial onsets and labels for `dataset`."""
    if dataset == "wh16":
        onsets, y3, y_face = [], [], []
        with open(tsv_path, "r") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                tt = r["trial_type"].strip()
                if tt in _WH_TRIAL_MAP:
                    t = float(r["onset"])
                    if 0.5 <= t <= max_t - 1.2:
                        c3, cf = _WH_TRIAL_MAP[tt]
                        onsets.append(t)
                        y3.append(c3)
                        y_face.append(cf)
        return np.asarray(onsets, np.float64), {
            "y3": np.asarray(y3, np.int64),
            "y_face": np.asarray(y_face, np.int64),
        }

    if dataset == "singsing":
        rows = []
        with open(tsv_path, "r") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                tt = r["trial_type"].strip()
                t = float(r["onset"])
                if 0.5 <= t <= max_t - 1.2 and tt in ("Stand", "Inter dev", "Large dev"):
                    rows.append((t, tt))
        clean_stand, inter_dev, large_dev = [], [], []
        for i, (t, tt) in enumerate(rows):
            nxt_tt = rows[i + 1][1] if i + 1 < len(rows) else "Stand"
            nxt_dt = (rows[i + 1][0] - t) if i + 1 < len(rows) else 9.9
            if tt == "Stand" and (nxt_tt == "Stand" or nxt_dt >= 1.05):
                clean_stand.append(t)
            elif tt == "Inter dev":
                inter_dev.append(t)
            elif tt == "Large dev":
                large_dev.append(t)
        s0 = _uniform_subsample(clean_stand, 60)
        s1 = _uniform_subsample(inter_dev, 60)
        s2 = _uniform_subsample(large_dev, 60)
        onsets = np.concatenate([s0, s1, s2])
        y3 = np.concatenate([np.zeros(len(s0), np.int64), np.ones(len(s1), np.int64), np.full(len(s2), 2, np.int64)])
        order = np.argsort(onsets)
        y3 = y3[order]
        return onsets[order], {"y3": y3, "y_dev": (y3 > 0).astype(np.int64)}

    if dataset == "ds008861":
        buckets = {0: [], 1: [], 2: [], 3: []}
        with open(tsv_path, "r") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                tt = r["trial_type"].strip()
                t = float(r["onset"])
                suf = tt[-2:]
                if suf in _VOWEL_CLASS_MAP and 0.5 <= t <= max_t - 1.2:
                    buckets[_VOWEL_CLASS_MAP[suf]].append(t)
        onsets_l, y4_l = [], []
        for cid in (0, 1, 2, 3):
            sel = _uniform_subsample(buckets[cid], 25)
            onsets_l.append(sel)
            y4_l.append(np.full(len(sel), cid, np.int64))
        onsets = np.concatenate(onsets_l)
        y4 = np.concatenate(y4_l)
        order = np.argsort(onsets)
        y4 = y4[order]
        return onsets[order], {
            "y4": y4,
            "y_periodic": np.isin(y4, [0, 2]).astype(np.int64),
            "y_vowel": np.isin(y4, [0, 1]).astype(np.int64),
        }

    raise ValueError(f"Unknown dataset: {dataset}")


def preprocess_subject(
    dataset: str,
    sub: str,
    tsv_path: Path,
    fif_path: Path,
    out_path: Path,
    release_dir: Path,
    delete_raw: bool = True,
) -> Path:
    """Extract simultaneous MEG + EEG 1.0s tensors via Meta's official load_processor and save compact .pt."""
    from universal_brain.processor import load_processor

    raw = mne.io.read_raw_fif(fif_path, preload=False, verbose=False)
    onsets, labels = parse_events(dataset, tsv_path, float(raw.times[-1]))
    proc_meg = load_processor(release_dir, device="meg")
    proc_eeg = load_processor(release_dir, device="eeg")
    meg_in = proc_meg(fif_path, starts=onsets, duration=1.0)
    eeg_in = proc_eeg(fif_path, starts=onsets, duration=1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "inputs": {"meg": meg_in, "eeg": eeg_in},
        "onsets": torch.tensor(onsets, dtype=torch.float32),
        **{k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()},
    }
    torch.save(payload, out_path)
    if delete_raw:
        fif_path.unlink(missing_ok=True)
    return out_path
