"""CLI to download and preprocess any of the 3 simultaneous MEG+EEG OpenNeuro datasets.

Example:
  python scripts/prepare_dataset.py --dataset ds008861 --data-dir ./data --release-dir $UBM_RELEASE_DIR
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from ub_virtual_cap.datasets import DATASET_SPECS, download_subject, preprocess_subject


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & preprocess OpenNeuro simultaneous MEG+EEG datasets.")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_SPECS.keys()))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--release-dir", type=Path, default=None, help="Path to universal-brain-base release (or $UBM_RELEASE_DIR)")
    ap.add_argument("--subs", nargs="*", default=None, help="Optional subset of subject IDs")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--preprocess-only", action="store_true")
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw ~300-1000 MB .fif files after preprocessing")
    args = ap.parse_args()

    subs = args.subs or DATASET_SPECS[args.dataset]["subjects"]
    raw_dir = args.data_dir / f"{args.dataset}_raw"
    out_dir = args.data_dir / f"{args.dataset}_inputs"
    rel_dir = Path(args.release_dir or os.environ.get("UBM_RELEASE_DIR", "")).expanduser()

    for sub in subs:
        out_pt = out_dir / f"{sub}.pt"
        if out_pt.exists():
            print(f"  [cached] {sub}", flush=True)
            continue
        tsv = raw_dir / f"{sub}_events.tsv"
        fif = raw_dir / f"{sub}_meg.fif"
        if not args.preprocess_only:
            print(f"  [download] {args.dataset}/{sub} ...", flush=True)
            tsv, fif = download_subject(args.dataset, sub, raw_dir)
        if not args.download_only:
            if not rel_dir or not rel_dir.exists():
                raise FileNotFoundError("Pass --release-dir or set UBM_RELEASE_DIR for preprocessing.")
            print(f"  [preprocess] {args.dataset}/{sub} ...", flush=True)
            preprocess_subject(args.dataset, sub, tsv, fif, out_pt, rel_dir, delete_raw=not args.keep_raw)
    print(f"Done preparing {args.dataset}: {len(list(out_dir.glob('sub-*.pt')))} subjects in {out_dir}")


if __name__ == "__main__":
    main()
