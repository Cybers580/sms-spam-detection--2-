#!/usr/bin/env python3
"""Run from repo root: python scripts/run_preprocessing.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sms_preprocessing import run_full_preprocessing  # noqa: E402

if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description="Build processed splits and TF-IDF matrices.")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    p.add_argument("--csv", type=Path, default=None, help="Optional path to combined_dataset.csv")
    p.add_argument("--skip-kaggle", action="store_true", help="Require --csv (no kagglehub download)")
    p.add_argument("--tfidf-features", type=int, default=8000)
    args = p.parse_args()

    if args.skip_kaggle and not args.csv:
        sys.exit("--skip-kaggle requires --csv")

    out = run_full_preprocessing(
        csv_path=args.csv,
        output_dir=args.output_dir,
        tfidf_max_features=args.tfidf_features,
    )
    print(json.dumps(out, indent=2, default=str))
