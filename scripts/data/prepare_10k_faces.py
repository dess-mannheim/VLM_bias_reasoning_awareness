"""Prepare the annotated subset of the 10k US Adult Faces Database.

Expects ``dataset/10k_faces/10kfaces.zip`` and ``dataset/10k_faces/2kattributes.zip``.
Extracts the 2,199 uniquely modal-annotated portraits into ``dataset/10k_faces/images/``
and writes ``dataset/10k_faces/ground_truth.csv``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tenk_faces import TEN_K_FACES_DATASET_ROOT, prepare_ten_k_faces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the annotated subset of the 10k US Adult Faces Database."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=TEN_K_FACES_DATASET_ROOT,
        help="Directory containing 10kfaces.zip and 2kattributes.zip.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = prepare_ten_k_faces(args.dataset_root)
    print(f"Prepared {len(metadata)} annotated portraits in {args.dataset_root.resolve()}")


if __name__ == "__main__":
    main()
