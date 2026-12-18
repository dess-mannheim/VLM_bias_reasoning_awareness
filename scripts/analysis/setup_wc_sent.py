"""Fetch pinned W&C-Sent training/validation/test splits into dataset/wc_sent/."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analysis.wc_sent import prepare_dataset


def main() -> None:
    splits = prepare_dataset(ROOT / "dataset" / "wc_sent")
    print("Prepared W&C-Sent splits:", {k: len(v) for k, v in splits.items()}, flush=True)


if __name__ == "__main__":
    main()
