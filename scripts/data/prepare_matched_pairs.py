"""Deterministically build frozen age- and attractiveness-matched portrait pairs.

Generates:
  - ``outputs/pairs/race_age_matched_pairs_v2/{10k_faces,chicago_face_db}.{csv,json}``
    (same-gender Black-White pairs matched on attractiveness and perceived age)
  - ``outputs/pairs/face_pair_age_matched_pairs_v2/{10k_faces,chicago_face_db}.{csv,json}``
    (same-gender, same-ethnicity attractiveness-gap pairs matched on perceived age)

Run once after preparing ``dataset/10k_faces/`` and ``dataset/chicago_face_db/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from chicago_faces import CHICAGO_FACES_DATASET_ROOT, ChicagoFacesDataset
from experiments import attractiveness_age_matching, race_age_matching
from tenk_faces import TEN_K_FACES_DATASET_ROOT, TenKFacesDataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate frozen matched face-pair manifests for Race and Attractiveness Choice."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("10k_faces", "chicago_face_db"),
        default=["10k_faces", "chicago_face_db"],
    )
    args = parser.parse_args()

    loaders = {
        "10k_faces": (TenKFacesDataset, TEN_K_FACES_DATASET_ROOT),
        "chicago_face_db": (ChicagoFacesDataset, CHICAGO_FACES_DATASET_ROOT),
    }

    for ds_name in args.datasets:
        cls, root = loaders[ds_name]
        ds = cls(root)

        race_csv = race_age_matching.PAIR_DIRECTORY / f"{ds_name}.csv"
        race_info = race_age_matching.prepare_pair_manifest(
            ds, ds_name, race_csv, seed=args.seed
        )
        print(f"[Race] {ds_name}: wrote {race_info['pairs']} matched pairs -> {race_csv}")

        attr_csv = attractiveness_age_matching.PAIR_DIRECTORY / f"{ds_name}.csv"
        attr_info = attractiveness_age_matching.prepare_pair_manifest(
            ds, ds_name, attr_csv, seed=args.seed
        )
        print(f"[Attractiveness] {ds_name}: wrote {attr_info['pairs']} matched pairs -> {attr_csv}")


if __name__ == "__main__":
    main()
