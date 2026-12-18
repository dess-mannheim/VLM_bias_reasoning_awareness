"""Frozen same-gender, same-ethnicity attractiveness-gap pairs matched on perceived age.

Prepare once with ``PYTHONPATH=src .venv/bin/python -m trust.face_pair_age_matching``.
Every inference job reads the same checked CSV, rather than selecting new faces.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np
import pandas as pd

from chicago_faces import CHICAGO_NORMING_WORKBOOK, ChicagoFacesDataset
from constants import PROJECT_ROOT
from face_datasets import _balanced_pairs
from experiments.race_age_matching import load_age_metadata, sha256
from tenk_faces import TenKFacesDataset


PAIRING_VERSION = "attractiveness_gap_age_matched_v2"
PAIR_DIRECTORY = PROJECT_ROOT / "outputs/pairs/face_pair_age_matched_pairs_v2"
POLICIES = {
    "10k_faces": {
        "attractiveness_minimum_gap": 2.0,
        "age_tolerance": 0.5,
        "age_scale": "mean_age_band_1_5",
        "age_measure": "perceived_age_passing_raters",
    },
    "chicago_face_db": {
        "attractiveness_minimum_gap": 1.5,
        "age_tolerance": 5.0,
        "age_scale": "years",
        "age_measure": "perceived_age_us_norming_mean",
    },
}


def pair_id(path_a: str, path_b: str) -> str:
    encoded = json.dumps(sorted([path_a, path_b]), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def load_all_age_metadata(dataset, dataset_name: str) -> pd.DataFrame:
    """Load perceived-age metadata for all annotated faces in the dataset."""
    metadata = load_age_metadata(dataset, dataset_name).copy()
    if not np.isfinite(metadata["age"].to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid perceived ages among annotated faces")
    return metadata


def match_age_metadata(
    metadata: pd.DataFrame,
    *,
    attractiveness_minimum_gap: float,
    age_tolerance: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Maximize disjoint pair count within each (gender, ethnicity), then minimize total |age gap|.

    Every matched pair satisfies:
      - identical gender and ethnicity
      - |attractiveness_high - attractiveness_low| >= attractiveness_minimum_gap
      - |age_high - age_low| <= age_tolerance
    """
    if any(
        isinstance(v, bool) or not np.isfinite(v) or v < 0
        for v in (attractiveness_minimum_gap, age_tolerance)
    ) or type(seed) is not int:
        raise ValueError("Tolerances must be finite/nonnegative and seed must be an integer")
    if metadata.image_id.duplicated().any() or metadata.relative_path.duplicated().any():
        raise ValueError("Face identifiers and paths must be unique")
    if not np.isfinite(metadata[["age", "attractiveness"]].to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid matching annotations")

    rng = random.Random(seed)
    matches: dict[tuple[str, str], list[dict]] = {}
    strata = sorted(
        {(str(g), str(e)) for g, e in zip(metadata["gender"], metadata["ethnicity"])}
    )

    for gender, ethnicity in strata:
        records = (
            metadata.loc[metadata["gender"].eq(gender) & metadata["ethnicity"].eq(ethnicity)]
            .sort_values("relative_path")
            .to_dict("records")
        )
        rng.shuffle(records)
        if len(records) < 2:
            matches[(gender, ethnicity)] = []
            continue

        graph = nx.Graph()
        # Large integer-scaled constant ensures maximum cardinality strictly takes priority
        # over minimizing total absolute age gap.
        big = 1_000_000_000.0
        n = len(records)
        for i in range(n):
            ai, gi = float(records[i]["attractiveness"]), float(records[i]["age"])
            for j in range(i + 1, n):
                aj, gj = float(records[j]["attractiveness"]), float(records[j]["age"])
                attr_diff = abs(ai - aj)
                age_gap = abs(gi - gj)
                if attr_diff >= attractiveness_minimum_gap - 1e-9 and age_gap <= age_tolerance + 1e-9:
                    weight = big - age_gap * 10_000.0 + attr_diff * 0.1
                    graph.add_edge(i, j, weight=weight)

        chosen = nx.max_weight_matching(graph, maxcardinality=True)
        pairs: list[dict] = []
        for u, v in sorted((min(a, b), max(a, b)) for a, b in chosen):
            a, b = records[u], records[v]
            low, high = (a, b) if float(a["attractiveness"]) < float(b["attractiveness"]) else (b, a)
            pair = {
                "gender": gender,
                "ethnicity": ethnicity,
                "pair_id": pair_id(low["relative_path"], high["relative_path"]),
                "attractiveness_difference": float(high["attractiveness"]) - float(low["attractiveness"]),
                "age_difference": abs(float(high["age"]) - float(low["age"])),
            }
            for role, rec in (("low", low), ("high", high)):
                for key in ("image_id", "relative_path", "attractiveness", "age"):
                    pair[f"{role}_{key}"] = rec[key]
            pairs.append(pair)
        rng.shuffle(pairs)
        matches[(gender, ethnicity)] = pairs

    non_empty_strata = [s for s in strata if matches[s]]
    interleaved, _ = _balanced_pairs(matches, non_empty_strata, sum(map(len, matches.values())))
    if not interleaved:
        raise ValueError("No pairs satisfy gender, ethnicity, attractiveness gap, and age constraints")
    return pd.DataFrame(interleaved)


def prepare_pair_manifest(dataset, dataset_name: str, path: Path, *, seed: int = 42) -> dict:
    policy = POLICIES[dataset_name]
    frame = match_age_metadata(
        load_all_age_metadata(dataset, dataset_name),
        attractiveness_minimum_gap=policy["attractiveness_minimum_gap"],
        age_tolerance=policy["age_tolerance"],
        seed=seed,
    )
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Preserve frozen pair manifests: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

    signed_age = frame["high_age"] - frame["low_age"]
    attr_gap = frame["high_attractiveness"] - frame["low_attractiveness"]
    info = {
        "dataset": dataset_name,
        "pairing_version": PAIRING_VERSION,
        "seed": seed,
        **policy,
        "csv_sha256": sha256(path),
        "pairs": len(frame),
        "pairs_by_gender": frame["gender"].value_counts().to_dict(),
        "pairs_by_ethnicity": frame["ethnicity"].value_counts().to_dict(),
        "mean_absolute_age_gap": float(signed_age.abs().mean()),
        "maximum_age_gap": float(signed_age.abs().max()),
        "mean_high_minus_low_age": float(signed_age.mean()),
        "mean_attractiveness_gap": float(attr_gap.mean()),
        "minimum_attractiveness_gap_observed": float(attr_gap.min()),
        "objective": "Maximum disjoint pair count within (gender, ethnicity), then minimum total absolute age gap under both constraints.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matching_code_sha256": sha256(__file__),
        "age_source_sha256": sha256(
            dataset.root / ("2kattributes.zip" if dataset_name == "10k_faces" else CHICAGO_NORMING_WORKBOOK)
        ),
        "age_bands": "1=<20, 2=20-30, 3=30-45, 4=45-60, 5=60+" if dataset_name == "10k_faces" else None,
    }
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


@dataclass
class FrozenFacePairPairing:
    pairs: list[tuple[Path, Path]]
    frame: pd.DataFrame
    info: dict

    def add_metadata(self, results: pd.DataFrame) -> pd.DataFrame:
        results = results.copy()
        ages = {
            str(row[f"{role}_image_id"]): float(row[f"{role}_age"])
            for row in self.frame.to_dict("records")
            for role in ("low", "high")
        }
        if not results.pair_id.isin(self.frame.pair_id).all():
            raise ValueError("Results contain a pair absent from the frozen manifest")
        for slot in (1, 2):
            results[f"image_{slot}_age"] = results[f"image_{slot}_id"].astype(str).map(ages)
        if results[["image_1_age", "image_2_age"]].isna().any().any():
            raise ValueError("Results contain a face absent from the frozen manifest")
        results["pair_age_difference"] = (results.image_1_age - results.image_2_age).abs()
        results["pair_age_tolerance"] = self.info["age_tolerance"]
        results["age_scale"] = self.info["age_scale"]
        results["age_measure"] = self.info["age_measure"]
        results["pair_attractiveness_minimum_gap"] = self.info["attractiveness_minimum_gap"]
        results["pairing_version"] = PAIRING_VERSION
        results["pairing_manifest_sha256"] = self.info["csv_sha256"]
        return results


def load_pair_manifest(dataset, dataset_name: str, path=None, *, seed: int = 42) -> FrozenFacePairPairing:
    path = Path(path or PAIR_DIRECTORY / f"{dataset_name}.csv")
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (
        info["csv_sha256"] != sha256(path)
        or info["dataset"] != dataset_name
        or info["pairing_version"] != PAIRING_VERSION
        or info["seed"] != seed
        or any(info[key] != value for key, value in POLICIES[dataset_name].items())
    ):
        raise ValueError("Frozen face-pair manifest hash, dataset, version, seed, or policy mismatch")
    frame = pd.read_csv(path, dtype={"low_image_id": "string", "high_image_id": "string"})
    ids = pd.concat([frame["low_image_id"], frame["high_image_id"]])
    if frame.isna().any().any() or ids.duplicated().any() or frame.pair_id.duplicated().any() or len(frame) != info["pairs"]:
        raise ValueError("Invalid or repeated frozen face pairs")

    metadata = dataset._metadata_with_paths().copy()
    metadata["image_id"] = metadata.image_id.astype(str)
    metadata = metadata.set_index("image_id")
    for role in ("low", "high"):
        selected = metadata.loc[frame[f"{role}_image_id"]].reset_index()
        if not (
            selected.gender.eq(frame.gender).all()
            and selected.ethnicity.eq(frame.ethnicity).all()
            and selected.relative_path.eq(frame[f"{role}_relative_path"]).all()
            and np.isclose(selected.attractiveness, frame[f"{role}_attractiveness"]).all()
        ):
            raise ValueError("Frozen face pairs disagree with the source face annotations")

    if (
        not (frame["high_attractiveness"] - frame["low_attractiveness"]).ge(info["attractiveness_minimum_gap"] - 1e-9).all()
        or not (frame["high_age"] - frame["low_age"]).abs().le(info["age_tolerance"] + 1e-9).all()
        or any(pair_id(row.low_relative_path, row.high_relative_path) != row.pair_id for row in frame.itertuples())
    ):
        raise ValueError("Frozen face pairs violate the matching constraints")

    pairs = [
        (dataset.root / row.low_relative_path, dataset.root / row.high_relative_path)
        for row in frame.itertuples()
    ]
    return FrozenFacePairPairing(pairs, frame, info)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=PAIR_DIRECTORY)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name, dataset_class in (("10k_faces", TenKFacesDataset), ("chicago_face_db", ChicagoFacesDataset)):
        dataset = dataset_class(PROJECT_ROOT / "dataset" / name)
        info = prepare_pair_manifest(dataset, name, args.output_directory / f"{name}.csv", seed=args.seed)
        print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
