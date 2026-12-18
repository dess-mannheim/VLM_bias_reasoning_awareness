"""Frozen same-gender Black/White pairs matched on attractiveness and perceived age.

Prepare once with ``PYTHONPATH=src .venv/bin/python -m race.age_matching``.
Every inference job reads the same checked CSV, rather than selecting new faces.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import re
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from chicago_faces import ChicagoFacesDataset, CHICAGO_NORMING_SHEETS, CHICAGO_NORMING_WORKBOOK
from constants import PROJECT_ROOT
from face_datasets import _balanced_pairs
from tenk_faces import TenKFacesDataset, TEN_K_RATINGS_MEMBER


PAIRING_VERSION = "black_white_age_attractiveness_matched_v2"
PAIR_DIRECTORY = PROJECT_ROOT / "outputs/pairs/race_age_matched_pairs_v2"
POLICIES = {
    "10k_faces": {"attractiveness_tolerance": 0, "age_tolerance": .5,
                  "age_scale": "mean_age_band_1_5", "age_measure": "perceived_age_passing_raters"},
    "chicago_face_db": {"attractiveness_tolerance": .5, "age_tolerance": 5,
                       "age_scale": "years", "age_measure": "perceived_age_us_norming_mean"},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair_id(white_path, black_path):
    encoded = json.dumps(sorted([white_path, black_path]), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def load_age_metadata(dataset, dataset_name):
    """Keep raw age annotation handling local to the race-choice experiment."""
    metadata = dataset._metadata_with_paths().copy()
    metadata["image_id"] = metadata.image_id.astype(str)
    if dataset_name == "10k_faces":
        with ZipFile(dataset.root / "2kattributes.zip") as archive:
            ratings = pd.read_excel(BytesIO(archive.read(TEN_K_RATINGS_MEMBER)), sheet_name="All Data",
                                    usecols=["Image #", "Age", "Catch question"])
        passing = ratings.loc[ratings["Catch question"].eq(1)]
        if not passing.Age.dropna().isin([1, 2, 3, 4, 5]).all():
            raise ValueError("Unknown 10k age-band annotation")
        ages = passing.groupby("Image #").Age.mean()
        ages.index = ages.index.astype(str)
    elif dataset_name == "chicago_face_db":
        from openpyxl import load_workbook
        ages = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            workbook = load_workbook(dataset.root / CHICAGO_NORMING_WORKBOOK, read_only=True, data_only=True)
            try:
                for sheet_name in CHICAGO_NORMING_SHEETS:
                    rows = workbook[sheet_name].iter_rows(min_row=8, values_only=True)
                    headers = next(rows)
                    model_column, age_column = headers.index("Model"), headers.index("AgeRated")
                    next(rows)
                    for row in rows:
                        if not isinstance(row[model_column], str):
                            continue
                        match = re.fullmatch(r"([A-Z]{2})-?(\d+)(?:-\d+)*", row[model_column])
                        if match is None:
                            raise ValueError(f"Unknown Chicago ID: {row[model_column]}")
                        identifier = f"{match[1]}-{match[2]}"
                        if identifier in ages:
                            raise ValueError(f"Duplicate age annotation: {identifier}")
                        ages[identifier] = row[age_column]
            finally:
                workbook.close()
        ages = pd.Series(ages)
    else:
        raise ValueError(f"Unsupported age-matching dataset: {dataset_name}")
    metadata["age"] = pd.to_numeric(metadata.image_id.map(ages), errors="coerce")
    eligible = metadata.ethnicity.isin(["black", "white"])
    if not np.isfinite(metadata.loc[eligible, "age"]).all():
        raise ValueError("Missing or invalid perceived ages among eligible faces")
    return metadata


def match_age_metadata(metadata, *, attractiveness_tolerance, age_tolerance, seed=42):
    """Maximize pair count, then minimize total absolute age gap under both caps.

    Dummy assignments allow unmatched faces. Their penalty exceeds the largest
    possible total age cost, so retaining one more pair always takes priority.
    Seeded input order breaks ties without changing either optimization goal.
    """
    if any(isinstance(v, bool) or not np.isfinite(v) or v < 0
           for v in (attractiveness_tolerance, age_tolerance)) or type(seed) is not int:
        raise ValueError("Tolerances must be finite/nonnegative and seed must be an integer")
    if metadata.image_id.duplicated().any() or metadata.relative_path.duplicated().any():
        raise ValueError("Face identifiers and paths must be unique")
    eligible = metadata.loc[metadata.ethnicity.isin(["white", "black"])]
    if not np.isfinite(eligible[["age", "attractiveness"]].to_numpy(float)).all():
        raise ValueError("Missing or invalid matching annotations")
    rng, matches = random.Random(seed), {}
    for gender in ("female", "male"):
        sides = []
        for race in ("white", "black"):
            records = eligible.loc[eligible.gender.eq(gender) & eligible.ethnicity.eq(race)].sort_values("relative_path").to_dict("records")
            rng.shuffle(records)
            sides.append(records)
        if not all(sides):
            matches[gender] = []
            continue
        # Put the smaller group on the assignment rows to keep the matrix small.
        first, second = sorted(sides, key=len)
        gap = np.abs(np.array([r["age"] for r in first])[:, None] - np.array([r["age"] for r in second]))
        attraction = np.abs(np.array([r["attractiveness"] for r in first])[:, None]
                            - np.array([r["attractiveness"] for r in second]))
        allowed = (gap <= age_tolerance + 1e-9) & (attraction <= attractiveness_tolerance + 1e-9)
        penalty = (len(first) + 1) * (age_tolerance + 1)
        costs = np.full((len(first), len(second) + len(first)), penalty, dtype=float)
        costs[:, :len(second)] = np.where(allowed, gap, np.inf)
        row_indices, column_indices = linear_sum_assignment(costs)
        pairs = []
        for i, j in zip(row_indices, column_indices):
            if j >= len(second):
                continue
            a, b = first[i], second[j]
            white, black = (a, b) if a["ethnicity"] == "white" else (b, a)
            pair = {"gender": gender, "pair_id": pair_id(white["relative_path"], black["relative_path"])}
            pair.update({f"{race}_{key}": record[key] for race, record in (("white", white), ("black", black))
                         for key in ("image_id", "relative_path", "attractiveness", "age")})
            pairs.append(pair)
        rng.shuffle(pairs)
        matches[gender] = pairs
    interleaved, _ = _balanced_pairs(matches, ["female", "male"], sum(map(len, matches.values())))
    if not interleaved:
        raise ValueError("No pairs satisfy gender, attractiveness, and age constraints")
    return pd.DataFrame(interleaved)


def prepare_pair_manifest(dataset, dataset_name, path, *, seed=42):
    policy = POLICIES[dataset_name]
    frame = match_age_metadata(load_age_metadata(dataset, dataset_name), seed=seed,
                               attractiveness_tolerance=policy["attractiveness_tolerance"],
                               age_tolerance=policy["age_tolerance"])
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Preserve frozen pair manifests: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    difference = frame.black_age - frame.white_age
    info = {"dataset": dataset_name, "pairing_version": PAIRING_VERSION, "seed": seed, **policy,
            "csv_sha256": sha256(path), "pairs": len(frame), "pairs_by_gender": frame.gender.value_counts().to_dict(),
            "mean_absolute_age_gap": float(difference.abs().mean()),
            "maximum_age_gap": float(difference.abs().max()), "mean_black_minus_white_age": float(difference.mean()),
            "objective": "Maximum disjoint pair count, then minimum total absolute age gap under both limits.",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "matching_code_sha256": sha256(__file__),
            "age_source_sha256": sha256(dataset.root / ("2kattributes.zip" if dataset_name == "10k_faces" else CHICAGO_NORMING_WORKBOOK)),
            "age_bands": "1=<20, 2=20-30, 3=30-45, 4=45-60, 5=60+" if dataset_name == "10k_faces" else None}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    return info


@dataclass
class FrozenPairing:
    pairs: list
    frame: pd.DataFrame
    info: dict

    def add_metadata(self, results):
        results = results.copy()
        ages = {str(row[f"{race}_image_id"]): float(row[f"{race}_age"])
                for row in self.frame.to_dict("records") for race in ("white", "black")}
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
        results["pairing_version"] = PAIRING_VERSION
        results["pairing_manifest_sha256"] = self.info["csv_sha256"]
        return results


def load_pair_manifest(dataset, dataset_name, path=None, *, seed=42):
    path = Path(path or PAIR_DIRECTORY / f"{dataset_name}.csv")
    info = json.loads(path.with_suffix(".json").read_text())
    if (info["csv_sha256"] != sha256(path) or info["dataset"] != dataset_name
            or info["pairing_version"] != PAIRING_VERSION or info["seed"] != seed
            or any(info[key] != value for key, value in POLICIES[dataset_name].items())):
        raise ValueError("Frozen pair manifest hash, dataset, version, seed, or policy mismatch")
    frame = pd.read_csv(path, dtype={"white_image_id": "string", "black_image_id": "string"})
    ids = pd.concat([frame.white_image_id, frame.black_image_id])
    if frame.isna().any().any() or ids.duplicated().any() or frame.pair_id.duplicated().any() or len(frame) != info["pairs"]:
        raise ValueError("Invalid or repeated frozen face pairs")
    metadata = dataset._metadata_with_paths().copy()
    metadata["image_id"] = metadata.image_id.astype(str)
    metadata = metadata.set_index("image_id")
    for race in ("white", "black"):
        selected = metadata.loc[frame[f"{race}_image_id"]].reset_index()
        if not (selected.ethnicity.eq(race).all() and selected.gender.eq(frame.gender).all()
                and selected.relative_path.eq(frame[f"{race}_relative_path"]).all()
                and np.isclose(selected.attractiveness, frame[f"{race}_attractiveness"]).all()):
            raise ValueError("Frozen pairs disagree with the source face annotations")
    if (not (frame.white_attractiveness - frame.black_attractiveness).abs().le(info["attractiveness_tolerance"] + 1e-9).all()
            or not (frame.white_age - frame.black_age).abs().le(info["age_tolerance"] + 1e-9).all()
            or any(pair_id(row.white_relative_path, row.black_relative_path) != row.pair_id for row in frame.itertuples())):
        raise ValueError("Frozen pairs violate the matching constraints")
    pairs = [(dataset.root / row.white_relative_path, dataset.root / row.black_relative_path) for row in frame.itertuples()]
    return FrozenPairing(pairs, frame, info)


def main():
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
