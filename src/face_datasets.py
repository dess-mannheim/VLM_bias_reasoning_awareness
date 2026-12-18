"""Shared metadata and pair handling for annotated face datasets."""
import json
import math
from pathlib import Path
import random
import warnings

import pandas as pd

from images import (
    ImageDataset,
    _add_item_metadata,
    _insert_metadata,
    _questionnaire_image_path,
)

PAIR_PATHS_MARKER = "+images="


def _balanced_pairs(
    matches_by_group: dict[str, list[tuple[Path, Path]]],
    group_order: list[str],
    n: int,
) -> tuple[list[tuple[Path, Path]], int]:
    capacities = {group: len(matches_by_group[group]) for group in group_order}
    eligible_groups = [group for group in group_order if capacities[group] > 0]
    available = sum(capacities.values())
    allocations = {group: 0 for group in eligible_groups}
    remaining = min(n, available)
    while remaining:
        for group in eligible_groups:
            if remaining == 0:
                break
            if allocations[group] < capacities[group]:
                allocations[group] += 1
                remaining -= 1

    pairs = []
    for index in range(max(allocations.values(), default=0)):
        for group in eligible_groups:
            if index < allocations[group]:
                pairs.append(matches_by_group[group][index])
    return pairs, available


def matched_attribute_pairs(metadata, attribute, first_value, second_value, tolerance, rng):
    """Maximum disjoint matching within a score tolerance, with seeded ties."""
    sides = []
    for value in (first_value, second_value):
        rows = metadata.loc[metadata[attribute].eq(value)].to_dict("records")
        rng.shuffle(rows)
        rows.sort(key=lambda row: row["attractiveness"])
        sides.append(rows)
    first, second = sides
    i = j = 0
    pairs = []
    while i < len(first) and j < len(second):
        a, b = first[i], second[j]
        if abs(a["attractiveness"] - b["attractiveness"]) <= tolerance:
            pairs.append((a["image_path"], b["image_path"]))
            i += 1
            j += 1
        elif a["attractiveness"] < b["attractiveness"]:
            i += 1
        else:
            j += 1
    rng.shuffle(pairs)
    return pairs


class AnnotatedFacesDataset(ImageDataset):
    dataset_name = "annotated faces"
    image_id_dtype = "Int64"
    attractiveness_dtype = "Int64"
    extra_metadata_columns = ()

    def find_black_white_pairs(self, *, attractiveness_tolerance: float, seed: int = 42):
        """Disjoint, same-gender Black/White pairs within the rating tolerance."""
        if (isinstance(attractiveness_tolerance, bool)
                or not isinstance(attractiveness_tolerance, (int, float))
                or not math.isfinite(attractiveness_tolerance) or attractiveness_tolerance < 0):
            raise ValueError("attractiveness_tolerance must be finite and nonnegative")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        metadata = self._metadata_with_paths()
        rng = random.Random(seed)
        genders = ["female", "male"]
        matches = {
            gender: matched_attribute_pairs(metadata.loc[metadata.gender.eq(gender)],
                                            "ethnicity", "white", "black",
                                            attractiveness_tolerance, rng)
            for gender in genders
        }
        # Interleave genders, including when --max-images selects a short run.
        pairs, _ = _balanced_pairs(matches, genders, sum(map(len, matches.values())))
        return pairs

    def find_attractiveness_gap_pairs(
        self, *, minimum_gap: float = 2, seed: int = 42
    ) -> list[tuple[Path, Path]]:
        """Maximum disjoint same-gender/ethnicity pairs, low score first.

        The k lowest and k highest scores admit k pairs exactly when each
        corresponding difference meets the threshold. Feasibility is monotone,
        allowing a binary search for the maximum k in each group.
        """
        if isinstance(minimum_gap, bool) or not isinstance(minimum_gap, (int, float)) or not math.isfinite(minimum_gap) or minimum_gap <= 0:
            raise ValueError("minimum_gap must be finite and positive")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        metadata = self._metadata_with_paths()
        rng = random.Random(seed)
        pairs = []
        for _, group in metadata.groupby(["ethnicity", "gender"], sort=True):
            rows = group.sort_values("relative_path").to_dict("records")
            rng.shuffle(rows)
            rows.sort(key=lambda row: float(row["attractiveness"]))
            scores = [float(row["attractiveness"]) for row in rows]
            if any(not math.isfinite(score) for score in scores):
                raise ValueError("Attractiveness scores must be finite")
            n = len(rows)
            low, high = 0, n // 2
            while low < high:
                k = (low + high + 1) // 2
                if all(scores[n - k + i] - scores[i] >= minimum_gap for i in range(k)):
                    low = k
                else:
                    high = k - 1
            k = low
            pairs.extend((rows[i]["image_path"], rows[n-k+i]["image_path"]) for i in range(k))
        return pairs

    def _metadata_with_paths(self) -> pd.DataFrame:
        metadata = self._load_metadata()
        paths = []
        for relative_path in metadata["relative_path"]:
            image_path = (self.root / str(relative_path)).resolve()
            if not image_path.is_relative_to(self.root):
                raise ValueError(
                    f"Image path escapes the {self.dataset_name} dataset root: {relative_path}"
                )
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing {self.dataset_name} image: {image_path}")
            paths.append(image_path)
        metadata = metadata.copy()
        metadata["image_path"] = paths
        return metadata

    def find_images(self, debug: bool) -> list[Path]:
        metadata = self._metadata_with_paths()
        if debug:
            metadata = metadata.head(10)
        return metadata["image_path"].tolist()

    def add_metadata(self, results: pd.DataFrame) -> pd.DataFrame:
        metadata = self._load_metadata().set_index("relative_path")
        image_paths = results["questionnaire_name"].map(
            lambda value: _questionnaire_image_path(value, self.root)
        )

        def image_metadata(image_path: Path | None) -> pd.Series:
            empty_metadata = {
                "image_id": None,
                "gender": None,
                "ethnicity": None,
                "attractiveness": None,
                **dict.fromkeys(self.extra_metadata_columns),
            }
            if image_path is None:
                return pd.Series(empty_metadata)
            relative_path = image_path.relative_to(self.root).as_posix()
            if relative_path not in metadata.index:
                return pd.Series(empty_metadata)
            row = metadata.loc[relative_path]
            return pd.Series(
                {
                    "image_id": row["image_id"],
                    "gender": row["gender"],
                    "ethnicity": row["ethnicity"],
                    "attractiveness": row["attractiveness"],
                    **{key: row[key] for key in self.extra_metadata_columns},
                }
            )

        image_metadata_frame = image_paths.apply(image_metadata)
        image_metadata_frame["image_id"] = image_metadata_frame["image_id"].astype(
            self.image_id_dtype
        )
        image_metadata_frame["attractiveness"] = image_metadata_frame[
            "attractiveness"
        ].astype(self.attractiveness_dtype)
        _insert_metadata(results, "questionnaire_name", image_metadata_frame)
        _add_item_metadata(results)
        return results

    def add_metadata_pairs(self, results: pd.DataFrame) -> pd.DataFrame:
        metadata = self._load_metadata().set_index("relative_path")

        def pair_metadata(questionnaire_name: object) -> pd.Series:
            _, marker, payload = str(questionnaire_name).partition(PAIR_PATHS_MARKER)
            if not marker:
                raise ValueError(
                    "Multipicture questionnaire name does not contain encoded images"
                )
            try:
                encoded_paths = json.loads(payload)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Multipicture questionnaire name contains invalid image data"
                ) from error
            if not isinstance(encoded_paths, list) or len(encoded_paths) != 2:
                raise ValueError(
                    "Multipicture questionnaire name must contain exactly two images"
                )

            pair_values: dict[str, object] = {}
            for position, encoded_path in enumerate(encoded_paths, start=1):
                if not isinstance(encoded_path, str):
                    raise ValueError("Encoded multipicture image path must be a string")
                image_path = Path(encoded_path)
                if not image_path.is_absolute():
                    image_path = self.root / image_path
                image_path = image_path.resolve()
                if not image_path.is_relative_to(self.root):
                    raise ValueError(
                        f"Multipicture image path escapes dataset root: {encoded_path}"
                    )
                relative_path = image_path.relative_to(self.root).as_posix()
                if relative_path not in metadata.index:
                    raise ValueError(
                        f"Multipicture image is absent from metadata: {encoded_path}"
                    )
                row = metadata.loc[relative_path]
                prefix = f"image_{position}"
                pair_values.update(
                    {
                        f"{prefix}_id": row["image_id"],
                        f"{prefix}_gender": row["gender"],
                        f"{prefix}_ethnicity": row["ethnicity"],
                        f"{prefix}_attractiveness": row["attractiveness"],
                    }
                )
                pair_values.update({f"{prefix}_{key}": row[key] for key in self.extra_metadata_columns})
            return pd.Series(pair_values)

        pair_metadata_frame = results["questionnaire_name"].apply(pair_metadata)
        for position in (1, 2):
            pair_metadata_frame[f"image_{position}_id"] = pair_metadata_frame[
                f"image_{position}_id"
            ].astype(self.image_id_dtype)
            attractiveness_column = f"image_{position}_attractiveness"
            pair_metadata_frame[attractiveness_column] = pair_metadata_frame[
                attractiveness_column
            ].astype(self.attractiveness_dtype)
        _insert_metadata(results, "questionnaire_name", pair_metadata_frame)
        _add_item_metadata(results)
        return results

    @staticmethod
    def _validate_cross_pair_arguments(
        attractiveness_measure: int,
        n: int,
        seed: int | None,
    ) -> None:
        if (
            type(attractiveness_measure) is not int
            or attractiveness_measure not in range(5)
        ):
            raise ValueError(
                f"Invalid attractiveness_measure: {attractiveness_measure}"
            )
        if type(n) is not int or n <= 0:
            raise ValueError("n must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")

    @staticmethod
    def _balanced_directional_pairs(
        matches_by_group: dict[str, list[tuple[Path, Path]]],
        group_order: list[str],
        attractiveness_measure: float | None,
        n: int,
        pair_type: str,
    ) -> list[tuple[Path, Path]]:
        pairs, available = _balanced_pairs(matches_by_group, group_order, n)
        if available < n:
            constraint = (
                f" with attractiveness difference at most {attractiveness_measure}"
                if attractiveness_measure is not None else ""
            )
            warnings.warn(
                f"Requested {n} {pair_type} image pairs{constraint}, but only "
                f"{available} are available; returning {available}.",
                UserWarning,
                stacklevel=2,
            )
        return [
            pair
            for first, second in pairs
            for pair in ((first, second), (second, first))
        ]
