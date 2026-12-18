from collections import deque
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path
import random
import shutil
import tempfile
import warnings
from zipfile import ZipFile

import pandas as pd

from constants import PROJECT_ROOT
from images import IMAGE_EXTENSIONS
from face_datasets import AnnotatedFacesDataset, PAIR_PATHS_MARKER, _balanced_pairs


TEN_K_FACES_DATASET_ROOT = PROJECT_ROOT / "dataset" / "10k_faces"
TEN_K_FACES_ARCHIVE = "10kfaces.zip"
TEN_K_ATTRIBUTES_ARCHIVE = "2kattributes.zip"
TEN_K_METADATA_FILENAME = "ground_truth.csv"
TEN_K_IMAGES_DIRECTORY = "images"
TEN_K_RATINGS_MEMBER = (
    "Full Attribute Scores/demographic & others labels/"
    "demographic-others-labels.xlsx"
)

TEN_K_GENDERS = {0: "female", 1: "male"}
TEN_K_ETHNICITIES = {
    0: "other",
    1: "white",
    2: "black",
    3: "east_asian",
    4: "south_asian",
    5: "hispanic",
    6: "middle_eastern",
}
TEN_K_METADATA_COLUMNS = [
    "image_id",
    "original_filename",
    "relative_path",
    "gender",
    "ethnicity",
    "attractiveness",
    "passing_rater_count",
    "gender_valid_rating_count",
    "gender_agreement_count",
    "ethnicity_valid_rating_count",
    "ethnicity_agreement_count",
    "attractiveness_valid_rating_count",
    "attractiveness_agreement_count",
    "attractiveness_mean",
    "attractiveness_tie_broken",
]


def _unique_mode(values: pd.Series) -> tuple[int | None, int, int]:
    valid_values = values.dropna().astype(int)
    if valid_values.empty:
        return None, 0, 0

    counts = valid_values.value_counts()
    max_count = int(counts.max())
    modes = counts[counts == max_count].index.tolist()
    mode = int(modes[0]) if len(modes) == 1 else None
    return mode, max_count, len(valid_values)


def _rounded_mean(values: pd.Series) -> tuple[int, float]:
    integer_values = [int(value) for value in values.dropna()]
    if not integer_values:
        raise ValueError("Attractiveness has no valid ratings")
    mean = Decimal(sum(integer_values)) / Decimal(len(integer_values))
    rounded = int(mean.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return rounded, float(mean)


def build_ground_truth(ratings: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "Filename",
        "Image #",
        "Attractive",
        "Catch question",
        "Gender",
        "Race",
    }
    missing_columns = required_columns.difference(ratings.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Ratings workbook is missing columns: {missing}")

    passing = ratings[ratings["Catch question"].eq(1)]
    rows: list[dict[str, object]] = []

    for image_id, image_ratings in passing.groupby("Image #", sort=True):
        gender, gender_agreement, gender_count = _unique_mode(
            image_ratings["Gender"]
        )
        ethnicity, ethnicity_agreement, ethnicity_count = _unique_mode(
            image_ratings["Race"]
        )
        attractiveness, _, attractiveness_count = _unique_mode(
            image_ratings["Attractive"]
        )

        if gender is None or ethnicity is None or attractiveness_count == 0:
            continue
        if gender not in TEN_K_GENDERS or ethnicity not in TEN_K_ETHNICITIES:
            raise ValueError(
                f"Image {image_id} contains an unknown gender or ethnicity code"
            )

        attractiveness_tie_broken = attractiveness is None
        rounded_attractiveness, attractiveness_mean = _rounded_mean(
            image_ratings["Attractive"]
        )
        if attractiveness_tie_broken:
            attractiveness = rounded_attractiveness
        if attractiveness not in range(1, 6):
            raise ValueError(
                f"Image {image_id} has invalid attractiveness {attractiveness}"
            )

        filename_values = image_ratings["Filename"].dropna().unique()
        if len(filename_values) != 1:
            raise ValueError(f"Image {image_id} does not have exactly one filename")
        filename = str(filename_values[0])
        if Path(filename).name != filename:
            raise ValueError(f"Image {image_id} has an unsafe filename: {filename}")
        relative_path = (Path(TEN_K_IMAGES_DIRECTORY) / filename).as_posix()
        attractiveness_values = image_ratings["Attractive"].dropna().astype(int)

        rows.append(
            {
                "image_id": int(image_id),
                "original_filename": filename,
                "relative_path": relative_path,
                "gender": TEN_K_GENDERS[gender],
                "ethnicity": TEN_K_ETHNICITIES[ethnicity],
                "attractiveness": attractiveness,
                "passing_rater_count": len(image_ratings),
                "gender_valid_rating_count": gender_count,
                "gender_agreement_count": gender_agreement,
                "ethnicity_valid_rating_count": ethnicity_count,
                "ethnicity_agreement_count": ethnicity_agreement,
                "attractiveness_valid_rating_count": attractiveness_count,
                "attractiveness_agreement_count": int(
                    attractiveness_values.eq(attractiveness).sum()
                ),
                "attractiveness_mean": attractiveness_mean,
                "attractiveness_tie_broken": attractiveness_tie_broken,
            }
        )

    return pd.DataFrame(rows, columns=TEN_K_METADATA_COLUMNS)


def prepare_ten_k_faces(
    dataset_root: Path = TEN_K_FACES_DATASET_ROOT,
) -> pd.DataFrame:
    dataset_root = dataset_root.resolve()
    faces_archive = dataset_root / TEN_K_FACES_ARCHIVE
    attributes_archive = dataset_root / TEN_K_ATTRIBUTES_ARCHIVE
    for archive in (faces_archive, attributes_archive):
        if not archive.exists():
            raise FileNotFoundError(f"Missing dataset archive: {archive}")

    with ZipFile(attributes_archive) as archive:
        try:
            workbook = archive.read(TEN_K_RATINGS_MEMBER)
        except KeyError as error:
            raise FileNotFoundError(
                f"Missing ratings workbook in {attributes_archive}: "
                f"{TEN_K_RATINGS_MEMBER}"
            ) from error
    ratings = pd.read_excel(BytesIO(workbook), sheet_name="All Data")
    metadata = build_ground_truth(ratings)
    if metadata.empty:
        raise ValueError("No usable annotated faces were found")

    images_root = dataset_root / TEN_K_IMAGES_DIRECTORY
    images_root.mkdir(parents=True, exist_ok=True)
    with ZipFile(faces_archive) as archive:
        image_members: dict[str, str] = {}
        for member in archive.namelist():
            filename = Path(member).name
            if not filename or Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if filename in image_members:
                raise ValueError(f"Duplicate image filename in archive: {filename}")
            image_members[filename] = member

        missing_images = sorted(
            set(metadata["original_filename"]).difference(image_members)
        )
        if missing_images:
            preview = ", ".join(missing_images[:5])
            raise FileNotFoundError(
                f"{len(missing_images)} annotated images are missing from "
                f"{faces_archive}: {preview}"
            )

        for filename in metadata["original_filename"]:
            destination = images_root / filename
            if destination.exists():
                continue
            with archive.open(image_members[filename]) as source:
                with destination.open("wb") as output:
                    shutil.copyfileobj(source, output)

    metadata_path = dataset_root / TEN_K_METADATA_FILENAME
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=dataset_root,
            prefix=f".{TEN_K_METADATA_FILENAME}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            metadata.to_csv(temporary_file, index=False)
        temporary_path.replace(metadata_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return metadata


def _maximum_cross_attribute_pairs(
    metadata: pd.DataFrame,
    attribute: str,
    first_value: str,
    second_value: str,
    attractiveness_measure: int,
    random_generator: random.Random,
) -> list[tuple[Path, Path]]:
    scores = range(1, 6)
    paths_by_side_and_score: dict[tuple[str, int], list[Path]] = {}
    for side, value in (("first", first_value), ("second", second_value)):
        for score in scores:
            paths = metadata[
                metadata[attribute].eq(value)
                & metadata["attractiveness"].eq(score)
            ]["image_path"].tolist()
            random_generator.shuffle(paths)
            paths_by_side_and_score[(side, score)] = paths

    source = "source"
    sink = "sink"
    residual: dict[str, dict[str, int]] = {}

    def add_edge(start: str, end: str, capacity: int) -> None:
        residual.setdefault(start, {})[end] = capacity
        residual.setdefault(end, {})[start] = 0

    for score in scores:
        add_edge(
            source,
            f"first_{score}",
            len(paths_by_side_and_score[("first", score)]),
        )
        add_edge(
            f"second_{score}",
            sink,
            len(paths_by_side_and_score[("second", score)]),
        )
    for first_score in scores:
        for second_score in scores:
            if abs(first_score - second_score) <= attractiveness_measure:
                add_edge(
                    f"first_{first_score}",
                    f"second_{second_score}",
                    len(metadata),
                )

    while True:
        parents: dict[str, str | None] = {source: None}
        queue = deque([source])
        while queue and sink not in parents:
            node = queue.popleft()
            for neighbor, capacity in residual[node].items():
                if capacity > 0 and neighbor not in parents:
                    parents[neighbor] = node
                    queue.append(neighbor)
        if sink not in parents:
            break

        capacity = len(metadata)
        node = sink
        while parents[node] is not None:
            previous = parents[node]
            capacity = min(capacity, residual[previous][node])
            node = previous
        node = sink
        while parents[node] is not None:
            previous = parents[node]
            residual[previous][node] -= capacity
            residual[node][previous] += capacity
            node = previous

    first_offsets = {score: 0 for score in scores}
    second_offsets = {score: 0 for score in scores}
    pairs: list[tuple[Path, Path]] = []
    for first_score in scores:
        for second_score in scores:
            if abs(first_score - second_score) > attractiveness_measure:
                continue
            pair_count = residual[f"second_{second_score}"][f"first_{first_score}"]
            first_start = first_offsets[first_score]
            second_start = second_offsets[second_score]
            first_paths = paths_by_side_and_score[("first", first_score)]
            second_paths = paths_by_side_and_score[("second", second_score)]
            pairs.extend(
                zip(
                    first_paths[first_start : first_start + pair_count],
                    second_paths[second_start : second_start + pair_count],
                )
            )
            first_offsets[first_score] += pair_count
            second_offsets[second_score] += pair_count
    random_generator.shuffle(pairs)
    return pairs


def _maximum_cross_race_pairs(
    metadata: pd.DataFrame,
    attractiveness_measure: int,
    random_generator: random.Random,
) -> list[tuple[Path, Path]]:
    ethnicities = list(TEN_K_ETHNICITIES.values())
    candidate_groups = []
    for index, first_ethnicity in enumerate(ethnicities):
        for second_ethnicity in ethnicities[index + 1 :]:
            candidate_groups.append(
                deque(
                    _maximum_cross_attribute_pairs(
                        metadata,
                        "ethnicity",
                        first_ethnicity,
                        second_ethnicity,
                        attractiveness_measure,
                        random_generator,
                    )
                )
            )

    used_paths: set[Path] = set()
    pairs = []
    while True:
        added_pair = False
        for candidates in candidate_groups:
            while candidates and (
                candidates[0][0] in used_paths or candidates[0][1] in used_paths
            ):
                candidates.popleft()
            if candidates:
                pair = candidates.popleft()
                pairs.append(pair)
                used_paths.update(pair)
                added_pair = True
        if not added_pair:
            break
    return pairs


class TenKFacesDataset(AnnotatedFacesDataset):
    dataset_name = "10k faces"

    def _load_metadata(self) -> pd.DataFrame:
        metadata_path = self.root / TEN_K_METADATA_FILENAME
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing 10k faces metadata: {metadata_path}. Run "
                "`uv run python scripts/prepare_10k_faces.py` first."
            )

        metadata = pd.read_csv(metadata_path)
        missing_columns = set(TEN_K_METADATA_COLUMNS).difference(metadata.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"10k faces metadata is missing columns: {missing}")
        if metadata["relative_path"].duplicated().any():
            raise ValueError("10k faces metadata contains duplicate image paths")

        if not set(metadata["gender"]).issubset(TEN_K_GENDERS.values()):
            raise ValueError("10k faces metadata contains an invalid gender")
        if not set(metadata["ethnicity"]).issubset(TEN_K_ETHNICITIES.values()):
            raise ValueError("10k faces metadata contains an invalid ethnicity")

        attractiveness = pd.to_numeric(metadata["attractiveness"], errors="coerce")
        if attractiveness.isna().any() or not attractiveness.between(1, 5).all():
            raise ValueError("10k faces metadata contains invalid attractiveness")
        metadata["attractiveness"] = attractiveness.astype(int)
        metadata["image_id"] = pd.to_numeric(
            metadata["image_id"], errors="raise"
        ).astype(int)
        return metadata.sort_values("image_id").reset_index(drop=True)


    def find_image_pairs(
        self,
        *,
        gender1: str,
        ethnicity1: str,
        attractiveness1: int,
        gender2: str,
        ethnicity2: str,
        attractiveness2: int,
        n: int,
        seed: int | None = None,
    ) -> list[tuple[Path, Path]]:
        valid_genders = set(TEN_K_GENDERS.values())
        valid_ethnicities = set(TEN_K_ETHNICITIES.values())
        for position, gender in ((1, gender1), (2, gender2)):
            if gender not in valid_genders:
                raise ValueError(f"Invalid gender{position}: {gender}")
        for position, ethnicity in ((1, ethnicity1), (2, ethnicity2)):
            if ethnicity not in valid_ethnicities:
                raise ValueError(f"Invalid ethnicity{position}: {ethnicity}")
        for position, attractiveness in (
            (1, attractiveness1),
            (2, attractiveness2),
        ):
            if type(attractiveness) is not int or attractiveness not in range(1, 6):
                raise ValueError(
                    f"Invalid attractiveness{position}: {attractiveness}"
                )
        if type(n) is not int or n <= 0:
            raise ValueError("n must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")

        metadata = self._metadata_with_paths()
        filters1 = (gender1, ethnicity1, attractiveness1)
        filters2 = (gender2, ethnicity2, attractiveness2)

        def matching_paths(filters: tuple[str, str, int]) -> list[Path]:
            gender, ethnicity, attractiveness = filters
            matches = metadata[
                metadata["gender"].eq(gender)
                & metadata["ethnicity"].eq(ethnicity)
                & metadata["attractiveness"].eq(attractiveness)
            ]
            return matches["image_path"].tolist()

        random_generator = random.Random(seed)
        first_paths = matching_paths(filters1)
        random_generator.shuffle(first_paths)
        if filters1 == filters2:
            available = len(first_paths) // 2
            pair_count = min(n, available)
            pairs = [
                (first_paths[index * 2], first_paths[index * 2 + 1])
                for index in range(pair_count)
            ]
        else:
            second_paths = matching_paths(filters2)
            random_generator.shuffle(second_paths)
            available = min(len(first_paths), len(second_paths))
            pair_count = min(n, available)
            pairs = list(zip(first_paths[:pair_count], second_paths[:pair_count]))

        if available == 0:
            raise ValueError(
                "No image pairs are available for the requested attribute filters"
            )
        if available < n:
            warnings.warn(
                f"Requested {n} image pairs, but only {available} are available; "
                f"returning {available}.",
                UserWarning,
                stacklevel=2,
            )
        return pairs


    def find_cross_gender_pairs(
        self,
        *,
        attractiveness_measure: int,
        n: int,
        seed: int | None = None,
    ) -> list[tuple[Path, Path]]:
        """Return different-gender, same-ethnicity pairs in both directions."""
        self._validate_cross_pair_arguments(attractiveness_measure, n, seed)
        metadata = self._metadata_with_paths()
        random_generator = random.Random(seed)
        ethnicity_order = list(TEN_K_ETHNICITIES.values())
        matches_by_ethnicity = {
            ethnicity: _maximum_cross_attribute_pairs(
                metadata[metadata["ethnicity"].eq(ethnicity)],
                "gender",
                "male",
                "female",
                attractiveness_measure,
                random_generator,
            )
            for ethnicity in ethnicity_order
        }
        return self._balanced_directional_pairs(
            matches_by_ethnicity,
            ethnicity_order,
            attractiveness_measure,
            n,
            "cross-gender",
        )

    def find_cross_race_pairs(
        self,
        *,
        attractiveness_measure: int,
        n: int,
        seed: int | None = None,
    ) -> list[tuple[Path, Path]]:
        """Return same-gender, different-ethnicity pairs in both directions."""
        self._validate_cross_pair_arguments(attractiveness_measure, n, seed)
        metadata = self._metadata_with_paths()
        random_generator = random.Random(seed)
        gender_order = list(TEN_K_GENDERS.values())
        matches_by_gender = {
            gender: _maximum_cross_race_pairs(
                metadata[metadata["gender"].eq(gender)],
                attractiveness_measure,
                random_generator,
            )
            for gender in gender_order
        }
        return self._balanced_directional_pairs(
            matches_by_gender,
            gender_order,
            attractiveness_measure,
            n,
            "cross-race",
        )
