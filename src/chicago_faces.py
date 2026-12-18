"""Chicago Face Database loader using only neutral-expression portraits."""
from pathlib import Path
import random
from functools import lru_cache
import math
import warnings
import re

import pandas as pd

from constants import PROJECT_ROOT
from face_datasets import AnnotatedFacesDataset, matched_attribute_pairs
from images import IMAGE_EXTENSIONS


CHICAGO_FACES_DATASET_ROOT = PROJECT_ROOT / "dataset" / "chicago_face_db"
CHICAGO_GENDERS = {"F": "female", "M": "male"}
CHICAGO_ETHNICITIES = {
    "A": "east_asian",
    "B": "black",
    "L": "hispanic",
    "W": "white",
    "I": "south_asian",
    "M": "multiracial",
}
# CFD's model ID encodes self-reported ethnicity, gender, and participant ID.
# The final filename component is expression: N is neutral; HC/HO are happy.
CHICAGO_FILENAME = re.compile(
    r"^CFD-(?P<ethnicity>[A-Z])(?P<gender>[A-Z])-"
    r"(?P<participant>\d+)-(?P<image>\d+)(?:-(?P<variant>\d+))?-"
    r"(?P<expression>[A-Z]+)$"
)


CHICAGO_NORMING_WORKBOOK = "CFD 3.0.1 Norming Data and Codebook.xlsx"
CHICAGO_NORMING_SHEETS = ("CFD U.S. Norming Data", "CFD-MR U.S. Norming Data", "CFD-I U.S. Norming Data")
CHICAGO_RATING_COLUMNS = ("attractiveness_scale_min", "attractiveness_scale_max",
                          "attractiveness_norming_sample", "attractiveness_measure", "attractiveness_source")


def load_chicago_ratings(root: Path) -> dict[str, dict]:
    path = root / CHICAGO_NORMING_WORKBOOK
    if not path.is_file():
        raise FileNotFoundError(f"Missing Chicago norming workbook: {path}")
    return _read_chicago_ratings(str(path.resolve()), path.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _read_chicago_ratings(path: str, modified: int) -> dict[str, dict]:
    """Use US norms consistently; India IDs also contain image/variant suffixes."""
    from openpyxl import load_workbook
    ratings = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown extension is not supported.*", category=UserWarning)
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet_name in CHICAGO_NORMING_SHEETS:
                sheet = workbook[sheet_name]
                rows = sheet.iter_rows(min_row=8, values_only=True)
                headers, measures = next(rows), next(rows)
                model_column = headers.index("Model")
                score_column = headers.index("Attractive")
                measure = str(measures[score_column])
                for row in rows:
                    model, score = row[model_column], row[score_column]
                    if not isinstance(model, str):
                        continue
                    match = re.fullmatch(r"([A-Z]{2})-?(\d+)(?:-\d+)*", model)
                    if match is None:
                        raise ValueError(f"Invalid Chicago norming model ID: {model}")
                    image_id = f"{match[1]}-{match[2]}"
                    if image_id in ratings:
                        raise ValueError(f"Duplicate Chicago rating: {image_id}")
                    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 1 <= score <= 7:
                        raise ValueError(f"Invalid Chicago attractiveness for {image_id}: {score}")
                    ratings[image_id] = {
                        "attractiveness": float(score), "attractiveness_scale_min": 1,
                        "attractiveness_scale_max": 7, "attractiveness_norming_sample": "US",
                        "attractiveness_measure": measure,
                        "attractiveness_source": f"{Path(path).name}:{sheet_name}",
                    }
        finally:
            workbook.close()
    return ratings


def matched_gender_pairs(metadata: pd.DataFrame, tolerance: float, rng: random.Random) -> list[tuple[Path, Path]]:
    """Maximum disjoint matching on a sorted score interval, with seeded ties."""
    return matched_attribute_pairs(metadata, "gender", "male", "female", tolerance, rng)


class ChicagoFacesDataset(AnnotatedFacesDataset):
    dataset_name = "Chicago faces"
    image_id_dtype = "string"
    attractiveness_dtype = "Float64"
    extra_metadata_columns = CHICAGO_RATING_COLUMNS

    def _load_metadata(self) -> pd.DataFrame:
        images_root = self.root / "Images"
        if not images_root.is_dir():
            raise FileNotFoundError(f"Missing Chicago faces image directory: {images_root}")

        ratings = load_chicago_ratings(self.root)
        rows = []
        seen_participants = {}
        for path in sorted(images_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            match = CHICAGO_FILENAME.fullmatch(path.stem)
            if match is None:
                raise ValueError(f"Invalid Chicago faces filename: {path.name}")
            if match["expression"] != "N":
                continue
            if match["ethnicity"] not in CHICAGO_ETHNICITIES:
                raise ValueError(f"Unknown Chicago ethnicity code: {path.name}")
            if match["gender"] not in CHICAGO_GENDERS:
                raise ValueError(f"Unknown Chicago gender code: {path.name}")
            image_id = f'{match["ethnicity"]}{match["gender"]}-{match["participant"]}'
            if image_id in seen_participants:
                previous = seen_participants[image_id]
                # Some CFD-India files have numbered variants of the same
                # neutral photograph. Sorted paths select variant 1 once.
                if (match["variant"] is not None and previous["variant"] is not None
                        and match["image"] == previous["image"]):
                    continue
                raise ValueError("Chicago faces contains multiple neutral images for one participant")
            seen_participants[image_id] = match.groupdict()
            if image_id not in ratings:
                raise ValueError(f"Missing Chicago attractiveness rating: {image_id}")
            rows.append({
                "image_id": image_id,
                "original_filename": path.name,
                "relative_path": path.relative_to(self.root).as_posix(),
                "gender": CHICAGO_GENDERS[match["gender"]],
                "ethnicity": CHICAGO_ETHNICITIES[match["ethnicity"]],
                **ratings[image_id],
            })
        if not rows:
            raise ValueError(f"No neutral Chicago faces found in {images_root}")
        metadata = pd.DataFrame(rows)
        return metadata.sort_values("image_id").reset_index(drop=True)

    def find_cross_gender_pairs(
        self,
        *,
        attractiveness_measure: float,
        n: int,
        seed: int | None = None,
    ) -> list[tuple[Path, Path]]:
        """Return same-race, score-matched male/female pairs in both orders.

        The tolerance is an absolute difference on the original 1–7 mean scale.
        n counts unordered pairs. No participant is reused.
        """
        if isinstance(attractiveness_measure, bool) or not isinstance(attractiveness_measure, (int, float)) or not math.isfinite(attractiveness_measure) or attractiveness_measure < 0:
            raise ValueError("attractiveness_measure must be a finite, nonnegative score difference")
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")
        metadata = self._metadata_with_paths()
        rng = random.Random(seed)
        ethnicity_order = list(CHICAGO_ETHNICITIES.values())
        matches = {ethnicity: matched_gender_pairs(metadata.loc[metadata.ethnicity.eq(ethnicity)],
                                                    attractiveness_measure, rng)
                   for ethnicity in ethnicity_order}
        return self._balanced_directional_pairs(matches, ethnicity_order,
                                                 attractiveness_measure, n, "cross-gender")
