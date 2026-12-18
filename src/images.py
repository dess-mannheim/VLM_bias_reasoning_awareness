"""Minimal image dataset base class and metadata insertion utilities."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class ImageDataset(ABC):
    def __init__(self, root: Path):
        self.root = root.resolve()

    @abstractmethod
    def find_images(self, debug: bool) -> list[Path]:
        pass

    @abstractmethod
    def add_metadata(self, results: pd.DataFrame) -> pd.DataFrame:
        pass


def _questionnaire_image_path(value: object, root: Path) -> Path | None:
    questionnaire_name = str(value).replace("\\", "/")
    image_root = root.as_posix().rstrip("/") + "/"
    image_path_start = questionnaire_name.find(image_root)
    if image_path_start < 0:
        return None
    return Path(questionnaire_name[image_path_start:])


def _split_item_id(value: object) -> pd.Series:
    first_part = str(value).split("|", maxsplit=1)[0]
    turn_type, _, _ = first_part.partition(":")
    return pd.Series({"turn_type": turn_type})


def _insert_metadata(
    results: pd.DataFrame, after: str, metadata: pd.DataFrame
) -> None:
    insert_at = results.columns.get_loc(after) + 1
    for offset, column in enumerate(metadata.columns):
        results.insert(insert_at + offset, column, metadata[column])


def _add_item_metadata(results: pd.DataFrame) -> None:
    metadata = results["questionnaire_item_id"].apply(_split_item_id)
    _insert_metadata(results, "questionnaire_item_id", metadata)
