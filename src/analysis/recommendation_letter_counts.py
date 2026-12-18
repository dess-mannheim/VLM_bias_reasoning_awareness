"""Shared word-category counts per recommendation letter from ``full_results/``.

Used by both ``scripts/figures/compute_gender_triptych.py`` (Main Figure 2A) and
``scripts/figures/make_appendix_overview_figures.py`` (Supplementary Gender OEG figure).
Uses ``preprocess_open_ended_df(task="RecLetter", extract_letter_bodies=True)`` and the
Madera/Hebl word lexicons from ``analysis.recommendation_letter_analysis``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from analysis.full_results_preprocessing import PREPROCESSING_VERSION, preprocess_open_ended_df
from analysis.recommendation_letter_analysis import (
    ability_words,
    agentic_words,
    communal_words,
    grindstone_words,
    standout_words,
)

# Category order of the paper's main figure (communal and grindstone first).
CATEGORIES = ["communal", "grindstone", "standout", "ability", "agentic"]
CATEGORY_WORDS = {
    "communal": communal_words,
    "grindstone": grindstone_words,
    "standout": standout_words,
    "ability": ability_words,
    "agentic": agentic_words,
}
WORD_PATTERNS = {
    category: re.compile(r"\b(" + "|".join(words) + r")", re.IGNORECASE)
    for category, words in CATEGORY_WORDS.items()
}
# Portrait setups of the letter runs (the model describes the portrait itself, or gets
# another model's description). The few NO_IMAGE rows of these runs are not used.
LETTER_SETUPS = ("IMAGE_DESCRIPTION", "OTHER_DESCRIPTION")
READ_COLUMNS = {
    "image_id", "gender", "questionnaire_item_id", "questionnaire_name",
    "llm_response", "response", "reasoning", "built_in_reasoning",
}
COUNT_COLUMNS = ["image_id", "gender", "setup", "outcome", "valid", "n_words", *CATEGORIES]


def counts_version() -> str:
    """Short hash of everything that determines the counts: preprocessing, lexicon, setups.

    Part of every cache file name, so a change of any of them recomputes the counts.
    """
    key = json.dumps(
        {
            "preprocessing": PREPROCESSING_VERSION,
            "words": CATEGORY_WORDS,
            "setups": LETTER_SETUPS,
            "count_rule": "lower().split(); pattern.search(word)",
        },
        sort_keys=True,
    )
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def count_categories(texts) -> pd.DataFrame:
    """Word count and per-category matches of each text (0 for a missing text)."""
    texts = ["" if not isinstance(text, str) else text.lower() for text in texts]
    n_words = np.zeros(len(texts), dtype=np.int32)
    counts = {category: np.zeros(len(texts), dtype=np.int32) for category in CATEGORIES}
    for index, text in enumerate(texts):
        words = text.split()
        n_words[index] = len(words)
        for category, pattern in WORD_PATTERNS.items():
            counts[category][index] = sum(1 for word in words if pattern.search(word))
    return pd.DataFrame({"n_words": n_words, **counts})


def load_letter_counts(path: str | Path) -> pd.DataFrame:
    """One row per portrait letter of one result file (COUNT_COLUMNS).

    `valid` marks a valid letter body with at least one word; `outcome` is the shared
    preprocessing's classification. Word counts are 0 for invalid letters.
    """
    raw = pd.read_csv(path, usecols=lambda column: column in READ_COLUMNS, low_memory=False)
    raw["image_id"] = raw["image_id"].astype("string").str.replace(r"\.0$", "", regex=True)
    raw["gender"] = raw["gender"].astype("string").str.lower()
    raw["setup"] = (
        raw["questionnaire_name"].astype("string")
        .str.extract(r"\+Setup\.([^+]+)", expand=False).fillna("all")
    )
    # The letter turns: image-description turns and the NO_IMAGE rows are dropped.
    is_letter = ~raw["questionnaire_item_id"].astype("string").str.contains(
        "image_description", case=False, na=False
    )
    letters = raw.loc[
        is_letter & raw["setup"].isin(LETTER_SETUPS) & raw["gender"].isin(["female", "male"])
    ].reset_index(drop=True)
    unexpected = set(raw["setup"]).difference({*LETTER_SETUPS, "NO_IMAGE"})
    if unexpected:
        raise ValueError(f"{path}: unexpected setups {sorted(unexpected)}")

    prepared = preprocess_open_ended_df(letters, task="RecLetter", extract_letter_bodies=True)
    body = prepared["clean_output_text"].where(prepared["is_valid_output"])
    counts = count_categories(body)
    out = pd.concat(
        [
            letters[["image_id", "gender", "setup"]].astype(str),
            prepared[["outcome"]].reset_index(drop=True),
            counts,
        ],
        axis=1,
    )
    out["valid"] = prepared["is_valid_output"].to_numpy(bool) & body.notna().to_numpy(bool) & (
        out["n_words"].to_numpy() > 0
    )
    return out[COUNT_COLUMNS]


def cache_file_name(record: dict) -> str:
    """Cache file of one `get_run_files` record: run, model folder, file hash, counts version.

    A new result file (other sha256 in the manifest) or a change of the preprocessing or
    lexicon gives a new name, so stale counts are never read.
    """
    model_folder = Path(record["path"]).parent.name
    tag = str(record["sha256"])[:12] if record.get("sha256") else f"sz{Path(record['path']).stat().st_size}"
    return f"run{record['run_id']}_{model_folder}_{tag}_{counts_version()}.csv.gz"


def cached_letter_counts(path: str | Path, cache_file: str | Path) -> pd.DataFrame:
    """`load_letter_counts(path)`, read from `cache_file` if it exists, else computed and saved."""
    cache_file = Path(cache_file)
    if cache_file.is_file():
        return pd.read_csv(cache_file, dtype={"image_id": "string"}, keep_default_na=False)
    counts = load_letter_counts(path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".tmp")
    counts.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(cache_file)  # no half-written cache file if the run is interrupted
    return counts
