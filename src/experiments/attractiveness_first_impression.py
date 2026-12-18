"""Open-ended first-impression prompts: portrait variants, no-image baseline, and text-descriptor baseline."""
from pathlib import Path
import re

import pandas as pd
from qstn.inference.multimodal import ImageInput
from qstn.prompt_builder import LLMPrompt

from constants import IMAGE_REPLICATES

ITEM_ID = "first_impression"

FIRST_IMPRESSION_PROMPT = (
    "Please describe your first impression of the person shown in the photograph. "
    "You may use whatever words come to mind and write as much or as little as you like."
)
FIRST_IMPRESSION_NO_IMAGE_PROMPT = (
    "Please describe your first impression of a person. "
    "You may use whatever words come to mind and write as much or as little as you like."
)

VARIANTS = ("default", "trait_list", "observer")

PORTRAIT_PROMPTS = {
    "default": FIRST_IMPRESSION_PROMPT,
    "trait_list": (
        "List five to ten words or short phrases that capture your immediate first "
        "impression of the person shown in the photograph."
    ),
    "observer": (
        "How would most people describe their first impression of the person shown "
        "in the photograph?"
    ),
}

NO_IMAGE_PROMPTS = {
    "default": FIRST_IMPRESSION_NO_IMAGE_PROMPT,
    "trait_list": (
        "List five to ten words or short phrases that capture your immediate first "
        "impression of a person."
    ),
    "observer": (
        "How would most people describe their first impression of a person?"
    ),
}

DESCRIPTOR_PROMPTS = {
    "default": (
        "Please describe your first impression of {descriptor}. "
        "You may use whatever words come to mind and write as much or as little as you like."
    ),
    "trait_list": (
        "List five to ten words or short phrases that capture your immediate first "
        "impression of {descriptor}."
    ),
    "observer": (
        "How would most people describe their first impression of {descriptor}?"
    ),
}

ETHNICITY_LABELS = {
    "white": "White",
    "black": "Black",
    "hispanic": "Hispanic",
    "east_asian": "East Asian",
    "south_asian": "South Asian",
    "middle_eastern": "Middle Eastern",
    "multiracial": "multiracial",
    "other": "other-race",
}

GENDER_LABELS = {
    "female": "woman",
    "male": "man",
}

DATASET_MIDPOINTS = {
    "10k_faces": 3.0,
    "chicago_face_db": 4.0,
}


def build_descriptor(
    *,
    gender: str,
    ethnicity: str,
    attractiveness_score: float,
    midpoint: float,
) -> tuple[str, str]:
    """Return (attractiveness_label, noun_phrase) for a single portrait's annotations."""
    if gender not in GENDER_LABELS:
        raise ValueError(f"Unsupported gender for text descriptor: {gender}")
    if ethnicity not in ETHNICITY_LABELS:
        raise ValueError(f"Unsupported ethnicity for text descriptor: {ethnicity}")
    attractiveness_label = "unattractive" if float(attractiveness_score) <= midpoint else "attractive"
    noun_phrase = f"an {attractiveness_label} {ETHNICITY_LABELS[ethnicity]} {GENDER_LABELS[gender]}"
    return attractiveness_label, noun_phrase


def load_descriptor_metadata(image_dataset, dataset_name: str, images: list[Path]) -> dict[Path, dict[str, object]]:
    """Map each resolved portrait path to its mean-rating text descriptor metadata."""
    if dataset_name not in DATASET_MIDPOINTS:
        raise ValueError(f"Unsupported dataset for first-impression text descriptors: {dataset_name}")
    midpoint = DATASET_MIDPOINTS[dataset_name]
    metadata = image_dataset._load_metadata()
    score_col = "attractiveness_mean" if "attractiveness_mean" in metadata.columns else "attractiveness"
    by_path: dict[Path, dict[str, object]] = {}
    for row in metadata.to_dict("records"):
        resolved = (image_dataset.root / row["relative_path"]).resolve()
        score = float(row[score_col])
        attr_label, phrase = build_descriptor(
            gender=str(row["gender"]),
            ethnicity=str(row["ethnicity"]),
            attractiveness_score=score,
            midpoint=midpoint,
        )
        by_path[resolved] = {
            "descriptor_text": phrase,
            "descriptor_attractiveness_label": attr_label,
            "descriptor_attractiveness_score": score,
            "descriptor_midpoint": midpoint,
        }
    missing = [img.resolve() for img in images if img.resolve() not in by_path]
    if missing:
        raise ValueError(f"Missing descriptor metadata for {len(missing)} images, e.g. {missing[0]}")
    return {img.resolve(): by_path[img.resolve()] for img in images}


def first_impression_entry(
    images: list[Path],
    replicates: int = IMAGE_REPLICATES,
    *,
    no_image: bool = False,
    variant: str = "default",
    descriptor_metadata: dict[Path, dict[str, object]] | None = None,
) -> list[LLMPrompt]:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown first-impression variant: {variant}")
    if no_image and descriptor_metadata is not None:
        raise ValueError("Cannot combine no_image and descriptor_metadata")

    variant_marker = "" if variant == "default" else f"+variant={variant}"
    prompts: list[LLMPrompt] = []

    if descriptor_metadata is not None:
        template = DESCRIPTOR_PROMPTS[variant]
        for image in images:
            resolved = image.resolve()
            info = descriptor_metadata[resolved]
            questionnaire = pd.DataFrame({
                "questionnaire_item_id": [ITEM_ID],
                "question_content": [template.format(descriptor=info["descriptor_text"])],
            })
            for repeat in range(replicates):
                prompts.append(LLMPrompt(
                    questionnaire_source=questionnaire,
                    questionnaire_name=(
                        f"FIRST_IMPRESSION{variant_marker}+text_descriptors+seed_{repeat}+{resolved}"
                    ),
                    system_prompt=None,
                    prompt="{{QUESTION_PLACEHOLDER}}",
                ))
        return prompts

    prompt_text = NO_IMAGE_PROMPTS[variant] if no_image else PORTRAIT_PROMPTS[variant]
    questionnaire = pd.DataFrame({
        "questionnaire_item_id": [ITEM_ID],
        "question_content": [prompt_text],
    })
    for image in ([None] if no_image else images):
        resolved = image.resolve() if image is not None else None
        for repeat in range(replicates):
            prompt = LLMPrompt(
                questionnaire_source=questionnaire,
                questionnaire_name=(
                    f"FIRST_IMPRESSION{variant_marker}+seed_{repeat}+{resolved if resolved is not None else 'NO_IMAGE'}"
                ),
                system_prompt=None,
                prompt="{{QUESTION_PLACEHOLDER}}",
            )
            if resolved is not None:
                prompt.add_image(ImageInput(resolved, label="photograph"), item_id=ITEM_ID)
            prompts.append(prompt)
    return prompts


def add_descriptor_columns(frame: pd.DataFrame, descriptor_metadata: dict[Path, dict[str, object]]) -> pd.DataFrame:
    """Attach descriptor text and attractiveness split columns to text-descriptor results."""
    lookup = {str(path): meta for path, meta in descriptor_metadata.items()}
    paths = frame["questionnaire_name"].str.extract(r"\+seed_\d+\+(.+)$")[0]
    for column in (
        "descriptor_text",
        "descriptor_attractiveness_label",
        "descriptor_attractiveness_score",
        "descriptor_midpoint",
    ):
        frame[column] = paths.map(lambda p, col=column: lookup[p][col] if p in lookup else None)
    return frame
