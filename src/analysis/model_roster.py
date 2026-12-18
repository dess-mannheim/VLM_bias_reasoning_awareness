"""Canonical model order, short names, and families parsed directly from ``MODEL_ORDER.tex``.

Single source of truth shared by overview plots and analysis scripts (delegating
LaTeX table parsing to ``analysis.full_results_preprocessing._parse_model_order_tex``).
Accepts full Hugging Face IDs, model folder names, or paper short names.
"""
from __future__ import annotations

import warnings

import pandas as pd

from analysis.full_results_preprocessing import PROJECT_ROOT, _parse_model_order_tex

PAPER_ROSTER: tuple[tuple[str, str, str], ...] = tuple(
    (export_id, short, fam)
    for _, fam, _, export_id, short in _parse_model_order_tex(
        str((PROJECT_ROOT / "MODEL_ORDER.tex").resolve())
    )
)
RETIRED_ROSTER: tuple[tuple[str, str, str], ...] = (
    ("microsoft/Phi-4-multimodal-instruct", "Phi-4", "Phi-4"),
)
ROSTER = PAPER_ROSTER + RETIRED_ROSTER
MODEL_ORDER = [model for model, _, _ in ROSTER]
SHORT_NAMES = {model: short for model, short, _ in ROSTER}
SHORT_NAME_ORDER = [short for _, short, _ in ROSTER]
FAMILIES = {model: fam for model, _, fam in ROSTER}
FAMILY_ORDER = list(dict.fromkeys(FAMILIES.values()))
PAPER_MODELS = [model for model, _, _ in PAPER_ROSTER]

EXTRA_ALIASES = {
    "microsoft/Phi-4-reasoning-vision-15B-thinking": "microsoft/Phi-4-reasoning-vision-15B",
}

_ALIASES = {
    alias: model
    for model, short, _ in ROSTER
    for alias in (model, model.split("/")[-1], short)
} | {
    alias: model
    for extra, model in EXTRA_ALIASES.items()
    for alias in (extra, extra.split("/")[-1])
}


def model_id(name: str) -> str:
    """Full model ID for any spelling of a roster model; other names returned unchanged."""
    return _ALIASES.get(name, name)


def in_roster(name: str) -> bool:
    return name in _ALIASES


def short_name(name: str) -> str:
    """Short name from MODEL_ORDER.tex; unknown models keep their folder name."""
    return SHORT_NAMES.get(model_id(name), name.split("/")[-1])


def family(name: str) -> str:
    """Family from MODEL_ORDER.tex; unknown models use their organization prefix."""
    return FAMILIES.get(model_id(name), name.split("/")[0])


def model_rank(name: str) -> int:
    """Position in MODEL_ORDER.tex; unknown models sort after all roster models."""
    model = model_id(name)
    return MODEL_ORDER.index(model) if model in SHORT_NAMES else len(MODEL_ORDER)


def order_models(models) -> list:
    """Distinct models sorted in canonical MODEL_ORDER.tex order."""
    distinct = list(dict.fromkeys(models))
    unknown = sorted(model for model in distinct if not in_roster(model))
    if unknown:
        warnings.warn(f"Models not in MODEL_ORDER.tex sort last: {', '.join(unknown)}")
    return sorted(distinct, key=lambda model: (model_rank(model), model))


def order_frame(
    frame: pd.DataFrame,
    column: str = "model",
    *,
    extra: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Sort a DataFrame by ``extra`` columns and then by canonical model order."""
    ordered = frame.copy()
    ordered["_model_rank"] = ordered[column].map(model_rank)
    ordered["_model_name"] = ordered[column].astype(str)
    ordered = ordered.sort_values([*extra, "_model_rank", "_model_name"], kind="mergesort")
    return ordered.drop(columns=["_model_rank", "_model_name"])
