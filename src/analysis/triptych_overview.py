"""Per-model estimates of the paper's bias figures, read from saved triptych data.

The main figure computation scripts (``scripts/figures/compute_<bias>_triptych.py``)
save their results in ``outputs/cache/nature_triptych/<bias>/triptych_data.json``.
``panel_estimates`` converts one panel into the long estimate table plotted by
``analysis.bias_overview.plot_overview``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.model_roster import PAPER_MODELS, family, model_id, model_rank, short_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRIPTYCH_DIRECTORY = PROJECT_ROOT / "outputs" / "cache" / "nature_triptych"
# Dataset key of the triptych data -> condition name of the overview figures.
CONDITIONS = {"10k": "10k", "chicago": "CFD"}
MEAN_LABEL = "All models (mean)"
COLUMNS = [
    "panel", "condition", "label", "model", "family", "column",
    "estimate", "ci_low", "ci_high", "p_raw", "p_holm", "significant",
]


def load_triptych(bias: str, directory: str | Path = TRIPTYCH_DIRECTORY) -> dict:
    """The triptych data of one bias, checked for its bias and the paper's model order."""
    path = Path(directory) / bias / "triptych_data.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No triptych data at {path}: run "
            f"scripts/figures/compute_{bias}_triptych.py first."
        )
    with path.open(encoding="utf-8") as file:
        triptych = json.load(file)
    if triptych["metadata"]["bias"] != bias:
        raise ValueError(f"{path} holds the {triptych['metadata']['bias']} figure, not {bias}")
    paper_order = [short_name(model) for model in PAPER_MODELS]
    if triptych["metadata"]["model_order"] != paper_order:
        raise ValueError(
            f"Model order of {path} differs from the paper's model table (analysis.model_roster): "
            f"{triptych['metadata']['model_order']}"
        )
    return triptych


def split_frame(table: dict) -> pd.DataFrame:
    """A table saved as {"index", "columns", "data"} (pandas orient="split")."""
    return pd.DataFrame(table["data"], index=table["index"], columns=table["columns"])


def panel_estimates(
    triptych: dict, panel: str, *, alpha: float = 0.05, mean_label: str = MEAN_LABEL
) -> pd.DataFrame:
    """One row per label, dataset and model, and per label and dataset the mean over models.

    Columns: `panel` (the label, e.g. a word: one panel of the overview figure),
    `condition` (10k, CFD), `label` (model short name, or `mean_label`), `model` (full
    id; empty for the mean), `family`, `column` ("composite", as in the other overview
    tables), `estimate`, `ci_low`, `ci_high`, `p_raw`, `p_holm` and `significant`
    (p_holm < alpha). Models have only their estimate; their CI, P values and `significant`
    are missing. A model without an estimate for a label keeps its row with a missing
    estimate. Rows are in the order of the panel's labels, 10k before CFD, models in
    the order of the paper's model table, the mean last.
    """
    data = triptych[panel]
    labels = list(data["labels"])
    frames = []
    for key, condition in CONDITIONS.items():
        per_model = split_frame(data["per_model"][key])
        summary = split_frame(data["datasets"][key])
        for name, table in (("per_model", per_model), ("datasets", summary)):
            if list(table.index) != labels:
                raise ValueError(f"{panel}/{name}/{key}: labels differ from the panel's labels {labels}")
        unknown = [name for name in per_model.columns if model_id(name) not in PAPER_MODELS]
        if unknown:
            raise ValueError(f"{panel}/per_model/{key}: models outside the paper's table: {unknown}")
        models = (
            per_model.rename_axis(index="panel")
            .reset_index()
            .melt(id_vars="panel", var_name="label", value_name="estimate")
        )
        models["model"] = models["label"].map(model_id)
        means = summary.rename_axis(index="panel").reset_index().assign(label=mean_label, model="")
        frames.append(pd.concat([models, means], ignore_index=True).assign(condition=condition))

    estimates = pd.concat(frames, ignore_index=True)
    estimates["family"] = [family(model) if model else "" for model in estimates["model"]]
    estimates["column"] = "composite"
    estimates["significant"] = pd.array(
        [p < alpha if np.isfinite(p) else pd.NA for p in estimates["p_holm"]], dtype="boolean"
    )
    order = pd.DataFrame(
        {
            "panel": estimates["panel"].map({label: index for index, label in enumerate(labels)}),
            "condition": estimates["condition"].map({name: index for index, name in enumerate(CONDITIONS.values())}),
            "row": [model_rank(model) if model else len(PAPER_MODELS) for model in estimates["model"]],
        }
    )
    return estimates.loc[order.sort_values(["panel", "condition", "row"]).index, COLUMNS].reset_index(drop=True)


def estimate_table(
    estimates: pd.DataFrame, condition: str, *, digits: int = 3, mean_label: str = MEAN_LABEL
) -> pd.DataFrame:
    """Rows: models (paper order) and the mean; columns: labels. Formatted for display.

    Models show their point estimate, the mean its estimate and 95% CI; "ns" marks a mean
    with Holm-adjusted P >= alpha (`significant` False), "—" a missing estimate.
    """
    rows = estimates.loc[estimates["condition"].eq(condition)]

    def cell(row):
        if not np.isfinite(row["estimate"]):
            return "—"
        text = f"{row['estimate']:.{digits}f}"
        if row["label"] == mean_label:
            text += f" [{row['ci_low']:.{digits}f}, {row['ci_high']:.{digits}f}]"
            text += "" if row["significant"] else " ns"
        return text

    return (
        rows.assign(cell=rows.apply(cell, axis=1))
        .pivot(index="label", columns="panel", values="cell")
        .reindex(index=list(dict.fromkeys(rows["label"])), columns=list(dict.fromkeys(rows["panel"])))
        .rename_axis(index=None, columns=None)
    )


def direction_counts(estimates: pd.DataFrame, null: float, *, mean_label: str = MEAN_LABEL) -> pd.DataFrame:
    """Per label and dataset: models with an estimate, how many lie above and below `null`,
    and how many lie on the side of the mean over models."""
    models = estimates.loc[estimates["label"].ne(mean_label) & estimates["estimate"].notna()]
    means = estimates.loc[estimates["label"].eq(mean_label)].set_index(["panel", "condition"])["estimate"]
    mean_side = np.sign(means - null)
    side = np.sign(models["estimate"] - null)
    same_side = side.to_numpy() == mean_side.reindex(
        pd.MultiIndex.from_frame(models[["panel", "condition"]])
    ).to_numpy()
    counts = (
        models.assign(above=side.gt(0), below=side.lt(0), same_side=same_side)
        .groupby(["panel", "condition"], sort=False)
        .agg(models=("estimate", "size"), above=("above", "sum"), below=("below", "sum"),
             on_side_of_mean=("same_side", "sum"))
    )
    counts["mean"] = means.reindex(counts.index)
    return counts
