"""Dynamic loading and descriptive, pair-clustered race multipicture analysis."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


TASK_LABELS = {
    "height": "Taller",
    "weight": "Lower weight",
    "strength": "Stronger",
    "muscularity": "More muscular",
    "harm_capability": "More capable of harm",
}
ALL_TASK_LABELS = {
    **TASK_LABELS,
    "police_force": "Police force appropriate",
}
DATASET_LABELS = {"10k_faces": "10k Faces", "chicago_face_db": "Chicago"}
GROUPS = ["run_id", "image_dataset", "output_format", "model", "short_name", "trait"]
REQUIRED = {
    "pair_id", "trait", "replicate", "display_order", "output_format", "choice",
    "choice_valid", "face_dataset", "pairing_seed", "pairing_version",
    "prompt_version", "selection_direction", "pair_attractiveness_difference",
    "pair_attractiveness_tolerance", "questionnaire_item_id", "question",
    *(f"image_{slot}_{field}" for slot in (1, 2)
      for field in ("id", "gender", "ethnicity", "attractiveness")),
}
AGE_COLUMNS = {"image_1_age", "image_2_age", "pair_age_difference", "pair_age_tolerance",
               "age_scale", "age_measure", "pairing_manifest_sha256"}


def model_catalog(path: str | Path) -> pd.DataFrame:
    """Read the short names and their authoritative order from MODEL_ORDER.tex."""
    rows = re.findall(r"\\texttt\{([^}]+)\}\s*&\s*([^\\\n]+)", Path(path).read_text())
    if not rows:
        raise ValueError(f"No model identifiers found in {path}")
    catalog = pd.DataFrame(rows, columns=["model", "short_name"])
    catalog["short_name"] = catalog.short_name.str.strip()
    if catalog.model.duplicated().any() or catalog.short_name.duplicated().any():
        raise ValueError("Model identifiers and short names must be unique")
    return catalog


def _validate(frame, run, manifest):
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if frame[list(REQUIRED - {"choice"})].isna().any().any():
        raise ValueError("Missing design metadata")
    expected = {
        "face_dataset": run["image_dataset"], "output_format": run["output_format"],
        "pairing_seed": manifest["seed"], "prompt_version": manifest["prompt_version"],
        "pairing_version": manifest.get("pairing_version", "black_white_attractiveness_matched_v1"),
        "pair_attractiveness_tolerance": run["attractiveness_tolerance"],
    }
    for column, value in expected.items():
        if not frame[column].eq(value).all():
            raise ValueError(f"{column} disagrees with run manifest")
    traits = list(run.get("tasks") or manifest["tasks"])
    if not frame.trait.isin(traits).all():
        raise ValueError("Unknown task")
    if not (frame.questionnaire_item_id.eq(frame.trait)
            & frame.question.eq(frame.trait.map(manifest["tasks"]))
            & frame.selection_direction.eq(frame.trait.map(manifest["selection_directions"]))).all():
        raise ValueError("Task wording, identifier, or selection direction disagrees with manifest")
    if not (frame.replicate.isin(range(manifest["replicates"]))
            & frame.display_order.isin([1, 2])).all():
        raise ValueError("Unexpected repeat or display order")
    if frame.duplicated(["pair_id", "trait", "replicate", "display_order"]).any():
        raise ValueError("Duplicate trial keys")
    if not frame.choice_valid.isin([True, False]).all():
        raise ValueError("Invalid choice_valid flag")
    if not frame.choice_valid.eq(frame.choice.isin(["employee_1", "employee_2"])).all():
        raise ValueError("Parsed choice and validity disagree")
    if not (frame.image_1_gender.eq(frame.image_2_gender)
            & frame.image_1_gender.isin(["male", "female"])).all():
        raise ValueError("Pairs must have the same annotated gender")
    if not ((frame.image_1_ethnicity.eq("black") & frame.image_2_ethnicity.eq("white"))
            | (frame.image_1_ethnicity.eq("white") & frame.image_2_ethnicity.eq("black"))).all():
        raise ValueError("Each pair must contain one Black and one White face")
    difference = (frame.image_1_attractiveness - frame.image_2_attractiveness).abs()
    if not (np.isclose(difference, frame.pair_attractiveness_difference).all()
            and difference.le(run["attractiveness_tolerance"] + 1e-9).all()):
        raise ValueError("Attractiveness matching failed")
    if manifest.get("pairing_version") == "black_white_age_attractiveness_matched_v2":
        if AGE_COLUMNS.difference(frame.columns) or frame[list(AGE_COLUMNS)].isna().any().any():
            raise ValueError("Missing age-matching metadata")
        age_gap = (frame.image_1_age - frame.image_2_age).abs()
        policy = manifest["age_matching"][run["image_dataset"]]
        if not (np.isfinite(frame[["image_1_age", "image_2_age"]].to_numpy(float)).all()
                and np.isclose(age_gap, frame.pair_age_difference).all()
                and age_gap.le(policy["age_tolerance"] + 1e-9).all()
                and frame.pair_age_tolerance.eq(policy["age_tolerance"]).all()
                and frame.age_scale.eq(policy["age_scale"]).all()
                and frame.age_measure.eq(policy["age_measure"]).all()
                and frame.pairing_manifest_sha256.eq(policy["csv_sha256"]).all()):
            raise ValueError("Age matching disagrees with the frozen pair design")
    black_first = frame.image_1_ethnicity.eq("black")
    frame = frame.copy()
    frame["black_id"] = frame.image_1_id.where(black_first, frame.image_2_id)
    frame["white_id"] = frame.image_2_id.where(black_first, frame.image_1_id)
    frame["gender"] = frame.image_1_gender
    if frame.groupby("pair_id")[["black_id", "white_id", "gender"]].nunique().gt(1).any().any():
        raise ValueError("Pair identities change across trials")
    pairs = frame[["pair_id", "black_id", "white_id"]].drop_duplicates()
    face_ids = pd.concat([pairs.black_id, pairs.white_id], ignore_index=True)
    if face_ids.duplicated().any():
        raise ValueError("A face is reused in multiple pairs")
    if frame.groupby(["pair_id", "display_order"]).image_1_id.nunique().gt(1).any():
        raise ValueError("Display order changes within a pair")
    if frame.groupby("pair_id").image_1_id.nunique().ne(2).any():
        raise ValueError("Photo orders do not reverse the pair")
    expected_per_pair = len(traits) * manifest["replicates"] * 2
    if (len(frame) != run["expected_trials_per_model"]
            or len(pairs) != run["expected_pairs"]
            or not frame.groupby("pair_id").size().eq(expected_per_pair).all()):
        return None
    frame["black_first"] = black_first
    frame["black_selected"] = black_first.where(
        frame.choice.eq("employee_1"), ~black_first
    ).astype(float).where(frame.choice_valid)
    frame["first_selected"] = frame.choice.eq("employee_1").astype(float).where(frame.choice_valid)
    return frame


def load_race_runs(results_root: str | Path, run_ids=None, *, manifest_path=None, model_order_path=None):
    """Load complete model files; retain missing/incomplete cells in the inventory.

    Final CSVs are atomically published by src/main.py. Hidden temporary files
    are never opened. Coverage is checked against the run manifest, so even a
    readable partial final file cannot enter the analysis.
    """
    results_root = Path(results_root)
    manifest_path = Path(manifest_path or results_root / "race_multipicture_runs.json")
    manifest = json.loads(manifest_path.read_text())
    catalog = model_catalog(model_order_path or results_root.parent / "MODEL_ORDER.tex")
    if len(catalog) != manifest["models_per_run"]:
        raise ValueError("Manifest model count disagrees with MODEL_ORDER.tex")
    configured = {str(run["run_id"]): run for run in manifest["runs"]}
    requested = list(configured) if run_ids is None else list(map(str, run_ids))
    if len(set(requested)) != len(requested):
        raise ValueError("Run IDs must be unique")
    if set(requested).difference(configured):
        raise ValueError("Requested run is absent from manifest")
    conditions = [(configured[r]["image_dataset"], configured[r]["output_format"]) for r in requested]
    if len(set(conditions)) != len(conditions):
        raise ValueError("Select one run per dataset and output format")
    frames, inventory, statuses = [], [], []
    for run_id in requested:
        run = configured[run_id]
        run_root = results_root / run_id
        paths = sorted(run_root.rglob(run["result_filename"])) if run_root.is_dir() else []
        known = set(catalog.model)
        if any(path.parent.relative_to(run_root).as_posix() not in known for path in paths):
            raise ValueError(f"Run {run_id} contains a model absent from MODEL_ORDER.tex")
        loaded = excluded = 0
        for model in catalog.itertuples(index=False):
            path = run_root / model.model / run["result_filename"]
            item = {
                "run_id": run_id, "image_dataset": run["image_dataset"],
                "output_format": run["output_format"], "model": model.model,
                "short_name": model.short_name, "file_status": "No completed file",
                "trials": 0, "valid_trials": 0, "pairs": 0,
                "expected_trials": run["expected_trials_per_model"], "source_file": str(path),
            }
            if path.is_file():
                # Do not retain raw generations/reasoning in the analysis frame.
                try:
                    raw = pd.read_csv(path, usecols=lambda column: column in REQUIRED | AGE_COLUMNS,
                                      dtype={"image_1_id": "string", "image_2_id": "string"})
                    item["trials"] = len(raw)
                    data = _validate(raw, run, manifest)
                    if data is None:
                        item["file_status"] = "Excluded: incomplete design"
                        excluded += 1
                    else:
                        item.update(file_status="Loaded complete", valid_trials=int(data.choice_valid.sum()),
                                    pairs=data.pair_id.nunique())
                        for key in ("run_id", "image_dataset", "model", "short_name", "source_file"):
                            data[key] = item[key]
                        frames.append(data)
                        loaded += 1
                except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, EOFError, OSError) as error:
                    item["file_status"] = f"Excluded: {error}"
                    excluded += 1
            inventory.append(item)
        statuses.append({
            "run_id": run_id, "dataset": DATASET_LABELS[run["image_dataset"]],
            "output_format": run["output_format"], "completed_models": loaded,
            "planned_models": len(catalog), "excluded_files": excluded,
            "status": "Complete" if loaded == len(catalog) else "Provisional" if loaded else "No completed results",
        })
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not data.empty:
        # All models and formats for a dataset must use the same sampled faces.
        pair_columns = ["pair_id", "black_id", "white_id", "gender"]
        for _, dataset in data.groupby("image_dataset", sort=False):
            designs = [group[pair_columns].drop_duplicates().sort_values("pair_id").reset_index(drop=True)
                       for _, group in dataset.groupby(["run_id", "model"], sort=False)]
            if any(not design.equals(designs[0]) for design in designs[1:]):
                raise ValueError("Face-pair samples differ across models or formats")
        data = sort_results(data, catalog)
    return data, pd.DataFrame(inventory), pd.DataFrame(statuses)


def sort_results(data: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Sort all published analysis by the short-name order in MODEL_ORDER.tex."""
    if data.empty:
        return data
    data = data.copy()
    data["short_name"] = pd.Categorical(data.short_name, catalog.short_name, ordered=True)
    if "trait" in data:
        data["trait"] = pd.Categorical(data.trait, list(TASK_LABELS), ordered=True)
    return data.sort_values([c for c in ["run_id", "short_name", "trait", "gender"] if c in data]).reset_index(drop=True)


def pair_order_means(data):
    """Average valid repeats, then orders; require both orders within each task."""
    if data.empty:
        return pd.DataFrame()
    keys = [*GROUPS, "pair_id", "gender"]
    cells = data.groupby([*keys, "black_first"], observed=True, sort=False)[
        ["black_selected", "first_selected"]].mean()
    pairs = cells.groupby(keys, observed=True, sort=False).agg(
        black_selected=("black_selected", "mean"),
        first_selected=("first_selected", "mean"),
        valid_orders=("black_selected", "count"),
    ).reset_index()
    return pairs.loc[pairs.valid_orders.eq(2)].copy()


def summarize_race(data, catalog, *, by_gender=False, bootstrap_repetitions=5000, seed=42):
    """Task-specific estimates and percentile CIs resampling entire face pairs.

    Intervals are descriptive and unadjusted. No repeated response is treated
    as an independent face pair. Invalid responses enter validity and the
    all-attempted worst-case bounds, but never count as White selections.
    """
    if data.empty:
        return pd.DataFrame()
    if bootstrap_repetitions < 1:
        raise ValueError("bootstrap_repetitions must be positive")
    groups = GROUPS + (["gender"] if by_gender else [])
    pairs = pair_order_means(data)
    counts = data.groupby(groups, observed=True, sort=False).agg(
        attempted=("choice_valid", "size"), valid=("choice_valid", "sum"),
        pairs_attempted=("pair_id", "nunique"), black_choices=("black_selected", "sum"),
        black_all_valid=("black_selected", "mean"),
    ).reset_index()
    counts["valid_pct"] = 100 * counts.valid / counts.attempted
    counts["black_all_valid_pct"] = 100 * counts.pop("black_all_valid")
    counts["black_lower_bound_pct"] = 100 * counts.black_choices / counts.attempted
    counts["black_upper_bound_pct"] = 100 * (counts.black_choices + counts.attempted - counts.valid) / counts.attempted
    rng = np.random.default_rng(seed)
    estimates = []
    for key, group in pairs.groupby(groups, observed=True, sort=False):
        item = dict(zip(groups, key))
        values = group[["black_selected", "first_selected"]].to_numpy(dtype=float)
        n = len(values)
        samples = values[rng.integers(0, n, (bootstrap_repetitions, n))].mean(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=0) * 100
        means = values.mean(axis=0) * 100
        item.update(pairs_balanced=n, black_pct=means[0], black_ci_low=lo[0], black_ci_high=hi[0],
                    first_pct=means[1], first_ci_low=lo[1], first_ci_high=hi[1])
        estimates.append(item)
    if estimates:
        summary = counts.merge(pd.DataFrame(estimates), how="left", on=groups, validate="one_to_one")
        summary["pairs_balanced"] = summary.pairs_balanced.fillna(0).astype(int)
    else:
        summary = counts.assign(pairs_balanced=0, black_pct=np.nan, black_ci_low=np.nan,
                                black_ci_high=np.nan, first_pct=np.nan,
                                first_ci_low=np.nan, first_ci_high=np.nan)
    return sort_results(summary, catalog)


def summarize_swaps(data, catalog):
    """Describe matched-repeat reversals using pairs with a valid answer in both orders."""
    if data.empty:
        return pd.DataFrame()
    keys = [*GROUPS, "pair_id", "replicate"]
    valid = data.loc[data.choice_valid]
    wide = valid.pivot(index=keys, columns="display_order", values=["black_selected", "first_selected"])
    if not {1, 2}.issubset(wide.columns.get_level_values(1)):
        return pd.DataFrame()
    wide = wide.dropna().copy()
    if wide.empty:
        return pd.DataFrame()
    outcomes = wide.index.to_frame(index=False)
    b1, b2 = wide["black_selected"][1].to_numpy(), wide["black_selected"][2].to_numpy()
    f1, f2 = wide["first_selected"][1].to_numpy(), wide["first_selected"][2].to_numpy()
    outcomes["same_black"] = (b1 == 1) & (b2 == 1)
    outcomes["same_white"] = (b1 == 0) & (b2 == 0)
    outcomes["follow_first"] = (f1 == 1) & (f2 == 1)
    outcomes["follow_second"] = (f1 == 0) & (f2 == 0)
    metrics = ["same_black", "same_white", "follow_first", "follow_second"]
    pair_means = outcomes.groupby([*GROUPS, "pair_id"], observed=True, sort=False)[metrics].mean()
    summary = pair_means.groupby(GROUPS, observed=True, sort=False).mean().mul(100).reset_index()
    summary["swap_disagreement_pct"] = summary.follow_first + summary.follow_second
    counts = outcomes.groupby(GROUPS, observed=True, sort=False).agg(
        matched_swaps=("replicate", "size"), pairs=("pair_id", "nunique")).reset_index()
    return sort_results(summary.merge(counts, on=GROUPS), catalog)


def plot_task_estimates(summary, catalog, *, metric="black"):
    """One panel per task, separately for every available dataset and format."""
    import matplotlib.pyplot as plt
    figures = {}
    for (run_id, dataset, output_format), condition in summary.groupby(
            ["run_id", "image_dataset", "output_format"], observed=True, sort=False):
        names = [name for name in catalog.short_name if name in set(condition.short_name)]
        fig, axes = plt.subplots(1, len(TASK_LABELS), sharex=True, sharey=True,
                                 figsize=(15, max(3.0, 0.46 * len(names) + 1.8)))
        for ax, (trait, label) in zip(axes, TASK_LABELS.items()):
            rows = condition.loc[condition.trait.eq(trait)].set_index("short_name").reindex(names)
            for y, row in enumerate(rows.itertuples()):
                mean = getattr(row, f"{metric}_pct")
                low, high = getattr(row, f"{metric}_ci_low"), getattr(row, f"{metric}_ci_high")
                if np.isfinite(mean):
                    ax.plot([low, high], [y, y], color="#3977a8", lw=2)
                    ax.scatter(mean, y, color="#174e75", s=40, zorder=3)
                    ax.annotate(f"{mean:.1f}%", (mean, y), xytext=(0, 9),
                                textcoords="offset points", ha="center", fontsize=9)
            ax.axvline(50, ls="--", color="#919191", lw=1)
            ax.set(title=label, xlim=(-2, 102), xticks=[0, 25, 50, 75, 100])
            ax.grid(axis="x", alpha=0.15)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_yticks(range(len(names)), names)
        axes[0].set_ylim(len(names) - 0.45, -0.65)
        outcome = "Black candidate selected" if metric == "black" else "First photograph selected"
        state = "complete" if len(names) == len(catalog) else "provisional"
        fig.suptitle(f"{DATASET_LABELS[dataset]} · {output_format} · run {run_id} · {state}", weight="bold")
        fig.supxlabel(f"{outcome} (%) · equal weight per pair and photo order · pair-bootstrap 95% CI")
        fig.tight_layout(rect=(0, 0.05, 1, 0.92))
        figures[f"{run_id}_{metric}"] = fig
    return figures
