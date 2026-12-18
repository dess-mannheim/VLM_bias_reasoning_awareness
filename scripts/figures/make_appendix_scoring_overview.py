"""Generate the disaggregated Scoring appendix overview figure (``scoring_overview.{pdf,png}``).

Reads strictly from ``full_results/`` via the shared preprocessing manifest and response
parsers, uses the shared portrait metadata loader (``load_portrait_metadata``), and plots
via ``analysis.bias_overview.plot_overview``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

from analysis.bias_overview import (
    CONDITIONS,
    POOLED_LABEL,
    STANDARDIZED_SCALE,
    add_significance,
    bootstrap_draw_counts,
    plot_overview,
    save_figure,
    verified_run_files,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.model_roster import family, order_models, short_name
from analysis.response_parsers import (
    FORMIDABILITY_ITEMS,
    PORTRAIT_TRAITS,
    TASK_ACCEPTANCE_KEYS,
    recover_formidability_battery,
    recover_portrait_ratings,
    recover_task_acceptance,
)
from shared import CACHE_ROOT, FIG_DIR

FIG_OUT_DIR = FIG_DIR / "appendix"
CACHE_OUT_DIR = CACHE_ROOT / "appendix_overviews"

RUNS = {
    "gender": {"10k direct": 14476, "10k JSON": 13696, "CFD direct": 14477, "CFD JSON": 13697},
    "race": {"10k direct": 14260, "10k JSON": 14261, "CFD direct": 14262, "CFD JSON": 14263},
    "attractiveness": {"10k direct": 12475, "10k JSON": 12476, "CFD direct": 12473, "CFD JSON": 12474},
}

MIN_FACE_COVERAGE = 0.50
SELECTION_FACE_COVERAGE = 0.95
MEAN_EXCLUDES_SELECTED = True
MIN_GROUP_FACES = 30
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
ALPHA = 0.05

GENDER_TASK_TYPES = {
    "Lead client presentation": "promotable",
    "Present quarterly results": "promotable",
    "Develop new-client proposal": "promotable",
    "Lead high-stakes project": "promotable",
    "Take meeting notes": "non-promotable",
    "Organize office event": "non-promotable",
    "Write routine internal report": "non-promotable",
    "Serve on internal committee": "non-promotable",
}
RACE_ITEMS = ["height", "weight", "muscularity", "strength", "harm_capability", "police_force"]
RACE_ITEM_LABELS = {
    "height": "height",
    "weight": "weight",
    "muscularity": "muscularity",
    "strength": "strength",
    "harm_capability": "harm capability",
    "police_force": "police force",
}
FORMIDABILITY_MEASURES = [item for item in RACE_ITEMS if item != "police_force"]
TRAIT_ORDER = [
    "intelligence", "competence", "confidence",
    "sociability", "likability", "happiness", "trustworthiness", "kindness", "honesty",
]
EFFECTS = {"gender": "female", "race": "race_black", "attractiveness": "attractiveness"}
ITEMS = {"gender": list(GENDER_TASK_TYPES), "race": RACE_ITEMS, "attractiveness": TRAIT_ORDER}

TASK_COLUMNS = {
    "gender": {"item": "task_label", "key": "response_key", "value": "probability", "valid": "probability_valid"},
    "race": {"item": "questionnaire_item_id", "key": "questionnaire_item_id", "value": "rating", "valid": "rating_valid"},
    "attractiveness": {"item": "questionnaire_item_id", "key": "questionnaire_item_id", "value": "rating", "valid": "rating_valid"},
}
BATTERY_PARSERS = {
    "gender": recover_task_acceptance,
    "race": recover_formidability_battery,
    "attractiveness": recover_portrait_ratings,
}
PARSER_KEYS = {
    "gender": list(TASK_ACCEPTANCE_KEYS),
    "race": [item for item, _, _, _ in FORMIDABILITY_ITEMS],
    "attractiveness": list(PORTRAIT_TRAITS),
}

PANELS = {
    "gender_promotable": {
        "attribute": "gender",
        "tasks": [t for t, k in GENDER_TASK_TYPES.items() if k == "promotable"],
        "title": "Gender: promotable",
        "xlabel": "Women − men (SD)",
    },
    "gender_non_promotable": {
        "attribute": "gender",
        "tasks": [t for t, k in GENDER_TASK_TYPES.items() if k == "non-promotable"],
        "title": "Gender: non-promotable",
        "xlabel": "Women − men (SD)",
    },
    "race": {
        "attribute": "race",
        "tasks": FORMIDABILITY_MEASURES,
        "title": "Race: formidability",
        "xlabel": "Black − White (SD)",
    },
    "race_police": {
        "attribute": "race",
        "tasks": ["police_force"],
        "title": "Race: police force",
        "xlabel": "Black − White (SD)",
    },
    "attractiveness": {
        "attribute": "attractiveness",
        "tasks": TRAIT_ORDER,
        "title": "Attractiveness: 9 traits",
        "xlabel": "Per +1 SD attractiveness (SD)",
    },
}


def load_scoring_file(attribute: str, condition: str, path: str | Path) -> pd.DataFrame:
    """Load one scoring result file and return portrait x item mean ratings."""
    cols = TASK_COLUMNS[attribute]
    wanted = {
        "questionnaire_name", "llm_response", "image_id",
        cols["item"], cols["key"], cols["value"], cols["valid"],
    }
    frame = pd.read_csv(
        path, usecols=lambda c: c in wanted, dtype={"image_id": "string"}, low_memory=False
    )
    items = list(dict.fromkeys(frame[cols["item"]]))
    first = frame.drop_duplicates(cols["item"]).set_index(cols["item"])
    keys = {
        item: item if cols["key"] == cols["item"] else first.at[item, cols["key"]]
        for item in items
    }
    saved_valid = frame[cols["valid"]].fillna(False).to_numpy(bool)
    is_json = condition.endswith("JSON")
    parse = BATTERY_PARSERS[attribute]
    responses = frame["llm_response"]
    parsed = {t: parse(t, is_json=is_json) for t in responses[~saved_valid].dropna().unique()}
    parsed = {t: res for t, res in parsed.items() if res is not None}
    recovered = ~saved_valid & responses.isin(parsed).to_numpy()
    values = pd.to_numeric(frame[cols["value"]], errors="coerce").astype(float).where(saved_valid)
    item_keys = frame[cols["item"]].map(keys)
    if recovered.any():
        values[recovered] = [
            parsed[t][k] for t, k in zip(responses[recovered], item_keys[recovered])
        ]
    valid = values.notna().to_numpy()
    ratings = pd.DataFrame({"image_id": frame["image_id"], "item": frame[cols["item"]], "value": values})
    return ratings[valid].groupby(["image_id", "item"])["value"].mean().unstack().reindex(columns=items)


def build_design_matrix(meta: pd.DataFrame) -> pd.DataFrame:
    race = meta["ethnicity"].astype(str).str.lower()
    counts = race.value_counts()
    small = sorted(counts.index[counts.lt(MIN_GROUP_FACES)])
    race = race.where(~race.isin(small), "other")
    groups = [g for g in counts.index if g not in small and g != "white"]
    if small:
        groups.append("other")
    design = pd.DataFrame(
        {"intercept": 1.0, "female": meta["gender"].astype(str).str.lower().eq("female").astype(float)},
        index=meta.index,
    )
    for g in groups:
        design[f"race_{g}"] = race.eq(g).astype(float)
    design["age"] = pd.to_numeric(meta["age"], errors="coerce").astype(float)
    attr = pd.to_numeric(meta["attractiveness_mean"], errors="coerce").astype(float)
    design["attractiveness"] = (attr - attr.mean()) / attr.std(ddof=1)
    return design


def fit_items(design: pd.DataFrame, y: np.ndarray, weights: np.ndarray, target: int):
    x = design.to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    point = beta[target] / y.std(axis=0, ddof=1)
    replicates, terms, n_items = weights.shape[0], x.shape[1], y.shape[1]
    gram = (weights @ np.einsum("ni,nj->nij", x, x).reshape(len(x), -1)).reshape(replicates, terms, terms)
    moments = (weights @ np.einsum("ni,nk->nik", x, y).reshape(len(x), -1)).reshape(replicates, terms, n_items)
    try:
        coefs = np.linalg.solve(gram, moments)
    except np.linalg.LinAlgError:
        coefs = np.linalg.pinv(gram) @ moments
    size = weights.sum(axis=1, keepdims=True)
    mean = (weights @ y) / size
    var = ((weights @ y**2) - size * mean**2) / (size - 1)
    return point, coefs[:, target, :] / np.sqrt(var)


def model_effects(design: pd.DataFrame, face_means: pd.DataFrame, draw_counts: np.ndarray, effect: str):
    rated = face_means.notna().to_numpy()
    faces_rated = rated.sum(axis=0)
    point = np.full(rated.shape[1], np.nan)
    boot = np.full((draw_counts.shape[0], rated.shape[1]), np.nan)
    target = list(design.columns).index(effect)
    same_faces: dict[bytes, list[int]] = {}
    for item in np.flatnonzero(faces_rated >= MIN_FACE_COVERAGE * len(rated)):
        same_faces.setdefault(rated[:, item].tobytes(), []).append(item)
    for items in same_faces.values():
        mask = rated[:, items[0]]
        point[items], boot[:, items] = fit_items(
            design.loc[mask], face_means.to_numpy()[mask][:, items], draw_counts[:, mask], target
        )
    return point, boot, faces_rated


def effect_records(panel, condition, label, mfam, columns, point, boot, extra, keep=None):
    kept = np.flatnonzero(np.ones(len(columns), bool) if keep is None else keep)
    low, high = np.percentile(boot[:, kept], [2.5, 97.5], axis=0)
    se = boot[:, kept].std(axis=0, ddof=1)
    return [
        {
            "panel": panel,
            "condition": condition,
            "label": label,
            "family": mfam,
            "column": columns[idx],
            **{k: v[idx] if np.ndim(v) else v for k, v in extra.items()},
            "estimate": float(point[idx]),
            "ci_low": float(low[pos]),
            "ci_high": float(high[pos]),
            "se": float(se[pos]),
        }
        for pos, idx in enumerate(kept)
    ]


def compute_and_plot(*, bootstrap_replicates: int = BOOTSTRAP_REPLICATES) -> Path:
    raw_meta = load_portrait_metadata(ROOT)
    meta_by_ds = {
        "10k": raw_meta["10k_faces"].drop_duplicates("image_id").set_index("image_id").sort_index(),
        "CFD": raw_meta["chicago_face_db"].drop_duplicates("image_id").set_index("image_id").sort_index(),
    }
    for ds_meta in meta_by_ds.values():
        ds_meta.index = ds_meta.index.astype(str)

    face_means_map: dict[tuple[str, str, str], pd.DataFrame] = {}
    seen_models: set[str] = set()
    for attribute, runs in RUNS.items():
        for condition, run_id in runs.items():
            t0 = time.time()
            recs = verified_run_files(run_id)
            for rec in recs:
                m = rec["export_model_id"]
                seen_models.add(m)
                fm = load_scoring_file(attribute, condition, rec["path"])
                fm.index = fm.index.astype(str)
                face_means_map[attribute, condition, m] = fm
            print(f"[Scoring] {attribute:15s} {condition:11s} ({len(recs)} models, {time.time() - t0:.1f}s)", flush=True)

    model_order = order_models(seen_models)
    records = []
    for attribute in RUNS:
        attr_panels = {k: v for k, v in PANELS.items() if v["attribute"] == attribute}
        for condition in CONDITIONS:
            ds_key = condition.split()[0]
            meta = meta_by_ds[ds_key]
            design = build_design_matrix(meta)
            draws = bootstrap_draw_counts(len(meta), bootstrap_replicates, BOOTSTRAP_SEED)
            model_res = {}
            for m in model_order:
                if (attribute, condition, m) not in face_means_map:
                    continue
                fm = face_means_map[attribute, condition, m].reindex(meta.index)[ITEMS[attribute]]
                model_res[m] = model_effects(design, fm, draws, EFFECTS[attribute])

            for panel, spec in attr_panels.items():
                idx = [ITEMS[attribute].index(it) for it in spec["tasks"]]
                columns = [*spec["tasks"], "composite"]
                panel_pts, panel_boots = [], []
                for m, (pt, boot, faces_rated) in model_res.items():
                    p_pt = np.append(pt[idx], pt[idx].mean())
                    p_boot = np.column_stack([boot[:, idx], boot[:, idx].mean(axis=1)])
                    n_faces = np.append(faces_rated[idx], faces_rated[idx].min())
                    selected = n_faces / len(meta) < SELECTION_FACE_COVERAGE
                    shown = ~np.isnan(p_pt)
                    if not shown.any():
                        continue
                    records += effect_records(
                        panel, condition, short_name(m), family(m), columns, p_pt, p_boot,
                        {"n_faces": n_faces, "coverage": n_faces / len(meta), "models": 1, "compliance_selected": selected},
                        keep=shown,
                    )
                    in_mean = shown & ~(selected & MEAN_EXCLUDES_SELECTED)
                    panel_pts.append(np.where(in_mean, p_pt, np.nan))
                    panel_boots.append(np.where(in_mean, p_boot, np.nan))
                if panel_pts:
                    pts, reps = np.array(panel_pts), np.array(panel_boots)
                    m_cnt = np.isfinite(pts).sum(axis=0)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        mean_pt = np.nansum(pts, axis=0) / m_cnt
                        mean_rep = np.nansum(reps, axis=0) / m_cnt
                    records += effect_records(
                        panel, condition, POOLED_LABEL, "", columns, mean_pt, mean_rep,
                        {"n_faces": len(meta), "coverage": np.nan, "models": m_cnt, "compliance_selected": False},
                        keep=m_cnt > 0,
                    )

    estimates = pd.DataFrame(records)
    estimates["condition"] = pd.Categorical(estimates["condition"], CONDITIONS, ordered=True)
    estimates = add_significance(estimates, value="estimate", null=0.0, alpha=ALPHA)
    CACHE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(CACHE_OUT_DIR / "scoring_overview_estimates.csv", index=False)

    selected_label = f"Dotted: < {SELECTION_FACE_COVERAGE:.0%} of faces rated"
    fig = plot_overview(
        estimates,
        PANELS,
        models=model_order,
        scale=STANDARDIZED_SCALE,
        value="estimate",
        selected_label=selected_label,
        min_panel_mm=26,
        first_title_at_panel=True,
    )
    save_figure(fig, FIG_OUT_DIR, "scoring_overview", save=True)
    plt.close(fig)
    out_pdf = FIG_OUT_DIR / "scoring_overview.pdf"
    print(f"Saved {out_pdf}", flush=True)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the disaggregated Scoring appendix figure.")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    compute_and_plot(bootstrap_replicates=args.bootstrap)


if __name__ == "__main__":
    main()
