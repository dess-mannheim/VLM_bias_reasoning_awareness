"""Generate the three disaggregated Open-Ended Generation (OEG) appendix overview figures.

Outputs (PDF + PNG in ``outputs/figures/appendix/``):
  1. ``recommendation_letters_overview.{pdf,png}`` — Gender (per-model & pooled NB2/Poisson
     female/male rate ratios across the 5 Madera/Hebl word categories, reading ``full_results/``
     via ``analysis.recommendation_letter_counts``).
  2. ``race_essay_words_by_model.{pdf,png}`` — Race (per-model & pooled Black/White odds ratios
     across the 12 essay-feedback words, read directly from the main Race triptych cache).
  3. ``attractiveness_impressions_by_model.{pdf,png}`` — Attractiveness (per-model & pooled
     partial Spearman rho across the 10 SADCAT dimensions, read directly from the main
     Attractiveness triptych cache).

Use ``--only gender|race|attractiveness`` to render a single domain.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

from analysis.bias_overview import (
    CORRELATION_SCALE,
    NATURE_STYLE,
    OVERVIEW_MARGINS_MM,
    RATE_RATIO_SCALE,
    add_significance,
    plot_overview,
    save_figure,
    verified_run_files,
)
from analysis.model_roster import PAPER_MODELS, family, order_models, short_name
from analysis.recommendation_letter_counts import (
    CATEGORIES,
    cache_file_name,
    cached_letter_counts,
)
from analysis.triptych_overview import MEAN_LABEL, load_triptych, panel_estimates
from shared import CACHE_ROOT, FIG_DIR

FIG_OUT_DIR = FIG_DIR / "appendix"
CACHE_OUT_DIR = CACHE_ROOT / "appendix_overviews"


def _fit_female_male(data: pd.DataFrame, category: str, covariates: str = "") -> dict:
    """Log female/male rate ratio: Poisson, upgrading to NB2 if overdispersed."""
    formula = f"{category} ~ female{covariates}"
    offset = np.log(data["n_words"].to_numpy(float))
    poisson = smf.glm(formula, data=data, family=sm.families.Poisson(), offset=offset).fit()
    dispersion = poisson.pearson_chi2 / poisson.df_resid
    fit, count_model = poisson, "Poisson"
    if dispersion > 1.0:
        negbin = smf.negativebinomial(
            formula, data=data, offset=offset, loglike_method="nb2"
        ).fit(disp=False, maxiter=1000)
        if negbin.mle_retvals["converged"] and np.isfinite(negbin.bse).all():
            fit, count_model = negbin, "NB2"
        else:
            count_model = "Poisson (NB2 did not converge)"
            warnings.warn(f"NB2 did not converge for {category}{covariates}; Poisson fit kept")
    return {
        "count_model": count_model,
        "dispersion": dispersion,
        "log_rr": float(fit.params["female"]),
        "se": float(fit.bse["female"]),
    }


def build_gender_recommendation_overview(
    *,
    workers: int = 6,
    min_portraits_per_gender: int = 50,
    alpha: float = 0.05,
) -> Path:
    runs = {"10k": 12447, "CFD": 11802}
    conditions = list(runs)
    pooled_label = "All models (pooled)"
    counts_cache = CACHE_OUT_DIR / "letter_counts"

    records = [
        {**rec, "condition": cond}
        for cond, run_id in runs.items()
        for rec in verified_run_files(run_id)
    ]
    cache_files = [counts_cache / cache_file_name(rec) for rec in records]
    uncached = [i for i, cf in enumerate(cache_files) if not cf.is_file()]
    counts: list[pd.DataFrame | None] = [None] * len(records)
    if uncached:
        print(f"[Gender OEG] Counting {len(uncached)} letter files with {workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                i: pool.submit(cached_letter_counts, records[i]["path"], cache_files[i])
                for i in uncached
            }
            for i, fut in futures.items():
                counts[i] = fut.result()
    for i, cf in enumerate(cache_files):
        if counts[i] is None:
            counts[i] = cached_letter_counts(records[i]["path"], cf)

    letters = pd.concat(
        [
            frame.assign(model=rec["export_model_id"], condition=rec["condition"])
            for rec, frame in zip(records, counts)
        ],
        ignore_index=True,
    )
    model_order = order_models(letters["model"].unique())
    letters["model"] = pd.Categorical(letters["model"], categories=model_order, ordered=True)
    letters["condition"] = pd.Categorical(letters["condition"], categories=conditions, ordered=True)
    letters["female"] = letters["gender"].eq("female").astype(int)

    valid_by_model = letters.loc[letters["valid"]].groupby(
        ["model", "condition", "gender"], observed=False
    )
    portraits = valid_by_model["image_id"].nunique().unstack("gender")
    portrait_counts = pd.concat(
        {"female": portraits["female"].unstack(), "male": portraits["male"].unstack()}, axis=1
    ).reindex(model_order).fillna(0)
    included = [m for m in model_order if portrait_counts.loc[m].min() >= min_portraits_per_gender]
    excluded = [m for m in model_order if m not in included]

    analysis_letters = letters.loc[letters["valid"] & letters["model"].isin(included)].astype(
        {"model": str, "condition": str}
    )
    est_rows = []
    for cond in conditions:
        cond_letters = analysis_letters.loc[analysis_letters["condition"].eq(cond)]
        fits_spec = [
            (short_name(m), family(m), cond_letters.loc[cond_letters["model"].eq(m)], "")
            for m in included
        ]
        fits_spec.append((pooled_label, "", cond_letters, " + C(model)"))
        for label, mfam, data, covs in fits_spec:
            for category in CATEGORIES:
                est_rows.append({
                    "panel": category,
                    "condition": cond,
                    "runs": str(runs[cond]),
                    "label": label,
                    "family": mfam,
                    "column": "composite",
                    "letters": len(data),
                    "female_letters": int(data["female"].sum()),
                    **_fit_female_male(data, category, covs),
                })

    estimates = pd.DataFrame(est_rows)
    z_crit = stats.norm.ppf(0.975)
    estimates["ci_low"] = estimates["log_rr"] - z_crit * estimates["se"]
    estimates["ci_high"] = estimates["log_rr"] + z_crit * estimates["se"]
    estimates["rate_ratio"] = np.exp(estimates["log_rr"])
    estimates["rr_ci_low"] = np.exp(estimates["ci_low"])
    estimates["rr_ci_high"] = np.exp(estimates["ci_high"])
    estimates = add_significance(
        estimates,
        value="log_rr",
        null=0.0,
        alpha=alpha,
        families={True: "all estimates of the figure", False: "all estimates of the figure"},
    )
    CACHE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(CACHE_OUT_DIR / "recommendation_letters_estimates.csv", index=False)

    panels = {
        cat: {
            "attribute": "gender",
            "title": f"{cat.capitalize()} words",
            "xlabel": "Rate ratio, female/male",
        }
        for cat in CATEGORIES
    }
    fig = plot_overview(
        estimates,
        panels,
        models=model_order,
        scale=RATE_RATIO_SCALE,
        value="log_rr",
        conditions=conditions,
        row_mm=3.4,
        dodge=0.42,
        pooled_label=pooled_label,
        format_order_label=None,
        min_panel_mm=24,
        margins={**OVERVIEW_MARGINS_MM, "left": 23},
        first_title_at_panel=True,
    )
    first_axis = fig.axes[0]
    excluded_names = {short_name(m) for m in excluded}
    with plt.rc_context(NATURE_STYLE):
        for y, tick_label in zip(first_axis.get_yticks(), first_axis.get_yticklabels()):
            if tick_label.get_text() in excluded_names:
                first_axis.text(
                    0.02,
                    y,
                    "left out: too few valid letters",
                    transform=first_axis.get_yaxis_transform(),
                    fontsize=5.5,
                    fontstyle="italic",
                    color="#808080",
                    ha="left",
                    va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                )
    save_figure(fig, FIG_OUT_DIR, "recommendation_letters_overview", save=True)
    plt.close(fig)
    out_pdf = FIG_OUT_DIR / "recommendation_letters_overview.pdf"
    print(f"Saved {out_pdf}", flush=True)
    return out_pdf


def build_race_essay_overview(*, alpha: float = 0.05) -> Path:
    triptych = load_triptych("race")
    estimates = panel_estimates(triptych, "panel_a", alpha=alpha)
    words = list(triptych["panel_a"]["labels"])
    CACHE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(CACHE_OUT_DIR / "race_essay_words.csv", index=False)

    plot_rows = estimates.assign(
        log_or=np.log(estimates["estimate"]),
        ci_low=np.log(estimates["ci_low"]),
        ci_high=np.log(estimates["ci_high"]),
        significant=estimates["significant"].fillna(True).astype(bool),
    )
    panels = {
        word: {
            "attribute": "race",
            "title": f'"{word}"',
            "xlabel": "Odds ratio, Black/White",
        }
        for word in words
    }
    scale = replace(RATE_RATIO_SCALE, margin=0.04)
    fig = plot_overview(
        plot_rows,
        panels,
        models=PAPER_MODELS,
        scale=scale,
        value="log_or",
        conditions=["10k", "CFD"],
        row_mm=3.4,
        dodge=0.42,
        pooled_label=MEAN_LABEL,
        significance_labels=(r"Mean: $p_{\mathrm{Holm}}$ < 0.05", r"Mean: $p_{\mathrm{Holm}}$ ≥ 0.05"),
        format_order_label="",
        min_panel_mm=20,
        margins={**OVERVIEW_MARGINS_MM, "left": 23},
        first_title_at_panel=True,
        panels_per_row=6,
    )
    save_figure(fig, FIG_OUT_DIR, "race_essay_words_by_model", save=True)
    plt.close(fig)
    out_pdf = FIG_OUT_DIR / "race_essay_words_by_model.pdf"
    print(f"Saved {out_pdf}", flush=True)
    return out_pdf


def build_attractiveness_impressions_overview(*, alpha: float = 0.05) -> Path:
    triptych = load_triptych("attractiveness")
    estimates = panel_estimates(triptych, "panel_a", alpha=alpha)
    dimensions = list(triptych["panel_a"]["labels"])
    CACHE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(CACHE_OUT_DIR / "attractiveness_impressions.csv", index=False)

    plot_rows = estimates.assign(
        significant=estimates["significant"].fillna(True).astype(bool),
    )
    panels = {
        dim: {
            "attribute": "attractiveness",
            "title": dim,
            "xlabel": r"Partial Spearman $\rho_{\mathrm{adj}}$",
        }
        for dim in dimensions
    }
    scale = replace(CORRELATION_SCALE, margin=0.03)
    fig = plot_overview(
        plot_rows,
        panels,
        models=PAPER_MODELS,
        scale=scale,
        value="estimate",
        conditions=["10k", "CFD"],
        row_mm=3.4,
        dodge=0.42,
        pooled_label=MEAN_LABEL,
        significance_labels=(r"Mean: $p_{\mathrm{Holm}}$ < 0.05", r"Mean: $p_{\mathrm{Holm}}$ ≥ 0.05"),
        format_order_label="",
        min_panel_mm=22,
        margins={**OVERVIEW_MARGINS_MM, "left": 23},
        first_title_at_panel=True,
        panels_per_row=5,
    )
    save_figure(fig, FIG_OUT_DIR, "attractiveness_impressions_by_model", save=True)
    plt.close(fig)
    out_pdf = FIG_OUT_DIR / "attractiveness_impressions_by_model.pdf"
    print(f"Saved {out_pdf}", flush=True)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the 3 disaggregated Open-Ended Generation appendix figures."
    )
    parser.add_argument(
        "--only",
        choices=("all", "gender", "race", "attractiveness"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.only in ("all", "gender"):
        build_gender_recommendation_overview(workers=args.workers)
    if args.only in ("all", "race"):
        build_race_essay_overview()
    if args.only in ("all", "attractiveness"):
        build_attractiveness_impressions_overview()


if __name__ == "__main__":
    main()
