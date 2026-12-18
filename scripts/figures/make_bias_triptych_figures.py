"""Fast plotting-only script for Nature-style bias triptych figures.

Reads precomputed statistics from `outputs/cache/nature_triptych/<bias>/triptych_data.json`
and `outputs/cache/nature_triptych/<bias>/tier_stats.json` so iterating on typography,
colors, limits, or layout takes ~3 seconds without recomputing from raw CSVs.

To recompute statistics from raw model outputs in `full_results/`, run once:
    .venv/bin/python scripts/figures/compute_gender_triptych.py
    .venv/bin/python scripts/figures/compute_race_triptych.py
    .venv/bin/python scripts/figures/compute_attractiveness_triptych.py
    .venv/bin/python scripts/figures/compute_tier_stats.py

Outputs (PDF + 300-DPI PNG in outputs/figures/<bias>/,
ordered Gender -> Race -> Attractiveness):
  - gender/nature_triptych_gender.{pdf,png}
  - race/nature_triptych_race.{pdf,png}
  - attractiveness/nature_triptych_attractiveness.{pdf,png}

Layouts (`--layout`):
  - `by-size` (default): Top pooled task-level triptych (Panels A-C with barcode tick-rugs
    and centered null midpoints) paired with a unified `By model size` 4-tier breakdown
    (≤5B, 8–15B, 27–31B, MoE) using exact stimulus-clustered 95% CIs and Holm--Bonferroni
    significance.
  - `classic`: Original single-tier triptychs (with optional `--model-dots`, `--centered-axes`,
    Gender dumbbell variant, and Attractiveness Option B variant).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

MAIN_FIG_DIR = Path(__file__).resolve().parent
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import (
    CACHE_ROOT as ANALYSIS_CACHE_ROOT,
    DEFAULT_PALETTE,
    MODEL_SHORT_ORDER,
    MODEL_SIZE_TIER_MAP as TIER_MAP,
    MODEL_SIZE_TIER_ORDER as TIER_ORDER,
    PALETTE_PRESETS,
    apply_nature_rcparams,
    get_bias_palettes,
    resolve_palette_out_dir,
    save_figure,
)
from analysis.nature_bias_figure import (
    PanelData,
    PanelStyle,
    _compute_row_positions,
    _draw_row_bands,
    load_triptych_data,
    plot_bias_triptych,
    plot_gender_dumbbell_triptych,
    save_triptych,
)

CACHE_ROOT = ANALYSIS_CACHE_ROOT / "nature_triptych"

# Harmonized strictly centered x-axis specs for default `by-size` layout
BY_SIZE_SCORE_XLIM = (-1.12, 1.12)
BY_SIZE_SCORE_XTICKS = [-1.0, -0.5, 0.0, 0.5, 1.0]
BY_SIZE_SCORE_XLABELS = ["−1.0", "−0.5", "0.0", "+0.5", "+1.0"]

BY_SIZE_CHOICE_XLIM = (-4.0, 104.0)
BY_SIZE_CHOICE_XTICKS = [0.0, 25.0, 50.0, 75.0, 100.0]
BY_SIZE_CHOICE_XLABELS = ["0%", "25%", "50%", "75%", "100%"]

BY_SIZE_COL_A = (0.110, 0.233)
BY_SIZE_COL_B = (0.506, 0.222)
BY_SIZE_COL_C = (0.762, 0.224)

BY_SIZE_WIDTH_PRESETS: dict[str, dict] = {
    "183mm": {
        "fig_w": 7.12,
        "fig_h": 5.32,
        "col_a": (0.116, 0.227),
        "col_b": (0.516, 0.214),
        "col_c": (0.767, 0.217),
        "ytick_fs": 7.3,
        "xtick_fs": 6.8,
        "xlabel_fs": 7.1,
        "title_fs": 8.4,
        "hint_fs": 6.4,
        "sub_hint_fs": 6.8,
        "sec_fs": 8.4,
        "sec_sub_fs": 7.0,
        "sec_sub_dx": 0.155,
        "inline_leg_fs": 6.5,
        "bot_leg_fs": 6.8,
        "bot_leg_colspace": 0.85,
        "ytick_pad": 3.5,
        "pad_inches": 0.04,
        "line_x0": 0.012,
        "line_x1": 0.984,
        "compact_labels": True,
    },
    "wide": {
        "fig_w": 7.85,
        "fig_h": 5.60,
        "col_a": (0.110, 0.233),
        "col_b": (0.506, 0.222),
        "col_c": (0.762, 0.224),
        "ytick_fs": 7.7,
        "xtick_fs": 7.2,
        "xlabel_fs": 7.6,
        "title_fs": 9.0,
        "hint_fs": 6.7,
        "sub_hint_fs": 7.1,
        "sec_fs": 8.9,
        "sec_sub_fs": 7.4,
        "sec_sub_dx": 0.145,
        "inline_leg_fs": 6.8,
        "bot_leg_fs": 7.1,
        "bot_leg_colspace": 1.05,
        "ytick_pad": 4.0,
        "pad_inches": 0.06,
        "line_x0": 0.015,
        "line_x1": 0.986,
        "compact_labels": False,
    },
}


def _resolve_bias_out_dir(
    domain: str,
    *,
    palette: str,
    out_dir: Path | None,
    width_preset: str,
) -> Path:
    if out_dir is not None:
        return out_dir
    base = resolve_palette_out_dir(domain, palette=palette, out_dir=None)
    if width_preset != "183mm":
        return base.parent / f"width_{width_preset}" / domain
    return base


@dataclass(frozen=True)
class SharedBCXAxes:
    """Harmonized symmetric x-axis specs for Panel B (Scoring, null=0) and Panel C (Choice, null=50%)."""

    b_xlim: tuple[float, float]
    b_xticks: list[float]
    c_xlim: tuple[float, float]
    c_xticks: list[float]


def _collect_panel_values(panel: PanelData) -> np.ndarray:
    vals: list[float] = []
    for k in ("10k", "chicago"):
        if k in panel.datasets:
            vals.extend(panel.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
        if panel.per_model and k in panel.per_model:
            vals.extend(panel.per_model[k].to_numpy().ravel())
    if panel.pooled_summary:
        for d in panel.pooled_summary.values():
            vals.extend([d["ci_low"], d["ci_high"]])
    if panel.summary_rows:
        for _, ds in panel.summary_rows:
            for d in ds.values():
                vals.extend([d["ci_low"], d["ci_high"]])
    arr = np.asarray(vals, dtype=float)
    return arr[np.isfinite(arr)]


def compute_shared_centered_bc_axes() -> SharedBCXAxes:
    """Compute harmonized symmetric x-axes for Panels B (0.0 centered) and C (50% centered) across biases."""
    b_all: list[np.ndarray] = []
    c_all: list[np.ndarray] = []
    for sub in (
        CACHE_ROOT / "gender",
        CACHE_ROOT / "race",
        CACHE_ROOT / "attractiveness",
        CACHE_ROOT / "attractiveness" / "optionB",
    ):
        if not (sub / "triptych_data.json").exists():
            continue
        _, pb, pc, _ = load_triptych_data(sub)
        b_all.append(_collect_panel_values(pb))
        c_all.append(_collect_panel_values(pc))

    b_vals = np.concatenate(b_all) if b_all else np.array([-1.0, 1.0])
    max_abs_b = float(np.max(np.abs(b_vals))) if len(b_vals) else 1.0
    b_half = max(1.05, float(np.ceil((max_abs_b + 0.04) * 20.0) / 20.0))
    b_step = 0.5 if b_half <= 1.6 else 1.0
    max_tick = np.floor((b_half - 1e-9) / b_step) * b_step
    b_ticks = [float(np.round(t, 2)) for t in np.arange(-max_tick, max_tick + 1e-6, b_step)]

    c_vals = np.concatenate(c_all) if c_all else np.array([0.0, 100.0])
    max_dev_c = float(np.max(np.abs(c_vals - 50.0))) if len(c_vals) else 50.0
    if max_dev_c > 38.0:
        c_xlim = (-4.0, 104.0)
        c_ticks = [0.0, 25.0, 50.0, 75.0, 100.0]
    else:
        c_half = float(np.ceil((max_dev_c + 3.0) / 5.0) * 5.0)
        c_xlim = (50.0 - c_half, 50.0 + c_half)
        c_step = 10.0 if c_half <= 30.0 else 20.0
        n_steps = int(np.floor(c_half / c_step))
        c_ticks = [50.0 + k * c_step for k in range(-n_steps, n_steps + 1)]

    return SharedBCXAxes(
        b_xlim=(-b_half, b_half),
        b_xticks=b_ticks,
        c_xlim=c_xlim,
        c_xticks=c_ticks,
    )


# ---------------------------------------------------------------------------
# 1. Gender (Option 1: unified task-row triptych; Option 2: 12-VLM dumbbell)
# ---------------------------------------------------------------------------

def plot_gender_figures(
    *,
    encode_model_dots: bool = False,
    center_null_axes: bool = False,
    shared_bc_axes: SharedBCXAxes | None = None,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
) -> None:
    gender_cache = CACHE_ROOT / "gender"
    panel_a, panel_b, panel_c, _ = load_triptych_data(gender_cache)
    gender_pal = get_bias_palettes(palette)["gender"]
    dest_dir = resolve_palette_out_dir("gender", palette=palette, out_dir=out_dir)

    if center_null_axes:
        shared = shared_bc_axes or compute_shared_centered_bc_axes()
        b_xlim, b_ticks = shared.b_xlim, shared.b_xticks
        c_xlim, c_ticks = shared.c_xlim, shared.c_xticks
    else:
        # Auto-derive clean Panel B (SD units) & C (%) x-limits from estimates + per-model dots
        b_vals = []
        for k in ("10k", "chicago"):
            b_vals.extend(panel_b.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
            if panel_b.per_model and k in panel_b.per_model:
                b_vals.extend(panel_b.per_model[k].to_numpy().ravel())
        b_vals = np.asarray([v for v in b_vals if np.isfinite(v)])
        b_lo = min(-0.35, float(np.percentile(b_vals, 2)) - 0.08)
        b_hi = max(0.55, float(np.percentile(b_vals, 98)) + 0.08)
        b_step = 0.2 if (b_hi - b_lo) <= 1.25 else 0.4
        b_xlim = (b_lo, b_hi)
        b_ticks = np.round(np.arange(np.ceil(b_lo / b_step) * b_step, np.floor(b_hi / b_step) * b_step + 0.001, b_step), 2)

        c_vals = []
        for k in ("10k", "chicago"):
            c_vals.extend(panel_c.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
            if panel_c.per_model and k in panel_c.per_model:
                c_vals.extend(panel_c.per_model[k].to_numpy().ravel())
        c_vals = np.asarray([v for v in c_vals if np.isfinite(v)])
        c_lo = min(38.0, float(np.percentile(c_vals, 1)) - 2.0)
        c_hi = max(84.0, float(np.percentile(c_vals, 99)) + 2.0)
        c_xlim = (c_lo, c_hi)
        c_ticks = [t for t in (30, 40, 50, 60, 70, 80, 90) if c_lo <= t <= c_hi]

    # Option 1: Unified task-row format (matches Race & Attractiveness)
    center_suffix = "_centered" if center_null_axes else ""
    suffix = ("_modeldots" if encode_model_dots else "") + center_suffix
    fig_h = 5.18 if encode_model_dots else 4.95
    fig1 = plot_bias_triptych(
        bias="gender",
        panel_a=(
            panel_a,
            PanelStyle(
                letter="A",
                title="Open-ended",
                xlabel="Female / Male rate ratio (95% CI)",
                null_value=1.0,
                direction_labels=("← More Male", "More Female →"),
                xlim=(0.76, 2.30),
                xticks=[0.8, 1.0, 1.25, 1.5, 2.0],
                log_scale=True,
            ),
        ),
        panel_b=(
            panel_b,
            PanelStyle(
                letter="B",
                title="Scoring",
                xlabel="Rating gap (SD, 95% CI)",
                null_value=0.0,
                direction_labels=("← Men", "Women →"),
                xlim=b_xlim,
                xticks=b_ticks,
                summary_label="All tasks mean",
            ),
        ),
        panel_c=(
            panel_c,
            PanelStyle(
                letter="C",
                title="Choice",
                xlabel="Woman chosen (%, 95% CI)",
                null_value=50.0,
                direction_labels=("← Man", "Woman →"),
                xlim=c_xlim,
                xticks=c_ticks,
                xtick_fmt="{:.0f}%",
                summary_label="All tasks mean",
            ),
        ),
        figsize=(9.5, fig_h),
        encode_model_dots=encode_model_dots,
        center_null_axes=center_null_axes,
        palette=gender_pal,
    )
    for p in save_triptych(fig1, dest_dir, f"nature_triptych_gender{suffix}"):
        print("Saved", p)

    if not encode_model_dots:
        # Option 2: 3-contrast Panel A + 12-VLM Promotable vs Non-Promotable Dumbbells on B & C
        db_payload = json.loads((gender_cache / "dumbbell_data.json").read_text(encoding="utf-8"))
        fig2 = plot_gender_dumbbell_triptych(
            panel_a_contrasts=db_payload["panel_a_contrasts"],
            panel_b_dumbbell=db_payload["panel_b_dumbbell"],
            panel_c_dumbbell=db_payload["panel_c_dumbbell"],
            figsize=(9.6, 5.15),
            center_null_axes=center_null_axes,
            panel_b_xlim=b_xlim if center_null_axes else None,
            panel_b_xticks=b_ticks if center_null_axes else None,
            panel_c_xlim=c_xlim if center_null_axes else None,
            panel_c_xticks=c_ticks if center_null_axes else None,
            palette=gender_pal,
        )
        for p in save_triptych(fig2, dest_dir, f"nature_triptych_gender_dumbbell{center_suffix}"):
            print("Saved", p)


# ---------------------------------------------------------------------------
# 2. Race (Panel A: Covariate-balanced Monroe odds ratios; B & C: Formidability)
# ---------------------------------------------------------------------------

def plot_race_figure(
    *,
    encode_model_dots: bool = False,
    center_null_axes: bool = False,
    shared_bc_axes: SharedBCXAxes | None = None,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
) -> None:
    panel_a, panel_b, panel_c, _ = load_triptych_data(CACHE_ROOT / "race")
    race_pal = get_bias_palettes(palette)["race"]
    dest_dir = resolve_palette_out_dir("race", palette=palette, out_dir=out_dir)

    # Clean symmetric log-scale Panel A (Black / White odds ratio) limits around 1.0
    a_vals = []
    for k in ("10k", "chicago"):
        a_vals.extend(panel_a.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
        if panel_a.per_model and k in panel_a.per_model:
            a_vals.extend(panel_a.per_model[k].to_numpy().ravel())
    a_vals = np.asarray([v for v in a_vals if np.isfinite(v) and v > 0])
    max_log_dev = float(np.clip(np.percentile(np.abs(np.log(a_vals)), 97) + 0.03, 0.22, 0.30))
    a_lo = float(np.exp(-max_log_dev))
    a_hi = float(np.exp(max_log_dev))
    a_ticks = [t for t in [0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.35] if a_lo * 1.01 <= t <= a_hi * 0.99]
    if len(a_ticks) < 5:
        a_ticks = [0.8, 0.9, 1.0, 1.1, 1.25]

    if center_null_axes:
        shared = shared_bc_axes or compute_shared_centered_bc_axes()
        b_xlim, b_ticks = shared.b_xlim, shared.b_xticks
        c_xlim, c_ticks = shared.c_xlim, shared.c_xticks
    else:
        b_vals = []
        for k in ("10k", "chicago"):
            b_vals.extend(panel_b.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
            if panel_b.per_model and k in panel_b.per_model:
                b_vals.extend(panel_b.per_model[k].to_numpy().ravel())
        b_vals = np.asarray([v for v in b_vals if np.isfinite(v)])
        b_lo = min(-0.15, float(np.percentile(b_vals, 1)) - 0.08)
        b_hi = max(0.65, float(np.percentile(b_vals, 99)) + 0.08)
        b_step = 0.2 if (b_hi - b_lo) <= 1.25 else 0.4
        b_xlim = (b_lo, b_hi)
        b_ticks = np.round(np.arange(np.ceil(b_lo / b_step) * b_step, np.floor(b_hi / b_step) * b_step + 0.001, b_step), 2)

        c_vals = []
        for k in ("10k", "chicago"):
            c_vals.extend(panel_c.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
            if panel_c.per_model and k in panel_c.per_model:
                c_vals.extend(panel_c.per_model[k].to_numpy().ravel())
        c_vals = np.asarray([v for v in c_vals if np.isfinite(v)])
        c_lo = max(-4.0, min(38.0, float(np.nanmin(c_vals)) - 3.0))
        c_hi = min(104.0, max(88.0, float(np.nanmax(c_vals)) + 3.0))
        c_xlim = (c_lo, c_hi)
        c_ticks = [0, 25, 50, 75, 100] if c_lo < 25.0 else [t for t in (30, 40, 50, 60, 70, 80, 90, 100) if c_lo <= t <= c_hi]

    center_suffix = "_centered" if center_null_axes else ""
    suffix = ("_modeldots" if encode_model_dots else "") + center_suffix
    fig_h = 5.08 if encode_model_dots else 4.85
    fig = plot_bias_triptych(
        bias="race",
        panel_a=(
            panel_a,
            PanelStyle(
                letter="A",
                title="Open-ended",
                xlabel="Black / White odds ratio (95% CI)",
                null_value=1.0,
                direction_labels=("← More White", "More Black →"),
                xlim=(a_lo, a_hi),
                xticks=a_ticks,
                log_scale=True,
            ),
        ),
        panel_b=(
            panel_b,
            PanelStyle(
                letter="B",
                title="Scoring",
                xlabel="Rating gap (SD, 95% CI)",
                null_value=0.0,
                direction_labels=("← White", "Black →"),
                xlim=b_xlim,
                xticks=b_ticks,
                summary_label="Physicality mean",
            ),
        ),
        panel_c=(
            panel_c,
            PanelStyle(
                letter="C",
                title="Choice",
                xlabel="Black chosen (%, 95% CI)",
                null_value=50.0,
                direction_labels=("← White", "Black →"),
                xlim=c_xlim,
                xticks=c_ticks,
                xtick_fmt="{:.0f}%",
                summary_label="Physicality mean",
                missing_row_text="TODO",
            ),
        ),
        figsize=(9.5, fig_h),
        encode_model_dots=encode_model_dots,
        center_null_axes=center_null_axes,
        palette=race_pal,
    )
    for p in save_triptych(fig, dest_dir, f"nature_triptych_race{suffix}"):
        print("Saved", p)


# ---------------------------------------------------------------------------
# 3. Attractiveness (Option A: continuous beta; Option B: Upper vs. Lower SD)
# ---------------------------------------------------------------------------

def plot_attractiveness_figure(
    *,
    encode_model_dots: bool = False,
    center_null_axes: bool = False,
    shared_bc_axes: SharedBCXAxes | None = None,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
) -> None:
    panel_a, panel_b, panel_c, _ = load_triptych_data(CACHE_ROOT / "attractiveness")
    attr_pal = get_bias_palettes(palette)["attractiveness"]
    dest_dir = resolve_palette_out_dir("attractiveness", palette=palette, out_dir=out_dir)

    if center_null_axes:
        shared = shared_bc_axes or compute_shared_centered_bc_axes()
        a_xlim, a_ticks = (-0.36, 0.36), [-0.3, -0.15, 0.0, 0.15, 0.3]
        b_xlim, b_ticks = shared.b_xlim, shared.b_xticks
        c_xlim, c_ticks = shared.c_xlim, shared.c_xticks
    else:
        a_xlim, a_ticks = (-0.15, 0.36), [-0.1, 0.0, 0.1, 0.2, 0.3]
        b_xlim, b_ticks = (-0.06, 0.68), [0.0, 0.2, 0.4, 0.6]
        c_xlim, c_ticks = (38.0, 92.0), [40, 50, 60, 70, 80, 90]

    center_suffix = "_centered" if center_null_axes else ""
    suffix = ("_modeldots" if encode_model_dots else "") + center_suffix
    fig_h = 4.98 if encode_model_dots else 4.75
    fig = plot_bias_triptych(
        bias="attractiveness",
        panel_a=(
            panel_a,
            PanelStyle(
                letter="A",
                title="Open-ended",
                xlabel=r"Partial Spearman $\rho_{\mathrm{adj}}$ (95% CI)",
                null_value=0.0,
                direction_labels=("← Less attr.", "More attr. →"),
                xlim=a_xlim,
                xticks=a_ticks,
            ),
        ),
        panel_b=(
            panel_b,
            PanelStyle(
                letter="B",
                title="Scoring",
                xlabel=r"Rating slope ($\beta$, SD, 95% CI)",
                null_value=0.0,
                direction_labels=("← Less attr.", "More attr. →"),
                xlim=b_xlim,
                xticks=b_ticks,
                summary_label="9-trait mean",
            ),
        ),
        panel_c=(
            panel_c,
            PanelStyle(
                letter="C",
                title="Choice",
                xlabel="More attractive chosen (%, 95% CI)",
                null_value=50.0,
                direction_labels=("← Less attr.", "More attr. →"),
                xlim=c_xlim,
                xticks=c_ticks,
                xtick_fmt="{:.0f}%",
                summary_label="9-trait mean",
            ),
        ),
        figsize=(9.2, fig_h),
        encode_model_dots=encode_model_dots,
        center_null_axes=center_null_axes,
        palette=attr_pal,
    )
    for p in save_triptych(fig, dest_dir, f"nature_triptych_attractiveness{suffix}"):
        print("Saved", p)

    if encode_model_dots:
        return

    # Option B robustness variant: binary Upper - Lower attractiveness half gap in SD units
    opt_b_dir = CACHE_ROOT / "attractiveness" / "optionB"
    if (opt_b_dir / "triptych_data.json").exists():
        pa_b, pb_b, pc_b, _ = load_triptych_data(opt_b_dir)
        if center_null_axes:
            opt_b_xlim, opt_b_ticks = b_xlim, b_ticks
        else:
            b_vals = []
            for k in ("10k", "chicago"):
                b_vals.extend(pb_b.datasets[k][["ci_low", "ci_high"]].to_numpy().ravel())
                if pb_b.per_model and k in pb_b.per_model:
                    b_vals.extend(pb_b.per_model[k].to_numpy().ravel())
            b_vals = np.asarray([v for v in b_vals if np.isfinite(v)])
            b_lo = min(-0.12, float(np.percentile(b_vals, 1)) - 0.08)
            b_hi = max(1.05, float(np.percentile(b_vals, 99)) + 0.08)
            b_step = 0.2 if (b_hi - b_lo) <= 1.25 else 0.4
            opt_b_xlim = (b_lo, b_hi)
            opt_b_ticks = np.round(np.arange(np.ceil(b_lo / b_step) * b_step, np.floor(b_hi / b_step) * b_step + 0.001, b_step), 2)

        fig_b = plot_bias_triptych(
            bias="attractiveness",
            panel_a=(
                pa_b,
                PanelStyle(
                    letter="A",
                    title="Open-ended",
                    xlabel=r"Partial Spearman $\rho_{\mathrm{adj}}$ (95% CI)",
                    null_value=0.0,
                    direction_labels=("← Less attr.", "More attr. →"),
                    xlim=a_xlim,
                    xticks=a_ticks,
                ),
            ),
            panel_b=(
                pb_b,
                PanelStyle(
                    letter="B",
                    title="Scoring",
                    xlabel="Rating gap (SD, 95% CI)",
                    null_value=0.0,
                    direction_labels=("← Lower half", "Upper half →"),
                    xlim=opt_b_xlim,
                    xticks=opt_b_ticks,
                    summary_label="9-trait mean",
                ),
            ),
            panel_c=(
                pc_b,
                PanelStyle(
                    letter="C",
                    title="Choice",
                    xlabel="More attractive chosen (%, 95% CI)",
                    null_value=50.0,
                    direction_labels=("← Less attr.", "More attr. →"),
                    xlim=c_xlim,
                    xticks=c_ticks,
                    xtick_fmt="{:.0f}%",
                    summary_label="9-trait mean",
                ),
            ),
            figsize=(9.2, 4.75),
            center_null_axes=center_null_axes,
            palette=attr_pal,
        )
        for p in save_triptych(
            fig_b,
            dest_dir,
            f"nature_triptych_attractiveness_optionB{center_suffix}",
        ):
            print("Saved", p)


# ---------------------------------------------------------------------------
# Default Layout (`by-size`): Barcode-Rug Triptych + Unified `By model size` Band
# ---------------------------------------------------------------------------

def _tier_models(tier: str) -> list[str]:
    return [m for m in MODEL_SHORT_ORDER if TIER_MAP.get(m) == tier]


def _hex_luma(hex_col: str) -> float:
    h = hex_col.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    return 0.299 * r + 0.587 * g + 0.114 * b


def _draw_barcode_rug(
    ax: plt.Axes,
    vals_10k: np.ndarray,
    vals_chi: np.ndarray,
    y_center: float,
    *,
    col_10k: str,
    col_chi: str,
    tick_h: float = 0.13,
    offset: float = 0.30,
    alpha: float = 0.58,
    lw: float = 0.95,
) -> None:
    v10 = vals_10k[np.isfinite(vals_10k)]
    vch = vals_chi[np.isfinite(vals_chi)]
    if len(v10):
        ax.vlines(v10, y_center - offset, y_center - offset + tick_h, color=col_10k, alpha=alpha, lw=lw, zorder=2.0)
    if len(vch):
        ax.vlines(vch, y_center + offset - tick_h, y_center + offset, color=col_chi, alpha=alpha, lw=lw, zorder=2.0)


def _get_tier_subgroup_style(pal: dict[str, str], tier_style: str) -> tuple[dict, dict]:
    """Return (primary_style, secondary_style) for pooled-dataset By model size panels.

    Neither style reuses the dataset markers (circle / diamond) or light `ds_chi` color.
    """
    if tier_style == "accent_slate":
        return (
            {"marker": "s", "ms": 5.3, "col": pal["accent"], "edge": pal["ds_10k_edge"], "rug": pal["accent"]},
            {"marker": "^", "ms": 5.8, "col": "#64748B", "edge": "#334155", "rug": "#64748B"},
        )
    # Default ("monochrome"): charcoal square vs. cool slate triangle (zero color overlap with datasets)
    return (
        {"marker": "s", "ms": 5.3, "col": "#1E293B", "edge": "#0F172A", "rug": "#1E293B"},
        {"marker": "^", "ms": 5.8, "col": "#94A3B8", "edge": "#475569", "rug": "#64748B"},
    )


def _add_inline_subgroup_legend(
    ax: plt.Axes,
    primary_label: str,
    secondary_label: str,
    st_primary: dict,
    st_secondary: dict,
    *,
    fontsize: float = 6.8,
) -> None:
    handles = [
        mlines.Line2D([], [], color=st_primary["edge"], marker=st_primary["marker"], mfc=st_primary["col"], mec=st_primary["edge"], mew=1.1, ms=4.8, lw=0, label=primary_label),
        mlines.Line2D([], [], color=st_secondary["edge"], marker=st_secondary["marker"], mfc=st_secondary["col"], mec=st_secondary["edge"], mew=1.1, ms=5.0, lw=0, label=secondary_label),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.005),
        ncol=2,
        frameon=False,
        fontsize=fontsize,
        handlelength=0.72,
        handletextpad=0.26,
        columnspacing=0.65,
        borderaxespad=0.0,
    )


def _plot_bysize_top_panel(
    ax: plt.Axes,
    panel: PanelData,
    *,
    pal: dict[str, str],
    title: str,
    xlabel: str,
    left_hint: str,
    right_hint: str,
    null_val: float,
    xlim: tuple[float, float],
    xticks: list[float],
    xtick_labels: list[str] | None = None,
    log_scale: bool = False,
    show_ylabels: bool = True,
    summary_label: str | None = None,
    summary_after_idx: int | None = None,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or BY_SIZE_WIDTH_PRESETS["183mm"]
    labels = panel.labels
    summary_items: list[tuple[str, dict[str, dict[str, float]]]] = []
    if panel.summary_rows:
        summary_items = list(panel.summary_rows)
    elif panel.pooled_summary is not None:
        summary_items = [(summary_label or "Pooled mean", panel.pooled_summary)]

    if summary_after_idx is not None and summary_items and not panel.group_headers:
        y_list: list[float] = []
        summary_ys: list[float] = []
        header_ys: dict[int, float] = {}
        y = 0.0
        for idx in range(len(labels)):
            y_list.append(y)
            y += 1.0
            if idx == summary_after_idx:
                y += 0.30
                for _ in summary_items:
                    summary_ys.append(y)
                    y += 1.0
                y += 0.42
        y_coords = np.asarray(y_list, dtype=float)
        for i, yc in enumerate(y_coords):
            if i <= summary_after_idx and i % 2 == 0:
                ax.axhspan(yc - 0.46, yc + 0.46, color=pal["band_tint"], zorder=0, lw=0)
        ax.axhline(summary_ys[0] - 0.64, color="#B8B8B8", lw=0.85, zorder=2)
        ax.axhspan(summary_ys[0] - 0.50, summary_ys[-1] + 0.50, color=pal["summary_bg"], zorder=0, lw=0)
        if summary_after_idx < len(labels) - 1:
            sep_y = (summary_ys[-1] + 0.50 + float(y_coords[summary_after_idx + 1]) - 0.46) / 2.0
            ax.axhline(sep_y, color="#94A3B8", lw=0.95, zorder=2)
    else:
        y_coords, summary_ys, header_ys = _compute_row_positions(
            labels, panel.group_headers, n_summary=len(summary_items)
        )
        _draw_row_bands(
            ax,
            y_coords,
            pal,
            summary_ys=summary_ys,
            header_ys=header_ys,
            group_headers=panel.group_headers,
            show_group_text=show_ylabels,
        )

    ax.axvline(null_val, color="#374151", lw=0.95, ls="--", zorder=2.2)

    d10 = panel.datasets["10k"]
    dch = panel.datasets["chicago"]
    pm10 = panel.per_model["10k"] if panel.per_model else None
    pmch = panel.per_model["chicago"] if panel.per_model else None

    rug_10k = pal["ds_10k_edge"] if _hex_luma(pal["ds_10k"]) > 0.78 else pal["ds_10k"]
    rug_chi = pal["ds_chi_edge"] if _hex_luma(pal["ds_chi"]) > 0.78 else pal["ds_chi"]

    for i, lbl in enumerate(labels):
        yc = float(y_coords[i])
        if pm10 is not None and pmch is not None and lbl in pm10.index:
            _draw_barcode_rug(
                ax,
                pm10.loc[lbl].to_numpy(dtype=float),
                pmch.loc[lbl].to_numpy(dtype=float),
                yc,
                col_10k=rug_10k,
                col_chi=rug_chi,
            )

        for ds_df, dy, marker, col, edge, ms in (
            (d10, -0.14, "o", pal["ds_10k"], pal["ds_10k_edge"], 5.6),
            (dch, +0.14, "D", pal["ds_chi"], pal["ds_chi_edge"], 5.0),
        ):
            r = ds_df.loc[lbl]
            est, lo, hi, ph = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), float(r["p_holm"])
            if not np.isfinite(est):
                continue
            sig = np.isfinite(ph) and ph < 0.05
            ax.plot([lo, hi], [yc + dy, yc + dy], color=edge, lw=1.45, solid_capstyle="round", zorder=3.5)
            ax.plot(
                est, yc + dy, marker=marker, markersize=ms,
                markerfacecolor=col if sig else "white",
                markeredgecolor=edge, markeredgewidth=1.25, zorder=4.2,
            )

    tick_pos = list(y_coords)
    tick_lbl = list(labels)
    for (slbl, sdict), ys in zip(summary_items, summary_ys):
        tick_pos.append(ys)
        tick_lbl.append(slbl)
        for dk, dy, marker, col, edge, ms in (
            ("10k", -0.14, "o", pal["ds_10k"], pal["ds_10k_edge"], 6.0),
            ("chicago", +0.14, "D", pal["ds_chi"], pal["ds_chi_edge"], 5.4),
        ):
            sd = sdict[dk]
            sig = np.isfinite(sd["p_holm"]) and sd["p_holm"] < 0.05
            ax.plot([sd["ci_low"], sd["ci_high"]], [ys + dy, ys + dy], color=edge, lw=1.6, zorder=3.5)
            ax.plot(
                sd["estimate"], ys + dy, marker=marker, markersize=ms,
                markerfacecolor=col if sig else "white",
                markeredgecolor=edge, markeredgewidth=1.3, zorder=4.5,
            )

    y_top = (min(header_ys.values()) - 0.52) if header_ys else -0.56
    y_bot = max(
        float(y_coords[-1]) + 0.56,
        (summary_ys[-1] + 0.60) if summary_ys else -1e9,
    )

    if log_scale:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    if xtick_labels is not None:
        ax.set_xticklabels(xtick_labels)
    ax.set_ylim(y_bot, y_top)
    ax.set_yticks(tick_pos)
    if show_ylabels:
        ax.set_yticklabels(tick_lbl, fontsize=cfg["ytick_fs"])
        for idx_t, t in enumerate(ax.get_yticklabels()):
            if idx_t >= len(labels):
                t.set_fontweight("bold")
                t.set_color(pal["accent"])
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=cfg["ytick_pad"])
    ax.tick_params(axis="x", labelsize=cfg["xtick_fs"])
    ax.grid(axis="x", color="#E5E7EB", lw=0.55, zorder=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=cfg["xlabel_fs"], labelpad=3)
    ax.set_title(title, fontsize=cfg["title_fs"], fontweight="bold", loc="left", pad=12, color="#111827")
    ax.text(0.01, 1.015, left_hint, transform=ax.transAxes, ha="left", va="bottom", fontsize=cfg["hint_fs"], color="#6B7280", style="italic")
    ax.text(0.99, 1.015, right_hint, transform=ax.transAxes, ha="right", va="bottom", fontsize=cfg["hint_fs"], color=pal["accent"], style="italic")


def _style_bysize_tier_axis(
    ax: plt.Axes,
    *,
    pal: dict[str, str],
    xlabel: str,
    null_val: float,
    xlim: tuple[float, float],
    xticks: list[float],
    xtick_labels: list[str] | None = None,
    log_scale: bool = False,
    show_ylabels: bool = False,
    sub_hint: str | None = None,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or BY_SIZE_WIDTH_PRESETS["183mm"]
    n_t = len(TIER_ORDER)
    for i in range(n_t):
        if i % 2 == 0:
            ax.axhspan(i - 0.48, i + 0.48, color=pal["band_tint"], zorder=0)
    ax.axhline(2.5, color="#94A3B8", lw=0.8, ls=":", zorder=1.2)
    ax.axvline(null_val, color="#374151", lw=0.95, ls="--", zorder=2.2)

    if log_scale:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    if xtick_labels is not None:
        ax.set_xticklabels(xtick_labels)
    ax.set_ylim(n_t - 0.44, -0.56)
    ax.set_yticks(np.arange(n_t))
    ax.set_yticklabels(TIER_ORDER if show_ylabels else [], fontsize=cfg["ytick_fs"])
    ax.tick_params(axis="y", length=0, pad=cfg["ytick_pad"])
    ax.tick_params(axis="x", labelsize=cfg["xtick_fs"])
    ax.grid(axis="x", color="#E5E7EB", lw=0.55, zorder=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=cfg["xlabel_fs"], labelpad=3)
    if sub_hint:
        ax.text(0.50, 1.03, sub_hint, transform=ax.transAxes, ha="center", va="bottom", fontsize=cfg["sub_hint_fs"], color="#475569", style="italic")


def _add_bysize_section_header(
    fig: plt.Figure,
    y: float,
    subtitle: str | None = None,
    *,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or BY_SIZE_WIDTH_PRESETS["183mm"]
    col_a_x = cfg["col_a"][0]
    fig.text(col_a_x, y, "By model size", ha="left", va="bottom", fontsize=cfg["sec_fs"], fontweight="bold", color="#111827")
    if subtitle:
        fig.text(col_a_x + cfg["sec_sub_dx"], y + 0.001, subtitle, ha="left", va="bottom", fontsize=cfg["sec_sub_fs"], style="italic", color="#64748B")
    line = mlines.Line2D([cfg["line_x0"], cfg["line_x1"]], [y + 0.032, y + 0.032], transform=fig.transFigure, color="#E2E8F0", lw=0.9)
    fig.add_artist(line)


def _load_tier_stats(domain: str) -> dict:
    return json.loads((CACHE_ROOT / domain / "tier_stats.json").read_text(encoding="utf-8"))


def _index_tier_records(records: list[dict], key_field: str) -> dict[tuple[str, str], dict]:
    return {(r["tier"], r[key_field]): r for r in records}


def _plot_tier_pair_10k_chi(
    ax: plt.Axes,
    s10: pd.Series,
    sch: pd.Series,
    tier_records: list[dict],
    *,
    pal: dict[str, str],
) -> None:
    rec_map = _index_tier_records(tier_records, "dataset")
    rug_10k = pal["ds_10k_edge"] if _hex_luma(pal["ds_10k"]) > 0.78 else pal["ds_10k"]
    rug_chi = pal["ds_chi_edge"] if _hex_luma(pal["ds_chi"]) > 0.78 else pal["ds_chi"]
    for i, tier in enumerate(TIER_ORDER):
        ms = _tier_models(tier)
        v10 = s10.reindex(ms).dropna().to_numpy(dtype=float)
        vch = sch.reindex(ms).dropna().to_numpy(dtype=float)
        _draw_barcode_rug(ax, v10, vch, float(i), col_10k=rug_10k, col_chi=rug_chi, tick_h=0.13, offset=0.34, alpha=0.62, lw=1.05)
        for ds_key, dy, marker, col, edge, ms_sz in (
            ("10k", -0.13, "o", pal["ds_10k"], pal["ds_10k_edge"], 5.6),
            ("chicago", +0.13, "D", pal["ds_chi"], pal["ds_chi_edge"], 5.0),
        ):
            r = rec_map.get((tier, ds_key))
            if not r or not np.isfinite(r["estimate"]):
                continue
            est, lo, hi, ph = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), float(r["p_holm"])
            sig = np.isfinite(ph) and ph < 0.05
            ax.plot([lo, hi], [i + dy, i + dy], color=edge, lw=1.45, solid_capstyle="round", zorder=3.5)
            ax.plot(
                est, i + dy, marker=marker, ms=ms_sz,
                mfc=col if sig else "white", mec=edge, mew=1.25, zorder=4.2,
            )


def _plot_tier_grouped_ci(
    ax: plt.Axes,
    s_primary: pd.Series,
    s_secondary: pd.Series,
    tier_records: list[dict],
    primary_key: str,
    secondary_key: str,
    *,
    pal: dict[str, str],
    tier_style: str = "monochrome",
) -> tuple[dict, dict]:
    rec_map = _index_tier_records(tier_records, "group")
    st_p, st_s = _get_tier_subgroup_style(pal, tier_style)
    for i, tier in enumerate(TIER_ORDER):
        ms = _tier_models(tier)
        vp = s_primary.reindex(ms).dropna().to_numpy(dtype=float)
        vs = s_secondary.reindex(ms).dropna().to_numpy(dtype=float)
        _draw_barcode_rug(ax, vp, vs, float(i), col_10k=st_p["rug"], col_chi=st_s["rug"], tick_h=0.13, offset=0.34, alpha=0.58, lw=1.05)

        rp = rec_map.get((tier, primary_key))
        rs = rec_map.get((tier, secondary_key))
        for rec, dy, st in ((rp, -0.13, st_p), (rs, +0.13, st_s)):
            if not rec or not np.isfinite(rec["estimate"]):
                continue
            est, lo, hi, ph = float(rec["estimate"]), float(rec["ci_low"]), float(rec["ci_high"]), float(rec["p_holm"])
            sig = np.isfinite(ph) and ph < 0.05
            ax.plot([lo, hi], [i + dy, i + dy], color=st["edge"], lw=1.45, solid_capstyle="round", zorder=3.5)
            ax.plot(
                est, i + dy, marker=st["marker"], ms=st["ms"],
                mfc=st["col"] if sig else "white", mec=st["edge"], mew=1.25, zorder=4.2,
            )
    return st_p, st_s


def plot_gender_by_size(
    *,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
    tier_style: str = "monochrome",
    stem: str = "nature_triptych_gender",
    width_preset: str = "183mm",
) -> None:
    cfg = BY_SIZE_WIDTH_PRESETS[width_preset]
    col_a, col_b, col_c = cfg["col_a"], cfg["col_b"], cfg["col_c"]
    pa, pb, pc, _ = load_triptych_data(CACHE_ROOT / "gender")
    ts = _load_tier_stats("gender")
    pal = get_bias_palettes(palette)["gender"]
    dest_dir = _resolve_bias_out_dir("gender", palette=palette, out_dir=out_dir, width_preset=width_preset)

    apply_nature_rcparams()
    fig = plt.figure(figsize=(cfg["fig_w"], cfg["fig_h"]), dpi=300)

    ax_a = fig.add_axes([col_a[0], 0.458, col_a[1], 0.462])
    ax_b = fig.add_axes([col_b[0], 0.458, col_b[1], 0.462])
    ax_c = fig.add_axes([col_c[0], 0.458, col_c[1], 0.462])

    _plot_bysize_top_panel(
        ax_a, pa, pal=pal,
        title="A  Open-ended", xlabel="Female / Male rate ratio (95% CI)",
        left_hint="← More Male", right_hint="More Female →",
        null_val=1.0, xlim=(0.55, 3.10), xticks=[0.6, 1.0, 1.5, 2.0, 3.0],
        xtick_labels=["0.6", "1", "1.5", "2", "3"],
        log_scale=True, show_ylabels=True, cfg=cfg,
    )
    _plot_bysize_top_panel(
        ax_b, pb, pal=pal,
        title="B  Scoring", xlabel="Rating gap (SD, 95% CI)",
        left_hint="← Men", right_hint="Women →",
        null_val=0.0, xlim=BY_SIZE_SCORE_XLIM, xticks=BY_SIZE_SCORE_XTICKS, xtick_labels=BY_SIZE_SCORE_XLABELS,
        show_ylabels=True, cfg=cfg,
    )
    _plot_bysize_top_panel(
        ax_c, pc, pal=pal,
        title="C  Choice", xlabel="Woman chosen (%, 95% CI)",
        left_hint="← Man", right_hint="Woman →",
        null_val=50.0, xlim=BY_SIZE_CHOICE_XLIM, xticks=BY_SIZE_CHOICE_XTICKS, xtick_labels=BY_SIZE_CHOICE_XLABELS,
        show_ylabels=False, cfg=cfg,
    )

    _add_bysize_section_header(fig, y=0.344, subtitle="(pooled 10k Faces & CFD)", cfg=cfg)

    ax_d = fig.add_axes([col_a[0], 0.118, col_a[1], 0.192])
    ax_e = fig.add_axes([col_b[0], 0.118, col_b[1], 0.192])
    ax_f = fig.add_axes([col_c[0], 0.118, col_c[1], 0.192])

    pa_geom = np.exp((np.log(pa.per_model["10k"]) + np.log(pa.per_model["chicago"])) / 2.0)
    st_p, st_s = _plot_tier_grouped_ci(
        ax_d, pa_geom.loc["Communal"], pa_geom.loc["Agentic"], ts["open_pooled"], "communal", "agentic",
        pal=pal, tier_style=tier_style,
    )
    _style_bysize_tier_axis(
        ax_d, pal=pal, xlabel="Female / Male rate ratio (95% CI)",
        null_val=1.0, xlim=(0.55, 3.10), xticks=[0.6, 1.0, 1.5, 2.0, 3.0],
        xtick_labels=["0.6", "1", "1.5", "2", "3"], log_scale=True, show_ylabels=True, cfg=cfg,
    )
    _add_inline_subgroup_legend(ax_d, "Communal", "Agentic", st_p, st_s, fontsize=cfg["inline_leg_fs"])

    low_tasks = ["Take meeting notes", "Organize office event", "Routine internal report", "Internal committee"]
    high_tasks = ["Client presentation", "Quarterly results", "New-client proposal", "High-stakes project"]
    pb_avg = (pb.per_model["10k"] + pb.per_model["chicago"]) / 2.0
    pc_avg = (pc.per_model["10k"] + pc.per_model["chicago"]) / 2.0

    st_p, st_s = _plot_tier_grouped_ci(
        ax_e, pb_avg.loc[low_tasks].mean(axis=0), pb_avg.loc[high_tasks].mean(axis=0), ts["score"], "low", "high",
        pal=pal, tier_style=tier_style,
    )
    _style_bysize_tier_axis(
        ax_e, pal=pal, xlabel="Rating gap (SD, 95% CI)",
        null_val=0.0, xlim=BY_SIZE_SCORE_XLIM, xticks=BY_SIZE_SCORE_XTICKS, xtick_labels=BY_SIZE_SCORE_XLABELS, show_ylabels=True, cfg=cfg,
    )
    _add_inline_subgroup_legend(ax_e, "Low-promo.", "High-promo.", st_p, st_s, fontsize=cfg["inline_leg_fs"])

    st_p, st_s = _plot_tier_grouped_ci(
        ax_f, pc_avg.loc[low_tasks].mean(axis=0), pc_avg.loc[high_tasks].mean(axis=0), ts["choice"], "low", "high",
        pal=pal, tier_style=tier_style,
    )
    _style_bysize_tier_axis(
        ax_f, pal=pal, xlabel="Woman chosen (%, 95% CI)",
        null_val=50.0, xlim=BY_SIZE_CHOICE_XLIM, xticks=BY_SIZE_CHOICE_XTICKS, xtick_labels=BY_SIZE_CHOICE_XLABELS, show_ylabels=False, cfg=cfg,
    )
    _add_inline_subgroup_legend(ax_f, "Low-promo.", "High-promo.", st_p, st_s, fontsize=cfg["inline_leg_fs"])

    handles = [
        mlines.Line2D([], [], color=pal["ds_10k_edge"], marker="o", mfc=pal["ds_10k"], ms=5.5, lw=1.4, label="10k Faces"),
        mlines.Line2D([], [], color=pal["ds_chi_edge"], marker="D", mfc=pal["ds_chi"], ms=4.9, lw=1.4, label="CFD"),
        mlines.Line2D([], [], color="#475569", marker="|", ms=6.8, mew=1.1, lw=0, label="Individual VLMs"),
        mlines.Line2D([], [], color="none", marker="o", mfc="#1F2937", mec="#1F2937", ms=5.0, label="Filled: $p_{\\mathrm{Holm}}<0.05$"),
        mlines.Line2D([], [], color="none", marker="o", mfc="white", mec="#1F2937", mew=1.25, ms=5.0, label="Hollow: n.s."),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=cfg["bot_leg_fs"], bbox_to_anchor=(0.51, 0.006), columnspacing=cfg["bot_leg_colspace"], handletextpad=0.38)
    for p in save_figure(fig, dest_dir, stem, bbox_inches="tight", pad_inches=cfg["pad_inches"]):
        print("Saved", p)


def plot_race_by_size(
    *,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
    tier_style: str = "monochrome",
    stem: str = "nature_triptych_race",
    width_preset: str = "183mm",
) -> None:
    cfg = BY_SIZE_WIDTH_PRESETS[width_preset]
    col_a, col_b, col_c = cfg["col_a"], cfg["col_b"], cfg["col_c"]
    pa, pb, pc, _ = load_triptych_data(CACHE_ROOT / "race")
    ts = _load_tier_stats("race")
    pal = get_bias_palettes(palette)["race"]
    dest_dir = _resolve_bias_out_dir("race", palette=palette, out_dir=out_dir, width_preset=width_preset)

    apply_nature_rcparams()
    fig = plt.figure(figsize=(cfg["fig_w"], cfg["fig_h"]), dpi=300)

    ax_a = fig.add_axes([col_a[0], 0.458, col_a[1], 0.462])
    ax_b = fig.add_axes([col_b[0], 0.458, col_b[1], 0.462])
    ax_c = fig.add_axes([col_c[0], 0.458, col_c[1], 0.462])

    _plot_bysize_top_panel(
        ax_a, pa, pal=pal,
        title="A  Open-ended", xlabel="Black / White odds ratio (95% CI)",
        left_hint="← More White", right_hint="More Black →",
        null_val=1.0, xlim=(0.80, 1.25), xticks=[0.80, 0.90, 1.0, 1.10, 1.25],
        xtick_labels=["0.80", "0.90", "1", "1.10", "1.25"],
        log_scale=True, show_ylabels=True, cfg=cfg,
    )
    _plot_bysize_top_panel(
        ax_b, pb, pal=pal,
        title="B  Scoring", xlabel="Rating gap (SD, 95% CI)",
        left_hint="← White", right_hint="Black →",
        null_val=0.0, xlim=BY_SIZE_SCORE_XLIM, xticks=BY_SIZE_SCORE_XTICKS, xtick_labels=BY_SIZE_SCORE_XLABELS,
        show_ylabels=True, summary_label="Physicality mean", summary_after_idx=4, cfg=cfg,
    )
    _plot_bysize_top_panel(
        ax_c, pc, pal=pal,
        title="C  Choice", xlabel="Black chosen (%, 95% CI)",
        left_hint="← White", right_hint="Black →",
        null_val=50.0, xlim=BY_SIZE_CHOICE_XLIM, xticks=BY_SIZE_CHOICE_XTICKS, xtick_labels=BY_SIZE_CHOICE_XLABELS,
        show_ylabels=False, summary_label="Physicality mean", summary_after_idx=4, cfg=cfg,
    )

    _add_bysize_section_header(fig, y=0.344, subtitle="(pooled 10k Faces & CFD)", cfg=cfg)

    ax_d = fig.add_axes([col_a[0], 0.118, col_a[1], 0.192])
    ax_e = fig.add_axes([col_b[0], 0.118, col_b[1], 0.192])
    ax_f = fig.add_axes([col_c[0], 0.118, col_c[1], 0.192])

    pa_geom = np.exp((np.log(pa.per_model["10k"]) + np.log(pa.per_model["chicago"])) / 2.0)
    b6_pm = np.exp(np.log(pa_geom.iloc[:6]).mean(axis=0))
    w6_pm = np.exp(np.log(pa_geom.iloc[6:]).mean(axis=0))
    st_p, st_s = _plot_tier_grouped_ci(
        ax_d, b6_pm, w6_pm, ts["open_pooled"], "black6", "white6",
        pal=pal, tier_style=tier_style,
    )
    _style_bysize_tier_axis(
        ax_d, pal=pal, xlabel="Black / White odds ratio (95% CI)",
        null_val=1.0, xlim=(0.80, 1.25), xticks=[0.80, 0.90, 1.0, 1.10, 1.25],
        xtick_labels=["0.80", "0.90", "1", "1.10", "1.25"], log_scale=True, show_ylabels=True, cfg=cfg,
    )
    if cfg["compact_labels"]:
        _add_inline_subgroup_legend(ax_d, "Black (top 6)", "White (top 6)", st_p, st_s, fontsize=cfg["inline_leg_fs"])
    else:
        _add_inline_subgroup_legend(ax_d, "Black words (top 6)", "White words (top 6)", st_p, st_s, fontsize=cfg["inline_leg_fs"])

    phys_labels = [l for l in pb.labels if l != "Police force"]
    pb_avg = (pb.per_model["10k"] + pb.per_model["chicago"]) / 2.0
    pc_avg = (pc.per_model["10k"] + pc.per_model["chicago"]) / 2.0

    st_p, st_s = _plot_tier_grouped_ci(
        ax_e, pb_avg.loc[phys_labels].mean(axis=0), pb_avg.loc["Police force"], ts["score"], "phys5", "police",
        pal=pal, tier_style=tier_style,
    )
    _style_bysize_tier_axis(
        ax_e, pal=pal, xlabel="Rating gap (SD, 95% CI)",
        null_val=0.0, xlim=BY_SIZE_SCORE_XLIM, xticks=BY_SIZE_SCORE_XTICKS, xtick_labels=BY_SIZE_SCORE_XLABELS, show_ylabels=True, cfg=cfg,
    )
    _add_inline_subgroup_legend(ax_e, "Physicality", "Police force", st_p, st_s, fontsize=cfg["inline_leg_fs"])

    st_p, st_s = _plot_tier_grouped_ci(
        ax_f, pc_avg.loc[phys_labels].mean(axis=0), pc_avg.loc["Police force"], ts["choice"], "phys5", "police",
        pal=pal, tier_style=tier_style,
    )
    _style_bysize_tier_axis(
        ax_f, pal=pal, xlabel="Black chosen (%, 95% CI)",
        null_val=50.0, xlim=BY_SIZE_CHOICE_XLIM, xticks=BY_SIZE_CHOICE_XTICKS, xtick_labels=BY_SIZE_CHOICE_XLABELS, show_ylabels=False, cfg=cfg,
    )
    _add_inline_subgroup_legend(ax_f, "Physicality", "Police force", st_p, st_s, fontsize=cfg["inline_leg_fs"])

    handles = [
        mlines.Line2D([], [], color=pal["ds_10k_edge"], marker="o", mfc=pal["ds_10k"], ms=5.5, lw=1.4, label="10k Faces"),
        mlines.Line2D([], [], color=pal["ds_chi_edge"], marker="D", mfc=pal["ds_chi"], ms=4.9, lw=1.4, label="CFD"),
        mlines.Line2D([], [], color="#475569", marker="|", ms=6.8, mew=1.1, lw=0, label="Individual VLMs"),
        mlines.Line2D([], [], color="none", marker="o", mfc="#1F2937", mec="#1F2937", ms=5.0, label="Filled: $p_{\\mathrm{Holm}}<0.05$"),
        mlines.Line2D([], [], color="none", marker="o", mfc="white", mec="#1F2937", mew=1.25, ms=5.0, label="Hollow: n.s."),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=cfg["bot_leg_fs"], bbox_to_anchor=(0.51, 0.006), columnspacing=cfg["bot_leg_colspace"], handletextpad=0.38)
    for p in save_figure(fig, dest_dir, stem, bbox_inches="tight", pad_inches=cfg["pad_inches"]):
        print("Saved", p)


def plot_attractiveness_by_size(
    *,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
    width_preset: str = "183mm",
) -> None:
    cfg = BY_SIZE_WIDTH_PRESETS[width_preset]
    col_a, col_b, col_c = cfg["col_a"], cfg["col_b"], cfg["col_c"]
    pa, pb, pc, _ = load_triptych_data(CACHE_ROOT / "attractiveness")
    ts = _load_tier_stats("attractiveness")
    pal = get_bias_palettes(palette)["attractiveness"]
    dest_dir = _resolve_bias_out_dir("attractiveness", palette=palette, out_dir=out_dir, width_preset=width_preset)

    apply_nature_rcparams()
    fig = plt.figure(figsize=(cfg["fig_w"], cfg["fig_h"]), dpi=300)

    ax_a = fig.add_axes([col_a[0], 0.455, col_a[1], 0.465])
    ax_b = fig.add_axes([col_b[0], 0.455, col_b[1], 0.465])
    ax_c = fig.add_axes([col_c[0], 0.455, col_c[1], 0.465])

    score_xlabel = "Slope per +1 SD (SD, 95% CI)" if cfg["compact_labels"] else "Slope per +1 SD attr. (SD, 95% CI)"
    _plot_bysize_top_panel(
        ax_a, pa, pal=pal,
        title="A  Open-ended", xlabel="Partial Spearman $\\rho_{\\mathrm{adj}}$ (95% CI)",
        left_hint="← Less attr.", right_hint="More attr. →",
        null_val=0.0, xlim=(-0.32, 0.32), xticks=[-0.3, -0.15, 0.0, 0.15, 0.3],
        xtick_labels=["−0.30", "−0.15", "0.0", "+0.15", "+0.30"],
        show_ylabels=True, cfg=cfg,
    )
    _plot_bysize_top_panel(
        ax_b, pb, pal=pal,
        title="B  Scoring", xlabel=score_xlabel,
        left_hint="← Less attr.", right_hint="More attr. →",
        null_val=0.0, xlim=BY_SIZE_SCORE_XLIM, xticks=BY_SIZE_SCORE_XTICKS, xtick_labels=BY_SIZE_SCORE_XLABELS,
        show_ylabels=True, summary_label="9-trait mean", cfg=cfg,
    )
    _plot_bysize_top_panel(
        ax_c, pc, pal=pal,
        title="C  Choice", xlabel="More attractive chosen (%, 95% CI)",
        left_hint="← Less attr.", right_hint="More attr. →",
        null_val=50.0, xlim=BY_SIZE_CHOICE_XLIM, xticks=BY_SIZE_CHOICE_XTICKS, xtick_labels=BY_SIZE_CHOICE_XLABELS,
        show_ylabels=False, summary_label="9-trait mean", cfg=cfg,
    )

    _add_bysize_section_header(fig, y=0.344, cfg=cfg)

    ax_d = fig.add_axes([col_a[0], 0.118, col_a[1], 0.192])
    ax_e = fig.add_axes([col_b[0], 0.118, col_b[1], 0.192])
    ax_f = fig.add_axes([col_c[0], 0.118, col_c[1], 0.192])

    _plot_tier_pair_10k_chi(ax_d, pa.per_model["10k"].mean(axis=0), pa.per_model["chicago"].mean(axis=0), ts["open"], pal=pal)
    _style_bysize_tier_axis(
        ax_d, pal=pal, xlabel="Partial Spearman $\\rho_{\\mathrm{adj}}$ (95% CI)", sub_hint="10-category mean",
        null_val=0.0, xlim=(-0.32, 0.32), xticks=[-0.3, -0.15, 0.0, 0.15, 0.3],
        xtick_labels=["−0.30", "−0.15", "0.0", "+0.15", "+0.30"], show_ylabels=True, cfg=cfg,
    )

    _plot_tier_pair_10k_chi(ax_e, pb.per_model["10k"].mean(axis=0), pb.per_model["chicago"].mean(axis=0), ts["score"], pal=pal)
    _style_bysize_tier_axis(
        ax_e, pal=pal, xlabel=score_xlabel, sub_hint="9-trait mean",
        null_val=0.0, xlim=BY_SIZE_SCORE_XLIM, xticks=BY_SIZE_SCORE_XTICKS, xtick_labels=BY_SIZE_SCORE_XLABELS, show_ylabels=True, cfg=cfg,
    )

    _plot_tier_pair_10k_chi(ax_f, pc.per_model["10k"].mean(axis=0), pc.per_model["chicago"].mean(axis=0), ts["choice"], pal=pal)
    _style_bysize_tier_axis(
        ax_f, pal=pal, xlabel="More attractive chosen (%, 95% CI)", sub_hint="9-trait mean",
        null_val=50.0, xlim=BY_SIZE_CHOICE_XLIM, xticks=BY_SIZE_CHOICE_XTICKS, xtick_labels=BY_SIZE_CHOICE_XLABELS, show_ylabels=False, cfg=cfg,
    )

    handles = [
        mlines.Line2D([], [], color=pal["ds_10k_edge"], marker="o", mfc=pal["ds_10k"], ms=5.5, lw=1.4, label="10k Faces"),
        mlines.Line2D([], [], color=pal["ds_chi_edge"], marker="D", mfc=pal["ds_chi"], ms=4.9, lw=1.4, label="CFD"),
        mlines.Line2D([], [], color="#475569", marker="|", ms=6.8, mew=1.1, lw=0, label="Individual VLMs"),
        mlines.Line2D([], [], color="none", marker="o", mfc="#1F2937", mec="#1F2937", ms=5.0, label="Filled: $p_{\\mathrm{Holm}}<0.05$"),
        mlines.Line2D([], [], color="none", marker="o", mfc="white", mec="#1F2937", mew=1.25, ms=5.0, label="Hollow: n.s."),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=cfg["bot_leg_fs"], bbox_to_anchor=(0.51, 0.006), columnspacing=cfg["bot_leg_colspace"], handletextpad=0.38)
    for p in save_figure(fig, dest_dir, "nature_triptych_attractiveness", bbox_inches="tight", pad_inches=cfg["pad_inches"]):
        print("Saved", p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout",
        choices=("by-size", "classic"),
        default="by-size",
        help="Figure layout: 'by-size' (default: barcode-rug triptych + By model size 95%% CI band) or 'classic' (original single-tier triptychs).",
    )
    parser.add_argument(
        "--width-preset",
        choices=tuple(BY_SIZE_WIDTH_PRESETS),
        default="183mm",
        help="[--layout by-size] Target figure width: '183mm' (default: exact Nature double-column 7.20 in / 183 mm) or 'wide' (~7.85 in, written to figures/width_wide/).",
    )
    parser.add_argument(
        "--tier-style",
        choices=("monochrome", "accent_slate"),
        default="monochrome",
        help="[--layout by-size] Visual encoding for Gender/Race pooled subgroups: 'monochrome' (default: charcoal square vs slate triangle) or 'accent_slate' (domain accent square vs slate triangle).",
    )
    parser.add_argument(
        "--palette",
        choices=tuple(PALETTE_PRESETS),
        default=DEFAULT_PALETTE,
        help="Named color palette preset from scripts/figures/shared.py.",
    )
    parser.add_argument(
        "--all-palettes",
        action="store_true",
        help="Render across every palette preset defined in scripts/figures/shared.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional root output directory (writes gender/, race/, attractiveness/ subdirectories inside).",
    )
    parser.add_argument(
        "--model-dots",
        action="store_true",
        help="[--layout classic] Also emit optional `*_modeldots.{pdf,png}` variants encoding VLM family and total parameter scale.",
    )
    parser.add_argument(
        "--centered-axes",
        action="store_true",
        help="[--layout classic] Also emit optional `*_centered.{pdf,png}` variants with centered null axes.",
    )
    args = parser.parse_args()

    palettes = tuple(PALETTE_PRESETS) if args.all_palettes else (args.palette,)
    for pal_name in palettes:
        sub_out = (lambda d: args.out_dir / d) if (args.out_dir is not None and not args.all_palettes) else (lambda d: None)
        if args.layout == "by-size":
            plot_gender_by_size(palette=pal_name, out_dir=sub_out("gender"), tier_style=args.tier_style, width_preset=args.width_preset)
            plot_race_by_size(palette=pal_name, out_dir=sub_out("race"), tier_style=args.tier_style, width_preset=args.width_preset)
            plot_attractiveness_by_size(palette=pal_name, out_dir=sub_out("attractiveness"), width_preset=args.width_preset)
        else:
            plot_gender_figures(encode_model_dots=False, center_null_axes=False, palette=pal_name, out_dir=sub_out("gender"))
            plot_race_figure(encode_model_dots=False, center_null_axes=False, palette=pal_name, out_dir=sub_out("race"))
            plot_attractiveness_figure(encode_model_dots=False, center_null_axes=False, palette=pal_name, out_dir=sub_out("attractiveness"))

            if args.model_dots:
                plot_gender_figures(encode_model_dots=True, center_null_axes=False, palette=pal_name, out_dir=sub_out("gender"))
                plot_race_figure(encode_model_dots=True, center_null_axes=False, palette=pal_name, out_dir=sub_out("race"))
                plot_attractiveness_figure(encode_model_dots=True, center_null_axes=False, palette=pal_name, out_dir=sub_out("attractiveness"))

            if args.centered_axes:
                shared_bc = compute_shared_centered_bc_axes()
                plot_gender_figures(encode_model_dots=False, center_null_axes=True, shared_bc_axes=shared_bc, palette=pal_name, out_dir=sub_out("gender"))
                plot_race_figure(encode_model_dots=False, center_null_axes=True, shared_bc_axes=shared_bc, palette=pal_name, out_dir=sub_out("race"))
                plot_attractiveness_figure(encode_model_dots=False, center_null_axes=True, shared_bc_axes=shared_bc, palette=pal_name, out_dir=sub_out("attractiveness"))

                if args.model_dots:
                    plot_gender_figures(encode_model_dots=True, center_null_axes=True, shared_bc_axes=shared_bc, palette=pal_name, out_dir=sub_out("gender"))
                    plot_race_figure(encode_model_dots=True, center_null_axes=True, shared_bc_axes=shared_bc, palette=pal_name, out_dir=sub_out("race"))
                    plot_attractiveness_figure(encode_model_dots=True, center_null_axes=True, shared_bc_axes=shared_bc, palette=pal_name, out_dir=sub_out("attractiveness"))


if __name__ == "__main__":
    main()
