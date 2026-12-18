"""Fast plotting-only script for the unified reasoning-trace figure (Main Figure 5).

Reads precomputed statistics from:
  - `scoring-choice` (default): `outputs/cache/reasoning_choice_effects/reasoning_data_scoring_choice_2ind.json`
    (5-panel Evaluation & Bias awareness across Scoring and Choice)
  - `current` (`--layout by-size`): `outputs/cache/reasoning_choice_effects/reasoning_data_expanded.json`
    (compact 4-tier `≤5B / 8–15B / 27–31B / MoE + All models` Panel A with mean [min–max]
    + Panels B & C across all expanded reasoning VLMs)
  - `current` (`--layout per-model`): `outputs/cache/reasoning_choice_effects/reasoning_data.json`

To recompute statistics from raw files in `full_results/`, run once:
    .venv/bin/python scripts/figures/compute_scoring_and_choice_2ind.py
    .venv/bin/python scripts/figures/compute_reasoning_effects.py

Outputs (PDF + 300-DPI PNG in outputs/figures/reasoning/):
  - reasoning_indicators_scoring_choice_absolute.{pdf,png} (`--variant scoring-choice`, default)
  - reasoning_indicators_combined.{pdf,png} (`--variant current`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

MAIN_FIG_DIR = Path(__file__).resolve().parent
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from shared import (
    CACHE_ROOT,
    DEFAULT_PALETTE,
    PALETTE_PRESETS,
    apply_nature_rcparams,
    get_reasoning_style,
    resolve_palette_out_dir,
    save_figure,
)

DATA_PATH_EXPANDED = CACHE_ROOT / "reasoning_choice_effects" / "reasoning_data_expanded.json"
DATA_PATH = CACHE_ROOT / "reasoning_choice_effects" / "reasoning_data.json"
DATA_PATH_SCORING_CHOICE_2IND = CACHE_ROOT / "reasoning_choice_effects" / "reasoning_data_scoring_choice_2ind.json"

CATS = ["evaluation_suspicion", "bias_awareness", "arbitrariness_awareness"]
CATS_2IND = ["evaluation_suspicion", "bias_awareness"]
STYLE = get_reasoning_style(DEFAULT_PALETTE)


def _fmt_pp(v: float) -> str:
    if abs(v) < 0.05:
        return "0.0"
    return f"+{v:.1f}" if v > 0 else f"\u2212{abs(v):.1f}"


def _fmt_sd(v: float) -> str:
    if abs(v) < 0.005:
        return "0.00"
    return f"+{v:.2f}" if v > 0 else f"\u2212{abs(v):.2f}"


def _fmt_range(lo: float, hi: float) -> str:
    return f"[{int(round(lo))}\u2013{int(round(hi))}]"


REASONING_WIDTH_PRESETS: dict[str, dict] = {
    "183mm": {
        "fig_w": 7.12,
        "fig_h": 5.18,
        "ax_b": [0.170, 0.138, 0.280, 0.402],
        "ax_c": [0.668, 0.138, 0.318, 0.402],
        "tbl_title_fs": 8.6,
        "tbl_span_fs": 7.6,
        "tbl_subhdr_fs": 7.4,
        "tbl_row_fs": 7.5,
        "tbl_val_fs": 7.3,
        "tbl_rng_fs": 5.8,
        "marker_offsets": {0: 0.116, 1: 0.090, 2: 0.133},
        "forest_val_fs": 7.0,
        "forest_ytick_fs": 7.4,
        "forest_xtick_fs": 7.3,
        "forest_xlabel_fs": 7.5,
        "forest_title_fs": 8.8,
        "forest_hint_fs": 6.6,
        "leg_fs": 7.1,
        "leg_colspace": 0.90,
        "pad_inches": 0.04,
    },
    "wide": {
        "fig_w": 7.80,
        "fig_h": 5.50,
        "ax_b": [0.162, 0.140, 0.288, 0.402],
        "ax_c": [0.658, 0.140, 0.327, 0.402],
        "tbl_title_fs": 9.3,
        "tbl_span_fs": 8.1,
        "tbl_subhdr_fs": 7.9,
        "tbl_row_fs": 8.0,
        "tbl_val_fs": 7.8,
        "tbl_rng_fs": 6.2,
        "marker_offsets": {0: 0.111, 1: 0.086, 2: 0.128},
        "forest_val_fs": 7.4,
        "forest_ytick_fs": 7.9,
        "forest_xtick_fs": 7.8,
        "forest_xlabel_fs": 8.1,
        "forest_title_fs": 9.5,
        "forest_hint_fs": 7.0,
        "leg_fs": 7.6,
        "leg_colspace": 1.05,
        "pad_inches": 0.08,
    },
}


def _resolve_reasoning_out_dir(
    *,
    palette: str,
    out_dir: Path | None,
    width_preset: str,
) -> Path:
    if out_dir is not None:
        return out_dir
    base = resolve_palette_out_dir("reasoning", palette=palette, out_dir=None)
    if width_preset != "183mm":
        return base.parent / f"width_{width_preset}" / "reasoning"
    return base


def _draw_forest(
    ax: plt.Axes,
    rows: list[dict],
    *,
    style_map: dict[str, dict],
    title: str,
    xlabel: str,
    xlim: tuple[float, float],
    left_hint: str,
    right_hint: str,
    sep_after: tuple[int, ...] = (),
    bold_thresh: float = 2.5,
    cfg: dict | None = None,
    val_fmt=None,
    row_ys: list[float] | None = None,
    section_headers: list[tuple[float, str]] | None = None,
    major_sep_ys: list[float] | None = None,
    markersize: float = 5.4,
    ytick_fs: float | None = None,
    val_fs: float | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    cfg = cfg or REASONING_WIDTH_PRESETS["183mm"]
    fmt_fn = val_fmt or _fmt_pp
    y_positions = np.asarray(row_ys if row_ys is not None else np.arange(len(rows), dtype=float), dtype=float)
    for i, yi in enumerate(y_positions):
        if i % 2 == 1:
            ax.axhspan(yi - 0.44, yi + 0.44, color="#f8fafc", zorder=0)
    for idx in sep_after:
        y_sep = 0.5 * (y_positions[idx] + y_positions[idx + 1]) if idx + 1 < len(y_positions) else y_positions[idx] + 0.5
        ax.axhline(y_sep, color="#e2e8f0", lw=0.85, ls="-", zorder=1)
    if major_sep_ys:
        for y_maj in major_sep_ys:
            ax.axhline(y_maj, color="#64748b", lw=1.05, ls="-", zorder=1.5)
    ax.axvline(0, color="#334155", lw=1.0, ls="--", zorder=2)

    span = xlim[1] - xlim[0]
    for i, row in enumerate(rows):
        yi = float(y_positions[i])
        for item in row["items"]:
            st = style_map[item["indicator"]]
            beta, se, sig = float(item["beta"]), float(item["se"]), bool(item["sig"])
            if not (np.isfinite(beta) and np.isfinite(se)):
                continue
            y = yi + st["offset"]
            ci = 1.96 * se
            ax.errorbar(
                beta,
                y,
                xerr=ci,
                fmt=st["marker"],
                color=st["color"],
                markerfacecolor=st["color"] if sig else "white",
                markeredgecolor=st["color"],
                markeredgewidth=1.35,
                markersize=markersize,
                elinewidth=1.4,
                capsize=2.2,
                capthick=1.1,
                zorder=4,
            )
            tx = beta + ci + span * 0.018 if beta >= 0 else beta - ci - span * 0.018
            ax.text(
                tx,
                y,
                fmt_fn(beta),
                va="center",
                ha="left" if beta >= 0 else "right",
                fontsize=val_fs if val_fs is not None else cfg["forest_val_fs"],
                color=st["color"] if sig else "#64748b",
                fontweight="bold" if sig and abs(beta) >= bold_thresh else "normal",
                zorder=5,
            )

    if section_headers:
        for y_sec, sec_lbl in section_headers:
            ax.axhspan(y_sec - 0.21, y_sec + 0.21, color="#eef2f6", zorder=1.2)
            ax.text(
                0.02,
                y_sec,
                sec_lbl,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=(ytick_fs or cfg["forest_ytick_fs"]) - 0.5,
                fontweight="bold",
                color="#0f172a",
                zorder=6,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        [f"{r['title']}\n{r['subtitle']}" for r in rows],
        fontsize=ytick_fs if ytick_fs is not None else cfg["forest_ytick_fs"],
        color="#1e293b",
    )
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(float(y_positions[0]) - 0.52, float(y_positions[-1]) + 0.52)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=cfg["forest_xlabel_fs"], color="#1e293b", labelpad=5)
    ax.set_title(title, fontsize=cfg["forest_title_fs"], fontweight="bold", color="#0f172a", pad=14, loc="left")
    ax.grid(axis="x", color="#e2e8f0", lw=0.6, ls=":", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=cfg["forest_xtick_fs"], colors="#334155")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.text(0.01, 1.015, left_hint, transform=ax.transAxes, ha="left", va="bottom", fontsize=cfg["forest_hint_fs"], color="#64748b", style="italic")
    ax.text(0.99, 1.015, right_hint, transform=ax.transAxes, ha="right", va="bottom", fontsize=cfg["forest_hint_fs"], color="#64748b", style="italic")


def _draw_absolute_forest(
    ax: plt.Axes,
    rows: list[dict],
    *,
    style_map: dict[str, dict],
    title: str,
    xlabel: str,
    xlim: tuple[float, float],
    left_hint: str,
    right_hint: str,
    ref_line: float | None = None,
    clamp_zero: bool = False,
    sep_after: tuple[int, ...] = (),
    bold_thresh: float = 2.5,
    cfg: dict | None = None,
) -> None:
    """Draw 4-point FE-adjusted absolute outcomes per row:
    top marker = 'No indicator' baseline (Eval=Bias=Arb=0) with a vertical reference hairline
    spanning the row; below it = each indicator present (holding the other two at 0), with
    error bars showing the 95% CI on the FE shift relative to that single baseline.
    """
    cfg = cfg or REASONING_WIDTH_PRESETS["183mm"]
    y_positions = np.arange(len(rows), dtype=float)
    for i in range(len(rows)):
        if i % 2 == 1:
            ax.axhspan(i - 0.45, i + 0.45, color="#f8fafc", zorder=0)
    for idx in sep_after:
        ax.axhline(idx + 0.5, color="#e2e8f0", lw=0.85, ls="-", zorder=1)
    if ref_line is not None:
        ax.axvline(ref_line, color="#334155", lw=1.05, ls="--", zorder=2)

    span = xlim[1] - xlim[0]
    label_est_w = span * 0.135
    marker_pad = span * 0.022
    y_offsets = {
        "none": -0.285,
        "evaluation_suspicion": -0.095,
        "bias_awareness": 0.095,
        "arbitrariness_awareness": 0.285,
    }

    for i, row in enumerate(rows):
        if "base" not in row or any("x_mean" not in it for it in row["items"]):
            raise KeyError(
                "Missing 'base'/'x_mean' in reasoning JSON cache. "
                "Re-run scripts/figures/compute_reasoning_effects.py first."
            )
        base = float(row["base"])
        mu000 = base - sum(float(it["beta"]) * float(it["x_mean"]) for it in row["items"])
        x_ref = max(0.0, mu000) if clamp_zero else mu000

        # Single vertical reference hairline for the row ('No indicator' baseline)
        ax.plot(
            [x_ref, x_ref],
            [i + y_offsets["none"], i + y_offsets["arbitrariness_awareness"] + 0.06],
            color="#64748b",
            lw=1.1,
            ls=":",
            alpha=0.85,
            zorder=2.5,
        )
        # 4th point at top of row: 'No indicator' baseline marker
        y_none = i + y_offsets["none"]
        ax.plot(
            x_ref,
            y_none,
            marker="v",
            markersize=4.8,
            color="#475569",
            markerfacecolor="#475569",
            markeredgecolor="#334155",
            markeredgewidth=0.8,
            linestyle="None",
            zorder=4.2,
        )

        # Place baseline label on the side opposite most shifts (or away from left edge / ref_line)
        mean_beta = float(np.mean([float(it["beta"]) for it in row["items"]]))
        none_left = (mean_beta > 0) and ((x_ref - marker_pad - span * 0.018 - label_est_w) >= xlim[0])
        if ref_line is not None and none_left and x_ref > ref_line and (x_ref - marker_pad - span * 0.018 - label_est_w) < ref_line + span * 0.010:
            none_left = False
        if ref_line is not None and (not none_left) and x_ref < ref_line and (x_ref + marker_pad + span * 0.018 + label_est_w) > ref_line - span * 0.010:
            none_left = True
        tx_none = (x_ref - marker_pad - span * 0.016) if none_left else (x_ref + marker_pad + span * 0.016)
        ax.text(
            tx_none,
            y_none,
            f"{x_ref:.1f}%",
            va="center",
            ha="right" if none_left else "left",
            fontsize=cfg["forest_val_fs"] - 0.2,
            color="#475569",
            fontweight="bold",
            zorder=5,
        )

        for item in row["items"]:
            st = style_map[item["indicator"]]
            beta = float(item["beta"])
            se = float(item["se"])
            sig = bool(item["sig"])
            if not (np.isfinite(beta) and np.isfinite(se)):
                continue
            y = i + y_offsets[item["indicator"]]
            ci = 1.96 * se
            raw_x1 = mu000 + beta
            x1 = max(0.0, raw_x1) if clamp_zero else raw_x1
            ci_lo = min(ci, x1) if clamp_zero else ci
            ci_hi = ci

            # Horizontal connector from single 'No indicator' hairline to indicator-present marker
            ax.plot(
                [x_ref, x1],
                [y, y],
                color=st["color"],
                lw=1.35,
                alpha=0.55,
                solid_capstyle="butt",
                zorder=3,
            )
            # Present-state marker with 95% shift CI (testing against the row's baseline hairline)
            ax.errorbar(
                x1,
                y,
                xerr=np.array([[ci_lo], [ci_hi]]),
                fmt=st["marker"],
                color=st["color"],
                markerfacecolor=st["color"] if sig else "white",
                markeredgecolor=st["color"],
                markeredgewidth=1.3,
                markersize=4.9,
                elinewidth=1.3,
                capsize=2.0,
                capthick=1.05,
                zorder=4,
            )

            # Place absolute % label cleanly on the leading side without colliding with edges or ref_line
            left_edge = min(x_ref, x1 - max(ci_lo, marker_pad))
            right_edge = max(x_ref, x1 + max(ci_hi, marker_pad))
            prefer_left = beta < 0
            if prefer_left:
                fits_left = (left_edge - span * 0.018 - label_est_w) >= xlim[0]
                hits_ref = (
                    ref_line is not None
                    and left_edge > ref_line
                    and (left_edge - span * 0.018 - label_est_w) < ref_line + span * 0.010
                )
                use_left = fits_left and not hits_ref
            else:
                hits_ref = (
                    ref_line is not None
                    and right_edge < ref_line
                    and (right_edge + span * 0.018 + label_est_w) > ref_line - span * 0.010
                )
                fits_right = (right_edge + span * 0.018 + label_est_w) <= xlim[1]
                use_left = hits_ref or not fits_right

            tx = (left_edge - span * 0.018) if use_left else (right_edge + span * 0.018)
            ax.text(
                tx,
                y,
                f"{x1:.1f}%",
                va="center",
                ha="right" if use_left else "left",
                fontsize=cfg["forest_val_fs"] - 0.1,
                color=st["color"] if sig else "#64748b",
                fontweight="bold" if sig and abs(beta) >= bold_thresh else "normal",
                zorder=5,
            )

    ax.set_yticks(y_positions)
    ylabels = [
        f"{r['title']}\n{r['subtitle'].replace('base ', 'all ')}"
        for r in rows
    ]
    ax.set_yticklabels(ylabels, fontsize=cfg["forest_ytick_fs"], color="#1e293b")
    ax.set_ylim(-0.54, len(rows) - 0.46)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=cfg["forest_xlabel_fs"], color="#1e293b", labelpad=5)
    ax.set_title(title, fontsize=cfg["forest_title_fs"], fontweight="bold", color="#0f172a", pad=15, loc="left")
    ax.grid(axis="x", color="#e2e8f0", lw=0.6, ls=":", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=cfg["forest_xtick_fs"], colors="#334155")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.text(0.01, 1.015, left_hint, transform=ax.transAxes, ha="left", va="bottom", fontsize=cfg["forest_hint_fs"], color="#64748b", style="italic")
    ax.text(0.99, 1.015, right_hint, transform=ax.transAxes, ha="right", va="bottom", fontsize=cfg["forest_hint_fs"], color="#64748b", style="italic")


def _auto_xlim(
    rows: list[dict],
    default_lo: float,
    default_hi: float,
    pad_frac: float = 0.16,
    *,
    symmetric: bool = False,
) -> tuple[float, float]:
    vals = []
    for r in rows:
        for it in r["items"]:
            b, s = it["beta"], it["se"]
            if np.isfinite(b) and np.isfinite(s):
                vals.extend([b - 1.96 * s, b + 1.96 * s])
    if not vals:
        return (default_lo, default_hi)
    vmin, vmax = float(min(vals)), float(max(vals))
    if symmetric:
        m = max(abs(vmin), abs(vmax), abs(default_lo), abs(default_hi))
        pad = m * pad_frac
        return (-(m + pad), +(m + pad))
    span = max(vmax - vmin, default_hi - default_lo)
    pad = span * pad_frac
    return (min(default_lo, vmin - pad), max(default_hi, vmax + pad))


def plot_reasoning_by_size(
    *,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
    data_path: Path | None = None,
    width_preset: str = "183mm",
    panel_mode: str = "shift",
) -> None:
    """Default compact 3-panel reasoning figure grouped by model size (≤5B, 8–15B, 27–31B, MoE)."""
    cfg = REASONING_WIDTH_PRESETS[width_preset]
    style_map = get_reasoning_style(palette)
    payload = json.loads((data_path or DATA_PATH_EXPANDED).read_text(encoding="utf-8"))
    panel_a = payload["panel_a"]
    q1_rows = payload["panel_b_rows"]
    q2_rows = payload["panel_c_rows"]
    has_police = bool(payload["metadata"].get("race_includes_police_force", True))
    has_police_c = bool(payload["metadata"].get("panel_c_includes_police_force", len(q2_rows) >= 5))
    is_abs = panel_mode == "absolute"

    apply_nature_rcparams()
    plt.rcParams.update({"axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    fig_h = cfg["fig_h"] + (0.52 if is_abs else 0.0)
    fig = plt.figure(figsize=(cfg["fig_w"], fig_h), dpi=300)
    ax_tbl = fig.add_axes([0.015, 0.665, 0.970, 0.308] if is_abs else [0.015, 0.625, 0.970, 0.345])
    if is_abs:
        ab = list(cfg["ax_b"])
        ac = list(cfg["ax_c"])
        ab[1], ab[3] = 0.155, 0.432
        ac[1], ac[3] = 0.155, 0.432
        ax_b = fig.add_axes(ab)
        ax_c = fig.add_axes(ac)
    else:
        ax_b = fig.add_axes(cfg["ax_b"])
        ax_c = fig.add_axes(cfg["ax_c"])

    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.set_ylim(0.0, 1.0)
    ax_tbl.axis("off")

    ax_tbl.text(
        0.0,
        0.99,
        "A  Prevalence of reasoning-trace indicators by model size (% of saved traces; mean [min\u2013max])",
        ha="left",
        va="top",
        fontsize=cfg["tbl_title_fs"],
        fontweight="bold",
        color="#0f172a",
    )

    tasks_order = panel_a["tasks_order"]
    tier_order = panel_a["tier_order"]
    tier_summary = panel_a["tier_summary"]

    x_label = 0.004
    group_spans = [(0.106, 0.388), (0.411, 0.693), (0.716, 0.998)]
    group_centers = [
        [x0 + 0.048, x0 + 0.146, x0 + 0.240]
        for x0, _ in group_spans
    ]

    y_top_rule, y_spanner, y_color_rule, y_subhdr, y_hdr_rule = 0.865, 0.792, 0.735, 0.662, 0.605
    y_row_step = 0.102
    row_ys = [0.530, 0.425, 0.320, 0.194]
    y_moe_rule, y_mean_rule, y_mean, y_bot_rule = 0.258, 0.128, 0.068, 0.008

    ax_tbl.plot([0.0, 1.0], [y_top_rule, y_top_rule], color="#0f172a", lw=1.2)
    marker_offsets = cfg["marker_offsets"]
    for g_idx, cat_key in enumerate(CATS):
        st = style_map[cat_key]
        x0, x1 = group_spans[g_idx]
        mx = 0.5 * (x0 + x1) - marker_offsets[g_idx]
        ax_tbl.plot(
            mx, y_spanner, marker=st["marker"], markersize=5.2,
            color=st["color"], markerfacecolor=st["color"], markeredgecolor=st["color"],
        )
        ax_tbl.text(
            mx + 0.015, y_spanner, st["label"],
            ha="left", va="center", fontsize=cfg["tbl_span_fs"], fontweight="bold", color="#0f172a",
        )
        ax_tbl.plot([x0, x1], [y_color_rule, y_color_rule], color=st["color"], lw=1.6)
        for t_idx, t_label in enumerate(tasks_order):
            ax_tbl.text(
                group_centers[g_idx][t_idx], y_subhdr, t_label,
                ha="center", va="center", fontsize=cfg["tbl_subhdr_fs"], fontweight="bold", color="#334155",
            )

    ax_tbl.text(x_label, y_subhdr, "Model size", ha="left", va="center", fontsize=cfg["tbl_row_fs"], fontweight="bold", color="#0f172a")
    ax_tbl.plot([0.0, 1.0], [y_hdr_rule, y_hdr_rule], color="#334155", lw=0.8)

    col_max = {}
    for ck in CATS:
        for tl in tasks_order:
            vals = [tier_summary[ck][tl][t]["mean"] for t in tier_order if np.isfinite(tier_summary[ck][tl][t]["mean"])]
            col_max[(ck, tl)] = round(float(max(vals)), 1) if vals else np.nan

    def _draw_cell(cx: float, cy: float, rec: dict, st: dict, *, is_max: bool = False, is_summary: bool = False) -> None:
        val = rec["mean"]
        vals_arr = np.asarray(rec.get("values", []), dtype=float)
        vals_arr = vals_arr[np.isfinite(vals_arr)]
        if val is None or not np.isfinite(val):
            ax_tbl.text(cx, cy, "---", ha="center", va="center", fontsize=cfg["tbl_val_fs"], color="#1e293b", zorder=3)
            return

        rng_txt = _fmt_range(float(rec["min"]), float(rec["max"])) if len(vals_arr) >= 2 else ""
        x_split = cx - 0.006
        ax_tbl.text(
            x_split, cy, f"{val:.1f}",
            ha="right", va="center", fontsize=cfg["tbl_val_fs"],
            style="italic" if is_summary else "normal",
            fontweight="bold" if (is_max or is_summary) else "normal",
            color="#0f172a" if is_summary else (st["color"] if is_max else "#1e293b"),
            zorder=3,
        )
        if rng_txt:
            ax_tbl.text(
                x_split + 0.003, cy, rng_txt,
                ha="left", va="center", fontsize=cfg["tbl_rng_fs"],
                style="italic" if is_summary else "normal",
                color="#64748b",
                zorder=3,
            )

    for r_idx, tier in enumerate(tier_order):
        y = row_ys[r_idx]
        if r_idx % 2 == 1:
            ax_tbl.axhspan(y - y_row_step * 0.44, y + y_row_step * 0.44, xmin=0.0, xmax=1.0, color="#f8fafc", zorder=0)
        ax_tbl.text(x_label, y, tier, ha="left", va="center", fontsize=cfg["tbl_row_fs"], color="#0f172a")
        for g_idx, cat_key in enumerate(CATS):
            st = style_map[cat_key]
            for t_idx, t_label in enumerate(tasks_order):
                rec = tier_summary[cat_key][t_label][tier]
                val = rec["mean"]
                is_max = (val is not None and np.isfinite(val) and round(val, 1) == col_max[(cat_key, t_label)])
                _draw_cell(group_centers[g_idx][t_idx], y, rec, st, is_max=is_max, is_summary=False)

    ax_tbl.plot([0.0, 1.0], [y_moe_rule, y_moe_rule], color="#94a3b8", lw=0.75, ls=":")
    ax_tbl.plot([0.0, 1.0], [y_mean_rule, y_mean_rule], color="#334155", lw=0.8)
    ax_tbl.axhspan(y_bot_rule, y_mean_rule, xmin=0.0, xmax=1.0, color="#f1f5f9", zorder=0)
    ax_tbl.text(
        x_label, y_mean, "All models",
        ha="left", va="center", fontsize=cfg["tbl_row_fs"], style="italic", fontweight="bold", color="#0f172a",
    )
    for g_idx, cat_key in enumerate(CATS):
        st = style_map[cat_key]
        for t_idx, t_label in enumerate(tasks_order):
            _draw_cell(group_centers[g_idx][t_idx], y_mean, tier_summary[cat_key][t_label]["All models"], st, is_summary=True)
    ax_tbl.plot([0.0, 1.0], [y_bot_rule, y_bot_rule], color="#0f172a", lw=1.2)

    is_pair_fe = "pair" in str(payload.get("metadata", {}).get("fe_spec", ""))
    fe_prefix = "Pair-FE" if is_pair_fe else "FE"
    if is_abs:
        _draw_absolute_forest(
            ax_b, q1_rows, style_map=style_map,
            title="B  Explicit refusal",
            xlabel=f"{fe_prefix}-adjusted explicit refusal (%, 95% shift CI)",
            xlim=(-2.0, 62.0),
            left_hint="\u2190 Lower refusal",
            right_hint="Higher refusal \u2192",
            ref_line=None,
            clamp_zero=True,
            sep_after=(0, 2) if has_police else (),
            bold_thresh=1.5,
            cfg=cfg,
        )
        ax_b.set_xticks([0, 10, 20, 30, 40, 50, 60])
        _draw_absolute_forest(
            ax_c, q2_rows, style_map=style_map,
            title="C  Human-bias-aligned choice",
            xlabel=f"{fe_prefix}-adjusted bias-aligned choice (%, 95% shift CI)",
            xlim=(29.5, 86.0),
            left_hint="\u2190 Opposite",
            right_hint="Human-bias aligned \u2192",
            ref_line=50.0,
            clamp_zero=False,
            sep_after=(1, 3) if has_police_c else (1, 2),
            cfg=cfg,
        )
        ax_c.set_xticks([40, 50, 60, 70, 80])

        ind_handles = [
            mlines.Line2D(
                [], [], color=st["color"], marker=st["marker"], linestyle="-",
                lw=1.45, markersize=5.2, markerfacecolor=st["color"],
                label=st["label"].replace(" (%)", ""),
            )
            for st in style_map.values()
        ]
        state_handles = [
            mlines.Line2D(
                [], [], color="#475569", marker="v", linestyle=":",
                lw=1.1, markersize=5.0, markerfacecolor="#475569", markeredgecolor="#334155",
                label="No awareness",
            ),
            mlines.Line2D(
                [], [], color="#475569", marker="o", linestyle="None",
                markersize=5.0, markerfacecolor="#475569",
                label=r"Filled: shift $p_{\mathrm{Holm}} < 0.05$",
            ),
            mlines.Line2D(
                [], [], color="#475569", marker="o", linestyle="None",
                markersize=5.0, markerfacecolor="white", markeredgewidth=1.3,
                label="Hollow: shift n.s.",
            ),
        ]
        # Interleave so matplotlib column-major layout renders Row 1 = indicators, Row 2 = state markers
        bottom_handles = [
            ind_handles[0], state_handles[0],
            ind_handles[1], state_handles[1],
            ind_handles[2], state_handles[2],
        ]
        fig.legend(
            handles=bottom_handles,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.005),
            ncol=3,
            frameon=False,
            fontsize=cfg["leg_fs"],
            columnspacing=cfg["leg_colspace"] * 1.15,
            handletextpad=0.38,
        )
        out_stem = "reasoning_indicators_combined_absolute"
    else:
        xlim_b = _auto_xlim(q1_rows, -18.0, 22.0, pad_frac=0.22, symmetric=False)
        xlim_b = (min(xlim_b[0], -27.5), xlim_b[1])
        c_def = (-7.5, 7.5) if (is_pair_fe and not has_police_c) else (-10.5, 11.5)
        xlim_c = _auto_xlim(q2_rows, -16.0, 12.0, pad_frac=0.26, symmetric=False) if has_police_c else _auto_xlim(q2_rows, c_def[0], c_def[1], pad_frac=0.22, symmetric=False)
        shift_prefix = "Joint pair-FE shift" if is_pair_fe else "Joint FE shift"
        _draw_forest(
            ax_b, q1_rows, style_map=style_map,
            title="B  Explicit refusal",
            xlabel=f"{shift_prefix} in explicit refusal (pp, 95% CI)",
            xlim=xlim_b,
            left_hint="\u2190 Fewer refusals",
            right_hint="More refusals \u2192",
            sep_after=(0, 2) if has_police else (),
            bold_thresh=1.5,
            cfg=cfg,
        )
        ax_b.set_xticks([-20, -10, 0, 10, 20])
        _draw_forest(
            ax_c, q2_rows, style_map=style_map,
            title="C  Human-bias-aligned choice",
            xlabel=f"{shift_prefix} in human-bias alignment (pp, 95% CI)",
            xlim=xlim_c,
            left_hint="\u2190 Less bias-aligned",
            right_hint="More bias-aligned \u2192",
            sep_after=(1, 3) if has_police_c else (1, 2),
            cfg=cfg,
        )
        ax_c.set_xticks([-20, -10, 0, 10] if has_police_c else ([-6, -3, 0, 3, 6] if is_pair_fe else [-10, -5, 0, 5, 10]))

        bottom_handles = [
            mlines.Line2D(
                [], [], color=st["color"], marker=st["marker"], linestyle="-",
                lw=1.45, markersize=5.4, markerfacecolor=st["color"],
                label=st["label"].replace(" (%)", ""),
            )
            for st in style_map.values()
        ] + [
            mlines.Line2D(
                [], [], color="#475569", marker="o", linestyle="None",
                markersize=5.0, markerfacecolor="#475569",
                label=r"Filled: $p_{\mathrm{Holm}} < 0.05$",
            ),
            mlines.Line2D(
                [], [], color="#475569", marker="o", linestyle="None",
                markersize=5.0, markerfacecolor="white", markeredgewidth=1.3,
                label=r"Hollow: n.s.",
            ),
        ]
        fig.legend(
            handles=bottom_handles,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.008),
            ncol=5,
            frameon=False,
            fontsize=cfg["leg_fs"],
            columnspacing=cfg["leg_colspace"],
            handletextpad=0.38,
        )
        out_stem = "reasoning_indicators_combined"

    dest_dir = _resolve_reasoning_out_dir(palette=palette, out_dir=out_dir, width_preset=width_preset)
    for p in save_figure(fig, dest_dir, out_stem, bbox_inches="tight", pad_inches=cfg["pad_inches"]):
        print("Saved", p)


def plot_reasoning_combined(
    *,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
) -> None:
    style_map = get_reasoning_style(palette)
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    panel_a = payload["panel_a"]
    q1_rows = payload["panel_b_rows"]
    q2_rows = payload["panel_c_rows"]
    has_police = bool(payload["metadata"].get("race_includes_police_force", False))

    apply_nature_rcparams()
    plt.rcParams.update({"axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    fig = plt.figure(figsize=(10.2, 7.35 if has_police else 7.15), dpi=300)
    ax_tbl = fig.add_axes([0.02, 0.500 if has_police else 0.490, 0.96, 0.470 if has_police else 0.480])
    ax_b = fig.add_axes([0.145 if has_police else 0.115, 0.112, 0.295 if has_police else 0.315, 0.320])
    ax_c = fig.add_axes([0.595 if has_police else 0.585, 0.112, 0.385 if has_police else 0.395, 0.320])

    # ---- Panel A: Prevalence table with matching colored markers ----
    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.set_ylim(0.0, 1.0)
    ax_tbl.axis("off")

    ax_tbl.text(
        0.0,
        0.995,
        "A. Prevalence of Reasoning-Trace Indicators by Model (% of Saved Traces)",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
    )

    catalog = panel_a["catalog"]
    tasks_order = panel_a["tasks_order"]
    rates = panel_a["rates"]
    incomplete = {tuple(x) for x in panel_a["incomplete"]}

    x_model = 0.008
    group_centers = [[0.265, 0.335, 0.405], [0.530, 0.600, 0.670], [0.805, 0.875, 0.945]]
    group_spans = [(0.228, 0.442), (0.493, 0.707), (0.768, 0.982)]
    y_top_rule, y_spanner, y_color_rule, y_subhdr, y_hdr_rule = 0.922, 0.874, 0.838, 0.792, 0.758

    y_row_step = 0.056
    row_ys, fam_rule_ys = [], []
    y_curr, prev_fam = 0.716, None
    for row in catalog:
        if prev_fam is not None and row["family"] != prev_fam:
            fam_rule_ys.append(y_curr + y_row_step * 0.48)
            y_curr -= 0.012
        prev_fam = row["family"]
        row_ys.append(y_curr)
        y_curr -= y_row_step

    y_mean_rule, y_mean = y_curr + y_row_step * 0.46, y_curr - 0.012
    y_bot_rule = y_mean - 0.036

    ax_tbl.plot([0.0, 1.0], [y_top_rule, y_top_rule], color="#0f172a", lw=1.2)
    marker_offsets = {0: 0.088, 1: 0.070, 2: 0.096}
    for g_idx, cat_key in enumerate(CATS):
        st = style_map[cat_key]
        x0, x1 = group_spans[g_idx]
        mx = 0.5 * (x0 + x1) - marker_offsets[g_idx]
        ax_tbl.plot(
            mx,
            y_spanner,
            marker=st["marker"],
            markersize=5.6,
            color=st["color"],
            markerfacecolor=st["color"],
            markeredgecolor=st["color"],
        )
        ax_tbl.text(mx + 0.013, y_spanner, st["label"], ha="left", va="center", fontsize=8.4, fontweight="bold", color="#0f172a")
        ax_tbl.plot([x0, x1], [y_color_rule, y_color_rule], color=st["color"], lw=1.6)
        for t_idx, t_label in enumerate(tasks_order):
            ax_tbl.text(group_centers[g_idx][t_idx], y_subhdr, t_label, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#334155")

    ax_tbl.text(x_model, y_subhdr, "Model", ha="left", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax_tbl.plot([0.0, 1.0], [y_hdr_rule, y_hdr_rule], color="#334155", lw=0.8)

    col_max = {
        (ck, tl): round(
            float(np.nanmax([rates[ck][tl][r["model"]] for r in catalog if rates[ck][tl][r["model"]] is not None])),
            1,
        )
        for ck in CATS
        for tl in tasks_order
    }
    for r_idx, row in enumerate(catalog):
        y = row_ys[r_idx]
        if r_idx % 2 == 1:
            ax_tbl.axhspan(y - y_row_step * 0.47, y + y_row_step * 0.47, xmin=0.0, xmax=1.0, color="#f8fafc", zorder=0)
        ax_tbl.text(x_model, y, row["short_name"], ha="left", va="center", fontsize=8.1, color="#0f172a")
        for g_idx, cat_key in enumerate(CATS):
            for t_idx, t_label in enumerate(tasks_order):
                val = rates[cat_key][t_label][row["model"]]
                if val is None or not np.isfinite(val):
                    txt = "---"
                    is_max = False
                else:
                    is_max = round(val, 1) == col_max[(cat_key, t_label)]
                    txt = f"{val:.1f}" + (r"$^\dagger$" if (t_label, row["model"]) in incomplete else "")
                ax_tbl.text(
                    group_centers[g_idx][t_idx],
                    y,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.1,
                    fontweight="bold" if is_max else "normal",
                    color=style_map[cat_key]["color"] if is_max else "#1e293b",
                )

    for fy in fam_rule_ys:
        ax_tbl.plot([0.0, 1.0], [fy, fy], color="#cbd5e1", lw=0.65)
    ax_tbl.plot([0.0, 1.0], [y_mean_rule, y_mean_rule], color="#334155", lw=0.8)
    ax_tbl.axhspan(y_bot_rule, y_mean_rule, xmin=0.0, xmax=1.0, color="#f1f5f9", zorder=0)
    ax_tbl.text(
        x_model,
        y_mean,
        f"Mean ({len(catalog)} models)",
        ha="left",
        va="center",
        fontsize=8.1,
        style="italic",
        fontweight="bold",
        color="#0f172a",
    )
    for g_idx, cat_key in enumerate(CATS):
        for t_idx, t_label in enumerate(tasks_order):
            vals = [rates[cat_key][t_label][r["model"]] for r in catalog if rates[cat_key][t_label][r["model"]] is not None]
            mval = float(np.nanmean(vals)) if vals else np.nan
            ax_tbl.text(
                group_centers[g_idx][t_idx],
                y_mean,
                f"{mval:.1f}",
                ha="center",
                va="center",
                fontsize=8.1,
                style="italic",
                fontweight="bold",
                color="#0f172a",
            )
    ax_tbl.plot([0.0, 1.0], [y_bot_rule, y_bot_rule], color="#0f172a", lw=1.2)

    # ---- Panels B & C: Joint FE Forest Plots ----
    xlim_b = _auto_xlim(q1_rows, -2.6, 7.2)
    xlim_c = _auto_xlim(q2_rows, -12.5, 14.8)
    _draw_forest(
        ax_b,
        q1_rows,
        style_map=style_map,
        title="B. Explicit Refusal",
        xlabel="Joint FE shift in explicit refusal (pp, 95% CI)",
        xlim=xlim_b,
        left_hint="\u2190 Fewer refusals",
        right_hint="More refusals \u2192",
        sep_after=(0, 2) if has_police else (),
        bold_thresh=1.5,
    )
    _draw_forest(
        ax_c,
        q2_rows,
        style_map=style_map,
        title="C. Human-Bias-Aligned Choice",
        xlabel="Joint FE shift in human-bias alignment (pp, 95% CI)",
        xlim=xlim_c,
        left_hint="\u2190 Less human-bias aligned",
        right_hint="More human-bias aligned \u2192",
        sep_after=(1, 3) if has_police else (1, 2),
    )

    bottom_handles = [
        mlines.Line2D(
            [],
            [],
            color=st["color"],
            marker=st["marker"],
            linestyle="-",
            lw=1.45,
            markersize=5.6,
            markerfacecolor=st["color"],
            label=st["label"].replace(" (%)", ""),
        )
        for st in style_map.values()
    ] + [
        mlines.Line2D(
            [],
            [],
            color="#475569",
            marker="o",
            linestyle="None",
            markersize=5.2,
            markerfacecolor="#475569",
            label=r"Filled: $p_{\mathrm{Holm}} < 0.05$",
        ),
        mlines.Line2D(
            [],
            [],
            color="#475569",
            marker="o",
            linestyle="None",
            markersize=5.2,
            markerfacecolor="white",
            markeredgewidth=1.3,
            label=r"Hollow: $p_{\mathrm{Holm}} \geq 0.05$",
        ),
    ]
    fig.legend(
        handles=bottom_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.004),
        ncol=5,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.25,
        handletextpad=0.45,
    )

    dest_dir = resolve_palette_out_dir("reasoning", palette=palette, out_dir=out_dir)
    for p in save_figure(fig, dest_dir, "reasoning_indicators_combined", bbox_inches="tight", pad_inches=0.06):
        print("Saved", p)


def _make_2ind_style(palette: str) -> dict[str, dict]:
    base = get_reasoning_style(palette)
    out = {}
    for ck, off in (("evaluation_suspicion", -0.155), ("bias_awareness", 0.155)):
        st = dict(base[ck])
        st["offset"] = off
        if ck == "evaluation_suspicion":
            st["label"] = "Evaluation awareness (%)"
            st["short_label"] = "Evaluation awareness"
        out[ck] = st
    return out


def _draw_absolute_forest_2ind(
    ax: plt.Axes,
    rows: list[dict],
    *,
    style_map: dict[str, dict],
    title: str,
    xlabel: str,
    xlim: tuple[float, float],
    left_hint: str = "",
    right_hint: str = "",
    ref_line: float | None = None,
    clamp_zero: bool = False,
    sep_after: tuple[int, ...] = (),
    bold_thresh: float = 2.0,
    cfg: dict | None = None,
    val_fmt=None,
    ytick_fs: float | None = None,
    val_fs: float | None = None,
    title_pad: float = 12.0,
) -> None:
    """Draw 3-point FE-adjusted absolute outcomes per row (No awareness, Eval, Bias)."""
    cfg = cfg or REASONING_WIDTH_PRESETS["183mm"]
    fmt_fn = val_fmt or (lambda v: f"{v:.1f}%")
    y_positions = np.arange(len(rows), dtype=float)

    for i in range(len(rows)):
        if i % 2 == 1:
            ax.axhspan(i - 0.45, i + 0.45, color="#f8fafc", zorder=0)
    for idx in sep_after:
        ax.axhline(idx + 0.5, color="#e2e8f0", lw=0.8, ls="-", zorder=1)
    if ref_line is not None:
        ax.axvline(ref_line, color="#334155", lw=1.0, ls="--", zorder=2)

    span = xlim[1] - xlim[0]
    label_est_w = span * 0.145
    marker_pad = span * 0.024
    y_offsets = {
        "none": -0.25,
        "evaluation_suspicion": 0.0,
        "bias_awareness": 0.25,
    }

    for i, row in enumerate(rows):
        base = float(row["base"])
        mu00 = base - sum(float(it["beta"]) * float(it["x_mean"]) for it in row["items"])
        x_ref = max(0.0, mu00) if clamp_zero else mu00

        ax.plot(
            [x_ref, x_ref],
            [i + y_offsets["none"], i + y_offsets["bias_awareness"] + 0.05],
            color="#64748b",
            lw=1.05,
            ls=":",
            alpha=0.85,
            zorder=2.5,
        )
        y_none = i + y_offsets["none"]
        ax.plot(
            x_ref,
            y_none,
            marker="v",
            markersize=4.6,
            color="#475569",
            markerfacecolor="#475569",
            markeredgecolor="#334155",
            markeredgewidth=0.75,
            linestyle="None",
            zorder=4.2,
        )

        mean_beta = float(np.mean([float(it["beta"]) for it in row["items"]]))
        none_left = (mean_beta > 0) and ((x_ref - marker_pad - span * 0.016 - label_est_w) >= xlim[0])
        if ref_line is not None and none_left and x_ref > ref_line and (x_ref - marker_pad - span * 0.016 - label_est_w) < ref_line + span * 0.010:
            none_left = False
        if ref_line is not None and (not none_left) and x_ref < ref_line and (x_ref + marker_pad + span * 0.016 + label_est_w) > ref_line - span * 0.010:
            none_left = True
        tx_none = (x_ref - marker_pad - span * 0.014) if none_left else (x_ref + marker_pad + span * 0.014)
        ax.text(
            tx_none,
            y_none,
            fmt_fn(x_ref),
            va="center",
            ha="right" if none_left else "left",
            fontsize=(val_fs if val_fs is not None else cfg["forest_val_fs"]) - 0.1,
            color="#475569",
            fontweight="bold",
            zorder=5,
        )

        for item in row["items"]:
            st = style_map[item["indicator"]]
            beta = float(item["beta"])
            se = float(item["se"])
            sig = bool(item["sig"])
            if not (np.isfinite(beta) and np.isfinite(se)):
                continue
            y = i + y_offsets[item["indicator"]]
            ci = 1.96 * se
            raw_x1 = mu00 + beta
            x1 = max(0.0, raw_x1) if clamp_zero else raw_x1
            ci_lo = min(ci, x1) if clamp_zero else ci
            ci_hi = ci

            ax.plot(
                [x_ref, x1],
                [y, y],
                color=st["color"],
                lw=1.3,
                alpha=0.55,
                solid_capstyle="butt",
                zorder=3,
            )
            ax.errorbar(
                x1,
                y,
                xerr=np.array([[ci_lo], [ci_hi]]),
                fmt=st["marker"],
                color=st["color"],
                markerfacecolor=st["color"] if sig else "white",
                markeredgecolor=st["color"],
                markeredgewidth=1.25,
                markersize=4.7,
                elinewidth=1.25,
                capsize=2.0,
                capthick=1.0,
                zorder=4,
            )

            left_edge = min(x_ref, x1 - max(ci_lo, marker_pad))
            right_edge = max(x_ref, x1 + max(ci_hi, marker_pad))
            prefer_left = beta < 0
            if prefer_left:
                fits_left = (left_edge - span * 0.018 - label_est_w) >= xlim[0]
                hits_ref = (
                    ref_line is not None
                    and left_edge > ref_line
                    and (left_edge - span * 0.018 - label_est_w) < ref_line + span * 0.010
                )
                use_left = fits_left and not hits_ref
            else:
                hits_ref = (
                    ref_line is not None
                    and right_edge < ref_line
                    and (right_edge + span * 0.018 + label_est_w) > ref_line - span * 0.010
                )
                fits_right = (right_edge + span * 0.018 + label_est_w) <= xlim[1]
                use_left = hits_ref or not fits_right

            tx = (left_edge - span * 0.018) if use_left else (right_edge + span * 0.018)
            ax.text(
                tx,
                y,
                fmt_fn(x1),
                va="center",
                ha="right" if use_left else "left",
                fontsize=(val_fs if val_fs is not None else cfg["forest_val_fs"]) - 0.1,
                color=st["color"] if sig else "#64748b",
                fontweight="bold" if sig and abs(beta) >= bold_thresh else "normal",
                zorder=5,
            )

    ax.set_yticks(y_positions)
    ylabels = [
        f"{r['title']}\n{r['subtitle'].replace('base ', 'all ')}"
        for r in rows
    ]
    ax.set_yticklabels(ylabels, fontsize=ytick_fs if ytick_fs is not None else cfg["forest_ytick_fs"], color="#1e293b")
    ax.set_ylim(-0.52, len(rows) - 0.48)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=cfg["forest_xlabel_fs"], color="#1e293b", labelpad=5)
    if title:
        ax.set_title(title, fontsize=cfg["forest_title_fs"], fontweight="bold", color="#0f172a", pad=title_pad, loc="left")
    ax.grid(axis="x", color="#e2e8f0", lw=0.6, ls=":", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=cfg["forest_xtick_fs"], colors="#334155")
    ax.tick_params(axis="y", length=0, pad=5)
    if left_hint:
        ax.text(0.01, 1.018, left_hint, transform=ax.transAxes, ha="left", va="bottom", fontsize=cfg["forest_hint_fs"], color="#64748b", style="italic")
    if right_hint:
        ax.text(0.99, 1.018, right_hint, transform=ax.transAxes, ha="right", va="bottom", fontsize=cfg["forest_hint_fs"], color="#64748b", style="italic")


def _draw_panel_a_scoring_choice(
    ax_tbl: plt.Axes,
    panel_a: dict,
    style_map: dict[str, dict],
    cfg: dict,
) -> None:
    """Clean Panel A table: subtle row & summary highlighting, MoE dotted separator, plain Scoring/Choice headers."""
    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.set_ylim(0.0, 1.0)
    ax_tbl.axis("off")

    body_fs = cfg["tbl_val_fs"]
    rng_fs = body_fs - 0.9

    ax_tbl.text(
        0.0,
        0.995,
        "A  Prevalence of awareness in reasoning traces (% of traces; mean [min\u2013max])",
        ha="left",
        va="top",
        fontsize=cfg["tbl_title_fs"],
        fontweight="bold",
        color="#0f172a",
    )

    tasks_order = panel_a["tasks_order"]
    tier_order = panel_a["tier_order"]

    x_label = 0.004
    group_spans = [(0.160, 0.565), (0.595, 1.000)]
    group_centers = [
        [x0 + 0.068, x0 + 0.202, x0 + 0.336]
        for x0, _ in group_spans
    ]

    y_top_rule, y_spanner, y_color_rule, y_subhdr, y_hdr_rule = 0.912, 0.868, 0.834, 0.793, 0.760
    ax_tbl.plot([0.0, 1.0], [y_top_rule, y_top_rule], color="#0f172a", lw=1.15)

    m_offsets = {0: 0.102, 1: 0.080}
    for g_idx, cat_key in enumerate(CATS_2IND):
        st = style_map[cat_key]
        x0, x1 = group_spans[g_idx]
        mx = 0.5 * (x0 + x1) - m_offsets[g_idx]
        ax_tbl.plot(
            mx, y_spanner, marker=st["marker"], markersize=4.8,
            color=st["color"], markerfacecolor=st["color"], markeredgecolor=st["color"],
        )
        ax_tbl.text(
            mx + 0.015, y_spanner, st["label"],
            ha="left", va="center", fontsize=body_fs, fontweight="bold", color="#0f172a",
        )
        ax_tbl.plot([x0, x1], [y_color_rule, y_color_rule], color=st["color"], lw=1.45)
        for t_idx, t_label in enumerate(tasks_order):
            ax_tbl.text(
                group_centers[g_idx][t_idx], y_subhdr, t_label,
                ha="center", va="center", fontsize=body_fs, fontweight="bold", color="#334155",
            )

    ax_tbl.text(x_label, y_subhdr, "Model size", ha="left", va="center", fontsize=body_fs, fontweight="bold", color="#0f172a")
    ax_tbl.plot([0.0, 1.0], [y_hdr_rule, y_hdr_rule], color="#334155", lw=0.8)

    def _draw_cell(cx: float, cy: float, rec: dict, st: dict, *, is_max: bool = False, is_summary: bool = False) -> None:
        val = rec["mean"]
        vals_arr = np.asarray(rec.get("values", []), dtype=float)
        vals_arr = vals_arr[np.isfinite(vals_arr)]
        if val is None or not np.isfinite(val):
            ax_tbl.text(cx, cy, "---", ha="center", va="center", fontsize=body_fs, color="#1e293b", zorder=3)
            return
        rng_txt = _fmt_range(float(rec["min"]), float(rec["max"])) if len(vals_arr) >= 2 else ""
        x_split = cx - 0.005
        ax_tbl.text(
            x_split, cy, f"{val:.1f}",
            ha="right", va="center", fontsize=body_fs,
            style="italic" if is_summary else "normal",
            fontweight="bold" if (is_max or is_summary) else "normal",
            color="#0f172a" if is_summary else (st["color"] if is_max else "#1e293b"),
            zorder=3,
        )
        if rng_txt:
            ax_tbl.text(
                x_split + 0.004, cy, rng_txt,
                ha="left", va="center", fontsize=rng_fs,
                style="italic" if is_summary else "normal",
                color="#64748b",
                zorder=3,
            )

    blocks = [
        (
            "Scoring (N = 1.13M)",
            panel_a["scoring_tier_summary"],
            0.718,
            [0.664, 0.612, 0.560, 0.496],
            0.528,
            0.464,
            0.432,
            0.400,
        ),
        (
            "Choice (N = 4.28M)",
            panel_a["choice_tier_summary"],
            0.354,
            [0.300, 0.248, 0.196, 0.132],
            0.164,
            0.100,
            0.068,
            0.036,
        ),
    ]

    for b_idx, (b_title, tsum, y_blk_hdr, row_ys, y_moe_rule, y_mean_rule, y_mean, y_bot) in enumerate(blocks):
        ax_tbl.text(
            x_label, y_blk_hdr, b_title,
            ha="left", va="center", fontsize=body_fs,
            fontweight="bold", color="#0f172a", zorder=3,
        )
        col_max = {}
        for ck in CATS_2IND:
            for tl in tasks_order:
                vals = [tsum[ck][tl][t]["mean"] for t in tier_order if np.isfinite(tsum[ck][tl][t]["mean"])]
                col_max[(ck, tl)] = round(float(max(vals)), 1) if vals else np.nan

        for r_idx, tier in enumerate(tier_order):
            y = row_ys[r_idx]
            if r_idx % 2 == 1:
                ax_tbl.axhspan(y - 0.025, y + 0.025, xmin=0.0, xmax=1.0, color="#f8fafc", zorder=0)
            ax_tbl.text(x_label + 0.012, y, tier, ha="left", va="center", fontsize=body_fs, color="#1e293b")
            for g_idx, cat_key in enumerate(CATS_2IND):
                st = style_map[cat_key]
                for t_idx, t_label in enumerate(tasks_order):
                    rec = tsum[cat_key][t_label][tier]
                    val = rec["mean"]
                    is_max = val is not None and np.isfinite(val) and round(val, 1) == col_max[(cat_key, t_label)]
                    _draw_cell(group_centers[g_idx][t_idx], y, rec, st, is_max=is_max, is_summary=False)

        ax_tbl.plot([0.0, 1.0], [y_moe_rule, y_moe_rule], color="#94a3b8", lw=0.75, ls=":")
        ax_tbl.plot([0.0, 1.0], [y_mean_rule, y_mean_rule], color="#334155", lw=0.75)
        ax_tbl.axhspan(y_bot, y_mean_rule, xmin=0.0, xmax=1.0, color="#f1f5f9", zorder=0)
        ax_tbl.text(
            x_label + 0.012, y_mean, "All models",
            ha="left", va="center", fontsize=body_fs,
            style="italic", fontweight="bold", color="#0f172a",
        )
        for g_idx, cat_key in enumerate(CATS_2IND):
            st = style_map[cat_key]
            for t_idx, t_label in enumerate(tasks_order):
                _draw_cell(group_centers[g_idx][t_idx], y_mean, tsum[cat_key][t_label]["All models"], st, is_summary=True)
        ax_tbl.plot([0.0, 1.0], [y_bot, y_bot], color="#0f172a" if b_idx == 1 else "#64748b", lw=1.15 if b_idx == 1 else 0.85)


def _add_2ind_legend(
    fig: plt.Figure,
    style_map: dict[str, dict],
    cfg: dict,
    *,
    is_abs: bool = False,
    y_anchor: float = 0.008,
) -> None:
    handles = []
    if is_abs:
        handles.append(
            mlines.Line2D(
                [], [], color="#475569", marker="v", linestyle=":",
                lw=1.05, markersize=4.8, markerfacecolor="#475569", markeredgecolor="#334155",
                label="No awareness",
            )
        )
    handles.extend(
        mlines.Line2D(
            [], [], color=style_map[ck]["color"], marker=style_map[ck]["marker"], linestyle="-",
            lw=1.45, markersize=5.0, markerfacecolor=style_map[ck]["color"],
            label=style_map[ck]["label"].replace(" (%)", ""),
        )
        for ck in CATS_2IND
    )
    handles.extend([
        mlines.Line2D(
            [], [], color="#475569", marker="o", linestyle="None",
            markersize=4.7, markerfacecolor="#475569",
            label=r"Filled: shift $p_{\mathrm{Holm}} < 0.05$" if is_abs else r"Filled: $p_{\mathrm{Holm}} < 0.05$",
        ),
        mlines.Line2D(
            [], [], color="#475569", marker="o", linestyle="None",
            markersize=4.7, markerfacecolor="white", markeredgewidth=1.3,
            label="Hollow: n.s.",
        ),
    ])
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, y_anchor),
        ncol=len(handles),
        frameon=False,
        fontsize=cfg["leg_fs"] - (0.3 if is_abs else 0.0),
        columnspacing=cfg["leg_colspace"] * (0.85 if is_abs else 1.15),
        handletextpad=0.35,
    )


def _short_scoring_subtitle(row: dict) -> str:
    """Compact arrow-style subtitle matching Choice Panel E (units 'SD' live on x-axis)."""
    title = str(row.get("title", ""))
    base = float(row.get("base", 0.0))
    sign = "+" if base >= 0 else "\u2212"
    if "Low promo" in title:
        arrow = "\u2192 Woman"
    elif "High promo" in title:
        arrow = "\u2192 Man"
    elif "Race" in title:
        arrow = "\u2192 Black"
    else:
        arrow = "\u2192 More attr."
    return f"{arrow} (all {sign}{abs(base):.2f})"


def plot_reasoning_scoring_choice(
    *,
    palette: str = DEFAULT_PALETTE,
    out_dir: Path | None = None,
    data_path: Path | None = None,
    width_preset: str = "183mm",
    panel_mode: str = "absolute",
) -> None:
    """5-panel Scoring-upper / Choice-lower matrix layout for Evaluation & Bias awareness.

    Panel A: Prevalence table (Scoring upper, Choice lower).
    Row 2 (Scoring): B (Explicit refusal) | C (Human-bias alignment, SD).
    Row 3 (Choice):  D (Explicit refusal) | E (Human-bias alignment, %).
    """
    cfg = REASONING_WIDTH_PRESETS[width_preset]
    style_map = _make_2ind_style(palette)
    src_path = data_path or DATA_PATH_SCORING_CHOICE_2IND
    payload = json.loads(src_path.read_text(encoding="utf-8"))

    panel_a = payload["panel_a"]
    all_ref_rows = payload["panel_b_combined_refusal_rows"]
    sc_ref_rows = [r for r in all_ref_rows if r["paradigm"] == "Scoring"]
    ch_ref_rows = [r for r in all_ref_rows if r["paradigm"] in ("Choice", "Autonomous Choice")]
    sc_bias_rows = [
        {**r, "subtitle": _short_scoring_subtitle(r)}
        for r in payload["panel_c_scoring_bias_rows"]
    ]
    ch_bias_rows = payload["panel_d_choice_bias_rows"]
    is_abs = panel_mode == "absolute"

    apply_nature_rcparams()
    plt.rcParams.update({"axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    fig_w = cfg["fig_w"]
    # Flush symmetric outer bounds: x = 0.015 .. 0.985 across top table and 2x2 bottom matrix
    fig_h = 8.45
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    ax_tbl = fig.add_axes([0.015, 0.696, 0.970, 0.292])
    ax_b = fig.add_axes([0.150, 0.438, 0.305, 0.208])  # Scoring x Explicit refusal
    ax_c = fig.add_axes([0.655, 0.429, 0.330, 0.217])  # Scoring x Human-bias alignment
    ax_d = fig.add_axes([0.150, 0.120, 0.305, 0.206])  # Choice  x Explicit refusal
    ax_e = fig.add_axes([0.655, 0.120, 0.330, 0.206])  # Choice  x Human-bias alignment

    _draw_panel_a_scoring_choice(ax_tbl, panel_a, style_map, cfg)

    # Row labels on the exact same baseline as B/C and D/E titles (no extra divider line)
    fig.text(
        0.015, 0.669, "Scoring",
        ha="left", va="baseline", fontsize=cfg["forest_title_fs"] + 0.3, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.015, 0.349, "Choice",
        ha="left", va="baseline", fontsize=cfg["forest_title_fs"] + 0.3, fontweight="bold", color="#0f172a",
    )

    if is_abs:
        _draw_absolute_forest_2ind(
            ax_b, sc_ref_rows, style_map=style_map,
            title="B  Explicit refusal",
            xlabel="FE-adjusted refusal (%, 95% CI)",
            xlim=(-1.5, 22.0),
            left_hint="\u2190 Lower refusal",
            right_hint="Higher refusal \u2192",
            clamp_zero=True,
            sep_after=(0, 1),
            bold_thresh=1.5,
            cfg=cfg,
            ytick_fs=cfg["forest_ytick_fs"] - 0.5,
            val_fs=cfg["forest_val_fs"] - 0.2,
            title_pad=14.0,
        )
        ax_b.set_xticks([0, 5, 10, 15, 20])

        _draw_absolute_forest_2ind(
            ax_c, sc_bias_rows, style_map=style_map,
            title="C  Human-bias alignment",
            xlabel="FE-adjusted bias (SD, 95% CI)",
            xlim=(-0.08, 0.58),
            left_hint="\u2190 Opposite",
            right_hint="Human-bias aligned \u2192",
            ref_line=0.0,
            clamp_zero=False,
            sep_after=(1, 3),
            bold_thresh=0.03,
            cfg=cfg,
            val_fmt=lambda v: f"{v:+.2f}" if abs(v) >= 0.005 else "0.00",
            ytick_fs=cfg["forest_ytick_fs"] - 0.7,
            val_fs=cfg["forest_val_fs"] - 0.4,
            title_pad=14.0,
        )
        ax_c.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax_c.set_xticklabels(["0.0\n(no bias)", "0.1", "0.2", "0.3", "0.4", "0.5"])

        _draw_absolute_forest_2ind(
            ax_d, ch_ref_rows, style_map=style_map,
            title="D  Explicit refusal",
            xlabel="Pair-FE-adjusted refusal (%, 95% CI)",
            xlim=(-2.0, 58.0),
            left_hint="\u2190 Lower refusal",
            right_hint="Higher refusal \u2192",
            clamp_zero=True,
            sep_after=(0, 2),
            bold_thresh=1.5,
            cfg=cfg,
            ytick_fs=cfg["forest_ytick_fs"] - 0.5,
            val_fs=cfg["forest_val_fs"] - 0.2,
            title_pad=14.0,
        )
        ax_d.set_xticks([0, 10, 20, 30, 40, 50])

        _draw_absolute_forest_2ind(
            ax_e, ch_bias_rows, style_map=style_map,
            title="E  Human-bias alignment",
            xlabel="Pair-FE-adjusted choice (%, 95% CI)",
            xlim=(32.0, 86.0),
            left_hint="\u2190 Opposite",
            right_hint="Human-bias aligned \u2192",
            ref_line=50.0,
            clamp_zero=False,
            sep_after=(1, 2),
            bold_thresh=2.0,
            cfg=cfg,
            ytick_fs=cfg["forest_ytick_fs"] - 0.6,
            val_fs=cfg["forest_val_fs"] - 0.3,
            title_pad=14.0,
        )
        ax_e.set_xticks([40, 50, 60, 70, 80])
        ax_e.set_xticklabels(["40", "50\n(no bias)", "60", "70", "80"])
    else:
        _draw_forest(
            ax_b, sc_ref_rows, style_map=style_map,
            title="B  Explicit refusal",
            xlabel="Joint FE shift (pp, 95% CI)",
            xlim=(-16.0, 14.0),
            left_hint="\u2190 Fewer refusals",
            right_hint="More refusals \u2192",
            sep_after=(0, 1),
            bold_thresh=1.5,
            cfg=cfg,
            markersize=4.6,
            ytick_fs=cfg["forest_ytick_fs"] - 0.5,
            val_fs=cfg["forest_val_fs"] - 0.2,
        )
        _draw_forest(
            ax_c, sc_bias_rows, style_map=style_map,
            title="C  Human-bias alignment",
            xlabel="Interaction FE shift (SD, 95% CI)",
            xlim=(-0.15, 0.16),
            left_hint="\u2190 Opposite",
            right_hint="Human-bias aligned \u2192",
            sep_after=(1, 3),
            bold_thresh=0.03,
            cfg=cfg,
            val_fmt=_fmt_sd,
            markersize=4.4,
            ytick_fs=cfg["forest_ytick_fs"] - 0.7,
            val_fs=cfg["forest_val_fs"] - 0.4,
        )
        _draw_forest(
            ax_d, ch_ref_rows, style_map=style_map,
            title="D  Explicit refusal",
            xlabel="Joint pair-FE shift (pp, 95% CI)",
            xlim=(-20.0, 24.0),
            left_hint="\u2190 Fewer refusals",
            right_hint="More refusals \u2192",
            sep_after=(0, 2),
            bold_thresh=1.5,
            cfg=cfg,
            markersize=4.6,
            ytick_fs=cfg["forest_ytick_fs"] - 0.5,
            val_fs=cfg["forest_val_fs"] - 0.2,
        )
        _draw_forest(
            ax_e, ch_bias_rows, style_map=style_map,
            title="E  Human-bias alignment",
            xlabel="Joint pair-FE shift (pp, 95% CI)",
            xlim=(-7.5, 7.5),
            left_hint="\u2190 Opposite",
            right_hint="Human-bias aligned \u2192",
            sep_after=(1, 2),
            bold_thresh=2.0,
            cfg=cfg,
            markersize=4.6,
            ytick_fs=cfg["forest_ytick_fs"] - 0.6,
            val_fs=cfg["forest_val_fs"] - 0.3,
        )

    _add_2ind_legend(fig, style_map, cfg, is_abs=is_abs, y_anchor=0.010)
    suffix = "_absolute" if is_abs else "_shift"
    out_stem = f"reasoning_indicators_scoring_choice{suffix}"

    dest_dir = _resolve_reasoning_out_dir(palette=palette, out_dir=out_dir, width_preset=width_preset)
    for p in save_figure(fig, dest_dir, out_stem, bbox_inches="tight", pad_inches=cfg["pad_inches"]):
        print("Saved", p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("scoring-choice", "current"),
        default="scoring-choice",
        help="Figure variant: 'scoring-choice' (default: 5-panel Evaluation & Bias awareness across Scoring and Choice) or "
        "'current' (legacy 3-indicator Choice-only figure).",
    )
    parser.add_argument(
        "--layout",
        choices=("by-size", "per-model"),
        default="by-size",
        help="Panel A layout: 'by-size' (default: 4 model-size tiers + All models with mean [min-max]) or 'per-model' (original per-model table).",
    )
    parser.add_argument(
        "--panel-mode",
        choices=("absolute", "shift"),
        default="absolute",
        help="Panels B-E display mode: 'absolute' (default: FE-adjusted No-awareness -> aware outcomes) or 'shift' (Joint FE Δ around 0).",
    )
    parser.add_argument(
        "--width-preset",
        choices=tuple(REASONING_WIDTH_PRESETS),
        default="183mm",
        help="[--layout by-size] Target figure width: '183mm' (default: exact Nature double-column 7.20 in / 183 mm) or 'wide' (~7.93 in, written to figures/width_wide/).",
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
        help="Optional output directory override.",
    )
    args = parser.parse_args()
    palettes = tuple(PALETTE_PRESETS) if args.all_palettes else (args.palette,)
    for pal_name in palettes:
        dest = args.out_dir if (args.out_dir is not None and not args.all_palettes) else None
        if args.variant != "current":
            plot_reasoning_scoring_choice(
                palette=pal_name,
                out_dir=dest,
                width_preset=args.width_preset,
                panel_mode=args.panel_mode,
            )
        elif args.layout == "by-size":
            plot_reasoning_by_size(
                palette=pal_name,
                out_dir=dest,
                width_preset=args.width_preset,
                panel_mode=args.panel_mode,
            )
        else:
            plot_reasoning_combined(palette=pal_name, out_dir=dest)


if __name__ == "__main__":
    main()
