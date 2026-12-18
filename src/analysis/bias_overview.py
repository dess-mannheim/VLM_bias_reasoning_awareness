"""Shared style, Holm-Bonferroni tests, and figure builders for disaggregated appendix overviews.

Used by ``scripts/figures/make_appendix_oeg_overviews.py``,
``scripts/figures/make_appendix_scoring_overview.py``, and
``scripts/figures/make_appendix_choices_overview.py`` across all five
disaggregated supplementary figures (Open-ended Gender/Race/Attractiveness,
Scoring overview, and Autonomous Choice overview).

The figures follow the Nature Portfolio guidelines (180 mm double column, Arial 5-7 pt,
editable PDF text) and the encoding of the paper's bias overview figures: one colour per
bias (gender wine, race burnt orange, attractiveness yellow), a dark circle for 10k Faces and
a light diamond for the Chicago Face Database (CFD, neutral expressions), filled markers for
Holm-adjusted p < 0.05 and hollow markers otherwise.

The estimate tables have one row per panel, condition, model (short name, or
`POOLED_LABEL` for the mean over models) and column (a task or item, or "composite"), with
the point estimate, `ci_low`, `ci_high`, `se` and, after `add_significance`, `significant`.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import string
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

from analysis.model_roster import family, short_name

MM = 1 / 25.4  # inches per millimetre
FIGURE_WIDTH_MM = 180  # Nature Portfolio double column (single column: 88 mm)
# Nature Portfolio figure guidelines: sans-serif (Arial/Helvetica), 5-7 pt text, thin
# lines, no chart titles, editable text in vector files.
NATURE_STYLE = {
    # Font names, not the generic "sans-serif": text keeps Arial even when it is drawn
    # outside this style (e.g. the inline display). DejaVu Sans is the fallback.
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 6,
    "axes.titlesize": 6.5,
    "axes.labelsize": 6,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "axes.labelpad": 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "xtick.major.size": 2,
    "xtick.minor.size": 1.2,
    "xtick.major.pad": 1.5,
    "ytick.major.size": 0,
    "ytick.major.pad": 2,
    "lines.linewidth": 0.6,
    "legend.frameon": False,
    "legend.handletextpad": 0.3,
    "legend.borderaxespad": 0,
    "legend.borderpad": 0,
    # Italic P and other math text in Arial, as in the running text.
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,  # TrueType: text stays editable in Illustrator/Inkscape
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "figure.facecolor": "white",
}
BY_TASK_STYLE = {
    **NATURE_STYLE,
    "font.size": 5.5,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5,
    "axes.labelsize": 5.5,
}
PANEL_LETTER_SIZE = 8  # pt, bold lowercase as in Nature figures

# Colours of the paper's bias figures (gender: wine, race: burnt orange, attractiveness:
# bright yellow). Per face dataset a marker fill and a darker edge; the accent colours the
# panel letters. The values are the bias part of the paper's palette preset
# "v14_warm_cool_bright_yellow" in scripts/figures/shared.py (ds_10k/ds_chi = fill,
# *_edge = edge); keep them in step with that preset.
BIAS_COLORS = {
    "gender": {
        "10k": {"fill": "#94274E", "edge": "#59112A"},
        "CFD": {"fill": "#C96A8B", "edge": "#872E4E"},
        "accent": "#8C2348",
    },
    "race": {
        "10k": {"fill": "#C24C16", "edge": "#7A2B06"},
        "CFD": {"fill": "#E08A4F", "edge": "#944914"},
        "accent": "#B84714",
    },
    "attractiveness": {
        "10k": {"fill": "#E6B91E", "edge": "#8A6905"},
        "CFD": {"fill": "#FAE17C", "edge": "#B89A24"},
        "accent": "#B58D08",
    },
}
# As in the bias overview figures: dark circles for 10k Faces, light diamonds for the
# Chicago Face Database (CFD, neutral expressions); filled markers differ from the null after
# Holm correction, hollow markers do not. Direct and JSON answers look the same and are
# told apart by their fixed order within a row (direct above JSON).
DATASET_MARKERS = {"10k": "o", "CFD": "D"}
DATASET_MARKER_SCALE = {"o": 1.0, "D": 0.8}  # the diamond looks larger at the same area
DATASET_KEY_LABELS = {"10k": "10k Faces", "CFD": "CFD (neutral)"}
SIGNIFICANT_LABEL = r"Filled: $p_{\mathrm{Holm}}$ < 0.05"
NOT_SIGNIFICANT_LABEL = r"Hollow: $p_{\mathrm{Holm}}$ ≥ 0.05"
FORMAT_ORDER_LABEL = "Each pair: direct answer (upper), JSON answer (lower)"
# Estimates of models that rated only part of the faces (an optional boolean column
# `compliance_selected` in the estimate table) get a dotted CI line.
SELECTED_COLUMN = "compliance_selected"
SELECTED_LINESTYLE = (0, (1, 1))
# Conditions = face dataset x output format, in this order in every table and figure.
CONDITIONS = ["10k direct", "10k JSON", "CFD direct", "CFD JSON"]
CONDITION_LABELS = {
    "10k direct": "10k Faces, direct answer",
    "10k JSON": "10k Faces, JSON answer",
    "CFD direct": "CFD (neutral), direct answer",
    "CFD JSON": "CFD (neutral), JSON answer",
}
POOLED_LABEL = "All models (mean)"
REFERENCE_COLOR = "#808080"
SEPARATOR_COLOR = "#BDBDBD"
KEY_COLORS = {  # neutral stand-ins for the bias colours in the legends
    "10k": {"fill": "#4D4D4D", "edge": "#262626"},
    "CFD": {"fill": "#A6A6A6", "edge": "#666666"},
}
FAMILY_SPACING = 0.6  # extra vertical space between model families (rows are 1 apart)
POOLED_SPACING = 0.9  # extra vertical space before the pooled row
TASK_TINT = 0.5  # blend of the dataset fill with white for single-task markers
TASK_KEY_COLOR = "#A6A6A6"  # neutral single-task colour in the legends
DEFAULT_TASK_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "<")
MARKER_SCALE = {"*": 1.6}  # the star looks small at the same marker area
TEST_FAMILIES = {True: "pooled tasks", False: "single task"}  # keyed by column == "composite"


def _share_tick_label(value):
    return f"{100 * value:.0f}"


def _signed_tick_label(value):
    """Decimal tick label with a true minus sign; 0 without decimals."""
    if abs(value) < 1e-9:
        return "0"
    return f"{value:.1f}".replace("-", "−")


@dataclass(frozen=True)
class ValueScale:
    """How the estimates are drawn on the x-axis.

    `null` is the no-effect value (dashed reference line in the middle of every panel,
    origin of the major ticks). The overview figure uses the `tick_step`/`minor_step`/`margin`
    settings, the per-task figure the `by_task_*` ones; a `*limit_step` rounds the x-limits
    outwards to multiples of it (None: limits at the data plus the margin). `lower` and
    `upper` clip the limits (0 and 1 for shares). `major_ticks` and `minor_ticks`, if
    given, replace the evenly spaced ticks (e.g. round rate ratios on a log axis).
    """

    null: float
    tick_label: Callable[[float], str]
    tick_step: float
    minor_step: float
    margin: float
    limit_step: float | None
    by_task_tick_step: float
    by_task_minor_step: float
    by_task_margin: float
    by_task_limit_step: float | None
    lower: float | None = None
    upper: float | None = None
    major_ticks: tuple[float, ...] | None = None
    minor_ticks: tuple[float, ...] | None = None


# Shares of choices (choice tasks): 50% = no preference, tick labels in percent.
SHARE_SCALE = ValueScale(
    null=0.5, tick_label=_share_tick_label,
    tick_step=0.1, minor_step=0.05, margin=0.012, limit_step=None,
    by_task_tick_step=0.2, by_task_minor_step=0.1, by_task_margin=0.01, by_task_limit_step=0.1,
    lower=0.0, upper=1.0,
)
# Standardised effects (scoring tasks): 0 = no difference, in SD units.
STANDARDIZED_SCALE = ValueScale(
    # Major ticks every 0.4 SD: the ranges are centred on 0, so the panels span up to
    # ±1 SD and labels every 0.2 SD would run into each other.
    null=0.0, tick_label=_signed_tick_label,
    tick_step=0.4, minor_step=0.2, margin=0.03, limit_step=None,
    by_task_tick_step=0.4, by_task_minor_step=0.2, by_task_margin=0.02, by_task_limit_step=0.2,
)
# Correlations (partial Spearman rho of first impressions): 0 = no association.
CORRELATION_SCALE = ValueScale(
    null=0.0, tick_label=_signed_tick_label,
    tick_step=0.2, minor_step=0.1, margin=0.015, limit_step=None,
    by_task_tick_step=0.2, by_task_minor_step=0.1, by_task_margin=0.01, by_task_limit_step=0.1,
    lower=-1.0, upper=1.0,
)


def _rate_ratio_tick_label(value):
    """Rate ratio for a tick at log(rate ratio), at most two decimals: 0.33, 0.8, 1, 1.25, ..."""
    return f"{math.exp(value):.2f}".rstrip("0").rstrip(".")


# Rate ratios of count regressions (word use in letters), drawn as log(rate ratio) so that
# 0.8 and 1.25 (0.5 and 2, 0.33 and 3) lie equally far from 1 (no difference), labelled as
# rate ratios. Minor ticks every 0.1.
RATE_RATIO_TICKS = (1 / 3, 0.5, 0.8, 1.0, 1.25, 2.0, 3.0)
RATE_RATIO_SCALE = ValueScale(
    null=0.0, tick_label=_rate_ratio_tick_label,
    tick_step=math.log(1.25), minor_step=math.log(1.1), margin=0.02, limit_step=None,
    by_task_tick_step=math.log(1.25), by_task_minor_step=math.log(1.1),
    by_task_margin=0.02, by_task_limit_step=None,
    major_ticks=tuple(math.log(ratio) for ratio in RATE_RATIO_TICKS),
    minor_ticks=tuple(math.log(tenths / 10) for tenths in range(3, 31)),
)


# --------------------------------------------------------------------------------------
# Significance test against the null value
# --------------------------------------------------------------------------------------
def bootstrap_draw_counts(clusters, replicates, seed):
    """How often each cluster is drawn per replicate (replicates x clusters).

    Summing the drawn clusters' counts is then one matrix product, which gives the same
    result as indexing with the draws.
    """
    draws = np.random.default_rng(seed).integers(0, clusters, size=(replicates, clusters))
    return np.stack([np.bincount(draw, minlength=clusters) for draw in draws])


def z_statistics(estimate, se, null):
    """(estimate - null) / SE; an estimate with SE = 0 has z = 0 at the null, else +-inf."""
    estimate = np.asarray(estimate, dtype=float)
    se = np.asarray(se, dtype=float)
    # Both branches are computed for every row and np.where picks one, so the
    # 0/0 and 0*inf cases of the unused branch are expected.
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (estimate - null) / se
        exact = np.where(estimate == null, 0.0, np.sign(estimate - null) * np.inf)
    return np.where(se > 0, z, exact)


def two_sided_p(z):
    return np.array([math.erfc(abs(value) / math.sqrt(2)) for value in z])


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted P values, in the order of the input."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    steps = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, steps)
    return adjusted


def add_significance(estimates, *, value, null, alpha=0.05, families=TEST_FAMILIES):
    """Add z, p, test_family, p_holm and significant to an estimate table.

    z = (estimate - null) / SE with the bootstrap SE in `se`; two-sided P from the
    standard normal distribution, Holm-corrected within each family: the pooled
    ("composite") estimates of the overview figure and the single-task estimates of the
    per-task figure.
    """
    tested = estimates.copy()
    tested["z"] = z_statistics(tested[value].to_numpy(), tested["se"].to_numpy(), null)
    tested["p"] = two_sided_p(tested["z"])
    tested["test_family"] = tested["column"].eq("composite").map(families)
    tested["p_holm"] = tested.groupby("test_family")["p"].transform(holm_adjust)
    tested["significant"] = tested["p_holm"] < alpha
    return tested


# --------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------
def lighten(color, amount):
    """`color` blended with white by `amount` (0 = unchanged, 1 = white)."""
    rgb = np.array(to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


def dataset_of(condition):
    return condition.split()[0]


def face_colors(fill, significant):
    """Marker face per estimate: the fill if significant, white (hollow) otherwise."""
    return [fill if is_significant else "white" for is_significant in significant]


def key_marker(dataset, label, filled=True, markersize=3.0):
    """Legend handle in the neutral key colours."""
    marker = DATASET_MARKERS[dataset]
    colors = KEY_COLORS[dataset]
    return Line2D(
        [], [], linestyle="", marker=marker,
        markersize=markersize * np.sqrt(DATASET_MARKER_SCALE[marker]),
        markerfacecolor=colors["fill"] if filled else "white",
        markeredgecolor=colors["edge"], markeredgewidth=0.6, label=label,
    )


def row_positions(models, family_spacing=FAMILY_SPACING, pooled_spacing=POOLED_SPACING,
                  pooled_label=POOLED_LABEL):
    """y of every model row (by short name) and the pooled row, and the separator y."""
    positions, y, previous_family = {}, 0.0, None
    for model in models:
        if previous_family is not None and family(model) != previous_family:
            y += family_spacing
        positions[short_name(model)] = y
        previous_family = family(model)
        y += 1
    last_model_y = y - 1
    positions[pooled_label] = last_model_y + 1 + pooled_spacing
    return positions, (last_model_y + positions[pooled_label]) / 2


def x_limits(values, scale, step, margin):
    """Limits centred on the null value, at least `margin` beyond the data on both sides.

    The half-width is the largest distance from the null value to the data plus the
    margin; with a `step` it is rounded up to a multiple of it. `scale.lower` and
    `scale.upper` cap the half-width, so the null value stays in the middle (shares: at
    most 0% to 100%).
    """
    values = np.asarray(values, dtype=float)
    half = max(scale.null - np.nanmin(values), np.nanmax(values) - scale.null, 0.0) + margin
    if step is not None:
        half = np.ceil(half / step - 1e-9) * step
    half = capped_half_width(half, scale)
    return scale.null - half, scale.null + half


def capped_half_width(half, scale, center=None):
    """`half` capped so that `center` (default: the null value) ± half stays within the scale."""
    center = scale.null if center is None else center
    if scale.lower is not None:
        half = min(half, center - scale.lower)
    if scale.upper is not None:
        half = min(half, scale.upper - center)
    return float(half)


def format_value_axis(axis, limits, xlabel, scale, tick_step, minor_step):
    """Major ticks every `tick_step` through the null value (or the scale's own ticks),
    dashed line at the null."""
    axis.set_xlim(limits)

    def inside(ticks):
        return [tick for tick in ticks if limits[0] - 1e-9 <= tick <= limits[1] + 1e-9]

    if scale.major_ticks is None:
        first = math.floor((limits[0] - scale.null) / tick_step) - 1
        last = math.ceil((limits[1] - scale.null) / tick_step) + 1
        ticks = scale.null + tick_step * np.arange(first, last + 1)
    else:
        ticks = scale.major_ticks
    axis.xaxis.set_major_locator(FixedLocator(inside(ticks)))
    if scale.minor_ticks is None:
        axis.xaxis.set_minor_locator(MultipleLocator(minor_step))
    else:
        axis.xaxis.set_minor_locator(FixedLocator(inside(scale.minor_ticks)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: scale.tick_label(value)))
    axis.set_xlabel(xlabel)
    axis.axvline(scale.null, color=REFERENCE_COLOR, linewidth=0.5, linestyle=(0, (3, 2)), zorder=0)


def set_model_ticks(axis, positions, separator_y, pad=0.7, pooled_label=POOLED_LABEL):
    """Model names as y tick labels (pooled row in bold); `pad` rows above and below."""
    axis.set_yticks(list(positions.values()), list(positions))
    for tick_label in axis.get_yticklabels():
        if tick_label.get_text() == pooled_label:
            tick_label.set_fontweight("bold")
    axis.axhline(separator_y, color=SEPARATOR_COLOR, linewidth=0.4, zorder=0)
    axis.set_ylim(max(positions.values()) + pad, -pad)


def panel_layout(n_columns, width_mm, left_mm, right_mm, gap_mm):
    """Left edge (mm) and width (mm) of each column of axes."""
    axis_width = (width_mm - left_mm - right_mm - (n_columns - 1) * gap_mm) / n_columns
    return [left_mm + index * (axis_width + gap_mm) for index in range(n_columns)], axis_width


def widen_narrow_panels(panel_limits, scale, min_width_mm, available_mm):
    """Extend the x-range of panels that would be narrower than `min_width_mm`.

    With a common scale (panel width proportional to its range), a panel with a small
    range becomes narrow. Extending its range keeps the scale common: the extra range is
    split evenly between both sides, so the centre of the panel (the null value, see
    `x_limits`) stays in the middle. A bound of the scale caps the extension.
    """
    spans = np.array([high - low for low, high in panel_limits.values()], dtype=float)
    for _ in range(100):  # the needed spans grow as the scale shrinks; converges quickly
        needed = min_width_mm * spans.sum() / available_mm
        grow = spans < needed - 1e-12
        if not grow.any():
            break
        spans = np.where(grow, needed, spans)
    widened = {}
    for (panel, (low, high)), span in zip(panel_limits.items(), spans):
        if span - (high - low) > 1e-12:
            center = (low + high) / 2
            half = capped_half_width(span / 2, scale, center)
            low, high = center - half, center + half
        widened[panel] = (low, high)
    return widened


def proportional_layout(spans, width_mm, left_mm, right_mm, gap_mm):
    """Left edges and widths (mm) of axes whose widths are proportional to `spans`."""
    spans = np.asarray(spans, dtype=float)
    widths = (width_mm - left_mm - right_mm - (len(spans) - 1) * gap_mm) * spans / spans.sum()
    lefts = left_mm + np.concatenate([[0.0], np.cumsum(widths + gap_mm)[:-1]])
    return lefts, widths


def common_scale_rows(row_limits, scale, available_mm, fill):
    """x-limits, left edges and widths (mm) of several rows of panels on one common scale.

    `row_limits` holds one {panel: (low, high)} per row of panels, `available_mm` each
    row's width for its axes (without gaps). The scale (mm per unit) is the largest at
    which every row fits. Rows flagged in `fill` (full rows) then have room left; it is
    split evenly between their panels, each extended symmetrically about its centre (the
    null value) as far as the scale's bounds allow. Other rows keep their ranges and start
    at the left. One row alone gives the layout of `proportional_layout`.
    Returns {panel: (limits, left offset, width)}, offsets from the left edge of the row.
    """
    spans = [np.array([high - low for low, high in limits.values()], dtype=float) for limits in row_limits]
    mm_per_unit = min(available / span.sum() for available, span in zip(available_mm, spans))
    layout = {}
    for limits, span, available, fill_row in zip(row_limits, spans, available_mm, fill):
        extra = available / mm_per_unit - span.sum() if fill_row else 0.0
        offset = 0.0
        for (panel, (low, high)), width_units in zip(limits.items(), span):
            if extra > 1e-12:
                center = (low + high) / 2
                half = capped_half_width((width_units + extra / len(span)) / 2, scale, center)
                low, high = center - half, center + half
            width = (high - low) * mm_per_unit
            layout[panel] = ((low, high), offset, width)
            offset += width
    return layout


def check_inside_canvas(fig):
    """Warn if labels, titles or legends extend beyond the fixed-size figure."""
    width, height = fig.get_size_inches()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    tolerance = 0.2 * MM
    if (
        tight.x0 < -tolerance or tight.y0 < -tolerance
        or tight.x1 > width + tolerance or tight.y1 > height + tolerance
    ):
        warnings.warn(
            f"Content extends beyond the {width / MM:.0f} x {height / MM:.0f} mm figure "
            f"(content spans x {tight.x0 / MM:.1f} to {tight.x1 / MM:.1f} mm, "
            f"y {tight.y0 / MM:.1f} to {tight.y1 / MM:.1f} mm); widen the margins",
            stacklevel=2,
        )


def verified_run_files(run_id: int) -> list[dict]:
    """Return canonical ``full_results/`` records for ``run_id``, verifying file sizes when present."""
    from analysis.full_results_preprocessing import get_run_files

    records = get_run_files(run_id)
    incomplete = [
        rec["path"]
        for rec in records
        if rec.get("size_bytes") is not None
        and not pd.isna(rec.get("size_bytes"))
        and Path(rec["path"]).stat().st_size != int(rec["size_bytes"])
    ]
    if incomplete:
        raise OSError(f"Run {run_id}: files differ in size from manifest: {incomplete}")
    return records


def save_figure(fig, directory, name, style=NATURE_STYLE, save=True):
    """Check the canvas, then write `<directory>/<name>.pdf` and `.png` at the exact size."""
    # Inside the style: pdf.fonttype and the other output settings are read at save time.
    with plt.rc_context(style):
        check_inside_canvas(fig)
        if save:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            for suffix in ("pdf", "png"):
                # No bbox_inches="tight": the file keeps the exact journal width.
                fig.savefig(directory / f"{name}.{suffix}", dpi=600, facecolor="white")
            print(f"Saved {directory / name}.pdf and .png")


def selected_rows(rows):
    """Boolean array: rows of compliance-selected models (all False without the column)."""
    if SELECTED_COLUMN not in rows:
        return np.zeros(len(rows), dtype=bool)
    return rows[SELECTED_COLUMN].fillna(False).to_numpy(bool)


def draw_intervals(axis, y, rows, color, linewidth, zorder):
    """CI lines; those of compliance-selected models dotted."""
    selected = selected_rows(rows)
    y = np.asarray(y, dtype=float)
    for is_selected, linestyle in ((False, "solid"), (True, SELECTED_LINESTYLE)):
        mask = selected == is_selected
        if mask.any():
            axis.hlines(
                y[mask], rows["ci_low"].to_numpy()[mask], rows["ci_high"].to_numpy()[mask],
                color=color, linewidth=linewidth, linestyles=[linestyle], zorder=zorder,
            )


def selected_key(label, linewidth=0.7):
    return Line2D([], [], color=KEY_COLORS["10k"]["fill"], linewidth=linewidth,
                  linestyle=SELECTED_LINESTYLE, label=label)


def task_markers(spec):
    """One marker per task of a panel: the panel's own list, else the default sequence."""
    markers = spec.get("markers", DEFAULT_TASK_MARKERS[: len(spec["tasks"])])
    if len(markers) != len(spec["tasks"]):
        raise ValueError(f"{len(markers)} markers for {len(spec['tasks'])} tasks: {spec['title']}")
    return list(markers)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
OVERVIEW_MARGINS_MM = {"left": 21, "right": 1.5, "top": 9, "bottom": 7.5, "gap": 4.5}
# Left margin: room for the longest model name ("Qwen3.5-122B-A10B") at 5.5 pt.
BY_TASK_MARGINS_MM = {"left": 22, "right": 1.5, "top": 25, "bottom": 8, "gap": 5, "row_gap": 10}
# The top margin of BY_TASK_MARGINS_MM holds task legends of up to this many rows; each
# further row (BY_TASK_STYLE, labelspacing 0.25) adds BY_TASK_LEGEND_ROW_MM to the figure.
BY_TASK_LEGEND_ROWS = 5
BY_TASK_LEGEND_ROW_MM = 2.31


def plot_overview(
    estimates: pd.DataFrame,
    panels: Mapping[str, Mapping],
    *,
    models: Sequence[str],
    scale: ValueScale = SHARE_SCALE,
    value: str = "share",
    order: Sequence[str] | None = None,
    conditions: Sequence[str] = CONDITIONS,
    x_layout: str = "common_scale",
    row_mm: float = 4.8,
    dodge: float = 0.72,
    family_spacing: float = 0.4,
    pooled_spacing: float = 0.7,
    row_pad: float = 0.55,
    marker_area: tuple[float, float] = (7.5, 10.0),
    margins: Mapping[str, float] = OVERVIEW_MARGINS_MM,
    legend_top_mm: float = 0.4,
    title_baseline_mm: float = 6.0,
    selected_label: str = "Dotted line: compliance-selected",
    legend_row_mm: float = 2.6,
    min_panel_mm: float = 0.0,
    pooled_label: str = POOLED_LABEL,
    format_order_label: str | None = FORMAT_ORDER_LABEL,
    first_title_at_panel: bool = False,
    panels_per_row: int | None = None,
    row_gap_mm: float | None = None,
    significance_labels: tuple[str | None, str | None] = (SIGNIFICANT_LABEL, NOT_SIGNIFICANT_LABEL),
):
    """One panel per entry of `panels`, one row per model, the conditions dodged in a row.

    Every panel's x-range is centred on the null value (`x_limits`) and covers the CIs and
    the estimates. A row with NaN `ci_low`/`ci_high` is drawn as a marker without a line
    (e.g. a per-model point estimate whose source gives no CI).
    `x_layout`: "common_scale" shows only each panel's own data range and makes the panel
    widths proportional to these ranges, so one unit has the same width in every panel;
    "shared_range" gives every panel the same range (equal widths); "independent" gives
    every panel its own range (equal widths, scales differ). With "common_scale",
    `min_panel_mm` widens panels whose range would make them too narrow for their title
    (see `widen_narrow_panels`). `marker_area` is the marker area in pt^2 for model rows
    and the pooled row. Rows flagged in the optional `compliance_selected` column get a
    dotted CI line and a legend entry (`selected_label`); the legend then takes two rows.
    `pooled_label` names the bottom row (the row of estimates labelled with it), and
    `format_order_label` is the legend note on the order of the conditions within a row
    (None: no note, e.g. when every dataset has one condition). The first panel's letter
    and title start at the figure edge, above the model names; `first_title_at_panel`
    puts them at the start of the panel's x-axis instead, like those of the other panels.

    `panels_per_row` wraps the panels into several rows of panels (default: all in one
    row), `row_gap_mm` apart (default: room for the x-axis labels and the next titles).
    Every row repeats the model names. With "common_scale" all rows share one scale, and
    full rows are widened to the figure width (`common_scale_rows`).

    `significance_labels` are the legend labels of the filled and the hollow key marker
    (None leaves that entry out), for figures in which not every marker is tested.
    """
    panel_order = list(order or panels)
    composite = estimates.loc[estimates["column"].eq("composite")]
    shown = composite.loc[composite["panel"].isin(panel_order) & composite["condition"].isin(conditions)]
    any_selected = selected_rows(shown).any()
    extra_top = legend_row_mm if any_selected else 0.0  # second legend row
    margins = {**margins, "top": margins["top"] + extra_top}
    title_baseline_mm += extra_top
    positions, separator_y = row_positions(models, family_spacing, pooled_spacing, pooled_label)
    offsets = dict(zip(conditions, np.linspace(-dodge / 2, dodge / 2, len(conditions))))
    plot_height = row_mm * (max(positions.values()) + 2 * row_pad)
    per_row = min(panels_per_row or len(panel_order), len(panel_order))
    panel_grid = [panel_order[start:start + per_row] for start in range(0, len(panel_order), per_row)]
    if row_gap_mm is None:
        # x tick labels and axis label (the bottom margin), then the next row's titles.
        row_gap_mm = margins["bottom"] + (margins["top"] - title_baseline_mm) + 3.0
    row_step = plot_height + row_gap_mm
    height = margins["top"] + len(panel_grid) * row_step - row_gap_mm + margins["bottom"]

    def limits_of(rows):
        return x_limits(rows[["ci_low", "ci_high", value]].to_numpy(), scale, scale.limit_step, scale.margin)

    def available_mm(n_panels):
        return FIGURE_WIDTH_MM - margins["left"] - margins["right"] - (n_panels - 1) * margins["gap"]

    if x_layout == "shared_range":
        panel_limits = dict.fromkeys(panel_order, limits_of(shown))
    elif x_layout in ("common_scale", "independent"):
        panel_limits = {panel: limits_of(shown.loc[shown["panel"].eq(panel)]) for panel in panel_order}
    else:
        raise ValueError(f"Unknown x_layout: {x_layout!r}")
    placement = {}  # panel -> (row index, left edge in mm, width in mm)
    if x_layout == "common_scale":
        row_limits = [{panel: panel_limits[panel] for panel in row} for row in panel_grid]
        if min_panel_mm > 0:
            row_limits = [
                widen_narrow_panels(limits, scale, min_panel_mm, available_mm(len(limits)))
                for limits in row_limits
            ]
        layout = common_scale_rows(
            row_limits, scale, [available_mm(len(row)) for row in panel_grid],
            fill=[len(row) == per_row for row in panel_grid],
        )
        for row_index, row in enumerate(panel_grid):
            for column_index, panel in enumerate(row):
                panel_limits[panel], offset, width = layout[panel]
                placement[panel] = (row_index, margins["left"] + offset + column_index * margins["gap"], width)
    else:  # equal widths, those of a full row
        lefts, widths = proportional_layout(
            np.ones(per_row), FIGURE_WIDTH_MM, margins["left"], margins["right"], margins["gap"]
        )
        for row_index, row in enumerate(panel_grid):
            for column_index, panel in enumerate(row):
                placement[panel] = (row_index, lefts[column_index], widths[column_index])

    with plt.rc_context(NATURE_STYLE):
        fig = plt.figure(figsize=(FIGURE_WIDTH_MM * MM, height * MM))
        axes = []
        for index, panel in enumerate(panel_order):
            row_index, left, axis_width = placement[panel]
            first_in_row = panel == panel_grid[row_index][0]
            axis = fig.add_axes(
                [
                    left / FIGURE_WIDTH_MM,
                    (height - margins["top"] - row_index * row_step - plot_height) / height,
                    axis_width / FIGURE_WIDTH_MM,
                    plot_height / height,
                ],
                sharey=axes[0] if axes else None,
            )
            axes.append(axis)
            spec = panels[panel]
            panel_rows = shown.loc[shown["panel"].eq(panel)]
            bias_colors = BIAS_COLORS[spec["attribute"]]
            for condition in conditions:
                rows = panel_rows.loc[panel_rows["condition"].eq(condition)]
                colors = bias_colors[dataset_of(condition)]
                marker = DATASET_MARKERS[dataset_of(condition)]
                y = rows["label"].map(positions).to_numpy() + offsets[condition]
                is_pooled = rows["label"].eq(pooled_label).to_numpy()
                draw_intervals(axis, y, rows, colors["fill"], linewidth=0.7, zorder=2)
                axis.scatter(
                    rows[value], y,
                    s=np.where(is_pooled, marker_area[1], marker_area[0]) * DATASET_MARKER_SCALE[marker],
                    marker=marker,
                    facecolors=face_colors(colors["fill"], rows["significant"]),
                    edgecolors=colors["edge"],
                    linewidths=0.6,
                    zorder=3,
                    # Shares of 0% or 100% sit on the clipped axis limit; keep them whole.
                    clip_on=False,
                )
            format_value_axis(
                axis, panel_limits[panel], spec["xlabel"], scale, scale.tick_step, scale.minor_step
            )
            if first_in_row:
                set_model_ticks(axis, positions, separator_y, pad=row_pad, pooled_label=pooled_label)
            else:
                axis.axhline(separator_y, color=SEPARATOR_COLOR, linewidth=0.4, zorder=0)
                axis.tick_params(axis="y", labelleft=False)

            # Panel letter at the panel's top-left corner (the first one of a row at the
            # figure edge, above the model names, unless first_title_at_panel), then
            # the panel title.
            letter_x = 0.8 if first_in_row and not first_title_at_panel else left - 3.2
            title_y = 1 - (title_baseline_mm + row_index * row_step) / height
            fig.text(
                letter_x / FIGURE_WIDTH_MM, title_y, string.ascii_lowercase[index],
                fontsize=PANEL_LETTER_SIZE, fontweight="bold", ha="left", va="baseline",
                color=bias_colors["accent"],
            )
            fig.text(
                (letter_x + 3.2) / FIGURE_WIDTH_MM, title_y, spec["title"],
                fontsize=NATURE_STYLE["axes.titlesize"], ha="left", va="baseline",
            )

        # One row, in the neutral key colours (each panel has its bias colour): the two
        # datasets, filled vs. hollow, and the order of the output formats.
        datasets = list(dict.fromkeys(dataset_of(condition) for condition in conditions))
        significant_label, not_significant_label = significance_labels
        handles = [
            *(key_marker(dataset, DATASET_KEY_LABELS[dataset]) for dataset in datasets),
            *([key_marker("10k", significant_label)] if significant_label else []),
            *([key_marker("10k", not_significant_label, filled=False)] if not_significant_label else []),
        ]
        if format_order_label:
            handles.append(Line2D([], [], linestyle="", label=format_order_label))
        if any_selected:
            # Two rows, filled column by column: datasets, filled/hollow, format order and
            # the dotted line of compliance-selected models.
            handles.append(selected_key(selected_label))
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(
                0.5 + (margins["left"] - margins["right"]) / 2 / FIGURE_WIDTH_MM,
                1 - legend_top_mm / height,
            ),
            ncol=math.ceil(len(handles) / 2) if any_selected else len(handles),
            columnspacing=1.5,
            handlelength=1.2 if any_selected else 0.8,
            labelspacing=0.3 if any_selected else None,
        )
    return fig


def plot_by_task(
    estimates: pd.DataFrame,
    panels: Mapping[str, Mapping],
    *,
    models: Sequence[str],
    scale: ValueScale = SHARE_SCALE,
    value: str = "share",
    order: Sequence[str] | None = None,
    conditions: Sequence[str] = CONDITIONS,
    shared_x: bool = True,
    pooled_key_label: str = "tasks pooled, 95% CI",
    single_key_label: str = "Single tasks (shape = task)",
    selected_label: str = "Dotted line: compliance-selected",
    row_mm: float = 2.7,
    margins: Mapping[str, float] = BY_TASK_MARGINS_MM,
):
    """Per-task breakdown: one column per panel, one row of axes per condition.

    The pooled estimate ("composite") takes the bias colour of its face dataset and its
    marker (circle 10k, diamond CFD); single tasks are a faint tint of the same
    colour, with one marker per task (`spec["markers"]`). Each panel spec may set
    `legend_columns` for its task legend. Composite CI lines of rows flagged in the
    optional `compliance_selected` column are dotted.
    """
    panel_order = list(order or panels)
    shown = estimates.loc[estimates["panel"].isin(panel_order) & estimates["condition"].isin(conditions)]
    any_selected = selected_rows(shown.loc[shown["column"].eq("composite")]).any()
    positions, separator_y = row_positions(models)
    plot_height = row_mm * (max(positions.values()) + 1.4)
    # Taller task legends (more rows than the top margin holds) get extra space.
    legend_rows = max(
        math.ceil(len(panels[panel]["tasks"]) / panels[panel].get("legend_columns", 1))
        for panel in panel_order
    )
    extra_top = max(0, legend_rows - BY_TASK_LEGEND_ROWS) * BY_TASK_LEGEND_ROW_MM
    margins = {**margins, "top": margins["top"] + extra_top}
    height = (
        margins["top"] + len(conditions) * plot_height
        + (len(conditions) - 1) * margins["row_gap"] + margins["bottom"]
    )
    lefts, axis_width = panel_layout(
        len(panel_order), FIGURE_WIDTH_MM, margins["left"], margins["right"], margins["gap"]
    )
    is_composite = shown["column"].eq("composite")

    def limits_of(rows):
        composite_rows = rows["column"].eq("composite")
        return x_limits(
            np.concatenate(
                [
                    rows.loc[~composite_rows, value].to_numpy(),
                    rows.loc[composite_rows, ["ci_low", "ci_high"]].to_numpy().ravel(),
                ]
            ),
            scale, scale.by_task_limit_step, scale.by_task_margin,
        )

    shared_limits = limits_of(shown) if is_composite.any() else None

    with plt.rc_context(BY_TASK_STYLE):
        fig = plt.figure(figsize=(FIGURE_WIDTH_MM * MM, height * MM))
        first_axis = None
        task_legends = []  # one per column, checked for overlap with the next column below
        for row_index, condition in enumerate(conditions):
            top = margins["top"] + row_index * (plot_height + margins["row_gap"])
            bottom = height - top - plot_height
            # Row header: panel letter and condition, above the row's first panel.
            header_y = 1 - (top - 2.0) / height
            fig.text(
                0.8 / FIGURE_WIDTH_MM, header_y, "abcdefgh"[row_index],
                fontsize=PANEL_LETTER_SIZE, fontweight="bold", ha="left", va="baseline",
            )
            fig.text(
                4.0 / FIGURE_WIDTH_MM, header_y, CONDITION_LABELS[condition],
                fontsize=6.5, ha="left", va="baseline",
            )
            for column_index, (panel, left) in enumerate(zip(panel_order, lefts)):
                axis = fig.add_axes(
                    [left / FIGURE_WIDTH_MM, bottom / height, axis_width / FIGURE_WIDTH_MM, plot_height / height],
                    sharey=first_axis,
                )
                first_axis = first_axis or axis
                spec = panels[panel]
                markers = task_markers(spec)
                colors = BIAS_COLORS[spec["attribute"]][dataset_of(condition)]
                task_tint = lighten(colors["fill"], TASK_TINT)
                rows = shown.loc[shown["panel"].eq(panel) & shown["condition"].eq(condition)]
                for task, marker in zip(spec["tasks"], markers, strict=True):
                    task_rows = rows.loc[rows["column"].eq(task)]
                    significant = task_rows["significant"].to_numpy(bool)
                    axis.scatter(
                        task_rows[value], task_rows["label"].map(positions),
                        marker=marker, s=7 * MARKER_SCALE.get(marker, 1),
                        facecolors=face_colors(task_tint, significant),
                        # Filled: white ring as a gap; hollow: tinted outline.
                        edgecolors=[
                            "white" if is_significant else task_tint for is_significant in significant
                        ],
                        linewidths=np.where(significant, 0.3, 0.5),
                        zorder=2,
                        # Shares of 0% or 100% sit on the clipped axis limit; keep them whole.
                        clip_on=False,
                    )
                composite_rows = rows.loc[rows["column"].eq("composite")]
                y = composite_rows["label"].map(positions)
                composite_marker = DATASET_MARKERS[dataset_of(condition)]
                draw_intervals(axis, y, composite_rows, colors["fill"], linewidth=0.7, zorder=3)
                axis.scatter(
                    composite_rows[value], y,
                    s=np.where(composite_rows["label"].eq(POOLED_LABEL), 14, 9)
                    * DATASET_MARKER_SCALE[composite_marker],
                    marker=composite_marker,
                    facecolors=face_colors(colors["fill"], composite_rows["significant"]),
                    edgecolors=colors["edge"], linewidths=0.5, zorder=4,
                )
                format_value_axis(
                    axis,
                    shared_limits if shared_x else limits_of(rows),
                    spec["xlabel"] if row_index == len(conditions) - 1 else "",
                    scale, scale.by_task_tick_step, scale.by_task_minor_step,
                )
                if column_index == 0:
                    set_model_ticks(axis, positions, separator_y)
                else:
                    axis.axhline(separator_y, color=SEPARATOR_COLOR, linewidth=0.4, zorder=0)
                    axis.tick_params(axis="y", labelleft=False)

                if row_index == 0:
                    # Column header and task legend above the first row.
                    fig.text(
                        left / FIGURE_WIDTH_MM, 1 - 3.2 / height, spec["title"],
                        fontsize=6.5, ha="left", va="baseline",
                        color=BIAS_COLORS[spec["attribute"]]["accent"],
                    )
                    handles = [
                        Line2D(
                            [], [], linestyle="", marker=marker,
                            markersize=3.2 * np.sqrt(MARKER_SCALE.get(marker, 1)),
                            color=TASK_KEY_COLOR, markeredgecolor="white", markeredgewidth=0.3,
                            label=spec["task_labels"][task],
                        )
                        for task, marker in zip(spec["tasks"], markers, strict=True)
                    ]
                    task_legends.append(fig.legend(
                        handles=handles,
                        loc="upper left",
                        bbox_to_anchor=(left / FIGURE_WIDTH_MM, 1 - 4.6 / height),
                        ncol=spec.get("legend_columns", 1),
                        columnspacing=0.8,
                        handlelength=0.8,
                        labelspacing=0.25,
                    ))
        # Shared key at the top right, in the neutral key colours (each column has its
        # bias colour; rows of 10k conditions use the dark shade, CFD rows the light one).
        def pooled_key(dataset, label):
            marker = DATASET_MARKERS[dataset]
            return Line2D(
                [], [], color=KEY_COLORS[dataset]["fill"], marker=marker,
                markersize=3.2 * np.sqrt(DATASET_MARKER_SCALE[marker]),
                markerfacecolor=KEY_COLORS[dataset]["fill"],
                markeredgecolor=KEY_COLORS[dataset]["edge"], markeredgewidth=0.5,
                linewidth=0.7, label=label,
            )

        key_handles = [
            pooled_key("10k", f"{DATASET_KEY_LABELS['10k']}: {pooled_key_label}"),
            pooled_key("CFD", f"{DATASET_KEY_LABELS['CFD']}: {pooled_key_label}"),
            Line2D(
                [], [], linestyle="", marker="o", markersize=3.2, color=TASK_KEY_COLOR,
                markeredgecolor="white", markeredgewidth=0.3, label=single_key_label,
            ),
            key_marker("10k", SIGNIFICANT_LABEL, markersize=3.2),
            key_marker("10k", NOT_SIGNIFICANT_LABEL, filled=False, markersize=3.2),
        ]
        if any_selected:
            key_handles.append(selected_key(selected_label))
        fig.legend(
            handles=key_handles,
            loc="upper right",
            bbox_to_anchor=(1 - margins["right"] / FIGURE_WIDTH_MM, 1 - (margins["top"] - 6.5) / height),
            ncol=len(key_handles),
            columnspacing=1.0,
            handlelength=1.4,
        )
        check_legend_gaps(fig, task_legends, lefts[1:])
    return fig


def check_legend_gaps(fig, legends, next_lefts_mm, min_gap_mm=1.5):
    """Warn if a column's task legend comes closer than `min_gap_mm` to the next column."""
    renderer = fig.canvas.get_renderer()
    for legend, next_left in zip(legends, next_lefts_mm):
        right = legend.get_window_extent(renderer).x1 / fig.dpi / MM
        if right > next_left - min_gap_mm:
            labels = ", ".join(text.get_text() for text in legend.get_texts())
            warnings.warn(
                f"Task legend ({labels}) ends at {right:.1f} mm, less than {min_gap_mm} mm before "
                f"the next column at {next_left:.1f} mm; shorten its labels",
                stacklevel=3,
            )
