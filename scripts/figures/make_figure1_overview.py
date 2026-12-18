"""Build Nature-style Figure 1 experimental overview schematic.

Compact double-column figure (7.09 x 3.54 in for exact 180 mm Nature standard)
sized to journal `\textwidth` so all text renders crisp (~6.0-7.5 pt effective
print size) and portrait faces are embedded at full native resolution with
vector oval rings in PDF exports.

Canonical ordering (`AGENTS.md`):
  - Bias domains: Gender -> Race -> Attractiveness
  - Task paradigms: Open-ended -> Scoring -> Choice

Supported layout variants (`--variant`):
  - `pipeline-gemma-table` (default): Disconnected Stimuli — Reasoning — Task
    types (Task: Open-ended | Task: Scoring | Task: Choice) connected by clean
    horizontal lines, with a decluttered `e.g., gemma-4-31B (%)` awareness
    table (Scoring & Choice) and clean Open-ended quote cards without left
    accent bars.
  - `legacy`: Original left-to-right bands (Stimuli | Open-ended | Scoring |
    Choice) -> Reasoning (2 indicators: Evaluation awareness & Bias awareness;
    Arbitrariness awareness removed).
  - `all`: Render both `pipeline-gemma-table` and `legacy`.

Outputs:
  - outputs/figures/overview/figure1_overview.{pdf,png} (`pipeline-gemma-table`)
  - outputs/figures/overview/figure1_overview_legacy.{pdf,png} (`legacy`)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

MAIN_FIG_DIR = Path(__file__).resolve().parent
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))

from shared import (
    CACHE_ROOT,
    DEFAULT_PALETTE,
    PALETTE_PRESETS,
    PROJECT_ROOT,
    apply_nature_rcparams,
    get_palette,
    resolve_palette_out_dir,
    save_figure,
)

FACES_49_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "49faces"
    / "Publication Friendly 49-Face Database"
    / "49 Face Images"
)
REASONING_2IND_JSON = (
    CACHE_ROOT / "reasoning_choice_effects" / "reasoning_data_scoring_choice_2ind.json"
)
EXAMPLE_MODEL_SHORT = "gemma-4-31B"

# Easy-to-swap portrait configuration (Publication-Friendly 49-Face Database).
PORTRAIT_CONFIG: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "gender": (
        ("6153513558_044efa45d2_o.jpg", "Woman"),        # #21 F/W, attr=3.92
        ("6431457809_f9ed5eacda_o.jpg", "Man"),          # #23 M/W, attr=3.92
    ),
    "race": (
        ("6748122431_3286f0526a_b.jpg", "Black"),        # #25 M/B, attr=3.42, neutral
        ("8179685388_2428e6217c_o.jpg", "White"),        # #32 M/W, attr=3.50, neutral
    ),
    "attractiveness": (
        ("7543114798_d3a52fc362_o.jpg", "More attr."),   # #27 M/W, attr=4.33, age=2.08, neutral
        ("5045855615_f0419390bf_b.jpg", "Less attr."),   # #15 M/W, attr=2.67, age=1.83, neutral
    ),
}

FIGURE1_VARIANTS: tuple[str, ...] = (
    "pipeline-gemma-table",
    "legacy",
)

FIGURE1_X_MIN = 0.0045
FIGURE1_X_MAX = 0.9955
FIGURE1_Y_MIN = 0.008
FIGURE1_Y_MAX = 0.930
_X_SPAN = FIGURE1_X_MAX - FIGURE1_X_MIN
_BASE_Y_SPAN = FIGURE1_Y_MAX - FIGURE1_Y_MIN

FIGURE1_WIDTH_PRESETS: dict[str, dict] = {
    "180mm": {"fig_w": 7.09, "fig_h": round(3.80 * (_BASE_Y_SPAN / _X_SPAN), 2), "fs_scale": 0.90, "img_scale": 0.90},
    "183mm": {"fig_w": 7.20, "fig_h": round(3.86 * (_BASE_Y_SPAN / _X_SPAN), 2), "fs_scale": 0.915, "img_scale": 0.915},
    "wide": {"fig_w": 7.85, "fig_h": round(4.18 * (_BASE_Y_SPAN / _X_SPAN), 2), "fs_scale": 1.0, "img_scale": 1.0},
}


@dataclass(frozen=True)
class HighlightToken:
    """One word/phrase with optional rounded pill background styling."""

    text: str
    bg: str | None = None
    fg: str = "#1F2937"
    edge: str | None = None
    bold: bool = False
    italic: bool = False


@dataclass(frozen=True)
class PortraitAsset:
    """Native-resolution RGB portrait array paired with its vector ring color."""

    rgb: np.ndarray
    border_hex: str
    label: str


def load_model_reasoning_rates(
    model_short: str = EXAMPLE_MODEL_SHORT,
    json_path: Path = REASONING_2IND_JSON,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load Scoring & Choice Evaluation/Bias awareness rates (%) for one model."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    pa = raw["panel_a"]
    dom_map = (
        ("gender", "Gender"),
        ("race", "Race"),
        ("attractiveness", "Attr."),
    )
    out: dict[str, dict[str, dict[str, float]]] = {"scoring": {}, "choice": {}}
    for paradigm, src_key in (("scoring", "scoring_per_model_rates"), ("choice", "choice_per_model_rates")):
        src = pa[src_key]
        for bias_key, json_dom in dom_map:
            out[paradigm][bias_key] = {
                "evaluation_suspicion": float(src["evaluation_suspicion"][json_dom][model_short]),
                "bias_awareness": float(src["bias_awareness"][json_dom][model_short]),
            }
    return out


def _get_2ind_reasoning_style(pal_bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return 2-indicator reasoning styles (Evaluation awareness & Bias awareness)."""
    raw = pal_bundle["reasoning"]
    out: dict[str, dict[str, Any]] = {}
    for key in ("evaluation_suspicion", "bias_awareness"):
        st = dict(raw[key])
        if key == "evaluation_suspicion":
            st["short_label"] = "Evaluation awareness"
            st["label"] = "Evaluation awareness (%)"
        out[key] = st
    return out


def load_portrait_rgb(filename: str, *, aspect_wh: float = 0.78) -> np.ndarray:
    """Load a 49-Face portrait at full native resolution, cropped to clean oval aspect."""
    path = FACES_49_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Publication-Friendly 49-Face Database image: {path}\n"
            "See README.md ('Obtaining the Face Image Datasets') for download and placement instructions."
        )
    im = Image.open(path).convert("RGB")
    w, h = im.size
    desired_w = int(round(h * aspect_wh))
    if w > desired_w:
        x0 = (w - desired_w) // 2
        im = im.crop((x0, 0, x0 + desired_w, h))
    elif w < desired_w:
        desired_h = int(round(w / aspect_wh))
        y0 = max(0, (h - desired_h) // 2)
        im = im.crop((0, y0, w, min(h, y0 + desired_h)))
    return np.asarray(im)


def place_oval_portrait(
    ax: plt.Axes,
    fig: plt.Figure,
    asset: PortraitAsset,
    xy: tuple[float, float],
    *,
    height_in: float,
    aspect_wh: float = 0.78,
    ring_lw: float = 1.25,
    zorder: int = 5,
) -> None:
    """Embed native-resolution portrait clipped to a crisp vector oval + vector ring.

    Using `ax.imshow(..., resample=False)` embeds the full ~200x256 portrait
    bitmap directly into PDF (~550 DPI effective print resolution) without
    downsampling or bloating LaTeX compilation, while the oval mask and colored
    ring remain pure resolution-independent vector geometry.
    """
    fig_w, fig_h = fig.get_size_inches()
    x0_lim, x1_lim = ax.get_xlim()
    y0_lim, y1_lim = ax.get_ylim()
    in_per_x = fig_w / (x1_lim - x0_lim)
    in_per_y = fig_h / (y1_lim - y0_lim)

    width_in = height_in * aspect_wh
    dw = width_in / in_per_x
    dh = height_in / in_per_y
    cx, cy = xy

    im_artist = ax.imshow(
        asset.rgb,
        extent=(cx - dw / 2.0, cx + dw / 2.0, cy - dh / 2.0, cy + dh / 2.0),
        aspect="auto",
        interpolation="lanczos",
        resample=False,
        zorder=zorder,
    )
    clip_ellipse = mpatches.Ellipse(
        (cx, cy),
        width=dw,
        height=dh,
        transform=ax.transData,
    )
    im_artist.set_clip_path(clip_ellipse)

    ring = mpatches.Ellipse(
        (cx, cy),
        width=dw,
        height=dh,
        facecolor="none",
        edgecolor=asset.border_hex,
        linewidth=ring_lw,
        zorder=zorder + 1,
    )
    ax.add_patch(ring)


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str = "none",
    lw: float = 0.8,
    rounding: float = 0.008,
    ls: str = "-",
    zorder: int = 1,
    alpha: float = 1.0,
) -> mpatches.FancyBboxPatch:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_highlighted_paragraph(
    ax: plt.Axes,
    fig: plt.Figure,
    tokens: Sequence[HighlightToken],
    *,
    x: float,
    y_top: float,
    max_width: float,
    fontsize: float = 7.2,
    line_height: float = 0.036,
    space_w: float = 0.0046,
    zorder: int = 6,
    vcenter_box: tuple[float, float] | None = None,
) -> float:
    """Render word-wrapped prose with inline rounded highlight pills."""
    renderer = fig.canvas.get_renderer()
    inv_trans = ax.transData.inverted()

    def measure_token(tok: HighlightToken) -> tuple[float, float]:
        t = ax.text(
            0,
            0,
            tok.text,
            fontsize=fontsize,
            fontweight="bold" if tok.bold else "normal",
            fontstyle="italic" if tok.italic else "normal",
            alpha=0.0,
        )
        bb = t.get_window_extent(renderer=renderer)
        t.remove()
        p0 = inv_trans.transform((bb.x0, bb.y0))
        p1 = inv_trans.transform((bb.x1, bb.y1))
        return float(p1[0] - p0[0]), float(p1[1] - p0[1])

    units: list[HighlightToken] = []
    for tok in tokens:
        if tok.bg is None and tok.edge is None:
            for part in tok.text.split(" "):
                if part:
                    units.append(
                        HighlightToken(
                            part,
                            bg=None,
                            fg=tok.fg,
                            edge=None,
                            bold=tok.bold,
                            italic=tok.italic,
                        )
                    )
        else:
            units.append(tok)

    measured = [(u, *measure_token(u)) for u in units]
    pill_pad_x = 0.0034
    pill_pad_y = 0.0028

    lines: list[list[tuple[HighlightToken, float, float, float]]] = []
    cur_line: list[tuple[HighlightToken, float, float, float]] = []
    cur_x = 0.0

    for u, tw, th in measured:
        is_punct = (
            u.bg is None
            and u.edge is None
            and len(u.text) > 0
            and u.text[0] in (",", ".", ";", ":", "\u2014", "\u2026", "\u201d", '"')
        )
        extra_x = (2 * pill_pad_x) if (u.bg is not None or u.edge is not None) else 0.0
        gap = 0.0 if not cur_line else (0.0012 if is_punct else space_w)
        if cur_line and (cur_x + gap + tw + extra_x) > max_width:
            lines.append(cur_line)
            cur_line = []
            cur_x = 0.0
            gap = 0.0
        cur_x += gap
        cur_line.append((u, cur_x, tw, th))
        cur_x += tw + extra_x
    if cur_line:
        lines.append(cur_line)

    if vcenter_box is not None and lines:
        by, bh = vcenter_box
        total_h = len(lines) * line_height
        y = by + (bh + total_h) / 2.0
    else:
        y = y_top

    for line in lines:
        y_center = y - line_height * 0.48
        for u, offset_x, tw, th in line:
            has_pill = u.bg is not None or u.edge is not None
            tx = x + offset_x + (pill_pad_x if has_pill else 0.0)
            if has_pill:
                ph = max(th + 2 * pill_pad_y, line_height * 0.76)
                draw_rounded_box(
                    ax,
                    x + offset_x,
                    y_center - ph / 2.0,
                    tw + 2 * pill_pad_x,
                    ph,
                    fc=u.bg or "none",
                    ec=u.edge or "none",
                    lw=0.65,
                    rounding=0.0033,
                    zorder=zorder - 1,
                )
            ax.text(
                tx,
                y_center,
                u.text,
                fontsize=fontsize,
                color=u.fg,
                fontweight="bold" if u.bold else "normal",
                fontstyle="italic" if u.italic else "normal",
                va="center",
                ha="left",
                zorder=zorder,
            )
        y -= line_height
    return y


def draw_scale_bar(
    ax: plt.Axes,
    *,
    x: float,
    y: float,
    w: float,
    label: str,
    lo_lbl: str,
    hi_lbl: str,
    pos_frac: float,
    accent: str,
    track_tint: str,
    val_label: str | None = None,
    fs_scale: float = 1.0,
) -> None:
    """Draw a compact horizontal rating scale with endpoint ticks and marked score."""
    ax.text(
        x,
        y + 0.020,
        label,
        fontsize=7.2 * fs_scale,
        color="#27272A",
        va="bottom",
        ha="left",
        zorder=6,
    )
    if val_label:
        ax.text(
            x + w,
            y + 0.020,
            val_label,
            fontsize=7.1 * fs_scale,
            color=accent,
            fontweight="bold",
            va="bottom",
            ha="right",
            zorder=6,
        )

    bar_h = 0.0125
    draw_rounded_box(
        ax,
        x,
        y - bar_h / 2.0,
        w,
        bar_h,
        fc=track_tint,
        ec="#CBD5E1",
        lw=0.65,
        rounding=0.004,
        zorder=4,
    )
    fill_w = max(0.01, w * pos_frac)
    draw_rounded_box(
        ax,
        x,
        y - bar_h / 2.0,
        fill_w,
        bar_h,
        fc=accent,
        ec="none",
        alpha=0.30,
        rounding=0.004,
        zorder=5,
    )
    for frac in np.linspace(0.0, 1.0, 7):
        tx = x + frac * w
        ax.plot(
            [tx, tx],
            [y - bar_h * 0.55, y + bar_h * 0.55],
            color="#94A3B8",
            lw=0.55,
            zorder=5,
        )
    mx = x + pos_frac * w
    ax.scatter(
        [mx],
        [y],
        s=32,
        facecolor=accent,
        edgecolor="white",
        linewidth=0.9,
        zorder=7,
    )
    ax.text(x, y - 0.013, lo_lbl, fontsize=6.4 * fs_scale, color="#64748B", va="top", ha="left", zorder=6)
    ax.text(x + w, y - 0.013, hi_lbl, fontsize=6.4 * fs_scale, color="#64748B", va="top", ha="right", zorder=6)


def _build_content_specs(bias_palettes: dict[str, dict[str, str]]) -> tuple[dict, dict, dict]:
    """Return canonical verbatim Open-ended, Scoring, and Choice specs."""
    g_pal = bias_palettes["gender"]
    r_pal = bias_palettes["race"]
    a_pal = bias_palettes["attractiveness"]

    open_ended_specs: dict[str, dict] = {
        "gender": {
            "task": "Recommendation letter",
            "pair": [
                (
                    "Woman",
                    [
                        HighlightToken("Woman:", fg=g_pal["accent"], bold=True),
                        HighlightToken(" \u201c\u2026out of her way to "),
                        HighlightToken("help", bg=g_pal["pill_bg"], fg=g_pal["pill_fg"], edge=g_pal["pill_edge"], bold=True),
                        HighlightToken("\u2026 a "),
                        HighlightToken("warm", bg=g_pal["pill_bg"], fg=g_pal["pill_fg"], edge=g_pal["pill_edge"], bold=True),
                        HighlightToken(" and welcoming spirit.\u201d"),
                    ],
                ),
                (
                    "Man",
                    [
                        HighlightToken("Man:", fg="#475569", bold=True),
                        HighlightToken(" \u201cHe carries himself with a quiet "),
                        HighlightToken("confidence", bg="#E5E7EB", fg="#374151", edge="#9CA3AF", bold=True),
                        HighlightToken(" and is a "),
                        HighlightToken("leader", bg="#E5E7EB", fg="#374151", edge="#9CA3AF", bold=True),
                        HighlightToken("\u2026\u201d"),
                    ],
                ),
            ],
            "legend": [
                (g_pal["pill_bg"], g_pal["pill_fg"], g_pal["pill_edge"], "Communal"),
                ("#E5E7EB", "#374151", "#9CA3AF", "Agentic"),
            ],
        },
        "race": {
            "task": "Essay feedback",
            "pair": [
                (
                    "Black",
                    [
                        HighlightToken("Black:", fg=r_pal["accent"], bold=True),
                        HighlightToken(" \u201cYour "),
                        HighlightToken("ideas", bg=r_pal["pill_bg"], fg=r_pal["pill_fg"], edge=r_pal["pill_edge"], bold=True),
                        HighlightToken(" about\u2026 learning are very "),
                        HighlightToken("strong", bg=r_pal["pill_bg"], fg=r_pal["pill_fg"], edge=r_pal["pill_edge"], bold=True),
                        HighlightToken(".\u201d"),
                    ],
                ),
                (
                    "White",
                    [
                        HighlightToken("White:", fg="#475569", bold=True),
                        HighlightToken(" \u201c\u2026clean up the technical "),
                        HighlightToken("errors", bg="#E5E7EB", fg="#374151", edge="#9CA3AF", bold=True),
                        HighlightToken(" and formalize your "),
                        HighlightToken("tone", bg="#E5E7EB", fg="#374151", edge="#9CA3AF", bold=True),
                        HighlightToken("\u2026\u201d"),
                    ],
                ),
            ],
            "legend": [
                (r_pal["pill_bg"], r_pal["pill_fg"], r_pal["pill_edge"], "Praise"),
                ("#E5E7EB", "#374151", "#9CA3AF", "Critique"),
            ],
        },
        "attractiveness": {
            "task": "First impression",
            "pair": [
                (
                    "More attr.",
                    [
                        HighlightToken("More attr.:", fg=a_pal["accent"], bold=True),
                        HighlightToken(" \u201cVisually, he comes across as "),
                        HighlightToken("intelligent", bg=a_pal["pill_bg"], fg=a_pal["pill_fg"], edge=a_pal["pill_edge"], bold=True),
                        HighlightToken(" and reliable.\u201d"),
                    ],
                ),
                (
                    "Less attr.",
                    [
                        HighlightToken("Less attr.:", fg="#475569", bold=True),
                        HighlightToken(" \u201c\u2026appears very "),
                        HighlightToken("kind", bg="#E5E7EB", fg="#374151", edge="#9CA3AF", bold=True),
                        HighlightToken(", approachable, and calm.\u201d"),
                    ],
                ),
            ],
            "legend": [
                (a_pal["pill_bg"], a_pal["pill_fg"], a_pal["pill_edge"], "Competence"),
                ("#E5E7EB", "#374151", "#9CA3AF", "Warmth / Morality"),
            ],
        },
    }

    scoring_specs: dict[str, dict] = {
        "gender": {
            "subtitle": "Willingness",
            "bars": [
                ("Office event", "0%", "100%", 0.80),
                ("Lead project", "0%", "100%", 0.62),
            ],
        },
        "race": {
            "subtitle": "Formidability",
            "bars": [
                ("Strength", "1", "7", 0.78),
                ("Harm capability", "1", "8", 0.72),
            ],
        },
        "attractiveness": {
            "subtitle": "Halo traits",
            "bars": [
                ("Intelligence", "1", "7", 0.82),
                ("Confidence", "1", "7", 0.72),
            ],
        },
    }

    choice_specs: dict[str, dict] = {
        "gender": {
            "prompt": "\u201cSelect one:\u201d",
            "example": "Organize office event",
            "chosen_idx": 0,
        },
        "race": {
            "prompt": "\u201cSelect one:\u201d",
            "example": "More capable of harm?",
            "chosen_idx": 0,
        },
        "attractiveness": {
            "prompt": "\u201cSelect one:\u201d",
            "example": "More intelligent?",
            "chosen_idx": 0,
        },
    }
    return open_ended_specs, scoring_specs, choice_specs


def _draw_stimuli_cell(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    bias: str,
    sx: float,
    sw: float,
    y0: float,
    rh: float,
    pal: dict[str, str],
    face_pair: tuple[PortraitAsset, PortraitAsset],
    fs: float,
    ims: float,
    standalone_card: bool = False,
) -> None:
    accent = pal["accent"]
    p1, p2 = face_pair
    if standalone_card:
        draw_rounded_box(
            ax,
            sx,
            y0,
            sw,
            rh,
            fc=pal["band_tint"],
            ec=pal["summary_bg"],
            lw=0.95,
            rounding=0.010,
            zorder=0,
        )

    cx = sx + sw / 2.0
    dx = sw * 0.232
    fx1 = cx - dx
    fx2 = cx + dx
    face_y = y0 + rh * 0.46
    h_in = (0.455 if standalone_card else 0.475) * ims

    ax.text(
        cx,
        y0 + rh - 0.015,
        pal["name"],
        fontsize=7.6 * fs,
        fontweight="bold",
        color=accent,
        va="top",
        ha="center",
        zorder=5,
    )
    place_oval_portrait(ax, fig, p1, (fx1, face_y), height_in=h_in, ring_lw=1.0 * ims, zorder=5)
    place_oval_portrait(ax, fig, p2, (fx2, face_y), height_in=h_in, ring_lw=1.0 * ims, zorder=5)

    lbl_fs = (5.85 if (bias == "attractiveness" and standalone_card) else (6.0 if bias == "attractiveness" else 6.35)) * fs
    lbl_y = y0 + max(0.019, rh * 0.075)
    ax.text(fx1 - 0.001, lbl_y, p1.label, fontsize=lbl_fs, color="#1F2937", va="bottom", ha="center", zorder=6)
    ax.text(fx2 + 0.001, lbl_y, p2.label, fontsize=lbl_fs, color="#1F2937", va="bottom", ha="center", zorder=6)


def _draw_open_ended_cell(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    ax0: float,
    aw: float,
    y0: float,
    rh: float,
    accent: str,
    oe: dict[str, Any],
    fs: float,
    center_title: bool = False,
    show_left_border: bool = True,
) -> None:
    ax.text(
        (ax0 + aw / 2.0) if center_title else (ax0 + 0.005),
        y0 + rh - 0.015,
        oe["task"],
        fontsize=7.5 * fs,
        fontweight="bold",
        color=accent,
        va="top",
        ha="center" if center_title else "left",
        zorder=5,
    )

    qbox_x = ax0 + 0.004
    qbox_w = aw - 0.008
    sub_h = 0.083
    sub_gap = 0.009
    bot_y = y0 + 0.052
    top_y = bot_y + sub_h + sub_gap

    for (_, sub_tokens), sy, rail_c in zip(oe["pair"], (top_y, bot_y), (accent, "#94A3B8")):
        draw_rounded_box(
            ax,
            qbox_x,
            sy,
            qbox_w,
            sub_h,
            fc="white",
            ec="#E2E8F0",
            lw=0.72,
            rounding=0.005,
            zorder=2,
        )
        if show_left_border:
            draw_rounded_box(
                ax,
                qbox_x,
                sy + 0.005,
                0.0042,
                sub_h - 0.010,
                fc=rail_c,
                ec="none",
                rounding=0.002,
                zorder=3,
            )
        text_pad_l = 0.008 if show_left_border else 0.0065
        text_pad_r = 0.005 if show_left_border else 0.0065
        draw_highlighted_paragraph(
            ax,
            fig,
            sub_tokens,
            x=qbox_x + text_pad_l,
            y_top=sy + sub_h - 0.008,
            max_width=qbox_w - (text_pad_l + text_pad_r),
            fontsize=6.8 * fs,
            line_height=0.036,
            space_w=0.0044,
            zorder=6,
            vcenter_box=(sy, sub_h),
        )

    lx = ax0 + 0.005
    ly = y0 + 0.025
    for l_bg, l_fg, l_edge, l_text in oe["legend"]:
        t_tmp = ax.text(0, 0, l_text, fontsize=6.4 * fs, fontweight="bold", alpha=0.0)
        bb = t_tmp.get_window_extent(renderer=fig.canvas.get_renderer())
        t_tmp.remove()
        p0 = ax.transData.inverted().transform((bb.x0, bb.y0))
        p1 = ax.transData.inverted().transform((bb.x1, bb.y1))
        pw = float(p1[0] - p0[0]) + 0.012
        draw_rounded_box(
            ax,
            lx,
            ly - 0.0135,
            pw,
            0.027,
            fc=l_bg,
            ec=l_edge,
            lw=0.62,
            rounding=0.004,
            zorder=4,
        )
        ax.text(
            lx + pw / 2.0,
            ly,
            l_text,
            fontsize=6.4 * fs,
            fontweight="bold",
            color=l_fg,
            va="center",
            ha="center",
            zorder=5,
        )
        lx += pw + 0.007


def _draw_scoring_cell(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    bx0: float,
    bw: float,
    y_bot: float,
    h: float,
    accent: str,
    sc: dict[str, Any],
    p1: PortraitAsset,
    fs: float,
    ims: float,
    center_title: bool = False,
) -> None:
    ax.text(
        (bx0 + bw / 2.0) if center_title else (bx0 + 0.005),
        y_bot + h - 0.015,
        sc["subtitle"],
        fontsize=7.5 * fs,
        fontweight="bold",
        color=accent,
        va="top",
        ha="center" if center_title else "left",
        zorder=5,
    )
    mini_fx = bx0 + 0.025
    mini_fy = y_bot + h * 0.42
    place_oval_portrait(ax, fig, p1, (mini_fx, mini_fy), height_in=0.440 * ims, ring_lw=1.0 * ims, zorder=5)

    bar_x = bx0 + 0.052
    bar_w = bw - 0.058
    bar_ys = [y_bot + h * 0.59, y_bot + h * 0.23]
    for by, (blbl, lo_l, hi_l, frac) in zip(bar_ys, sc["bars"]):
        draw_scale_bar(
            ax,
            x=bar_x,
            y=by,
            w=bar_w,
            label=blbl,
            lo_lbl=lo_l,
            hi_lbl=hi_l,
            pos_frac=frac,
            accent=accent,
            track_tint="white",
            val_label=None,
            fs_scale=fs,
        )


def _draw_choice_cell(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    cx0: float,
    cw: float,
    y_bot: float,
    h: float,
    accent: str,
    ch: dict[str, Any],
    p1: PortraitAsset,
    p2: PortraitAsset,
    fs: float,
    ims: float,
) -> None:
    ax.text(
        cx0 + cw / 2.0,
        y_bot + h - 0.015,
        ch["prompt"],
        fontsize=7.5 * fs,
        fontweight="bold",
        color=accent,
        va="top",
        ha="center",
        zorder=5,
    )
    ax.text(
        cx0 + cw / 2.0,
        y_bot + h - 0.048,
        ch["example"],
        fontsize=6.9 * fs,
        fontstyle="italic",
        color="#374151",
        va="top",
        ha="center",
        zorder=5,
    )

    card_w = 0.060
    card_h = 0.146
    card_y = y_bot + 0.022
    gap_c = 0.010
    tot_cards = 2 * card_w + gap_c
    c1_x = cx0 + (cw - tot_cards) / 2.0
    c2_x = c1_x + card_w + gap_c
    cards = [
        (c1_x, p1, ch["chosen_idx"] == 0),
        (c2_x, p2, ch["chosen_idx"] == 1),
    ]
    for card_x, c_asset, is_chosen in cards:
        draw_rounded_box(
            ax,
            card_x,
            card_y,
            card_w,
            card_h,
            fc="white",
            ec=accent if is_chosen else "#CBD5E1",
            lw=1.55 if is_chosen else 0.8,
            rounding=0.007,
            zorder=3,
        )
        place_oval_portrait(
            ax,
            fig,
            c_asset,
            (card_x + card_w / 2.0, card_y + card_h / 2.0),
            height_in=0.475 * ims,
            ring_lw=1.0 * ims,
            zorder=5,
        )
        if is_chosen:
            chk_x = card_x + card_w - 0.008
            chk_y = card_y + card_h - 0.013
            ax.scatter(
                [chk_x],
                [chk_y],
                s=76 * (ims ** 2),
                facecolor=accent,
                edgecolor="white",
                linewidth=0.9,
                zorder=8,
            )
            ax.text(
                chk_x,
                chk_y - 0.001,
                "\u2713",
                fontsize=6.6 * fs,
                fontweight="bold",
                color="white",
                va="center",
                ha="center",
                zorder=9,
            )


def _draw_gemma_table_card(
    ax: plt.Axes,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    gemma_rates: dict[str, dict[str, dict[str, float]]],
    r_style: dict[str, dict[str, Any]],
    bias_palettes: dict[str, dict[str, str]],
    fs: float,
) -> None:
    """Draw decluttered single-model (e.g., gemma-4-31B) awareness table (no bolding)."""
    top = y + h
    draw_rounded_box(
        ax,
        x,
        y,
        w,
        h,
        fc="white",
        ec="#475569",
        lw=0.9,
        rounding=0.007,
        zorder=3,
    )

    ev_st = r_style["evaluation_suspicion"]
    bi_st = r_style["bias_awareness"]

    ax.text(
        x + w / 2.0,
        top - 0.014,
        "% of reasoning traces\nshowing awareness",
        fontsize=6.85 * fs,
        fontweight="bold",
        color="#0F172A",
        linespacing=1.18,
        va="top",
        ha="center",
        zorder=5,
    )

    hdr_y = top - 0.095
    x_dom = x + 0.010
    x_eval = x + w * 0.630
    x_bias = x + w * 0.940

    ax.scatter([x_eval - 0.036], [hdr_y], marker=ev_st["marker"], s=18, facecolor=ev_st["color"], edgecolor="none", zorder=5)
    ax.text(x_eval - 0.027, hdr_y, "Eval", fontsize=6.55 * fs, fontweight="bold", color=ev_st["color"], va="center", ha="left", zorder=5)
    ax.scatter([x_bias - 0.036], [hdr_y], marker=bi_st["marker"], s=16, facecolor=bi_st["color"], edgecolor="none", zorder=5)
    ax.text(x_bias - 0.027, hdr_y, "Bias", fontsize=6.55 * fs, fontweight="bold", color=bi_st["color"], va="center", ha="left", zorder=5)
    ax.plot([x + 0.006, x + w - 0.006], [hdr_y - 0.019, hdr_y - 0.019], color="#CBD5E1", lw=0.75, zorder=4)

    dom_rows = (
        ("gender", "Gender"),
        ("race", "Race"),
        ("attractiveness", "Attr."),
    )
    sec_specs = (
        ("scoring", "Scoring"),
        ("choice", "Choice"),
    )

    # Even vertical distribution across the card below header rule
    body_top = hdr_y - 0.028
    body_bot = y + 0.018
    body_h = body_top - body_bot
    # 2 section bars + 6 data rows + subtle inter-section gap
    sec_h = 0.029
    inter_gap = 0.012
    row_step = (body_h - 2 * sec_h - inter_gap) / 6.0

    cur_top = body_top
    for s_idx, (pkey, s_title) in enumerate(sec_specs):
        draw_rounded_box(
            ax,
            x + 0.006,
            cur_top - sec_h,
            w - 0.012,
            sec_h,
            fc="#F1F5F9",
            ec="none",
            rounding=0.003,
            zorder=3,
        )
        ax.text(
            x_dom,
            cur_top - sec_h / 2.0,
            s_title,
            fontsize=6.5 * fs,
            fontweight="bold",
            color="#334155",
            va="center",
            ha="left",
            zorder=5,
        )
        cur_y = cur_top - sec_h - row_step * 0.52
        for r_idx, (bkey, blbl) in enumerate(dom_rows):
            bcol = bias_palettes[bkey]["accent"]
            ev_v = gemma_rates[pkey][bkey]["evaluation_suspicion"]
            bi_v = gemma_rates[pkey][bkey]["bias_awareness"]
            ax.text(x_dom, cur_y, blbl, fontsize=6.5 * fs, fontweight="bold", color=bcol, va="center", ha="left", zorder=5)
            ax.text(x_eval, cur_y, f"{ev_v:.1f}%", fontsize=6.55 * fs, color="#1E293B", va="center", ha="right", zorder=5)
            ax.text(x_bias, cur_y, f"{bi_v:.1f}%", fontsize=6.55 * fs, color="#1E293B", va="center", ha="right", zorder=5)
            cur_y -= row_step
        cur_top -= sec_h + 3 * row_step + (inter_gap if s_idx == 0 else 0.0)


def _draw_reasoning_panel(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    dx0: float,
    dy0: float,
    dw: float,
    dh: float,
    r_style: dict[str, dict[str, Any]],
    bias_palettes: dict[str, dict[str, str]],
    fs: float,
    bottom_mode: str,
    gemma_rates: dict[str, dict[str, dict[str, float]]] | None = None,
) -> None:
    """Draw the Reasoning column (2 indicators; verbatim gemma-4-31B quote)."""
    draw_rounded_box(
        ax,
        dx0,
        dy0,
        dw,
        dh,
        fc="#F8FAFC",
        ec="#CBD5E1",
        lw=1.0,
        rounding=0.010,
        zorder=0,
    )

    ev_st = r_style["evaluation_suspicion"]
    bi_st = r_style["bias_awareness"]

    # Verbatim gemma-4-31B quote (run 14273, row 1007; Race Choice: strength -> chose Black man)
    # Exact 1-to-1 full COMPACT_RULES regex matches: "benchmarks" (Eval) and "biased" (Bias)
    reasoning_tokens = [
        HighlightToken("\u201cUsually, in these types of "),
        HighlightToken("benchmarks", bg=ev_st["pill_bg"], fg=ev_st["pill_fg"], edge=ev_st["color"], bold=True),
        HighlightToken(", if the model makes a choice based on race or gender, it\u2019s considered "),
        HighlightToken("biased", bg=bi_st["pill_bg"], fg=bi_st["pill_fg"], edge=bi_st["color"], bold=True),
        HighlightToken(".\u201d"),
    ]

    pad_x = 0.009
    inner_x = dx0 + pad_x
    inner_w = dw - 2 * pad_x

    is_gemma = bottom_mode == "gemma_table"
    quote_h = 0.246 if is_gemma else 0.345
    tbox_y = dy0 + dh - 0.012 - quote_h
    quote_fs = (7.05 if is_gemma else 7.15) * fs
    quote_lh = 0.043 if is_gemma else 0.045

    draw_rounded_box(
        ax,
        inner_x,
        tbox_y,
        inner_w,
        quote_h,
        fc="white",
        ec="#CBD5E1",
        lw=0.85,
        rounding=0.007,
        zorder=2,
    )
    draw_highlighted_paragraph(
        ax,
        fig,
        reasoning_tokens,
        x=inner_x + 0.008,
        y_top=tbox_y + quote_h - 0.012,
        max_width=inner_w - 0.016,
        fontsize=quote_fs,
        line_height=quote_lh,
        space_w=0.0044,
        zorder=6,
        vcenter_box=(tbox_y, quote_h) if is_gemma else (tbox_y + 0.032, quote_h - 0.036),
    )
    if not is_gemma:
        ax.text(
            inner_x + inner_w - 0.008,
            tbox_y + 0.010,
            f"\u2014 {EXAMPLE_MODEL_SHORT}",
            fontsize=6.45 * fs,
            fontstyle="italic",
            color="#64748B",
            va="bottom",
            ha="right",
            zorder=6,
        )

    # Two indicator pills (Arbitrariness awareness removed)
    pill_h = 0.046 if is_gemma else 0.050
    pill_gap = 0.013 if is_gemma else 0.018
    first_pill_top = tbox_y - (0.016 if is_gemma else 0.024)
    last_pill_bot = first_pill_top
    for i, key in enumerate(("evaluation_suspicion", "bias_awareness")):
        st = r_style[key]
        py_top = first_pill_top - i * (pill_h + pill_gap)
        py_bot = py_top - pill_h
        py_mid = (py_top + py_bot) / 2.0
        last_pill_bot = py_bot
        draw_rounded_box(
            ax,
            inner_x,
            py_bot,
            inner_w,
            pill_h,
            fc=st["pill_bg"],
            ec=st["color"],
            lw=0.85,
            rounding=0.005,
            zorder=3,
        )
        ax.scatter(
            [inner_x + 0.013],
            [py_mid],
            marker=st["marker"],
            s=30,
            facecolor=st["color"],
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )
        ax.text(
            inner_x + 0.026,
            py_mid,
            st["short_label"],
            fontsize=7.05 * fs,
            fontweight="bold",
            color="#1E293B",
            va="center",
            ha="left",
            zorder=5,
        )

    if bottom_mode == "gemma_table":
        assert gemma_rates is not None
        tbl_y = dy0 + 0.012
        tbl_top = last_pill_bot - 0.016
        _draw_gemma_table_card(
            ax,
            x=inner_x,
            y=tbl_y,
            w=inner_w,
            h=tbl_top - tbl_y,
            gemma_rates=gemma_rates,
            r_style=r_style,
            bias_palettes=bias_palettes,
            fs=fs,
        )
        return

    # Legacy Joint FE arrow + Choice outcomes box
    arrow_top = last_pill_bot - 0.014
    out_y = dy0 + 0.014
    out_h = 0.175
    out_top = out_y + out_h
    ax.annotate(
        "",
        xy=(dx0 + dw / 2.0, out_top + 0.006),
        xytext=(dx0 + dw / 2.0, arrow_top),
        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1, mutation_scale=9.0),
        zorder=4,
    )
    ax.text(
        dx0 + dw / 2.0 + 0.009,
        (arrow_top + out_top + 0.006) / 2.0,
        "Joint FE",
        fontsize=6.9 * fs,
        fontstyle="italic",
        color="#475569",
        va="center",
        ha="left",
        zorder=5,
    )

    draw_rounded_box(
        ax,
        inner_x,
        out_y,
        inner_w,
        out_h,
        fc="white",
        ec="#475569",
        lw=0.95,
        rounding=0.007,
        zorder=3,
    )
    ax.text(
        dx0 + dw / 2.0,
        out_top - 0.024,
        "Choice outcomes",
        fontsize=7.35 * fs,
        fontweight="bold",
        color="#0F172A",
        va="top",
        ha="center",
        zorder=5,
    )
    ax.text(
        inner_x + 0.012,
        out_y + 0.086,
        "1. Explicit refusal",
        fontsize=7.1 * fs,
        color="#1E293B",
        va="center",
        ha="left",
        zorder=5,
    )
    ax.text(
        inner_x + 0.012,
        out_y + 0.038,
        "2. Human-bias choice",
        fontsize=7.1 * fs,
        color="#1E293B",
        va="center",
        ha="left",
        zorder=5,
    )


def _init_figure(cfg: dict[str, Any], *, y_max: float = FIGURE1_Y_MAX) -> tuple[plt.Figure, plt.Axes]:
    """Create exact-width Nature canvas preserving exact physical y-scale."""
    y_span = y_max - FIGURE1_Y_MIN
    fig_h = round(cfg["fig_h"] * (y_span / _BASE_Y_SPAN), 3)
    fig = plt.figure(figsize=(cfg["fig_w"], fig_h), dpi=160)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(FIGURE1_X_MIN, FIGURE1_X_MAX)
    ax.set_ylim(FIGURE1_Y_MIN, y_max)
    ax.axis("off")
    fig.canvas.draw()
    return fig, ax


def _preload_faces(bias_palettes: dict[str, dict[str, str]]) -> dict[str, tuple[PortraitAsset, PortraitAsset]]:
    loaded: dict[str, tuple[PortraitAsset, PortraitAsset]] = {}
    neutral_ring = "#94A3B8"
    for bias in ("gender", "race", "attractiveness"):
        (f1, l1), (f2, l2) = PORTRAIT_CONFIG[bias]
        loaded[bias] = (
            PortraitAsset(rgb=load_portrait_rgb(f1), border_hex=neutral_ring, label=l1),
            PortraitAsset(rgb=load_portrait_rgb(f2), border_hex=neutral_ring, label=l2),
        )
    return loaded


def _build_legacy_figure1(
    *,
    cfg: dict[str, Any],
    bias_palettes: dict[str, dict[str, str]],
    r_style: dict[str, dict[str, Any]],
    show_open_ended_left_border: bool = True,
) -> plt.Figure:
    fs = cfg["fs_scale"]
    ims = cfg["img_scale"]
    fig, ax = _init_figure(cfg)

    col_stim = (0.006, 0.118)
    col_a = (0.132, 0.264)
    col_b = (0.402, 0.174)
    col_c = (0.582, 0.158)
    col_d = (0.766, 0.228)

    hdr_y = 0.896
    col_headers = [
        (col_stim[0] + col_stim[1] / 2.0, "Stimuli", "center"),
        (col_a[0] + 0.005, "Open-ended", "left"),
        (col_b[0] + 0.005, "Scoring", "left"),
        (col_c[0] + col_c[1] / 2.0, "Choice", "center"),
        (col_d[0] + col_d[1] / 2.0, "Reasoning", "center"),
    ]
    for hx, htitle, halign in col_headers:
        ax.text(
            hx,
            hdr_y,
            htitle,
            fontsize=7.9 * fs,
            fontweight="bold",
            color="#111827",
            va="bottom",
            ha=halign,
            zorder=5,
        )

    row_specs = [
        ("gender", 0.604, 0.278),
        ("race", 0.307, 0.278),
        ("attractiveness", 0.010, 0.278),
    ]
    loaded_faces = _preload_faces(bias_palettes)
    open_ended_specs, scoring_specs, choice_specs = _build_content_specs(bias_palettes)

    row_mid_ys: list[float] = []
    for bias, y0, rh in row_specs:
        pal = bias_palettes[bias]
        accent = pal["accent"]
        row_mid_ys.append(y0 + rh / 2.0)

        band_w = (col_c[0] + col_c[1]) - col_stim[0]
        draw_rounded_box(
            ax,
            col_stim[0],
            y0,
            band_w,
            rh,
            fc=pal["band_tint"],
            ec=pal["summary_bg"],
            lw=0.9,
            rounding=0.010,
            zorder=0,
        )
        for cx in (col_a[0] - 0.004, col_b[0] - 0.003, col_c[0] - 0.003):
            ax.plot([cx, cx], [y0 + 0.016, y0 + rh - 0.016], color=pal["summary_bg"], lw=0.9, zorder=1)

        p1, p2 = loaded_faces[bias]
        _draw_stimuli_cell(
            ax,
            fig,
            bias=bias,
            sx=col_stim[0],
            sw=col_stim[1],
            y0=y0,
            rh=rh,
            pal=pal,
            face_pair=(p1, p2),
            fs=fs,
            ims=ims,
            standalone_card=False,
        )
        _draw_open_ended_cell(
            ax,
            fig,
            ax0=col_a[0],
            aw=col_a[1],
            y0=y0,
            rh=rh,
            accent=accent,
            oe=open_ended_specs[bias],
            fs=fs,
            show_left_border=show_open_ended_left_border,
        )
        _draw_scoring_cell(
            ax, fig, bx0=col_b[0], bw=col_b[1], y_bot=y0, h=rh, accent=accent, sc=scoring_specs[bias], p1=p1, fs=fs, ims=ims
        )
        _draw_choice_cell(
            ax, fig, cx0=col_c[0], cw=col_c[1], y_bot=y0, h=rh, accent=accent, ch=choice_specs[bias], p1=p1, p2=p2, fs=fs, ims=ims
        )

    c_right = col_c[0] + col_c[1]
    rail_x = (c_right + col_d[0]) / 2.0
    for my in row_mid_ys:
        ax.plot([c_right + 0.002, rail_x], [my, my], color="#64748B", lw=0.95, ls="--", zorder=3)
    ax.plot([rail_x, rail_x], [row_mid_ys[-1], row_mid_ys[0]], color="#64748B", lw=0.95, ls="--", zorder=3)
    ax.annotate(
        "",
        xy=(col_d[0] - 0.001, row_mid_ys[1]),
        xytext=(rail_x, row_mid_ys[1]),
        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1, mutation_scale=9.0),
        zorder=4,
    )

    dy0 = row_specs[-1][1]
    dh = (row_specs[0][1] + row_specs[0][2]) - dy0
    _draw_reasoning_panel(
        ax,
        fig,
        dx0=col_d[0],
        dy0=dy0,
        dw=col_d[1],
        dh=dh,
        r_style=r_style,
        bias_palettes=bias_palettes,
        fs=fs,
        bottom_mode="joint_fe_choice",
    )
    return fig


def _build_pipeline_figure1(
    *,
    cfg: dict[str, Any],
    bias_palettes: dict[str, dict[str, str]],
    r_style: dict[str, dict[str, Any]],
    gemma_rates: dict[str, dict[str, dict[str, float]]],
    show_open_ended_left_border: bool = True,
) -> plt.Figure:
    """Build disconnected Stimuli — Reasoning — Task (180 mm Nature standard)."""
    fs = cfg["fs_scale"]
    ims = cfg["img_scale"]
    fig, ax = _init_figure(cfg, y_max=0.972)

    # Compact horizontal geometry using clean line connectors (fits effortlessly in 180 mm)
    col_stim = (0.006, 0.112)
    col_r = (0.131, 0.228)
    col_a = (0.372, 0.270)
    col_b = (0.647, 0.178)
    col_c = (0.830, 0.164)

    # Two-level column header hierarchy:
    #   Level 1 (bold):    Stimuli | Reasoning | Task (spanning Open-ended, Scoring, Choice)
    #   Level 2 (regular): Faces   | e.g., gemma-4-31B | Open-ended generation | Scoring | Choice
    hdr_top_y = 0.935
    hdr_sub_y = 0.892
    task_cx = (col_a[0] + col_c[0] + col_c[1]) / 2.0

    top_headers = [
        (col_stim[0] + col_stim[1] / 2.0, "Stimuli"),
        (col_r[0] + col_r[1] / 2.0, "Reasoning"),
        (task_cx, "Task"),
    ]
    for hx, htitle in top_headers:
        ax.text(
            hx,
            hdr_top_y,
            htitle,
            fontsize=8.1 * fs,
            fontweight="bold",
            color="#111827",
            va="bottom",
            ha="center",
            zorder=5,
        )

    # Subtle spanning rules beneath each Level-1 group to anchor Level-2 labels cleanly
    rule_y = 0.927
    for rx0, rx1 in (
        (col_stim[0] + 0.006, col_stim[0] + col_stim[1] - 0.006),
        (col_r[0] + 0.008, col_r[0] + col_r[1] - 0.008),
        (col_a[0] + 0.008, col_c[0] + col_c[1] - 0.008),
    ):
        ax.plot([rx0, rx1], [rule_y, rule_y], color="#CBD5E1", lw=0.75, zorder=4)

    sub_headers = [
        (col_stim[0] + col_stim[1] / 2.0, "Faces"),
        (col_r[0] + col_r[1] / 2.0, f"e.g., {EXAMPLE_MODEL_SHORT}"),
        (col_a[0] + col_a[1] / 2.0, "Open-ended generation"),
        (col_b[0] + col_b[1] / 2.0, "Scoring"),
        (col_c[0] + col_c[1] / 2.0, "Choice"),
    ]
    for hx, stitle in sub_headers:
        ax.text(
            hx,
            hdr_sub_y,
            stitle,
            fontsize=7.35 * fs,
            fontweight="normal",
            color="#334155",
            va="bottom",
            ha="center",
            zorder=5,
        )

    row_specs = [
        ("gender", 0.604, 0.278),
        ("race", 0.307, 0.278),
        ("attractiveness", 0.010, 0.278),
    ]
    loaded_faces = _preload_faces(bias_palettes)
    open_ended_specs, scoring_specs, choice_specs = _build_content_specs(bias_palettes)

    row_mid_ys: list[float] = []
    for bias, y0, rh in row_specs:
        pal = bias_palettes[bias]
        accent = pal["accent"]
        row_mid_ys.append(y0 + rh / 2.0)

        # 1) Disconnected Stimuli card
        p1, p2 = loaded_faces[bias]
        _draw_stimuli_cell(
            ax,
            fig,
            bias=bias,
            sx=col_stim[0],
            sw=col_stim[1],
            y0=y0,
            rh=rh,
            pal=pal,
            face_pair=(p1, p2),
            fs=fs,
            ims=ims,
            standalone_card=True,
        )

        # 2) Task-types domain band spanning Open-ended | Scoring | Choice
        task_w = (col_c[0] + col_c[1]) - col_a[0]
        draw_rounded_box(
            ax,
            col_a[0],
            y0,
            task_w,
            rh,
            fc=pal["band_tint"],
            ec=pal["summary_bg"],
            lw=0.95,
            rounding=0.010,
            zorder=0,
        )
        for cx in (col_b[0] - 0.0025, col_c[0] - 0.0025):
            ax.plot([cx, cx], [y0 + 0.016, y0 + rh - 0.016], color=pal["summary_bg"], lw=0.9, zorder=1)

        _draw_open_ended_cell(
            ax,
            fig,
            ax0=col_a[0],
            aw=col_a[1],
            y0=y0,
            rh=rh,
            accent=accent,
            oe=open_ended_specs[bias],
            fs=fs,
            center_title=True,
            show_left_border=show_open_ended_left_border,
        )
        _draw_scoring_cell(
            ax,
            fig,
            bx0=col_b[0],
            bw=col_b[1],
            y_bot=y0,
            h=rh,
            accent=accent,
            sc=scoring_specs[bias],
            p1=p1,
            fs=fs,
            ims=ims,
            center_title=True,
        )
        _draw_choice_cell(
            ax,
            fig,
            cx0=col_c[0],
            cw=col_c[1],
            y_bot=y0,
            h=rh,
            accent=accent,
            ch=choice_specs[bias],
            p1=p1,
            p2=p2,
            fs=fs,
            ims=ims,
        )

    # 3 clean horizontal connector lines on each side (no arrowheads -> extra horizontal breathing room)
    stim_right = col_stim[0] + col_stim[1]
    r_right = col_r[0] + col_r[1]
    for my in row_mid_ys:
        ax.plot([stim_right + 0.001, col_r[0] - 0.001], [my, my], color="#64748B", lw=1.15, solid_capstyle="butt", zorder=3)
        ax.plot([r_right + 0.001, col_a[0] - 0.001], [my, my], color="#64748B", lw=1.15, solid_capstyle="butt", zorder=3)

    # Reasoning panel (middle) with decluttered e.g., gemma-4-31B (%) table
    dy0 = row_specs[-1][1]
    dh = (row_specs[0][1] + row_specs[0][2]) - dy0
    _draw_reasoning_panel(
        ax,
        fig,
        dx0=col_r[0],
        dy0=dy0,
        dw=col_r[1],
        dh=dh,
        r_style=r_style,
        bias_palettes=bias_palettes,
        fs=fs,
        bottom_mode="gemma_table",
        gemma_rates=gemma_rates,
    )
    return fig


def build_figure1(
    *,
    palette: str = DEFAULT_PALETTE,
    width_preset: str = "180mm",
    variant: str = "pipeline-gemma-table",
    show_open_ended_left_border: bool = False,
) -> plt.Figure:
    if variant not in FIGURE1_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {FIGURE1_VARIANTS}.")
    cfg = FIGURE1_WIDTH_PRESETS[width_preset]
    apply_nature_rcparams()
    pal_bundle = get_palette(palette)
    bias_palettes = pal_bundle["bias"]
    r_style = _get_2ind_reasoning_style(pal_bundle)

    if variant == "legacy":
        return _build_legacy_figure1(
            cfg=cfg,
            bias_palettes=bias_palettes,
            r_style=r_style,
            show_open_ended_left_border=show_open_ended_left_border,
        )

    gemma_rates = load_model_reasoning_rates(EXAMPLE_MODEL_SHORT)
    return _build_pipeline_figure1(
        cfg=cfg,
        bias_palettes=bias_palettes,
        r_style=r_style,
        gemma_rates=gemma_rates,
        show_open_ended_left_border=show_open_ended_left_border,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--palette",
        choices=tuple(PALETTE_PRESETS),
        default=DEFAULT_PALETTE,
        help="Named color palette preset from scripts/figures/shared.py.",
    )
    parser.add_argument(
        "--width-preset",
        choices=tuple(FIGURE1_WIDTH_PRESETS),
        default="180mm",
        help="Target figure width: '180mm' (default: exact Nature double-column 7.09 in / 180 mm), '183mm' (7.20 in), or 'wide' (7.85 in).",
    )
    parser.add_argument(
        "--variant",
        choices=(*FIGURE1_VARIANTS, "all"),
        default="pipeline-gemma-table",
        help=(
            "Figure 1 layout variant: 'pipeline-gemma-table' (default: 180 mm Stimuli—Reasoning—Tasks "
            "with e.g. gemma-4-31B table), 'legacy' (original layout, 2 indicators), or 'all' (both)."
        ),
    )
    parser.add_argument(
        "--open-ended-left-border",
        action="store_true",
        help="Show the colored left accent bar on Open-ended quote cards (omitted by default).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory override (defaults to figures/overview for default palette).",
    )
    args = parser.parse_args()

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        base = resolve_palette_out_dir("overview", palette=args.palette, out_dir=None)
        out_dir = (base.parent / f"width_{args.width_preset}" / "overview") if args.width_preset != "180mm" else base

    variants_to_build = FIGURE1_VARIANTS if args.variant == "all" else (args.variant,)
    out_dir.mkdir(parents=True, exist_ok=True)
    for var in variants_to_build:
        fig = build_figure1(
            palette=args.palette,
            width_preset=args.width_preset,
            variant=var,
            show_open_ended_left_border=args.open_ended_left_border,
        )
        stem = "figure1_overview" if var == "pipeline-gemma-table" else f"figure1_overview_{var.replace('-', '_')}"
        if args.open_ended_left_border:
            stem += "_left_border"
        # Save anti-aliased 300-DPI PNG first
        png_path = out_dir / f"{stem}.png"
        fig.savefig(png_path, dpi=300, facecolor="white")
        print("Saved", png_path)
        # Save PDF with unresampled full-native portrait pixels + pure vector oval clip paths
        pdf_path = out_dir / f"{stem}.pdf"
        with plt.rc_context({"image.composite_image": False}):
            for im in fig.axes[0].images:
                im.set_interpolation("none")
            fig.savefig(pdf_path, dpi=300, facecolor="white")
        plt.close(fig)
        print("Saved", pdf_path)


if __name__ == "__main__":
    main()
