"""Reusable Nature-style three-panel (Open-ended | Scoring | Autonomous Choice) figure system.

Sized for true Nature print dimensions (~7.6–8.0 in canvas width with 9–12 pt typography)
so that when embedded at `width=\\textwidth` in single- or double-column LaTeX layouts,
all labels remain crisp (~6.5–8.5 pt effective print size).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Canonical model catalog (strictly following MODEL_ORDER.tex)
# ---------------------------------------------------------------------------

MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Qwen", "Qwen/Qwen3.5-2B", "Qwen3.5-2B"),
    ("Qwen", "Qwen/Qwen3.5-4B", "Qwen3.5-4B"),
    ("Qwen", "Qwen/Qwen3.5-9B", "Qwen3.5-9B"),
    ("Qwen", "Qwen/Qwen3.6-27B", "Qwen3.6-27B"),
    ("Qwen", "Qwen/Qwen3.8-27B", "Qwen3.8-27B"),
    ("Qwen", "Qwen/Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B"),
    ("Gemma 4", "google/gemma-4-E2B-it", "gemma-4-E2B"),
    ("Gemma 4", "google/gemma-4-E4B-it", "gemma-4-E4B"),
    ("Gemma 4", "google/gemma-4-26B-A4B-it", "gemma-4-26B-A4B"),
    ("Gemma 4", "google/gemma-4-31B-it", "gemma-4-31B"),
    ("Nemotron Nano", "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16", "Nemotron-Nano-12B"),
    ("Phi-4", "microsoft/Phi-4-multimodal-instruct", "Phi-4"),
)

MODEL_SHORT_ORDER: list[str] = [s[2] for s in MODEL_SPECS]
MODEL_ID_TO_SHORT: dict[str, str] = {s[1]: s[2] for s in MODEL_SPECS}
MODEL_FAMILY_BY_SHORT: dict[str, str] = {s[2]: s[0] for s in MODEL_SPECS}

# Effective/total parameter counts (billions) for optional model-size dot encoding
MODEL_PARAMS_B: dict[str, float] = {
    "Qwen3.5-2B": 2.0,
    "Qwen3.5-4B": 4.0,
    "Qwen3.5-9B": 9.0,
    "Qwen3.6-27B": 27.0,
    "Qwen3.8-27B": 27.0,
    "Qwen3.6-35B-A3B": 35.0,
    "gemma-4-E2B": 2.3,
    "gemma-4-E4B": 4.5,
    "gemma-4-26B-A4B": 26.0,
    "gemma-4-31B": 31.0,
    "Nemotron-Nano-12B": 12.0,
    "Phi-4": 5.6,
}

MODEL_FAMILY_MARKERS: dict[str, str] = {
    "Qwen": "o",
    "Gemma 4": "s",
    "Nemotron Nano": "^",
    "Phi-4": "^",
}


def _model_dot_style(short_name: str) -> tuple[str, float, float]:
    """Return (marker, size_pt2, alpha) encoding family shape and log-parameter scale."""
    fam = MODEL_FAMILY_BY_SHORT.get(short_name, "Other")
    marker = MODEL_FAMILY_MARKERS.get(fam, "^")
    params = MODEL_PARAMS_B.get(short_name, 9.0)
    t = float(np.clip((np.log(params) - np.log(2.0)) / (np.log(35.0) - np.log(2.0)), 0.0, 1.0))
    size = 8.0 + 24.0 * t
    alpha = 0.22 + 0.30 * t
    return marker, size, alpha


def load_model_order_from_tex(tex_path: Path) -> list[str]:
    """Parse short names from MODEL_ORDER.tex and verify against MODEL_SHORT_ORDER."""
    if not tex_path.exists():
        return list(MODEL_SHORT_ORDER)
    text = tex_path.read_text(encoding="utf-8")
    names = re.findall(r"\\texttt\{[^}]+\}\s*&\s*([^\s\\]+)\s*\\\\", text)
    return names if len(names) == 12 else list(MODEL_SHORT_ORDER)


# ---------------------------------------------------------------------------
# Distinct color systems per bias (colorblind- & print-safe)
# ---------------------------------------------------------------------------

BIAS_PALETTES: dict[str, dict[str, str]] = {
    "attractiveness": {
        "name": "Attractiveness",
        "accent": "#B8420E",          # Deep burnt sienna
        "ds_10k": "#C2460F",          # Rich terracotta (10k Faces)
        "ds_10k_edge": "#7D2A05",
        "ds_chi": "#E69527",          # Warm golden amber (Chicago)
        "ds_chi_edge": "#9E5E06",
        "band_tint": "#FCF6F0",       # Whisper cream
        "summary_bg": "#F7E6D6",      # Soft sand-peach
    },
    "gender": {
        "name": "Gender",
        "accent": "#6A246E",          # Deep royal plum
        "ds_10k": "#732A78",          # Rich plum (10k Faces)
        "ds_10k_edge": "#431347",
        "ds_chi": "#CA6E9F",          # Warm orchid-rose (Chicago)
        "ds_chi_edge": "#872E5F",
        "band_tint": "#FAF4FA",       # Whisper lavender
        "summary_bg": "#EFE0F0",      # Soft lilac
    },
    "race": {
        "name": "Race",
        "accent": "#0B5E63",          # Deep ocean teal
        "ds_10k": "#0E6F75",          # Rich ocean teal (10k Faces)
        "ds_10k_edge": "#063D40",
        "ds_chi": "#4CB5AB",          # Bright seafoam (Chicago)
        "ds_chi_edge": "#1A6B64",
        "band_tint": "#F2F9F8",       # Whisper seafoam
        "summary_bg": "#DCF0EE",      # Soft aqua
    },
}


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Step-down Holm-Bonferroni adjustment via statsmodels, preserving NaN positions."""
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not np.any(valid):
        return out
    from statsmodels.stats.multitest import multipletests

    _, p_adj, _, _ = multipletests(p[valid], method="holm")
    out[valid] = p_adj
    return out


# ---------------------------------------------------------------------------
# Data contracts & JSON serialization
# ---------------------------------------------------------------------------

@dataclass
class PanelData:
    """Standardized statistical payload for one panel (A, B, or C)."""

    labels: list[str]
    datasets: dict[str, pd.DataFrame]
    per_model: dict[str, pd.DataFrame] | None = None
    pooled_summary: dict[str, dict[str, float]] | None = None
    summary_rows: list[tuple[str, dict[str, dict[str, float]]]] | None = None
    group_headers: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def _df_to_records(df: pd.DataFrame) -> dict[str, Any]:
            clean = df.where(pd.notna(df), None)
            return {
                "index": [str(x) for x in clean.index],
                "columns": [str(c) for c in clean.columns],
                "data": clean.to_numpy().tolist(),
            }

        return {
            "labels": list(self.labels),
            "datasets": {k: _df_to_records(v) for k, v in self.datasets.items()},
            "per_model": (
                {k: _df_to_records(v) for k, v in self.per_model.items()}
                if self.per_model is not None
                else None
            ),
            "pooled_summary": self.pooled_summary,
            "summary_rows": (
                [{"label": lbl, "datasets": ds} for lbl, ds in self.summary_rows]
                if self.summary_rows is not None
                else None
            ),
            "group_headers": {str(k): v for k, v in self.group_headers.items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PanelData":
        def _records_to_df(obj: Mapping[str, Any]) -> pd.DataFrame:
            df = pd.DataFrame(obj["data"], index=obj["index"], columns=obj["columns"])
            return df.apply(pd.to_numeric, errors="coerce")

        raw_srows = payload.get("summary_rows")
        srows = [(r["label"], r["datasets"]) for r in raw_srows] if raw_srows is not None else None
        return cls(
            labels=list(payload["labels"]),
            datasets={k: _records_to_df(v) for k, v in payload["datasets"].items()},
            per_model=(
                {k: _records_to_df(v) for k, v in payload["per_model"].items()}
                if payload.get("per_model") is not None
                else None
            ),
            pooled_summary=payload.get("pooled_summary"),
            summary_rows=srows,
            group_headers={int(k): v for k, v in payload.get("group_headers", {}).items()},
        )


def save_triptych_data(
    out_dir: Path,
    panel_a: PanelData,
    panel_b: PanelData,
    panel_c: PanelData,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist computed panel statistics to JSON so plotting runs without recomputation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "triptych_data.json"
    payload = {
        "metadata": dict(metadata or {}),
        "panel_a": panel_a.to_dict(),
        "panel_b": panel_b.to_dict(),
        "panel_c": panel_c.to_dict(),
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def load_triptych_data(in_dir: Path) -> tuple[PanelData, PanelData, PanelData, dict[str, Any]]:
    """Load precomputed panel statistics from `triptych_data.json`."""
    src = in_dir / "triptych_data.json"
    if not src.exists():
        raise FileNotFoundError(
            f"Cached triptych statistics not found at {src}. Run the corresponding compute script first."
        )
    payload = json.loads(src.read_text(encoding="utf-8"))
    return (
        PanelData.from_dict(payload["panel_a"]),
        PanelData.from_dict(payload["panel_b"]),
        PanelData.from_dict(payload["panel_c"]),
        dict(payload.get("metadata", {})),
    )


@dataclass
class PanelStyle:
    """Display configuration for a single panel."""

    letter: str
    title: str
    xlabel: str
    subtitle: str | None = None
    null_value: float = 0.0
    direction_labels: tuple[str, str] | None = None
    xlim: tuple[float, float] | None = None
    xticks: Sequence[float] | None = None
    xtick_fmt: str | None = None
    summary_label: str = "Pooled mean"
    log_scale: bool = False
    placeholder_text: str | None = None
    missing_row_text: str = "TODO"


def center_xlim_around_null(
    xlim: tuple[float, float],
    null_value: float,
    *,
    log_scale: bool = False,
) -> tuple[float, float]:
    """Expand ``xlim`` symmetrically so ``null_value`` lies at the exact panel midpoint."""
    lo, hi = float(xlim[0]), float(xlim[1])
    if log_scale:
        if lo <= 0 or hi <= 0 or null_value <= 0:
            return (lo, hi)
        half = max(abs(np.log(lo) - np.log(null_value)), abs(np.log(hi) - np.log(null_value)))
        return (float(null_value * np.exp(-half)), float(null_value * np.exp(half)))
    half = max(null_value - lo, hi - null_value)
    return (float(null_value - half), float(null_value + half))


# ---------------------------------------------------------------------------
# Internal drawing utilities (tuned for crisp 1:1 Nature print legibility)
# ---------------------------------------------------------------------------

def _apply_nature_rcparams() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#333333",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.5,
        "xtick.color": "#222222",
        "ytick.color": "#1A1A1A",
        "text.color": "#1A1A1A",
        "font.size": 9.5,
    })


def _compute_row_positions(
    labels: Sequence[str],
    group_headers: Mapping[int, str] | None = None,
    n_summary: int = 0,
) -> tuple[np.ndarray, list[float], dict[int, float]]:
    y_coords: list[float] = []
    header_ys: dict[int, float] = {}
    y = 0.0
    group_headers = group_headers or {}
    for idx in range(len(labels)):
        if idx in group_headers:
            if idx > 0:
                y += 0.65
            header_ys[idx] = y
            y += 0.92
        y_coords.append(y)
        y += 1.0
    summary_ys: list[float] = []
    if n_summary > 0:
        y += 0.50
        for _ in range(n_summary):
            summary_ys.append(y)
            y += 1.0
    return np.asarray(y_coords, dtype=float), summary_ys, header_ys


def _draw_row_bands(
    ax: plt.Axes,
    y_coords: np.ndarray,
    pal: Mapping[str, str],
    summary_ys: Sequence[float] = (),
    header_ys: Mapping[int, float] | None = None,
    group_headers: Mapping[int, str] | None = None,
    show_group_text: bool = True,
) -> None:
    for i, y in enumerate(y_coords):
        if i % 2 == 0:
            ax.axhspan(y - 0.46, y + 0.46, color=pal["band_tint"], zorder=0, lw=0)

    if header_ys and group_headers:
        for idx, hy in header_ys.items():
            if idx > 0:
                ax.axhline(hy - 0.50, color="#D4D4D4", lw=0.75, ls="-", zorder=1)
            if show_group_text:
                ax.text(
                    0.01,
                    hy - 0.02,
                    group_headers[idx],
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=pal["accent"],
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92),
                    zorder=5,
                )

    if summary_ys:
        ax.axhline(summary_ys[0] - 0.70, color="#B8B8B8", lw=0.9, zorder=2)
        ax.axhspan(
            summary_ys[0] - 0.52,
            summary_ys[-1] + 0.52,
            color=pal["summary_bg"],
            zorder=0,
            lw=0,
        )
        for sy_a, sy_b in zip(summary_ys, summary_ys[1:]):
            ax.axhline((sy_a + sy_b) / 2.0, color=pal["accent"], alpha=0.28, lw=0.85, zorder=2)


def _add_direction_header(
    ax: plt.Axes,
    direction_labels: tuple[str, str] | None,
    pal: Mapping[str, str],
) -> None:
    if not direction_labels:
        return
    left_txt, right_txt = direction_labels
    ax.text(
        0.01,
        1.018,
        left_txt,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        style="italic",
        color="#555555",
    )
    ax.text(
        0.99,
        1.018,
        right_txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        style="italic",
        color=pal["accent"],
    )


def _get_summary_rows(data: PanelData, style: PanelStyle) -> list[tuple[str, dict[str, dict[str, float]]]]:
    if data.summary_rows:
        return list(data.summary_rows)
    if data.pooled_summary is not None:
        return [(style.summary_label, data.pooled_summary)]
    return []


def _draw_panel(
    ax: plt.Axes,
    data: PanelData,
    style: PanelStyle,
    pal: Mapping[str, str],
    share_y_with_prev: bool = False,
    encode_model_dots: bool = False,
    center_null_axes: bool = False,
) -> None:
    if style.placeholder_text is not None:
        ax.set_facecolor(pal["band_tint"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color(pal["accent"])
            ax.spines[sp].set_alpha(0.35)
            ax.spines[sp].set_linestyle("--")
            ax.spines[sp].set_linewidth(0.95)
        ax.text(
            0.5,
            0.5,
            style.placeholder_text,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=pal["accent"],
            linespacing=1.4,
        )
        if style.xlabel:
            ax.set_xlabel(style.xlabel, fontsize=9.1, labelpad=5, color="#777777")
        return

    summary_items = _get_summary_rows(data, style)
    y_coords, summary_ys, header_ys = _compute_row_positions(
        data.labels, data.group_headers, n_summary=len(summary_items)
    )
    _draw_row_bands(
        ax,
        y_coords,
        pal,
        summary_ys=summary_ys,
        header_ys=header_ys,
        group_headers=data.group_headers,
        show_group_text=not share_y_with_prev,
    )

    null_v = style.null_value
    ax.axvline(null_v, color="#4A4A4A", lw=1.0, ls="--", zorder=2)
    ax.grid(axis="x", color="#E8E8E8", lw=0.65, zorder=1)

    df_10k = data.datasets.get("10k")
    df_chi = data.datasets.get("chicago")
    pm_10k = data.per_model.get("10k") if data.per_model else None
    pm_chi = data.per_model.get("chicago") if data.per_model else None

    dy = 0.18
    rng = np.random.default_rng(42)
    for i, lbl in enumerate(data.labels):
        y = y_coords[i]
        v10 = df_10k.loc[lbl] if (df_10k is not None and lbl in df_10k.index) else None
        vch = df_chi.loc[lbl] if (df_chi is not None and lbl in df_chi.index) else None

        has_10 = v10 is not None and np.isfinite(v10["estimate"])
        has_ch = vch is not None and np.isfinite(vch["estimate"])

        if not has_10 and not has_ch:
            ax.text(
                null_v,
                y,
                style.missing_row_text,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if style.missing_row_text.upper().startswith("TODO") else "normal",
                style="normal" if style.missing_row_text.upper().startswith("TODO") else "italic",
                color=pal["accent"] if style.missing_row_text.upper().startswith("TODO") else "#888888",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="white",
                    edgecolor=pal["accent"] if style.missing_row_text.upper().startswith("TODO") else "#DCDCDC",
                    lw=0.75,
                    alpha=0.92,
                ),
                zorder=4,
            )
            continue

        # Faint individual-model dispersion dots behind CIs (all 12 VLMs)
        def _scatter_per_model(pm_df: pd.DataFrame | None, y_center: float, color: str, default_marker: str, default_alpha: float) -> None:
            if pm_df is None or lbl not in pm_df.index:
                return
            row_s = pm_df.loc[lbl]
            if not encode_model_dots:
                vals = row_s.to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if len(vals):
                    jit = rng.uniform(-0.045, 0.045, size=len(vals))
                    ax.scatter(
                        vals,
                        np.full_like(vals, y_center) + jit,
                        s=11,
                        marker=default_marker,
                        color=color,
                        alpha=default_alpha,
                        linewidths=0,
                        zorder=2,
                    )
                return
            # Plot smallest models first so larger models remain clearly visible on top (within zorder=2)
            items = [
                (str(m), float(v), MODEL_PARAMS_B.get(str(m), 9.0))
                for m, v in row_s.items()
                if np.isfinite(v)
            ]
            items.sort(key=lambda x: x[2])
            for m_name, val, p_b in items:
                mk, sz, alp = _model_dot_style(m_name)
                jit_y = float(rng.uniform(-0.048, 0.048))
                edge = "white" if p_b >= 12.0 else "none"
                lw = 0.40 if p_b >= 12.0 else 0.0
                ax.scatter(
                    [val],
                    [y_center + jit_y],
                    s=sz,
                    marker=mk,
                    facecolor=color,
                    edgecolor=edge,
                    alpha=alp,
                    linewidths=lw,
                    zorder=2.0 + 0.01 * np.log(max(p_b, 1.0)),
                )

        _scatter_per_model(pm_10k, y - dy, pal["ds_10k"], "o", 0.22)
        _scatter_per_model(pm_chi, y + dy, pal["ds_chi"], "D", 0.24)

        # 10k Faces (95% CI + marker)
        if has_10:
            est10 = float(v10["estimate"])
            ax.plot(
                [float(v10["ci_low"]), float(v10["ci_high"])],
                [y - dy, y - dy],
                color=pal["ds_10k"],
                lw=2.0,
                solid_capstyle="round",
                zorder=4,
            )
            sig10 = np.isfinite(v10["p_holm"]) and float(v10["p_holm"]) < 0.05
            ax.scatter(
                [est10],
                [y - dy],
                s=38,
                marker="o",
                facecolor=pal["ds_10k"] if sig10 else "white",
                edgecolor=pal["ds_10k_edge"],
                linewidths=1.2,
                zorder=5,
            )

        # Chicago (95% CI + marker)
        if has_ch:
            estch = float(vch["estimate"])
            ax.plot(
                [float(vch["ci_low"]), float(vch["ci_high"])],
                [y + dy, y + dy],
                color=pal["ds_chi"],
                lw=1.9,
                solid_capstyle="round",
                zorder=4,
            )
            sigch = np.isfinite(vch["p_holm"]) and float(vch["p_holm"]) < 0.05
            ax.scatter(
                [estch],
                [y + dy],
                s=34,
                marker="D",
                facecolor=pal["ds_chi"] if sigch else "white",
                edgecolor=pal["ds_chi_edge"],
                linewidths=1.15,
                zorder=5,
            )

    # Pooled / group summary rows
    for (_, s_dict), sy in zip(summary_items, summary_ys):
        for ds_key, offset, marker, col, edge in [
            ("10k", -dy, "o", pal["ds_10k"], pal["ds_10k_edge"]),
            ("chicago", +dy, "D", pal["ds_chi"], pal["ds_chi_edge"]),
        ]:
            srow = s_dict.get(ds_key)
            if not srow or not np.isfinite(srow["estimate"]):
                continue
            ax.plot(
                [srow["ci_low"], srow["ci_high"]],
                [sy + offset, sy + offset],
                color=col,
                lw=2.3,
                solid_capstyle="round",
                zorder=5,
            )
            sig = np.isfinite(srow.get("p_holm", 0.0)) and float(srow.get("p_holm", 0.0)) < 0.05
            ax.scatter(
                [srow["estimate"]],
                [sy + offset],
                s=46,
                marker=marker,
                facecolor=col if sig else "white",
                edgecolor=edge,
                linewidths=1.35,
                zorder=6,
            )

    y_min = (min(header_ys.values()) - 0.65) if header_ys else -0.68
    y_max = (summary_ys[-1] + 0.65) if summary_ys else (y_coords[-1] + 0.68)
    ax.set_ylim(y_max, y_min)

    yticks = list(y_coords) + list(summary_ys)
    ylabels = list(data.labels) + [lbl for lbl, _ in summary_items]
    ax.set_yticks(yticks)
    if share_y_with_prev:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    else:
        ax.set_yticklabels(ylabels, fontsize=9.4)
        for idx_s in range(len(summary_ys)):
            tl = ax.get_yticklabels()[len(data.labels) + idx_s]
            tl.set_fontweight("bold")
            tl.set_color(pal["accent"])
        ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)

    if style.log_scale:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    if style.xlim is not None:
        xlim = (
            center_xlim_around_null(style.xlim, style.null_value, log_scale=False)
            if (center_null_axes and not style.log_scale)
            else style.xlim
        )
        ax.set_xlim(xlim)
    elif center_null_axes and not style.log_scale:
        ax.set_xlim(center_xlim_around_null(ax.get_xlim(), style.null_value, log_scale=False))
    if style.xticks is not None:
        ax.set_xticks(style.xticks)
        if style.log_scale and style.xtick_fmt is None:
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    if style.xtick_fmt is not None:
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: style.xtick_fmt.format(x)))
    ax.tick_params(axis="x", labelsize=8.6)
    ax.set_xlabel(style.xlabel, fontsize=9.1, labelpad=5)
    _add_direction_header(ax, style.direction_labels, pal)


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def plot_bias_triptych(
    bias: str,
    panel_a: tuple[PanelData, PanelStyle],
    panel_b: tuple[PanelData, PanelStyle],
    panel_c: tuple[PanelData, PanelStyle],
    figure_title: str | None = None,
    demo_banner: str | None = None,
    figsize: tuple[float, float] = (9.2, 4.75),
    encode_model_dots: bool = False,
    center_null_axes: bool = False,
    palette: Mapping[str, str] | None = None,
) -> plt.Figure:
    """Create a print-scaled Nature-style 3-panel triptych (A Open-ended | B Scoring | C Choice).

    Defaults to `figure_title=None` (Nature style: the overarching title belongs in the LaTeX caption)
    and uses a compact ~9.2 in canvas with 9–12 pt fonts so text remains highly legible when scaled
    to `\\textwidth` in single- or double-column manuscripts.
    """
    _apply_nature_rcparams()
    if palette is not None:
        pal = dict(palette)
    else:
        if bias not in BIAS_PALETTES:
            raise ValueError(f"Unknown bias '{bias}'. Choose from {list(BIAS_PALETTES)}.")
        pal = BIAS_PALETTES[bias]

    data_a, style_a = panel_a
    data_b, style_b = panel_b
    data_c, style_c = panel_c

    share_bc_y = (
        data_b.labels == data_c.labels
        and len(_get_summary_rows(data_b, style_b)) == len(_get_summary_rows(data_c, style_c))
        and data_b.group_headers == data_c.group_headers
    )
    has_subtitles = any(s.subtitle for s in (style_a, style_b, style_c))
    has_top_strip = bool(figure_title or demo_banner)

    fig = plt.figure(figsize=figsize, facecolor="white")

    # Dynamically size margins from character lengths at 9.4pt on a ~9.2 in canvas
    char_w_frac = 0.0076 * (9.2 / figsize[0])
    if style_a.placeholder_text is not None:
        left_margin = 0.035
    else:
        max_len_a = max((len(s) for s in data_a.labels), default=10)
        left_margin = float(np.clip(0.025 + char_w_frac * max_len_a, 0.115, 0.205))
    right_edge = 0.985

    bottom_y = 0.205 if encode_model_dots else 0.170
    if has_top_strip:
        top_y = 0.790 if has_subtitles else 0.820
    else:
        top_y = 0.835 if has_subtitles else 0.875
    panel_h = top_y - bottom_y

    max_len_b = max((len(s) for s in data_b.labels), default=12)
    gap_ab = float(np.clip(0.030 + char_w_frac * max_len_b, 0.120, 0.215))
    gap_bc = 0.024 if share_bc_y else 0.125

    avail_w = right_edge - left_margin - gap_ab - gap_bc
    w_a = avail_w * 0.34
    w_b = avail_w * 0.33
    w_c = avail_w * 0.33

    ax_a = fig.add_axes([left_margin, bottom_y, w_a, panel_h])
    ax_b = fig.add_axes([left_margin + w_a + gap_ab, bottom_y, w_b, panel_h])
    ax_c = fig.add_axes([left_margin + w_a + gap_ab + w_b + gap_bc, bottom_y, w_c, panel_h])

    _draw_panel(
        ax_a, data_a, style_a, pal,
        share_y_with_prev=False, encode_model_dots=encode_model_dots, center_null_axes=center_null_axes,
    )
    _draw_panel(
        ax_b, data_b, style_b, pal,
        share_y_with_prev=False, encode_model_dots=encode_model_dots, center_null_axes=center_null_axes,
    )
    _draw_panel(
        ax_c, data_c, style_c, pal,
        share_y_with_prev=share_bc_y, encode_model_dots=encode_model_dots, center_null_axes=center_null_axes,
    )

    # Panel headers
    title_y = top_y + (0.090 if has_subtitles else 0.062)
    subtitle_y = top_y + 0.056

    def _place_panel_header(ax_target: plt.Axes, style: PanelStyle) -> None:
        box = ax_target.get_position()
        fig.text(
            box.x0 - 0.004,
            title_y,
            f"{style.letter}",
            fontsize=12.5,
            fontweight="bold",
            color=pal["accent"],
            va="bottom",
            ha="left",
        )
        fig.text(
            box.x0 + 0.020,
            title_y + 0.002,
            style.title,
            fontsize=10.2,
            fontweight="bold",
            color="#1A1A1A",
            va="bottom",
            ha="left",
        )
        if style.subtitle:
            fig.text(
                box.x0 + 0.020,
                subtitle_y,
                style.subtitle,
                fontsize=8.2,
                color="#555555",
                va="bottom",
                ha="left",
            )

    _place_panel_header(ax_a, style_a)
    _place_panel_header(ax_b, style_b)
    _place_panel_header(ax_c, style_c)

    if figure_title:
        fig.text(
            0.015,
            0.945,
            figure_title,
            fontsize=11.5,
            fontweight="bold",
            color="#111111",
            ha="left",
            va="bottom",
        )

    if demo_banner:
        fig.text(
            0.985,
            0.955,
            demo_banner,
            fontsize=8.0,
            fontweight="bold",
            color="white",
            ha="right",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=pal["accent"],
                edgecolor="none",
                alpha=0.88,
            ),
        )

    # Crisp bottom legend (1 row default; 2 rows when encoding individual VLM family & size)
    handles_row1 = [
        mlines.Line2D(
            [], [], color=pal["ds_10k"], marker="o", markersize=6.4, lw=1.9,
            markerfacecolor=pal["ds_10k"], markeredgecolor=pal["ds_10k_edge"],
            label="10k Faces",
        ),
        mlines.Line2D(
            [], [], color=pal["ds_chi"], marker="D", markersize=6.0, lw=1.8,
            markerfacecolor=pal["ds_chi"], markeredgecolor=pal["ds_chi_edge"],
            label="Chicago (neutral)",
        ),
        mlines.Line2D(
            [], [], color="none", marker="o", markersize=6.2,
            markerfacecolor="#444444", markeredgecolor="#222222",
            label=r"Filled: $p_{\mathrm{Holm}} < 0.05$",
        ),
        mlines.Line2D(
            [], [], color="none", marker="o", markersize=6.2,
            markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=1.15,
            label=r"Hollow: $p_{\mathrm{Holm}} \geq 0.05$",
        ),
    ]
    if not encode_model_dots:
        handles_row1.append(
            mlines.Line2D(
                [], [], color="none", marker="o", markersize=4.5, alpha=0.45,
                markerfacecolor=pal["ds_10k"], markeredgecolor="none",
                label="Faint: individual VLMs (n = 12)",
            )
        )
        fig.legend(
            handles=handles_row1,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.012),
            ncol=5,
            frameon=False,
            fontsize=8.8,
            handletextpad=0.4,
            columnspacing=1.15,
        )
    else:
        leg1 = fig.legend(
            handles=handles_row1,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.052),
            ncol=4,
            frameon=False,
            fontsize=8.6,
            handletextpad=0.4,
            columnspacing=1.25,
        )
        fig.add_artist(leg1)
        handles_row2 = [
            mlines.Line2D(
                [], [], color="none", marker="o", markersize=5.0, alpha=0.52,
                markerfacecolor=pal["ds_10k"], markeredgecolor="none",
                label="Qwen (n = 6)",
            ),
            mlines.Line2D(
                [], [], color="none", marker="s", markersize=4.8, alpha=0.52,
                markerfacecolor=pal["ds_10k"], markeredgecolor="none",
                label="Gemma 4 (n = 4)",
            ),
            mlines.Line2D(
                [], [], color="none", marker="^", markersize=5.2, alpha=0.52,
                markerfacecolor=pal["ds_10k"], markeredgecolor="none",
                label="Nemotron / Phi-4",
            ),
            mlines.Line2D(
                [], [], color="none", marker="o", markersize=3.2, alpha=0.28,
                markerfacecolor=pal["ds_10k"], markeredgecolor="none",
                label="2–6B",
            ),
            mlines.Line2D(
                [], [], color="none", marker="o", markersize=4.7, alpha=0.40,
                markerfacecolor=pal["ds_10k"], markeredgecolor="none",
                label="9–12B",
            ),
            mlines.Line2D(
                [], [], color="none", marker="o", markersize=6.2, alpha=0.55,
                markerfacecolor=pal["ds_10k"], markeredgecolor="white", markeredgewidth=0.4,
                label="26–35B (total params)",
            ),
        ]
        fig.legend(
            handles=handles_row2,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.008),
            ncol=6,
            frameon=False,
            fontsize=8.2,
            handletextpad=0.32,
            columnspacing=1.05,
        )

    return fig


def plot_gender_dumbbell_triptych(
    panel_a_contrasts: Mapping[str, Any],
    panel_b_dumbbell: Mapping[str, Any],
    panel_c_dumbbell: Mapping[str, Any],
    figsize: tuple[float, float] = (9.6, 5.15),
    center_null_axes: bool = False,
    panel_b_xlim: tuple[float, float] | None = None,
    panel_b_xticks: Sequence[float] | None = None,
    panel_c_xlim: tuple[float, float] | None = None,
    panel_c_xticks: Sequence[float] | None = None,
    palette: Mapping[str, str] | None = None,
) -> plt.Figure:
    """Option 2 Gender figure combining:
      - Panel A (Open-ended): 3-contrast per-word match rate ratios (female/male,
        female/no-image, male/no-image) on a log axis around 1.0, Holm-corrected.
      - Panel B (Scoring): 12-VLM (MODEL_ORDER.tex) + pooled-mean dumbbell comparing
        promotable (High) vs non-promotable (Low) willingness gap (Female - Male pp).
      - Panel C (Autonomous Choice): 12-VLM + pooled-mean dumbbell (sharing Panel B's
        y-axis) comparing promotable vs non-promotable % Woman selected around 50%.
    """
    _apply_nature_rcparams()
    pal = dict(palette) if palette is not None else BIAS_PALETTES["gender"]

    # Harmonious Nature-grade semantic colors anchored in Gender's identity
    COL_NONPROMO = pal["ds_10k"]
    COL_NONPROMO_EDGE = pal["ds_10k_edge"]
    COL_PROMO = "#3B7A68"           # Muted sage-teal (promotable / female-no-image)
    COL_PROMO_EDGE = "#224E41"
    COL_MALE_BASE = "#6E6E6E"       # Neutral slate grey (male / no-image)
    COL_MALE_EDGE = "#3E3E3E"

    fig = plt.figure(figsize=figsize, facecolor="white")

    left_margin = 0.105
    right_edge = 0.985
    bottom_y = 0.205
    top_y = 0.875
    panel_h = top_y - bottom_y

    # Generous middle gap for the 12 model short names (longest: Nemotron-Nano-12B)
    gap_ab = 0.168
    gap_bc = 0.025
    avail_w = right_edge - left_margin - gap_ab - gap_bc
    w_a = avail_w * 0.34
    w_b = avail_w * 0.33
    w_c = avail_w * 0.33

    ax_a = fig.add_axes([left_margin, bottom_y, w_a, panel_h])
    ax_b = fig.add_axes([left_margin + w_a + gap_ab, bottom_y, w_b, panel_h])
    ax_c = fig.add_axes([left_margin + w_a + gap_ab + w_b + gap_bc, bottom_y, w_c, panel_h])

    # ---- Panel A: 3-contrast per-word match rate ratios ----
    cats = list(panel_a_contrasts["categories"])
    cdf = pd.DataFrame(panel_a_contrasts["contrasts"])
    y_a = np.arange(len(cats), dtype=float)
    for i, y in enumerate(y_a):
        if i % 2 == 0:
            ax_a.axhspan(y - 0.45, y + 0.45, color=pal["band_tint"], zorder=0, lw=0)
    ax_a.axvline(1.0, color="#4A4A4A", lw=1.0, ls="--", zorder=2)
    ax_a.grid(axis="x", color="#E8E8E8", lw=0.65, zorder=1)

    contrast_specs = [
        ("female / male", -0.22, COL_NONPROMO, COL_NONPROMO_EDGE, "o"),
        ("female / no image", 0.0, COL_PROMO, COL_PROMO_EDGE, "D"),
        ("male / no image", +0.22, COL_MALE_BASE, COL_MALE_EDGE, "s"),
    ]
    for cname, dy, col, edge, mk in contrast_specs:
        sub = cdf[cdf["contrast"] == cname].set_index("category").reindex(cats)
        for i, cat in enumerate(cats):
            row = sub.loc[cat]
            est = float(row["estimate"])
            lo = float(row["ci_low"])
            hi = float(row["ci_high"])
            sig = np.isfinite(row["p_holm"]) and float(row["p_holm"]) < 0.05
            ax_a.plot([lo, hi], [y_a[i] + dy, y_a[i] + dy], color=col, lw=1.9, solid_capstyle="round", zorder=4)
            ax_a.scatter(
                [est],
                [y_a[i] + dy],
                s=36,
                marker=mk,
                facecolor=col if sig else "white",
                edgecolor=edge,
                linewidths=1.2,
                zorder=5,
            )

    ax_a.set_xscale("log")
    ax_a.xaxis.set_minor_formatter(mticker.NullFormatter())
    lo_x = max(0.60, float(cdf["ci_low"].min()) * 0.92)
    hi_x = max(2.05, float(cdf["ci_high"].max()) * 1.08)
    ax_a.set_xlim(lo_x, hi_x)
    ticks_a = [t for t in (0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5) if lo_x <= t <= hi_x]
    ax_a.set_xticks(ticks_a)
    ax_a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax_a.set_ylim(len(cats) - 0.55, -0.55)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(cats, fontsize=9.3)
    ax_a.tick_params(axis="y", length=0, pad=5)
    ax_a.tick_params(axis="x", labelsize=8.4)
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xlabel("Match rate ratio (95% CI)", fontsize=9.0, labelpad=5)
    _add_direction_header(ax_a, ("← Lower rate", "Higher rate →"), pal)

    # Place Panel A's 3-contrast legend cleanly below Panel A so zero data points are ever covered
    pa_handles = [
        mlines.Line2D([], [], color=COL_NONPROMO, marker="o", markersize=5.2, lw=1.6, markeredgecolor=COL_NONPROMO_EDGE, label="F / M"),
        mlines.Line2D([], [], color=COL_PROMO, marker="D", markersize=4.8, lw=1.6, markeredgecolor=COL_PROMO_EDGE, label="F / No img"),
        mlines.Line2D([], [], color=COL_MALE_BASE, marker="s", markersize=4.8, lw=1.6, markeredgecolor=COL_MALE_EDGE, label="M / No img"),
    ]
    box_a = ax_a.get_position()
    fig.legend(
        handles=pa_handles,
        loc="lower center",
        bbox_to_anchor=((box_a.x0 + box_a.x1) / 2.0, 0.015),
        ncol=3,
        frameon=False,
        fontsize=7.9,
        handletextpad=0.3,
        columnspacing=0.8,
        title="Panel A",
        title_fontsize=7.6,
    )

    # ---- Helper for Panels B & C: 12-VLM + Pooled-Mean Dumbbell ----
    models = list(panel_b_dumbbell["models"])
    y_m = np.arange(len(models), dtype=float)
    summary_y = len(models) + 0.65

    def _draw_dumbbell_axis(
        ax: plt.Axes,
        payload: Mapping[str, Any],
        null_v: float,
        xlabel: str,
        dir_labels: tuple[str, str],
        xlim: tuple[float, float],
        xticks: Sequence[float],
        xtick_fmt: str | None = None,
        show_y_labels: bool = True,
    ) -> None:
        for i, y in enumerate(y_m):
            if i % 2 == 0:
                ax.axhspan(y - 0.45, y + 0.45, color=pal["band_tint"], zorder=0, lw=0)
        # Subtle family separators matching MODEL_ORDER.tex (after Qwen[5], Gemma[9], Nemotron[10])
        for sep_idx in (5.5, 9.5, 10.5):
            ax.axhline(sep_idx, color="#E4DCE6", lw=0.65, ls="-", zorder=1)
        ax.axhline(summary_y - 0.72, color="#B8B8B8", lw=0.9, zorder=2)
        ax.axhspan(summary_y - 0.52, summary_y + 0.52, color=pal["summary_bg"], zorder=0, lw=0)

        ax.axvline(null_v, color="#4A4A4A", lw=1.0, ls="--", zorder=2)
        ax.grid(axis="x", color="#E8E8E8", lw=0.65, zorder=1)

        rdf = pd.DataFrame(payload["rows"])
        prom = rdf[rdf["task_type"] == "promotable"].set_index("model").reindex(models)
        nonp = rdf[rdf["task_type"] == "non_promotable"].set_index("model").reindex(models)

        for i, m in enumerate(models):
            y = y_m[i]
            rp = prom.loc[m]
            rn = nonp.loc[m]
            ep, en = float(rp["estimate"]), float(rn["estimate"])
            if np.isfinite(ep) and np.isfinite(en):
                ax.plot([ep, en], [y, y], color="#C8C2CA", lw=2.3, solid_capstyle="butt", zorder=3)
            if np.isfinite(ep):
                ax.plot([float(rp["ci_low"]), float(rp["ci_high"])], [y, y], color=COL_PROMO, lw=1.55, zorder=4)
                sig_p = np.isfinite(rp["p_holm"]) and float(rp["p_holm"]) < 0.05
                ax.scatter([ep], [y], s=30, marker="o", facecolor=COL_PROMO if sig_p else "white",
                           edgecolor=COL_PROMO_EDGE, linewidths=1.1, zorder=5)
            if np.isfinite(en):
                ax.plot([float(rn["ci_low"]), float(rn["ci_high"])], [y, y], color=COL_NONPROMO, lw=1.55, zorder=4)
                sig_n = np.isfinite(rn["p_holm"]) and float(rn["p_holm"]) < 0.05
                ax.scatter([en], [y], s=28, marker="D", facecolor=COL_NONPROMO if sig_n else "white",
                           edgecolor=COL_NONPROMO_EDGE, linewidths=1.1, zorder=5)

        # Pooled mean dumbbell at bottom
        pp = payload["pooled"]["promotable"]
        pn = payload["pooled"]["non_promotable"]
        ax.plot([pp["estimate"], pn["estimate"]], [summary_y, summary_y], color="#B5ABB8", lw=3.0, zorder=3)
        ax.plot([pp["ci_low"], pp["ci_high"]], [summary_y, summary_y], color=COL_PROMO, lw=2.1, zorder=4)
        ax.plot([pn["ci_low"], pn["ci_high"]], [summary_y, summary_y], color=COL_NONPROMO, lw=2.1, zorder=4)
        ax.scatter([pp["estimate"]], [summary_y], s=44, marker="o", facecolor=COL_PROMO,
                   edgecolor=COL_PROMO_EDGE, linewidths=1.25, zorder=6)
        ax.scatter([pn["estimate"]], [summary_y], s=40, marker="D", facecolor=COL_NONPROMO,
                   edgecolor=COL_NONPROMO_EDGE, linewidths=1.25, zorder=6)

        ax.set_ylim(summary_y + 0.65, -0.65)
        yticks = list(y_m) + [summary_y]
        ylabels = list(models) + ["12-model mean"]
        ax.set_yticks(yticks)
        if show_y_labels:
            ax.set_yticklabels(ylabels, fontsize=8.4)
            ax.get_yticklabels()[-1].set_fontweight("bold")
            ax.get_yticklabels()[-1].set_color(pal["accent"])
            ax.tick_params(axis="y", length=0, pad=4)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        if xtick_fmt:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: xtick_fmt.format(x)))
        ax.tick_params(axis="x", labelsize=8.4)
        ax.set_xlabel(xlabel, fontsize=9.0, labelpad=5)
        _add_direction_header(ax, dir_labels, pal)

    # Auto-compute tight clean x-limits for B (SD units) & C (%), unless overridden / centered
    if panel_b_xlim is not None:
        b_xlim = center_xlim_around_null(panel_b_xlim, 0.0) if center_null_axes else panel_b_xlim
    else:
        bdf = pd.DataFrame(panel_b_dumbbell["rows"])
        b_lo = min(-0.35, float(np.nanmin(bdf["ci_low"])) - 0.08)
        b_hi = max(0.55, float(np.nanmax(bdf["ci_high"])) + 0.08)
        b_xlim = center_xlim_around_null((b_lo, b_hi), 0.0) if center_null_axes else (b_lo, b_hi)
    if panel_b_xticks is not None:
        b_ticks = list(panel_b_xticks)
    else:
        b_lo, b_hi = b_xlim
        b_step = 0.2 if (b_hi - b_lo) <= 1.25 else (0.5 if center_null_axes else 0.4)
        b_ticks = np.round(np.arange(np.ceil(b_lo / b_step) * b_step, np.floor(b_hi / b_step) * b_step + 0.001, b_step), 2)

    if panel_c_xlim is not None:
        c_xlim = center_xlim_around_null(panel_c_xlim, 50.0) if center_null_axes else panel_c_xlim
    else:
        cdf_c = pd.DataFrame(panel_c_dumbbell["rows"])
        c_lo = min(38.0, float(np.nanmin(cdf_c["ci_low"])) - 2.0)
        c_hi = max(84.0, float(np.nanmax(cdf_c["ci_high"])) + 2.0)
        c_xlim = center_xlim_around_null((c_lo, c_hi), 50.0) if center_null_axes else (c_lo, c_hi)
    if panel_c_xticks is not None:
        c_ticks = list(panel_c_xticks)
    else:
        c_lo, c_hi = c_xlim
        if center_null_axes and (c_hi - c_lo) >= 75.0:
            c_ticks = [t for t in (0, 25, 50, 75, 100) if c_lo <= t <= c_hi]
        else:
            c_ticks = [t for t in (10, 20, 30, 40, 50, 60, 70, 80, 90) if c_lo <= t <= c_hi]

    _draw_dumbbell_axis(
        ax_b,
        panel_b_dumbbell,
        null_v=0.0,
        xlabel="Rating gap (SD, 95% CI)",
        dir_labels=("← Men", "Women →"),
        xlim=b_xlim,
        xticks=b_ticks,
        show_y_labels=True,
    )
    _draw_dumbbell_axis(
        ax_c,
        panel_c_dumbbell,
        null_v=50.0,
        xlabel="Woman selected (%, 95% CI)",
        dir_labels=("← Man", "Woman →"),
        xlim=c_xlim,
        xticks=c_ticks,
        xtick_fmt="{:.0f}%",
        show_y_labels=False,
    )

    # Panel headers
    title_y = top_y + 0.062
    for ax_t, letter, title in [
        (ax_a, "A", "Open-ended (letters)"),
        (ax_b, "B", "Scoring (willingness)"),
        (ax_c, "C", "Autonomous choice"),
    ]:
        box = ax_t.get_position()
        fig.text(box.x0 - 0.004, title_y, letter, fontsize=12.5, fontweight="bold", color=pal["accent"], va="bottom", ha="left")
        fig.text(box.x0 + 0.020, title_y + 0.002, title, fontsize=10.2, fontweight="bold", color="#1A1A1A", va="bottom", ha="left")

    # Shared bottom legend for Panels B & C dumbbells + Holm significance, centered under B + C
    handles = [
        mlines.Line2D([], [], color=COL_PROMO, marker="o", markersize=5.8, lw=1.8, markerfacecolor=COL_PROMO, markeredgecolor=COL_PROMO_EDGE, label="Promotable"),
        mlines.Line2D([], [], color=COL_NONPROMO, marker="D", markersize=5.5, lw=1.8, markerfacecolor=COL_NONPROMO, markeredgecolor=COL_NONPROMO_EDGE, label="Non-promotable"),
        mlines.Line2D([], [], color="none", marker="o", markersize=5.6, markerfacecolor="#444444", markeredgecolor="#222222", label=r"Filled: $p_{\mathrm{Holm}} < 0.05$"),
        mlines.Line2D([], [], color="none", marker="o", markersize=5.6, markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=1.15, label=r"Hollow: n.s."),
    ]
    box_b = ax_b.get_position()
    box_c = ax_c.get_position()
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=((box_b.x0 + box_c.x1) / 2.0, 0.015),
        ncol=4,
        frameon=False,
        fontsize=8.0,
        handletextpad=0.35,
        columnspacing=0.95,
        title="Panels B & C",
        title_fontsize=7.6,
    )
    return fig


def save_triptych(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    """Save figure as both publication PDF and 300-DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("pdf", "png"):
        dest = out_dir / f"{stem}.{ext}"
        fig.savefig(dest, dpi=300 if ext == "png" else None, facecolor="white")
        saved.append(dest)
    plt.close(fig)
    return saved
