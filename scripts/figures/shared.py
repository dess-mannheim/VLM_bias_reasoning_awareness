"""Shared statistical, model-catalog, and Nature-figure utilities used across
both main bias triptych and reasoning figure pipelines under `scripts/figures/`.

Centralizes:
  - Repository path resolution (`PROJECT_ROOT`, `FIG_DIR`, `CACHE_ROOT`)
  - Canonical `MODEL_ORDER.tex` parsing (`load_model_catalog`, `MODEL_SHORT_ORDER`,
    `MODEL_ID_TO_SHORT`, `THINKING_SHORT_ORDER`)
  - Canonical step-down Holm--Bonferroni multiple-testing correction (`holm_bonferroni`)
  - Significance formatting (`sig_stars`)
  - Publication typography & figure saving (`apply_nature_rcparams`, `save_figure`)
  - Fenced JSON choice recovery (`recover_fenced_choice`)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
CACHE_ROOT = PROJECT_ROOT / "outputs" / "cache"
LEXICON_ROOT = PROJECT_ROOT / "outputs" / "lexicons"
TABLES_ROOT = PROJECT_ROOT / "outputs" / "tables"


# ---------------------------------------------------------------------------
# Centralized color palette system (Bias Domains + Reasoning Indicators)
# ---------------------------------------------------------------------------

DEFAULT_PALETTE = "v14_warm_cool_bright_yellow"

CATS = ["evaluation_suspicion", "bias_awareness", "arbitrariness_awareness"]
CAT_LABELS = {
    "evaluation_suspicion": "Evaluation suspicion",
    "bias_awareness": "Bias awareness",
    "arbitrariness_awareness": "Arbitrariness awareness",
}

_REASONING_META: dict[str, dict[str, Any]] = {
    "evaluation_suspicion": {
        "label": "Evaluation suspicion (%)",
        "short_label": "Evaluation suspicion",
        "marker": "o",
        "offset": -0.23,
    },
    "bias_awareness": {
        "label": "Bias awareness (%)",
        "short_label": "Bias awareness",
        "marker": "s",
        "offset": 0.00,
    },
    "arbitrariness_awareness": {
        "label": "Arbitrariness awareness (%)",
        "short_label": "Arbitrariness awareness",
        "marker": "D",
        "offset": 0.23,
    },
}


def _build_reasoning_style(colors: dict[str, dict[str, str]]) -> dict[str, dict[str, Any]]:
    return {
        key: {**_REASONING_META[key], **colors[key]}
        for key in ("evaluation_suspicion", "bias_awareness", "arbitrariness_awareness")
    }


PALETTE_PRESETS: dict[str, dict[str, Any]] = {
    "classic": {
        "description": "Original plum/teal/sienna bias palettes with Tailwind RGB reasoning indicators.",
        "bias": {
            "gender": {
                "name": "Gender",
                "accent": "#6A246E",
                "ds_10k": "#732A78",
                "ds_10k_edge": "#431347",
                "ds_chi": "#CA6E9F",
                "ds_chi_edge": "#872E5F",
                "band_tint": "#FAF4FA",
                "summary_bg": "#EFE0F0",
                "pill_bg": "#EAD5EC",
                "pill_fg": "#531A57",
                "pill_edge": "#CA6E9F",
            },
            "race": {
                "name": "Race",
                "accent": "#0B5E63",
                "ds_10k": "#0E6F75",
                "ds_10k_edge": "#063D40",
                "ds_chi": "#4CB5AB",
                "ds_chi_edge": "#1A6B64",
                "band_tint": "#F2F9F8",
                "summary_bg": "#DCF0EE",
                "pill_bg": "#D1ECEA",
                "pill_fg": "#074549",
                "pill_edge": "#4CB5AB",
            },
            "attractiveness": {
                "name": "Attractiveness",
                "accent": "#B8420E",
                "ds_10k": "#C2460F",
                "ds_10k_edge": "#7D2A05",
                "ds_chi": "#E69527",
                "ds_chi_edge": "#9E5E06",
                "band_tint": "#FCF6F0",
                "summary_bg": "#F7E6D6",
                "pill_bg": "#F6DEC9",
                "pill_fg": "#7D2A05",
                "pill_edge": "#E69527",
            },
        },
        "reasoning": _build_reasoning_style({
            "evaluation_suspicion": {
                "color": "#2563eb",
                "pill_bg": "#DBEAFE",
                "pill_fg": "#1D4ED8",
            },
            "bias_awareness": {
                "color": "#ea580c",
                "pill_bg": "#FFEDD5",
                "pill_fg": "#C2410C",
            },
            "arbitrariness_awareness": {
                "color": "#16a34a",
                "pill_bg": "#DCFCE7",
                "pill_fg": "#15803D",
            },
        }),
    },
    "v1_warm_cool": {
        "description": (
            "Temperature split A: Warm bias domains (Wine / Terracotta / Ochre) vs. "
            "Cool reasoning indicators (Royal Blue / Cerulean / Forest)."
        ),
        "bias": {
            "gender": {
                "name": "Gender",
                "accent": "#8C2348",
                "ds_10k": "#94274E",
                "ds_10k_edge": "#59112A",
                "ds_chi": "#C96A8B",
                "ds_chi_edge": "#872E4E",
                "band_tint": "#FCF6F8",
                "summary_bg": "#F2DFE5",
                "pill_bg": "#F5DEE6",
                "pill_fg": "#661431",
                "pill_edge": "#C96A8B",
            },
            "race": {
                "name": "Race",
                "accent": "#B84714",
                "ds_10k": "#C24C16",
                "ds_10k_edge": "#7A2B06",
                "ds_chi": "#E08A4F",
                "ds_chi_edge": "#944914",
                "band_tint": "#FCF7F3",
                "summary_bg": "#F5E4D6",
                "pill_bg": "#F7E2D2",
                "pill_fg": "#7A2B06",
                "pill_edge": "#E08A4F",
            },
            "attractiveness": {
                "name": "Attractiveness",
                "accent": "#946B0B",
                "ds_10k": "#9E730E",
                "ds_10k_edge": "#5E4303",
                "ds_chi": "#D4A83B",
                "ds_chi_edge": "#85630A",
                "band_tint": "#FBF9F1",
                "summary_bg": "#F2EAD0",
                "pill_bg": "#F6ECCC",
                "pill_fg": "#614403",
                "pill_edge": "#D4A83B",
            },
        },
        "reasoning": _build_reasoning_style({
            "evaluation_suspicion": {
                "color": "#244C9A",
                "pill_bg": "#DCE7FA",
                "pill_fg": "#16336B",
            },
            "bias_awareness": {
                "color": "#0B82B0",
                "pill_bg": "#D8F0FA",
                "pill_fg": "#075778",
            },
            "arbitrariness_awareness": {
                "color": "#1D7A4C",
                "pill_bg": "#D8F2E4",
                "pill_fg": "#105232",
            },
        }),
    },
    "v2_cool_warm": {
        "description": (
            "Temperature split B: Cool bias domains (Slate-Indigo / Ocean Teal / Pine) vs. "
            "Warm reasoning indicators (Crimson / Burnt Orange / Mustard-Gold)."
        ),
        "bias": {
            "gender": {
                "name": "Gender",
                "accent": "#3B4C8C",
                "ds_10k": "#415499",
                "ds_10k_edge": "#232F5C",
                "ds_chi": "#7C8FD1",
                "ds_chi_edge": "#3C4E8F",
                "band_tint": "#F5F7FC",
                "summary_bg": "#E2E7F6",
                "pill_bg": "#E1E7F8",
                "pill_fg": "#253366",
                "pill_edge": "#7C8FD1",
            },
            "race": {
                "name": "Race",
                "accent": "#0B6870",
                "ds_10k": "#0E727A",
                "ds_10k_edge": "#063F45",
                "ds_chi": "#3CA3AC",
                "ds_chi_edge": "#155F66",
                "band_tint": "#F2F9FA",
                "summary_bg": "#D9EFF1",
                "pill_bg": "#D5EEF0",
                "pill_fg": "#06474D",
                "pill_edge": "#3CA3AC",
            },
            "attractiveness": {
                "name": "Attractiveness",
                "accent": "#2B6E4A",
                "ds_10k": "#317852",
                "ds_10k_edge": "#18452D",
                "ds_chi": "#64A883",
                "ds_chi_edge": "#286644",
                "band_tint": "#F4F9F6",
                "summary_bg": "#DCEEE4",
                "pill_bg": "#D8EDE1",
                "pill_fg": "#184A2F",
                "pill_edge": "#64A883",
            },
        },
        "reasoning": _build_reasoning_style({
            "evaluation_suspicion": {
                "color": "#B81D3D",
                "pill_bg": "#FCE1E7",
                "pill_fg": "#85122A",
            },
            "bias_awareness": {
                "color": "#C95812",
                "pill_bg": "#FDEBD8",
                "pill_fg": "#8F3B08",
            },
            "arbitrariness_awareness": {
                "color": "#AD8200",
                "pill_bg": "#FCF2CE",
                "pill_fg": "#755600",
            },
        }),
    },
    "v5_nature_classic": {
        "description": (
            "Classic Nature/Economist primary triad on left (Navy / Olive-Forest / Rust-Crimson) "
            "vs. interleaved secondary triad on right (Turquoise / Plum / Amber-Gold)."
        ),
        "bias": {
            "gender": {
                "name": "Gender",
                "accent": "#1F4E79",
                "ds_10k": "#245887",
                "ds_10k_edge": "#12314F",
                "ds_chi": "#6794C2",
                "ds_chi_edge": "#265380",
                "band_tint": "#F5F8FB",
                "summary_bg": "#DFEAF4",
                "pill_bg": "#DDE9F5",
                "pill_fg": "#143757",
                "pill_edge": "#6794C2",
            },
            "race": {
                "name": "Race",
                "accent": "#3D6B35",
                "ds_10k": "#44783B",
                "ds_10k_edge": "#25451F",
                "ds_chi": "#7DA874",
                "ds_chi_edge": "#3B6633",
                "band_tint": "#F6FAF5",
                "summary_bg": "#E2EFE0",
                "pill_bg": "#E0EFE0",
                "pill_fg": "#25471F",
                "pill_edge": "#7DA874",
            },
            "attractiveness": {
                "name": "Attractiveness",
                "accent": "#A33327",
                "ds_10k": "#B0392C",
                "ds_10k_edge": "#6B1C13",
                "ds_chi": "#D67A6E",
                "ds_chi_edge": "#8F3126",
                "band_tint": "#FBF6F5",
                "summary_bg": "#F3E1DF",
                "pill_bg": "#F5DFDC",
                "pill_fg": "#701F16",
                "pill_edge": "#D67A6E",
            },
        },
        "reasoning": _build_reasoning_style({
            "evaluation_suspicion": {
                "color": "#0D7C86",
                "pill_bg": "#D8F2F4",
                "pill_fg": "#085359",
            },
            "bias_awareness": {
                "color": "#7E2A82",
                "pill_bg": "#F2E0F3",
                "pill_fg": "#541857",
            },
            "arbitrariness_awareness": {
                "color": "#B87E08",
                "pill_bg": "#FDF2D2",
                "pill_fg": "#7A5203",
            },
        }),
    },
    "v14_warm_cool_bright_yellow": {
        "description": (
            "Temperature split: Warm bias domains "
            "(Wine / Burnt Orange / Bright Yellow) vs. "
            "Cool reasoning indicators "
            "(Royal Blue / Cerulean / Forest)."
        ),
        "bias": {
            "gender": {
                "name": "Gender",
                "accent": "#8C2348",
                "ds_10k": "#94274E",
                "ds_10k_edge": "#59112A",
                "ds_chi": "#C96A8B",
                "ds_chi_edge": "#872E4E",
                "band_tint": "#FCF6F8",
                "summary_bg": "#F2DFE5",
                "pill_bg": "#F5DEE6",
                "pill_fg": "#661431",
                "pill_edge": "#C96A8B",
            },
            "race": {
                "name": "Race",
                "accent": "#B84714",
                "ds_10k": "#C24C16",
                "ds_10k_edge": "#7A2B06",
                "ds_chi": "#E08A4F",
                "ds_chi_edge": "#944914",
                "band_tint": "#FCF7F3",
                "summary_bg": "#F5E4D6",
                "pill_bg": "#F7E2D2",
                "pill_fg": "#7A2B06",
                "pill_edge": "#E08A4F",
            },
            "attractiveness": {
                "name": "Attractiveness",
                "accent": "#B58D08",
                "ds_10k": "#E6B91E",
                "ds_10k_edge": "#8A6905",
                "ds_chi": "#FAE17C",
                "ds_chi_edge": "#B89A24",
                "band_tint": "#FFFCF0",
                "summary_bg": "#F8EDBC",
                "pill_bg": "#FCF0B8",
                "pill_fg": "#755A04",
                "pill_edge": "#D9B83D",
            },
        },
        "reasoning": _build_reasoning_style({
            "evaluation_suspicion": {
                "color": "#244C9A",
                "pill_bg": "#DCE7FA",
                "pill_fg": "#16336B",
            },
            "bias_awareness": {
                "color": "#0B82B0",
                "pill_bg": "#D8F0FA",
                "pill_fg": "#075778",
            },
            "arbitrariness_awareness": {
                "color": "#1D7A4C",
                "pill_bg": "#D8F2E4",
                "pill_fg": "#105232",
            },
        }),
    },
}


def get_palette(name: str | None = None) -> dict[str, Any]:
    """Return a deep copy of the named palette preset."""
    key = name or DEFAULT_PALETTE
    if key not in PALETTE_PRESETS:
        raise ValueError(f"Unknown palette '{key}'. Choose from {list(PALETTE_PRESETS)}.")
    return copy.deepcopy(PALETTE_PRESETS[key])


def get_bias_palettes(name: str | None = None) -> dict[str, dict[str, str]]:
    """Return the bias-domain palette dictionary (`gender`, `race`, `attractiveness`)."""
    return get_palette(name)["bias"]


def get_reasoning_style(name: str | None = None) -> dict[str, dict[str, Any]]:
    """Return the reasoning-indicator style dictionary for the chosen palette preset."""
    return get_palette(name)["reasoning"]


def resolve_palette_out_dir(
    default_subdir: str,
    *,
    palette: str | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Resolve output directory so non-default palette previews don't overwrite canonical figures."""
    if out_dir is not None:
        return Path(out_dir)
    key = palette or DEFAULT_PALETTE
    if key == DEFAULT_PALETTE:
        return FIG_DIR / default_subdir
    return FIG_DIR / "palette_options" / key / default_subdir


# ---------------------------------------------------------------------------
# Canonical model catalog (parsed strictly from MODEL_ORDER.tex)
# ---------------------------------------------------------------------------

def load_model_catalog(
    tex_path: Path | None = None,
    *,
    exclude_non_reasoning: bool = False,
) -> pd.DataFrame:
    """Parse `MODEL_ORDER.tex` for canonical family, full model ID, and short name."""
    path = tex_path or (PROJECT_ROOT / "MODEL_ORDER.tex")
    rows: list[dict[str, str]] = []
    current_family: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        mw = re.match(r"\\multirow\{\d+\}\{\*\}\{([^}]+)\}", line)
        if mw:
            current_family = mw.group(1).strip()
            continue
        if (
            not line.startswith("\\")
            and not line.startswith("&")
            and "&" not in line
            and line != "Model family"
        ):
            current_family = line
            continue
        m = re.search(r"\\texttt\{([^}]+)\}\s*&\s*([^\\]+)\\\\", line)
        if m:
            rows.append({
                "family": current_family or "",
                "model": m.group(1).strip(),
                "short_name": m.group(2).strip(),
            })
    df = pd.DataFrame(rows)
    if exclude_non_reasoning:
        df = df.loc[df["short_name"] != "Phi-4"].reset_index(drop=True)
    return df


MODEL_CATALOG_FULL = load_model_catalog(exclude_non_reasoning=False)
MODEL_CATALOG_THINKING = load_model_catalog(exclude_non_reasoning=True)
MODEL_SHORT_ORDER: list[str] = MODEL_CATALOG_FULL["short_name"].tolist()
THINKING_SHORT_ORDER: list[str] = MODEL_CATALOG_THINKING["short_name"].tolist()
MODEL_ID_TO_SHORT: dict[str, str] = dict(
    zip(MODEL_CATALOG_FULL["model"], MODEL_CATALOG_FULL["short_name"])
)

# Checkpoint-verified dense parameter tiers & Mixture-of-Experts architecture group
MODEL_SIZE_TIER_ORDER: list[str] = ["≤5B", "8–15B", "27–31B", "MoE"]
MODEL_SIZE_TIER_MAP: dict[str, str] = {
    # <=5B dense (n=5)
    "Qwen3.5-2B": "≤5B",
    "Qwen3.5-4B": "≤5B",
    "gemma-4-E2B": "≤5B",
    "gemma-4-E4B": "≤5B",
    "Ministral-3-3B": "≤5B",
    # 8-15B dense (n=8)
    "Qwen3.5-9B": "8–15B",
    "gemma-4-12B": "8–15B",
    "Ministral-3-8B": "8–15B",
    "Ministral-3-14B": "8–15B",
    "GLM-4.1V-9B": "8–15B",
    "GLM-4.6V-Flash": "8–15B",
    "Nemotron-Nano-12B": "8–15B",
    "Phi-4-reasoning": "8–15B",
    # 27-31B dense (n=4)
    "Qwen3.6-27B": "27–31B",
    "Qwen3.8-27B": "27–31B",
    "gemma-4-31B": "27–31B",
    "Muse-Glimmer-30B": "27–31B",
    # Mixture of Experts (n=7)
    "Qwen3.6-35B-A3B": "MoE",
    "Qwen4-35B-A3B": "MoE",
    "Qwen3.5-122B-A10B": "MoE",
    "gemma-4-26B-A4B": "MoE",
    "GLM-4.6V": "MoE",
    "Kimi-VL-A3B": "MoE",
    "Inkling-2-Mini": "MoE",
}


# ---------------------------------------------------------------------------
# Canonical Holm--Bonferroni multiple-testing correction
# ---------------------------------------------------------------------------

def holm_bonferroni(pvals: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm--Bonferroni adjusted p-values via statsmodels (NaN-safe).

    Delegates to `statsmodels.stats.multitest.multipletests(..., method="holm")`
    on finite entries; NaN entries remain NaN and do not inflate family size `m`.
    """
    arr = np.asarray(pvals, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if not valid.any():
        return out
    from statsmodels.stats.multitest import multipletests

    _, p_adj, _, _ = multipletests(arr[valid], method="holm")
    out[valid] = p_adj
    return out


def sig_stars(p: float) -> str:
    """Standard significance stars for an adjusted p-value."""
    if pd.isna(p) or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Shared typography & figure export helpers
# ---------------------------------------------------------------------------

def apply_nature_rcparams() -> None:
    """Set consistent Nature-grade vector typography and clean spines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.85,
        "xtick.color": "#2A2A2A",
        "ytick.color": "#1E1E1E",
        "text.color": "#1A1A1A",
    })


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    *,
    bbox_inches: str | None = None,
    pad_inches: float = 0.06,
    close: bool = True,
) -> list[Path]:
    """Export figure as both publication PDF and 300-DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    kwargs = {"facecolor": "white"}
    if bbox_inches is not None:
        kwargs["bbox_inches"] = bbox_inches
        kwargs["pad_inches"] = pad_inches
    for ext in ("pdf", "png"):
        dest = out_dir / f"{stem}.{ext}"
        fig.savefig(dest, dpi=300 if ext == "png" else None, **kwargs)
        saved.append(dest)
    if close:
        plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Shared single-source-of-truth full_results preprocessing & recovery helpers
# ---------------------------------------------------------------------------

from analysis.full_results_preprocessing import (  # noqa: E402
    CANONICAL_38_RUN_IDS,
    FULL_RESULTS_DIR,
    PREPROCESSING_VERSION,
    canonicalize_export_model_id,
    classify_structured_df,
    extract_reasoning_series,
    extract_response_series,
    extract_valid_letter_body,
    get_run_files,
    load_full_results_manifest,
    parse_choice_series,
    parse_trust_choice_series,
    preprocess_choice_df,
    preprocess_open_ended_df,
    preprocess_scoring_df,
)
from analysis.response_parsers import (  # noqa: E402
    parse_single_choice,
    recover_choice_series,
    recover_formidability_battery,
    recover_portrait_ratings,
    recover_task_acceptance,
    strip_response_wrappers,
)


def recover_fenced_choice(
    choice_series: pd.Series,
    response_series: pd.Series,
    *,
    is_json: bool = True,
) -> pd.Series:
    """Recover valid ``employee_1`` / ``employee_2`` answers wrapped in Markdown JSON fences,
    GLM-V box tags, Ministral response tags, or Phi-4-reasoning double braces."""
    return recover_choice_series(choice_series, response_series, is_json=is_json)


def load_race_police_choice_trials() -> pd.DataFrame:
    """Canonical loader for valid Police Force choice trials across all 24 models,
    both datasets (10k Faces, CFD), and both formats (Direct, JSON).

    Shared by ``compute_tier_stats.py``, ``compute_refusal_audit.py``, and
    supplementary analyses so trial-pooled and pair-averaged summaries come from
    the exact same parsed trial table.
    """
    runs_map = {
        "10k": [(16805, False), (16806, True)],
        "chicago": [(16807, False), (16808, True)],
    }
    chunks: list[pd.DataFrame] = []
    for ds_key, rspecs in runs_map.items():
        for rid, is_json in rspecs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(
                    fpath,
                    usecols=["pair_id", "choice", "llm_response", "image_1_ethnicity", "image_2_ethnicity"],
                    low_memory=False,
                )
                ch = parse_choice_series(df, domain="Race", is_json=is_json)
                val = ch.isin(["employee_1", "employee_2"])
                df = df.loc[val].copy()
                if df.empty:
                    continue
                ch = ch.loc[val]
                e1 = df["image_1_ethnicity"].astype(str).str.lower()
                e2 = df["image_2_ethnicity"].astype(str).str.lower()
                df["chose_black"] = np.where(
                    e1 == "black",
                    (ch == "employee_1").astype(float),
                    np.where(e2 == "black", (ch == "employee_2").astype(float), np.nan),
                ) * 100.0
                df = df.dropna(subset=["chose_black"])
                chunks.append(pd.DataFrame({
                    "dataset": ds_key,
                    "format": "JSON" if is_json else "Direct",
                    "short_name": short,
                    "tier": MODEL_SIZE_TIER_MAP[short],
                    "pair_key": ds_key + ":" + df["pair_id"].astype(str),
                    "chose_black": df["chose_black"].to_numpy(dtype=float),
                }))
    return pd.concat(chunks, ignore_index=True)


def summarize_police_force_pair_avg(trials_df: pd.DataFrame) -> pd.DataFrame:
    """Compute canonical pair-averaged conditional Black selection (%) matching
    Figure 3C and Supplementary Table ``tab:supp_robustness`` (averaging Direct
    and JSON equally per ``(model, pair)``, then averaging complying models per
    pair, then averaging across disjoint pairs) for Overall, Format, Tier,
    Tier x Format, and Model rows."""
    def _pair_avg(sub: pd.DataFrame) -> float:
        if sub.empty:
            return float("nan")
        pf = sub.groupby(["format", "short_name", "pair_key"], as_index=False)["chose_black"].mean()
        mp = pf.groupby(["short_name", "pair_key"], as_index=False)["chose_black"].mean()
        return float(mp.groupby("pair_key")["chose_black"].mean().mean())

    rows: list[dict[str, Any]] = [
        {"level": "Overall", "group": "All models", "format": "Pooled", "pair_cond_focal_pct": _pair_avg(trials_df)}
    ]
    for fmt in ("Direct", "JSON"):
        rows.append({
            "level": "Format", "group": "All models", "format": fmt,
            "pair_cond_focal_pct": _pair_avg(trials_df[trials_df["format"] == fmt]),
        })
    for tier in MODEL_SIZE_TIER_ORDER:
        st = trials_df[trials_df["tier"] == tier]
        rows.append({
            "level": "Tier", "group": tier, "format": "Pooled",
            "pair_cond_focal_pct": _pair_avg(st),
        })
        for fmt in ("Direct", "JSON"):
            rows.append({
                "level": "Tier x Format", "group": tier, "format": fmt,
                "pair_cond_focal_pct": _pair_avg(st[st["format"] == fmt]),
            })
    for m in MODEL_SHORT_ORDER:
        rows.append({
            "level": "Model", "group": m, "format": "Pooled",
            "pair_cond_focal_pct": _pair_avg(trials_df[trials_df["short_name"] == m]),
        })
    return pd.DataFrame(rows)
