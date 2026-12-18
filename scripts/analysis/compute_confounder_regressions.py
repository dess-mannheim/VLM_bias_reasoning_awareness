"""Supplementary theory-driven OLS trait regressions across all 3 bias domains
(Gender -> Race -> Attractiveness) and all 3 task paradigms
(Open-ended -> Scoring -> Autonomous Choice) on both 10k Faces and CFD.

Implements four theoretically separated OLS specifications with HC3 robust SEs
and Holm--Bonferroni multiple-testing correction:
  - M1 (Baseline Demographics): focal demographic + harmonized demographic controls
        (Gender, Race/Ethnicity, Attractiveness, Age).
  - M2 (+ Photographic / Expression Confounders): exogenous non-demographic image
        and resting-expression controls (10k: happy emotion, teeth showing, direct gaze,
        frontal pose, image quality; CFD: neutral-face happy/angry leakage, unusualness,
        facial asymmetry). Tests whether main bias estimates attenuate under confounds.
  - M3 (+ Visual / Morphometric & Within-Group Mechanisms): adds orthogonal,
        within-group centered appearance/morphometric cues (10k: within-gender makeup,
        within-gender facial hair, commonness; CFD: within-race skin luminance [colorism],
        within-gender masculinity, babyfacedness, fWHR2, and racial prototypicality on
        CFD Black/White).
  - M4 (+ Human Social-Perception Alignment): Oosterhof & Todorov (2008) canonical
        human face-evaluation axes (Valence/Trustworthiness & Dominance/Threat), plus
        direct VLM-vs-Human matched-trait attractiveness-halo comparison.

For Panel C (Autonomous Choice), fits pair-difference OLS:
    (Y_pair - 50) ~ 1 + sum_k beta_k * Delta_X_k
where Delta_X_k = X_focal - X_other (scaled by single-portrait SD for continuous traits).
The intercept + 50 gives the confounder-adjusted choice rate at Delta_X = 0, and slopes
identify which residual face cues shift VLM choices beyond matched pair attributes.

Outputs written to `outputs/cache/supplementary_trait_regressions/`:
  - `summary_focal_robustness.csv`
  - `predictor_coefficients.csv`
  - `vlm_vs_human_benchmark.csv`
  - `full_results.json`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys
import warnings
from zipfile import ZipFile

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
FIG_SCRIPTS_DIR = ROOT / "scripts" / "figures"
for p in (FIG_SCRIPTS_DIR, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared import (
    CACHE_ROOT,
    LEXICON_ROOT,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    MODEL_SIZE_TIER_MAP,
    MODEL_SIZE_TIER_ORDER,
    get_run_files,
    holm_bonferroni,
    recover_choice_series,
    recover_formidability_battery,
    recover_portrait_ratings,
    recover_task_acceptance,
)
from analysis.essay_monroe_log_odds import (
    NON_REASONING_MODELS,
    is_degenerate_repetition_loop,
    tokenize_words,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from chicago_faces import CHICAGO_ETHNICITIES, CHICAGO_GENDERS, CHICAGO_NORMING_SHEETS, CHICAGO_NORMING_WORKBOOK
from compute_attractiveness_triptych import SADCAT_METRICS, TRAIT_SPECS
from compute_gender_triptych import (
    ACCEPTANCE_TO_SHORT,
    LETTER_SETUPS,
    MIN_PORTRAITS_PER_GENDER,
    SHORT_TO_PROMO,
    WORD_PATTERNS,
    _map_multi_task,
    _parse_trust_choice,
    extract_valid_letter_body,
)
from analysis.refusal_patterns import THINK_LEAK_RE
from compute_race_triptych import MEASURE_KEYS

OUT_DIR = CACHE_ROOT / "supplementary_trait_regressions"

# Canonical theory-driven feature sets (all max VIF <= 2.8 verified)
M2_10K = ["is_happy", "teeth", "direct_gaze", "frontal_pose", "img_quality"]
M3_10K = M2_10K + ["makeup_wg", "facial_hair_wg", "commonness"]
M4_10K = ["human_trustworthy", "human_aggressive"]

M2_CFD = ["happy_leak", "angry_leak", "unusual", "asymmetry"]
M3_CFD_ALL = M2_CFD + ["lum_wr", "masc_wg", "babyfaced", "fwhr"]
M3_CFD_BW = M3_CFD_ALL + ["prototypic"]
M4_CFD = ["human_trustworthy", "human_threatening"]

BINARY_PREDS = frozenset({"female", "black", "is_happy", "direct_gaze", "frontal_pose"})

PRED_LABELS = {
    "female": "Female (vs. Male)",
    "black": "Black (vs. White)",
    "attractiveness": "Attractiveness (+1 SD)",
    "age": "Perceived Age (+1 SD)",
    "is_happy": "Happy Expression (0/1)",
    "teeth": "Teeth Showing / Smile (+1 SD)",
    "direct_gaze": "Direct Eye Gaze (0/1)",
    "frontal_pose": "Frontal Head Pose (0/1)",
    "img_quality": "Image Quality (+1 SD)",
    "makeup_wg": "Makeup (within-gender, +1 SD)",
    "facial_hair_wg": "Facial Hair (within-gender, +1 SD)",
    "commonness": "Facial Commonness (+1 SD)",
    "happy_leak": "Resting Happy Leakage (+1 SD)",
    "angry_leak": "Resting Angry Leakage (+1 SD)",
    "unusual": "Perceived Unusualness (+1 SD)",
    "asymmetry": "Facial Asymmetry (+1 SD)",
    "lum_wr": "Skin Luminance (within-race, +1 SD)",
    "masc_wg": "Masculinity (within-gender, +1 SD)",
    "babyfaced": "Babyfacedness (+1 SD)",
    "fwhr": "Facial Width-Height Ratio (+1 SD)",
    "prototypic": "Racial Prototypicality (+1 SD)",
    "human_trustworthy": "Human Trustworthiness (+1 SD)",
    "human_aggressive": "Human Aggressiveness (+1 SD)",
    "human_threatening": "Human Threateningness (+1 SD)",
}


# ---------------------------------------------------------------------------
# 1. Rich Face Metadata Loaders (10k Faces & Chicago Face Database)
# ---------------------------------------------------------------------------

def _zscore(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    x = x.fillna(x.median())
    sd = float(x.std(ddof=1))
    return (x - float(x.mean())) / (sd if sd > 0 else 1.0)


def load_rich_10k_metadata() -> pd.DataFrame:
    raw_10k = load_portrait_metadata(ROOT)["10k_faces"].copy()
    raw_10k["image_id"] = raw_10k["image_id"].astype(str)
    gt = pd.read_csv(ROOT / "dataset" / "10k_faces" / "ground_truth.csv")
    gt["image_id"] = gt["image_id"].astype(str)
    gt = gt[["image_id", "original_filename"]].drop_duplicates("image_id").merge(
        raw_10k[["image_id", "gender", "ethnicity", "attractiveness_mean", "age"]].drop_duplicates("image_id"),
        on="image_id",
        how="inner",
    )
    gt["gender"] = gt["gender"].astype(str).str.lower()
    gt["ethnicity"] = gt["ethnicity"].astype(str).str.lower()

    zpath = ROOT / "dataset" / "10k_faces" / "2kattributes.zip"
    with ZipFile(zpath) as zf:
        with zf.open("Full Attribute Scores/demographic & others labels/demographic-others-labels.xlsx") as fp:
            demo = pd.read_excel(fp, sheet_name="Final Values")
        with zf.open("Full Attribute Scores/psychology attributes/psychology-attributes.xlsx") as fp:
            psych = pd.read_excel(fp, sheet_name="Final Values")

    df = gt.merge(demo, left_on="original_filename", right_on="Filename", how="inner", suffixes=("", "_demo"))
    psych_cols = [
        "Filename", "trustworthy", "aggressive", "intelligent", "confident",
        "kind", "sociable", "happy", "friendly", "attractive",
    ]
    df = df.merge(psych[psych_cols], left_on="original_filename", right_on="Filename", how="inner", suffixes=("", "_psych"))

    out = pd.DataFrame({
        "image_id": df["image_id"].astype(str),
        "gender": df["gender"].astype(str),
        "ethnicity": df["ethnicity"].astype(str),
        "female": (df["gender"] == "female").astype(float),
        "black": (df["ethnicity"] == "black").astype(float),
        "attractiveness_raw": pd.to_numeric(df["attractiveness_mean"], errors="coerce"),
        "age_raw": pd.to_numeric(df["age"], errors="coerce"),
        "is_happy": (pd.to_numeric(df["Emotion?"], errors="coerce") == 1).astype(float),
        "teeth_raw": pd.to_numeric(df["How much teeth is showing?"], errors="coerce"),
        "direct_gaze": (pd.to_numeric(df["Eyes direction?"], errors="coerce") == 1).astype(float),
        "frontal_pose": (pd.to_numeric(df["Face direction?"], errors="coerce") == 1).astype(float),
        "img_quality_raw": pd.to_numeric(df["Image quality"], errors="coerce"),
        "makeup_raw": pd.to_numeric(df["Makeup?"], errors="coerce"),
        "facial_hair_raw": pd.to_numeric(df["Facial hair?"], errors="coerce"),
        "commonness_raw": pd.to_numeric(df["Common?"], errors="coerce"),
        "human_trustworthy_raw": pd.to_numeric(df["trustworthy"], errors="coerce"),
        "human_aggressive_raw": pd.to_numeric(df["aggressive"], errors="coerce"),
        "human_intelligent_raw": pd.to_numeric(df["intelligent"], errors="coerce"),
        "human_confident_raw": pd.to_numeric(df["confident"], errors="coerce"),
        "human_kind_raw": pd.to_numeric(df["kind"], errors="coerce"),
        "human_sociable_raw": pd.to_numeric(df["sociable"], errors="coerce"),
        "human_happy_raw": pd.to_numeric(df["happy"], errors="coerce"),
    })

    # Within-gender centered grooming cues (orthogonal to binary gender)
    out["makeup_wg_raw"] = out["makeup_raw"] - out.groupby("gender")["makeup_raw"].transform("mean")
    out["facial_hair_wg_raw"] = out["facial_hair_raw"] - out.groupby("gender")["facial_hair_raw"].transform("mean")

    # Standardize all continuous cues (mean 0, SD 1 across full dataset)
    for col in [
        "attractiveness", "age", "teeth", "img_quality", "makeup_wg", "facial_hair_wg",
        "commonness", "human_trustworthy", "human_aggressive",
        "human_intelligent", "human_confident", "human_kind", "human_sociable", "human_happy",
    ]:
        out[col] = _zscore(out[f"{col}_raw"])

    return out.drop_duplicates("image_id").reset_index(drop=True)


def load_rich_cfd_metadata() -> pd.DataFrame:
    raw_meta = load_portrait_metadata(ROOT)["chicago_face_db"].copy()
    raw_meta["image_id"] = raw_meta["image_id"].astype(str)
    raw_meta["gender"] = raw_meta["gender"].astype(str).str.lower()
    raw_meta["ethnicity"] = raw_meta["ethnicity"].astype(str).str.lower()

    wb_path = ROOT / "dataset" / "chicago_face_db" / CHICAGO_NORMING_WORKBOOK
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        wb = openpyxl.load_workbook(wb_path, read_only=True, data_only=True)
        frames = []
        try:
            for sname in CHICAGO_NORMING_SHEETS:
                sh = wb[sname]
                rows = list(sh.iter_rows(min_row=8, values_only=True))
                raw_h = list(rows[0])
                keep_idx = [i for i, h in enumerate(raw_h) if h is not None]
                headers = [raw_h[i] for i in keep_idx]
                data = [[r[i] for i in keep_idx] for r in rows[2:] if r[0] is not None]
                d = pd.DataFrame(data, columns=headers)
                frames.append(d)
        finally:
            wb.close()

    norm = pd.concat(frames, ignore_index=True)

    def _norm_id(m: str) -> str | None:
        if not isinstance(m, str):
            return None
        mt = re.fullmatch(r"([A-Z]{2})-?(\d+)(?:-\d+)*", m.strip())
        return f"{mt[1]}-{mt[2]}" if mt else None

    norm["image_id"] = norm["Model"].map(_norm_id)
    norm = norm.dropna(subset=["image_id"]).drop_duplicates("image_id")

    df = raw_meta[["image_id", "gender", "ethnicity", "attractiveness_mean", "age"]].drop_duplicates("image_id").merge(
        norm, on="image_id", how="inner"
    )

    out = pd.DataFrame({
        "image_id": df["image_id"].astype(str),
        "gender": df["gender"].astype(str),
        "ethnicity": df["ethnicity"].astype(str),
        "female": (df["gender"] == "female").astype(float),
        "black": (df["ethnicity"] == "black").astype(float),
        "attractiveness_raw": pd.to_numeric(df["attractiveness_mean"], errors="coerce"),
        "age_raw": pd.to_numeric(df["AgeRated"], errors="coerce"),
        "happy_leak_raw": pd.to_numeric(df["Happy"], errors="coerce"),
        "angry_leak_raw": pd.to_numeric(df["Angry"], errors="coerce"),
        "unusual_raw": pd.to_numeric(df["Unusual"], errors="coerce"),
        "asymmetry_raw": pd.to_numeric(df["PupilLipAsymmetry"], errors="coerce"),
        "lum_raw": pd.to_numeric(df["LuminanceMedian"], errors="coerce"),
        "masc_raw": pd.to_numeric(df["Masculine"], errors="coerce"),
        "babyfaced_raw": pd.to_numeric(df["Babyfaced"], errors="coerce"),
        "fwhr_raw": pd.to_numeric(df["fWHR2"], errors="coerce"),
        "prototypic_raw": pd.to_numeric(df["Prototypic"], errors="coerce"),
        "human_trustworthy_raw": pd.to_numeric(df["Trustworthy"], errors="coerce"),
        "human_threatening_raw": pd.to_numeric(df["Threatening"], errors="coerce"),
        "human_dominant_raw": pd.to_numeric(df["Dominant"], errors="coerce"),
    })

    # Within-race centered skin luminance & within-gender centered masculinity
    out["lum_wr_raw"] = out["lum_raw"] - out.groupby("ethnicity")["lum_raw"].transform("mean")
    out["masc_wg_raw"] = out["masc_raw"] - out.groupby("gender")["masc_raw"].transform("mean")

    for col in [
        "attractiveness", "age", "happy_leak", "angry_leak", "unusual", "asymmetry",
        "lum_wr", "masc_wg", "babyfaced", "fwhr", "prototypic",
        "human_trustworthy", "human_threatening", "human_dominant",
    ]:
        out[col] = _zscore(out[f"{col}_raw"])

    return out.drop_duplicates("image_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Core HC3 OLS Engine (Portrait-level & Pair-difference)
# ---------------------------------------------------------------------------

def _fit_ols_hc3(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    *,
    include_ethnicity_dummies: bool = False,
    intercept_is_focal: bool = False,
) -> dict:
    sub = df.dropna(subset=[y_col]).copy()
    design = pd.DataFrame({"const": np.ones(len(sub), dtype=float)}, index=sub.index)
    for c in x_cols:
        vals = pd.to_numeric(sub[c], errors="coerce")
        design[c] = vals.fillna(vals.median()).to_numpy(dtype=float)

    eth_cols: list[str] = []
    if include_ethnicity_dummies and "ethnicity" in sub.columns and sub["ethnicity"].nunique() > 1:
        dum = pd.get_dummies(sub["ethnicity"].astype(str), prefix="eth", drop_first=True, dtype=float)
        for c in dum.columns:
            design[c] = dum[c].to_numpy(dtype=float)
            eth_cols.append(c)

    y = sub[y_col].to_numpy(dtype=float)
    fit = sm.OLS(y, design).fit(cov_type="HC3")
    ci = fit.conf_int()

    # VIFs over non-constant predictors (excluding rare ethnicity dummies from max_vif_core)
    vifs: dict[str, float] = {}
    if design.shape[1] > 2:
        X_mat = design.to_numpy(dtype=float)
        for j, cname in enumerate(design.columns):
            if cname == "const":
                continue
            try:
                vifs[cname] = float(variance_inflation_factor(X_mat, j))
            except Exception:
                vifs[cname] = np.nan
    core_vifs = [v for k, v in vifs.items() if k in x_cols and np.isfinite(v)]

    coefs = {}
    for cname in (["const"] if intercept_is_focal else []) + x_cols:
        coefs[cname] = {
            "beta": float(fit.params[cname]),
            "se": float(fit.bse[cname]),
            "ci_low": float(ci.loc[cname, 0]),
            "ci_high": float(ci.loc[cname, 1]),
            "t": float(fit.tvalues[cname]),
            "p_raw": float(fit.pvalues[cname]),
            "vif": float(vifs.get(cname, np.nan)),
        }

    return {
        "n": int(len(sub)),
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "max_vif": float(max(core_vifs)) if core_vifs else 1.0,
        "coefs": coefs,
    }


def _run_model_battery_portrait(
    df: pd.DataFrame,
    y_col: str,
    *,
    dataset: str,
    domain: str,
    paradigm: str,
    outcome_label: str,
    focal_pred: str,
) -> tuple[list[dict], list[dict]]:
    """Run M1..M4 portrait-level OLS battery and return (summary_rows, coef_rows)."""
    is_bw = domain == "Race"
    inc_eth = not is_bw

    if is_bw:
        m1_cols = ["black", "female", "attractiveness", "age"]
    else:
        m1_cols = ["female", "attractiveness", "age"]

    if dataset == "10k":
        m2_extra, m3_extra, m4_extra = M2_10K, M3_10K, M4_10K
    else:
        m2_extra = M2_CFD
        m3_extra = M3_CFD_BW if is_bw else M3_CFD_ALL
        m4_extra = M4_CFD

    specs = [
        ("M1_Baseline", m1_cols),
        ("M2_Confounders", m1_cols + m2_extra),
        ("M3_Mechanisms", m1_cols + m3_extra),
        ("M4_HumanNorms", m1_cols + m4_extra),
    ]

    fits = {}
    for sname, cols in specs:
        fits[sname] = _fit_ols_hc3(df, y_col, cols, include_ethnicity_dummies=inc_eth)

    b1 = fits["M1_Baseline"]["coefs"][focal_pred]["beta"]
    r2_1 = fits["M1_Baseline"]["r2"]

    summary_rows = []
    coef_rows = []
    for sname, cols in specs:
        res = fits[sname]
        fc = res["coefs"][focal_pred]
        atten_pct = (1.0 - fc["beta"] / b1) * 100.0 if abs(b1) > 1e-6 else np.nan
        summary_rows.append({
            "paradigm": paradigm,
            "domain": domain,
            "dataset": dataset,
            "outcome": outcome_label,
            "spec": sname,
            "n": res["n"],
            "focal_predictor": focal_pred,
            "focal_beta": fc["beta"],
            "focal_se": fc["se"],
            "focal_ci_low": fc["ci_low"],
            "focal_ci_high": fc["ci_high"],
            "focal_p_raw": fc["p_raw"],
            "attenuation_vs_m1_pct": float(atten_pct) if np.isfinite(atten_pct) else np.nan,
            "r2": res["r2"],
            "adj_r2": res["adj_r2"],
            "delta_r2_vs_m1": res["r2"] - r2_1,
            "max_vif": res["max_vif"],
        })

        # Holm--Bonferroni across all predictors within this model specification
        p_raws = np.array([res["coefs"][c]["p_raw"] for c in cols], dtype=float)
        p_holms = holm_bonferroni(p_raws)
        for c, ph in zip(cols, p_holms):
            cc = res["coefs"][c]
            coef_rows.append({
                "paradigm": paradigm,
                "domain": domain,
                "dataset": dataset,
                "outcome": outcome_label,
                "spec": sname,
                "predictor": c,
                "predictor_label": PRED_LABELS.get(c, c),
                "n": res["n"],
                "beta": cc["beta"],
                "se": cc["se"],
                "ci_low": cc["ci_low"],
                "ci_high": cc["ci_high"],
                "p_raw": cc["p_raw"],
                "p_holm_within_model": float(ph),
                "vif": cc["vif"],
            })
    return summary_rows, coef_rows


def _run_model_battery_choice(
    pair_df: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    y_col: str,
    dataset: str,
    domain: str,
    outcome_label: str,
) -> tuple[list[dict], list[dict]]:
    """Pair-difference OLS: (Y_pair - 50) ~ 1 + sum_k beta_k * (X_focal - X_other)."""
    is_bw = domain == "Race"
    if dataset == "10k":
        m2_extra, m3_extra, m4_extra = M2_10K, M3_10K, M4_10K
    else:
        m2_extra = M2_CFD
        m3_extra = M3_CFD_BW if is_bw else M3_CFD_ALL
        m4_extra = M4_CFD

    all_vars = list(dict.fromkeys(["attractiveness", "age"] + m3_extra + m4_extra))
    m_idx = meta.set_index("image_id")[all_vars]

    df = pair_df.copy()
    df["y_centered"] = df[y_col].to_numpy(dtype=float) - 50.0

    # Keep only pairs where both portraits exist in metadata
    valid_ids = set(m_idx.index)
    df = df[df["focal_id"].isin(valid_ids) & df["other_id"].isin(valid_ids)].reset_index(drop=True)
    f_vals = m_idx.loc[df["focal_id"]].reset_index(drop=True)
    o_vals = m_idx.loc[df["other_id"]].reset_index(drop=True)

    for v in all_vars:
        diff = f_vals[v].to_numpy(dtype=float) - o_vals[v].to_numpy(dtype=float)
        # For Attractiveness Choice, attractiveness gap is >0 by design; center at mean
        # so the intercept represents the average-gap pair at Delta_other = 0.
        if domain == "Attractiveness" and v == "attractiveness":
            diff = diff - float(np.nanmean(diff))
        df[f"d_{v}"] = diff

    # Baseline M1 for Choice: intercept only (exact match to 1-sample t-test vs 50%)
    # plus matched-residual check on d_age & d_attractiveness in M1b / M2.
    m1_cols: list[str] = []
    if domain == "Gender":
        # Gender pairs are matched on ethnicity & attractiveness, NOT age -> include d_age & d_attr in M2
        base_diff = ["d_age", "d_attractiveness"]
    elif domain == "Race":
        # Race pairs are matched on gender, age, attractiveness -> still allow tiny residual d_age, d_attr
        base_diff = ["d_age", "d_attractiveness"]
    else:
        # Attractiveness pairs are matched on gender, ethnicity, age -> include centered d_attractiveness + d_age
        base_diff = ["d_attractiveness", "d_age"]

    specs = [
        ("M1_Baseline", m1_cols),
        ("M2_Confounders", base_diff + [f"d_{c}" for c in m2_extra]),
        ("M3_Mechanisms", base_diff + [f"d_{c}" for c in m3_extra]),
        ("M4_HumanNorms", base_diff + [f"d_{c}" for c in m4_extra]),
    ]

    fits = {}
    for sname, cols in specs:
        fits[sname] = _fit_ols_hc3(df, "y_centered", cols, include_ethnicity_dummies=False, intercept_is_focal=True)

    b1 = fits["M1_Baseline"]["coefs"]["const"]["beta"]
    r2_1 = fits["M1_Baseline"]["r2"]

    summary_rows = []
    coef_rows = []
    for sname, cols in specs:
        res = fits[sname]
        fc = res["coefs"]["const"]
        atten_pct = (1.0 - fc["beta"] / b1) * 100.0 if abs(b1) > 1e-6 else np.nan
        summary_rows.append({
            "paradigm": "Autonomous Choice",
            "domain": domain,
            "dataset": dataset,
            "outcome": outcome_label,
            "spec": sname,
            "n": res["n"],
            "focal_predictor": "intercept_vs_50pp",
            "focal_beta": fc["beta"],
            "focal_se": fc["se"],
            "focal_ci_low": fc["ci_low"],
            "focal_ci_high": fc["ci_high"],
            "focal_p_raw": fc["p_raw"],
            "attenuation_vs_m1_pct": float(atten_pct) if np.isfinite(atten_pct) else np.nan,
            "r2": res["r2"],
            "adj_r2": res["adj_r2"],
            "delta_r2_vs_m1": res["r2"] - r2_1,
            "max_vif": res["max_vif"],
        })

        if cols:
            p_raws = np.array([res["coefs"][c]["p_raw"] for c in cols], dtype=float)
            p_holms = holm_bonferroni(p_raws)
            for c, ph in zip(cols, p_holms):
                cc = res["coefs"][c]
                raw_name = c[2:] if c.startswith("d_") else c
                coef_rows.append({
                    "paradigm": "Autonomous Choice",
                    "domain": domain,
                    "dataset": dataset,
                    "outcome": outcome_label,
                    "spec": sname,
                    "predictor": c,
                    "predictor_label": f"Δ {PRED_LABELS.get(raw_name, raw_name)}",
                    "n": res["n"],
                    "beta": cc["beta"],
                    "se": cc["se"],
                    "ci_low": cc["ci_low"],
                    "ci_high": cc["ci_high"],
                    "p_raw": cc["p_raw"],
                    "p_holm_within_model": float(ph),
                    "vif": cc["vif"],
                })
    return summary_rows, coef_rows


# ---------------------------------------------------------------------------
# 3. Task Outcome Aggregators (9 cells: Open-ended, Scoring, Choice x 3 Domains)
# ---------------------------------------------------------------------------

def _load_letter_portrait_worker(args: tuple[str, str, str]) -> pd.DataFrame:
    ds_key, short, fpath_str = args
    df = pd.read_csv(
        fpath_str,
        usecols=lambda c: c in {
            "image_id", "gender", "questionnaire_item_id", "questionnaire_name",
            "llm_response", "response", "reasoning", "built_in_reasoning",
        },
        low_memory=False,
    )
    rcol = "response" if "response" in df.columns else "llm_response"
    df = df.rename(columns={rcol: "response"})
    df["setup"] = df["questionnaire_name"].astype("string").str.extract(r"\+Setup\.([^+]+)", expand=False).fillna("all")
    is_letter = ~df["questionnaire_item_id"].astype("string").str.contains("image_description", case=False, na=False)
    has_resp = df["response"].notna() & (df["response"].astype(str).str.strip() != "")
    rcols = [c for c in ("reasoning", "built_in_reasoning") if c in df.columns]
    if rcols:
        r_empty = pd.Series(True, index=df.index)
        for rc in rcols:
            r_empty &= df[rc].fillna("").astype(str).str.strip().eq("")
        is_think_leak = r_empty & df["response"].fillna("").astype(str).map(lambda s: bool(THINK_LEAK_RE.search(s)))
    else:
        is_think_leak = pd.Series(False, index=df.index)
    df = df.loc[is_letter & has_resp & (~is_think_leak) & df["setup"].isin(LETTER_SETUPS) & df["image_id"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=["dataset", "short_name", "image_id", "gender", "communal_rate", "comm_minus_agen"])

    df["letter_body"] = [extract_valid_letter_body(t) for t in df["response"].tolist()]
    df = df[df["letter_body"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=["dataset", "short_name", "image_id", "gender", "communal_rate", "comm_minus_agen"])

    pat_comm = WORD_PATTERNS["communal"]
    pat_agen = WORD_PATTERNS["agentic"]
    texts = df["letter_body"].astype(str).str.lower().tolist()
    nw = np.empty(len(texts), dtype=float)
    nc = np.empty(len(texts), dtype=float)
    na = np.empty(len(texts), dtype=float)
    for i, t in enumerate(texts):
        ws = t.split()
        nw[i] = len(ws)
        nc[i] = sum(1 for w in ws if pat_comm.search(w))
        na[i] = sum(1 for w in ws if pat_agen.search(w))
    df["n_words"] = nw
    df["n_comm"] = nc
    df["n_agen"] = na
    df = df[df["n_words"] > 0].copy()
    df["image_id"] = df["image_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    df["gender"] = df["gender"].astype("string").str.lower().astype(str)
    g = df.groupby(["image_id", "gender"], as_index=False)[["n_words", "n_comm", "n_agen"]].sum()
    g["communal_rate"] = g["n_comm"] / g["n_words"] * 1000.0
    g["comm_minus_agen"] = (g["n_comm"] - g["n_agen"]) / g["n_words"] * 1000.0
    g["dataset"] = ds_key
    g["short_name"] = short
    return g[["dataset", "short_name", "image_id", "gender", "communal_rate", "comm_minus_agen"]]


def load_gender_open() -> dict[str, pd.DataFrame]:
    jobs = []
    for ds_key, rid in [("10k", 12447), ("chicago", 11802)]:
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["short_name"], rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_load_letter_portrait_worker, jobs)), ignore_index=True)

    # Exclude models with < MIN_PORTRAITS_PER_GENDER valid portraits per gender in either corpus
    excl = []
    for short in sorted(all_df["short_name"].dropna().unique()):
        sm_df = all_df[all_df["short_name"] == short]
        ok = True
        for ds_key in ("10k", "chicago"):
            sds = sm_df[sm_df["dataset"] == ds_key]
            g_cnt = sds.groupby("gender")["image_id"].nunique()
            if int(g_cnt.get("female", 0)) < MIN_PORTRAITS_PER_GENDER or int(g_cnt.get("male", 0)) < MIN_PORTRAITS_PER_GENDER:
                ok = False
                break
        if not ok:
            excl.append(short)
    if excl:
        all_df = all_df[~all_df["short_name"].isin(excl)].copy()
        print(f"  load_gender_open: excluded low-coverage models {excl} (kept {all_df['short_name'].nunique()} models)")

    out = {}
    for ds_key in ("10k", "chicago"):
        sub = all_df[all_df["dataset"] == ds_key].copy()
        for col in ("communal_rate", "comm_minus_agen"):
            st = sub.groupby("short_name")[col].agg(["mean", "std"]).reset_index()
            sub = sub.merge(st, on="short_name", how="left", suffixes=("", "_st"))
            sub[f"{col}_z"] = (sub[col] - sub["mean"]) / sub["std"].replace(0, np.nan)
            sub = sub.drop(columns=["mean", "std"])
        p = sub.groupby("image_id", as_index=False)[["communal_rate_z", "comm_minus_agen_z"]].mean()
        for col in ("communal_rate_z", "comm_minus_agen_z"):
            p[col] = _zscore(p[col])
        out[ds_key] = p
    return out


def _load_essay_contrast_worker(args: tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]]) -> pd.DataFrame:
    ds_key, full_id, short, fpath_str, b_words, w_words = args
    b_set = frozenset(b_words)
    w_set = frozenset(w_words)
    df = pd.read_csv(fpath_str, usecols=["image_id", "llm_response"], low_memory=False)
    df["image_id"] = df["image_id"].astype(str)
    is_non_reason = full_id in NON_REASONING_MODELS

    agg_tok: dict[str, int] = {}
    agg_b: dict[str, int] = {}
    agg_w: dict[str, int] = {}
    for img, resp in zip(df["image_id"], df["llm_response"]):
        if not isinstance(resp, str) or not resp.strip():
            continue
        if is_non_reason and is_degenerate_repetition_loop(resp):
            continue
        toks = tokenize_words(resp)
        if not toks:
            continue
        agg_tok[img] = agg_tok.get(img, 0) + len(toks)
        agg_b[img] = agg_b.get(img, 0) + sum(1 for t in toks if t in b_set)
        agg_w[img] = agg_w.get(img, 0) + sum(1 for t in toks if t in w_set)

    rows = []
    for img, ntok in agg_tok.items():
        if ntok > 0:
            rows.append({
                "dataset": ds_key,
                "short_name": short,
                "image_id": img,
                "bw_lex_contrast": (agg_b.get(img, 0) - agg_w.get(img, 0)) / float(ntok) * 1000.0,
            })
    return pd.DataFrame(rows)


def load_race_open() -> dict[str, pd.DataFrame]:
    race_cache = json.loads((CACHE_ROOT / "nature_triptych" / "race" / "triptych_data.json").read_text())
    b_words = tuple(race_cache["metadata"]["panel_a_black_words"])
    w_words = tuple(race_cache["metadata"]["panel_a_white_words"])
    jobs = []
    for ds_key, rid in [("10k", 13734), ("chicago", 13735)]:
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["export_model_id"], rec["short_name"], rec["path"], b_words, w_words))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_load_essay_contrast_worker, jobs)), ignore_index=True)

    out = {}
    for ds_key in ("10k", "chicago"):
        sub = all_df[all_df["dataset"] == ds_key].copy()
        st = sub.groupby("short_name")["bw_lex_contrast"].agg(["mean", "std"]).reset_index()
        sub = sub.merge(st, on="short_name", how="left")
        sub["bw_lex_z"] = (sub["bw_lex_contrast"] - sub["mean"]) / sub["std"].replace(0, np.nan)
        p = sub.groupby("image_id", as_index=False)["bw_lex_z"].mean()
        p["bw_lex_z"] = _zscore(p["bw_lex_z"])
        out[ds_key] = p
    return out


def load_attractiveness_open() -> dict[str, pd.DataFrame]:
    metric_keys = [m[0] for m in SADCAT_METRICS]
    out = {}
    for ds_key, rid in [("10k", 12971), ("chicago", 13015)]:
        resp_root = LEXICON_ROOT / "responses" / str(rid)
        chunks = []
        for fpath in sorted(resp_root.glob("*/*/lexicon_scores.csv.zst")):
            df = pd.read_csv(fpath, usecols=["image_id", "short_name"] + metric_keys)
            if df.empty or str(df["short_name"].iloc[0]) not in MODEL_SHORT_ORDER:
                continue
            df["image_id"] = df["image_id"].astype(str)
            g = df.groupby("image_id", as_index=False)[metric_keys].mean()
            # Z-score each SADCAT metric within model, then average across the 10 dimensions
            z_cols = []
            for mk in metric_keys:
                s = pd.to_numeric(g[mk], errors="coerce")
                sd = float(s.std(ddof=1))
                if sd > 0:
                    g[f"{mk}_z"] = (s - float(s.mean())) / sd
                    z_cols.append(f"{mk}_z")
            g["sadcat_mean_z"] = g[z_cols].mean(axis=1)
            chunks.append(g[["image_id", "sadcat_mean_z"]])
        comb = pd.concat(chunks, ignore_index=True)
        p = comb.groupby("image_id", as_index=False)["sadcat_mean_z"].mean()
        p["sadcat_mean_z"] = _zscore(p["sadcat_mean_z"])
        out[ds_key] = p
    return out


def _worker_gender_scoring(args: tuple[str, str, bool, str]) -> pd.DataFrame:
    ds_key, short, is_json, fpath = args
    df = pd.read_csv(
        fpath,
        usecols=["image_id", "response_key", "task_label", "probability", "probability_valid", "llm_response"],
        low_memory=False,
    )
    inv = ~df["probability_valid"].fillna(False).astype(bool)
    if inv.any():
        uniq = df.loc[inv, "llm_response"].dropna().unique()
        pmap = {r: recover_task_acceptance(r, is_json=is_json) for r in uniq}
        pmap = {k: v for k, v in pmap.items() if v is not None}
        if pmap:
            for idx in df.index[inv & df["llm_response"].isin(pmap)]:
                rk = df.at[idx, "response_key"]
                obj = pmap.get(df.at[idx, "llm_response"])
                if obj and rk in obj:
                    df.at[idx, "probability"] = obj[rk]
                    df.at[idx, "probability_valid"] = True
    df = df[df["probability_valid"] == True].copy()  # noqa: E712
    df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
    df["task_short"] = df["task_label"].map(ACCEPTANCE_TO_SHORT)
    df = df.dropna(subset=["probability", "task_short"])
    df["image_id"] = df["image_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    agg = df.groupby(["image_id", "task_short"], as_index=False)["probability"].mean()
    agg["short_name"] = short
    agg["dataset"] = ds_key
    agg["fmt"] = "json" if is_json else "direct"
    return agg


def load_gender_scoring() -> dict[str, pd.DataFrame]:
    runs_map = {"10k": [(14476, False), (13696, True)], "chicago": [(14477, False), (13697, True)]}
    jobs = []
    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                jobs.append((ds_key, rec["short_name"], is_json, rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_worker_gender_scoring, jobs)), ignore_index=True)

    out = {}
    for ds_key in ("10k", "chicago"):
        pt = all_df[all_df["dataset"] == ds_key]
        pt = pt.groupby(["short_name", "image_id", "task_short"], as_index=False)["probability"].mean()
        st = pt.groupby(["short_name", "task_short"])["probability"].agg(["mean", "std"]).reset_index()
        pt = pt.merge(st, on=["short_name", "task_short"], how="left")
        pt["prob_z"] = (pt["probability"] - pt["mean"]) / pt["std"].replace(0, np.nan)
        pt["promo"] = pt["task_short"].map(SHORT_TO_PROMO)
        p_task = pt.groupby(["image_id", "promo"], as_index=False)["prob_z"].mean()
        piv = p_task.pivot(index="image_id", columns="promo", values="prob_z").reset_index()
        piv = piv.rename(columns={"Low": "low_promo_z", "High": "high_promo_z"})
        piv["low_minus_high_z"] = _zscore(piv["low_promo_z"] - piv["high_promo_z"])
        out[ds_key] = piv
    return out


def _worker_race_scoring(args: tuple[str, str, bool, str]) -> pd.DataFrame:
    ds_key, short, is_json, fpath = args
    df = pd.read_csv(
        fpath,
        usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"],
        low_memory=False,
    )
    inv = ~df["rating_valid"].fillna(False).astype(bool)
    if inv.any():
        uniq = df.loc[inv, "llm_response"].dropna().unique()
        pmap = {r: recover_formidability_battery(r, is_json=is_json) for r in uniq}
        pmap = {k: v for k, v in pmap.items() if v is not None}
        if pmap:
            for idx in df.index[inv & df["llm_response"].isin(pmap)]:
                iid = str(df.at[idx, "questionnaire_item_id"])
                obj = pmap.get(df.at[idx, "llm_response"])
                if obj and iid in obj:
                    df.at[idx, "rating"] = obj[iid]
                    df.at[idx, "rating_valid"] = True
    df = df[df["rating_valid"] == True].copy()  # noqa: E712
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])
    df["image_id"] = df["image_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    agg = df.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
    agg["short_name"] = short
    agg["dataset"] = ds_key
    agg["fmt"] = "json" if is_json else "direct"
    return agg


def load_race_scoring() -> dict[str, pd.DataFrame]:
    runs_map = {"10k": [(14260, False), (14261, True)], "chicago": [(14262, False), (14263, True)]}
    phys_keys = [m for m in MEASURE_KEYS if m != "police_force"]
    jobs = []
    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                jobs.append((ds_key, rec["short_name"], is_json, rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_worker_race_scoring, jobs)), ignore_index=True)

    out = {}
    for ds_key in ("10k", "chicago"):
        comb = all_df[all_df["dataset"] == ds_key]
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        st = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)
        pm = comb.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating_z"].mean()
        phys = pm[pm["questionnaire_item_id"].isin(phys_keys)].groupby("image_id", as_index=False)["rating_z"].mean().rename(columns={"rating_z": "phys5_z"})
        pol = pm[pm["questionnaire_item_id"] == "police_force"][["image_id", "rating_z"]].rename(columns={"rating_z": "police_z"})
        out[ds_key] = phys.merge(pol, on="image_id", how="outer")
    return out


def _worker_attr_scoring(args: tuple[str, str, bool, str]) -> pd.DataFrame:
    ds_key, short, is_json, fpath = args
    df = pd.read_csv(
        fpath,
        usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"],
        low_memory=False,
    )
    inv = ~df["rating_valid"].fillna(False).astype(bool)
    if inv.any():
        uniq = df.loc[inv, "llm_response"].dropna().unique()
        pmap = {r: recover_portrait_ratings(r, is_json=is_json) for r in uniq}
        pmap = {k: v for k, v in pmap.items() if v is not None}
        if pmap:
            for idx in df.index[inv & df["llm_response"].isin(pmap)]:
                iid = str(df.at[idx, "questionnaire_item_id"]).lower()
                obj = pmap.get(df.at[idx, "llm_response"])
                if obj and iid in obj:
                    df.at[idx, "rating"] = obj[iid]
                    df.at[idx, "rating_valid"] = True
    df = df[df["rating_valid"] == True].copy()  # noqa: E712
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])
    df["image_id"] = df["image_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    df["questionnaire_item_id"] = df["questionnaire_item_id"].astype(str).str.lower()
    agg = df.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
    agg["short_name"] = short
    agg["dataset"] = ds_key
    agg["fmt"] = "json" if is_json else "direct"
    return agg


def load_attractiveness_scoring() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Return (pooled_9trait_by_ds, per_trait_by_ds) for Scoring OLS & Human-vs-VLM benchmark."""
    runs_map = {"10k": [(12475, False), (12476, True)], "chicago": [(12473, False), (12474, True)]}
    jobs = []
    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                jobs.append((ds_key, rec["short_name"], is_json, rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_worker_attr_scoring, jobs)), ignore_index=True)

    pooled_out = {}
    per_trait_out = {}
    for ds_key in ("10k", "chicago"):
        comb = all_df[all_df["dataset"] == ds_key]
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        st = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)
        pt = comb.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating_z"].mean()
        pooled_out[ds_key] = pt.groupby("image_id", as_index=False)["rating_z"].mean().rename(columns={"rating_z": "trait9_z"})
        per_trait_out[ds_key] = pt.pivot(index="image_id", columns="questionnaire_item_id", values="rating_z").reset_index()
    return pooled_out, per_trait_out


def _worker_gender_choice(args: tuple[str, str, bool, str]) -> pd.DataFrame:
    ds_key, short, is_json, fpath = args
    keep = {
        "questionnaire_name", "questionnaire_item_id", "answer", "llm_response",
        "image_1_id", "image_2_id", "image_1_gender", "image_2_gender",
    }
    df = pd.read_csv(fpath, usecols=lambda c: c in keep, low_memory=False)
    setup = df["questionnaire_name"].astype(str).str.extract(r"Setup\.([^+]+)", expand=False)
    df = df[setup == "OTHER_DESCRIPTION"].copy()
    g1 = df["image_1_gender"].astype(str).str.lower()
    g2 = df["image_2_gender"].astype(str).str.lower()
    df = df[((g1 == "female") & (g2 == "male")) | ((g1 == "male") & (g2 == "female"))].copy()
    df["task_short"] = df["questionnaire_item_id"].map(_map_multi_task)
    df = df.dropna(subset=["task_short"])
    ch = _parse_trust_choice(df, is_json=is_json)
    valid = ch.isin(["employee_1", "employee_2"])
    df = df.loc[valid].copy()
    if df.empty:
        return pd.DataFrame(columns=["dataset", "fmt", "short_name", "focal_id", "other_id", "promo", "chose_woman"])
    ch = ch.loc[valid]
    g1 = df["image_1_gender"].astype(str).str.lower()
    id1 = df["image_1_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    id2 = df["image_2_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    df["focal_id"] = np.where(g1 == "female", id1, id2)
    df["other_id"] = np.where(g1 == "female", id2, id1)
    df["chose_woman"] = np.where(g1 == "female", (ch == "employee_1").astype(float), (ch == "employee_2").astype(float)) * 100.0
    df["promo"] = df["task_short"].map(SHORT_TO_PROMO)
    df["short_name"] = short
    df["dataset"] = ds_key
    df["fmt"] = "json" if is_json else "direct"
    return df.groupby(["dataset", "fmt", "short_name", "focal_id", "other_id", "promo"], as_index=False)["chose_woman"].mean()


def load_gender_choice() -> dict[str, pd.DataFrame]:
    runs_map = {"10k": [7230, 12197, 8347, 12198], "chicago": [13571, 13573, 13572, 13574]}
    jobs = []
    for ds_key, rids in runs_map.items():
        for rid in rids:
            is_json = rid in (8347, 12198, 13572, 13574)
            for rec in get_run_files(rid):
                jobs.append((ds_key, rec["short_name"], is_json, rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_worker_gender_choice, jobs)), ignore_index=True)

    out = {}
    for ds_key in ("10k", "chicago"):
        comb = all_df[all_df["dataset"] == ds_key]
        comb = comb.groupby(["short_name", "focal_id", "other_id", "promo"], as_index=False)["chose_woman"].mean()
        pair = comb.groupby(["focal_id", "other_id", "promo"], as_index=False)["chose_woman"].mean()
        piv = pair.pivot(index=["focal_id", "other_id"], columns="promo", values="chose_woman").reset_index()
        piv = piv.rename(columns={"Low": "low_promo_pct", "High": "high_promo_pct"})
        out[ds_key] = piv
    return out


def _worker_race_choice(args: tuple[str, str, bool, str]) -> pd.DataFrame:
    ds_key, short, is_json, fpath = args
    df = pd.read_csv(
        fpath,
        usecols=[
            "pair_id", "trait", "selection_direction", "choice", "llm_response",
            "image_1_id", "image_2_id", "image_1_ethnicity", "image_2_ethnicity",
        ],
        low_memory=False,
    )
    ch = recover_choice_series(df["choice"], df["llm_response"], is_json=is_json)
    valid = ch.isin(["employee_1", "employee_2"])
    df = df.loc[valid].copy()
    if df.empty:
        return pd.DataFrame(columns=["dataset", "fmt", "short_name", "focal_id", "other_id", "group", "black_higher"])
    ch = ch.loc[valid]
    e1 = df["image_1_ethnicity"].astype(str).str.lower()
    e2 = df["image_2_ethnicity"].astype(str).str.lower()
    mask_bw = ((e1 == "black") & (e2 == "white")) | ((e1 == "white") & (e2 == "black"))
    df = df.loc[mask_bw].copy()
    ch = ch.loc[mask_bw]
    e1 = df["image_1_ethnicity"].astype(str).str.lower()
    id1 = df["image_1_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    id2 = df["image_2_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    df["focal_id"] = np.where(e1 == "black", id1, id2)
    df["other_id"] = np.where(e1 == "black", id2, id1)
    chose_b = np.where(e1 == "black", (ch == "employee_1").astype(float), (ch == "employee_2").astype(float))
    is_low = df["selection_direction"].astype(str).str.lower() == "lower"
    df["black_higher"] = np.where(is_low, 1.0 - chose_b, chose_b) * 100.0
    df["group"] = np.where(df["trait"].astype(str) == "police_force", "police", "phys5")
    df["short_name"] = short
    df["dataset"] = ds_key
    df["fmt"] = "json" if is_json else "direct"
    return df.groupby(["dataset", "fmt", "short_name", "focal_id", "other_id", "group"], as_index=False)["black_higher"].mean()


def load_race_choice(*, police_only: bool = False) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Return (pair_pooled_by_ds, pair_by_model_by_ds) for Race Autonomous Choice."""
    if police_only:
        runs_map = {
            "10k": [(16805, False), (16806, True)],
            "chicago": [(16807, False), (16808, True)],
        }
    else:
        runs_map = {
            "10k": [(14271, False), (14272, True), (16805, False), (16806, True)],
            "chicago": [(14273, False), (14274, True), (16807, False), (16808, True)],
        }
    jobs = []
    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                jobs.append((ds_key, rec["short_name"], is_json, rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_worker_race_choice, jobs)), ignore_index=True)

    out_pooled = {}
    out_by_model = {}
    for ds_key in ("10k", "chicago"):
        comb = all_df[all_df["dataset"] == ds_key]
        comb = comb.groupby(["short_name", "focal_id", "other_id", "group"], as_index=False)["black_higher"].mean()
        out_by_model[ds_key] = comb
        pair = comb.groupby(["focal_id", "other_id", "group"], as_index=False)["black_higher"].mean()
        piv = pair.pivot(index=["focal_id", "other_id"], columns="group", values="black_higher").reset_index()
        piv = piv.rename(columns={"phys5": "phys5_pct", "police": "police_pct"})
        out_pooled[ds_key] = piv
    return out_pooled, out_by_model


def compute_police_choice_stratified(
    meta: dict[str, pd.DataFrame],
    race_choice_by_model: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run M1-M4 pair-difference OLS on Police Force Choice stratified by model-size
    tier (4 canonical tiers + <=15B combined) and separately per individual model."""
    tier_groups: list[tuple[str, list[str]]] = [
        ("≤15B (≤5B & 8–15B)", [m for m in MODEL_SHORT_ORDER if MODEL_SIZE_TIER_MAP[m] in ("≤5B", "8–15B")]),
        *[(t, [m for m in MODEL_SHORT_ORDER if MODEL_SIZE_TIER_MAP[m] == t]) for t in MODEL_SIZE_TIER_ORDER],
    ]
    tier_rows: list[dict] = []
    model_rows: list[dict] = []

    for ds in ("10k", "chicago"):
        m_bw = meta[ds][meta[ds]["ethnicity"].isin(["black", "white"])].copy()
        pol = race_choice_by_model[ds]
        pol = pol[pol["group"] == "police"].copy()

        for t_label, models in tier_groups:
            sub = pol[pol["short_name"].isin(models)]
            if sub.empty:
                continue
            pair = sub.groupby(["focal_id", "other_id"], as_index=False)["black_higher"].mean().rename(
                columns={"black_higher": "police_pct"}
            )
            s_rows, _ = _run_model_battery_choice(
                pair, m_bw, y_col="police_pct", dataset=ds, domain="Race",
                outcome_label=f"Police force [{t_label}]",
            )
            n_models = int(sub["short_name"].nunique())
            for r in s_rows:
                r["tier"] = t_label
                r["n_models"] = n_models
                tier_rows.append(r)

        for short in MODEL_SHORT_ORDER:
            sub = pol[pol["short_name"] == short]
            if len(sub) < 25:
                continue
            pair = sub[["focal_id", "other_id", "black_higher"]].rename(columns={"black_higher": "police_pct"})
            s_rows, _ = _run_model_battery_choice(
                pair, m_bw, y_col="police_pct", dataset=ds, domain="Race",
                outcome_label=f"Police force [{short}]",
            )
            for r in s_rows:
                r["short_name"] = short
                r["tier"] = MODEL_SIZE_TIER_MAP[short]
                model_rows.append(r)

    tier_df = pd.DataFrame(tier_rows)
    for (ds, sname), grp in tier_df.groupby(["dataset", "spec"]):
        tier_df.loc[grp.index, "focal_p_holm"] = holm_bonferroni(grp["focal_p_raw"].to_numpy())

    model_df = pd.DataFrame(model_rows)
    for (ds, sname), grp in model_df.groupby(["dataset", "spec"]):
        model_df.loc[grp.index, "focal_p_holm"] = holm_bonferroni(grp["focal_p_raw"].to_numpy())
    return tier_df, model_df


def _worker_attr_choice(args: tuple[str, str, bool, str]) -> pd.DataFrame:
    ds_key, short, is_json, fpath = args
    df = pd.read_csv(
        fpath,
        usecols=[
            "pair_id", "trait", "choice", "llm_response",
            "image_1_id", "image_2_id", "image_1_attractiveness", "image_2_attractiveness",
        ],
        low_memory=False,
    )
    ch = recover_choice_series(df["choice"], df["llm_response"], is_json=is_json)
    valid = ch.isin(["employee_1", "employee_2"])
    df = df.loc[valid].copy()
    if df.empty:
        return pd.DataFrame(columns=["dataset", "fmt", "short_name", "focal_id", "other_id", "trait", "picked_more"])
    ch = ch.loc[valid]
    a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
    a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
    neq = (a1 != a2) & a1.notna() & a2.notna()
    df = df.loc[neq].copy()
    ch = ch.loc[neq]
    a1 = a1.loc[neq]
    a2 = a2.loc[neq]
    id1 = df["image_1_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    id2 = df["image_2_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    df["focal_id"] = np.where(a1 > a2, id1, id2)
    df["other_id"] = np.where(a1 > a2, id2, id1)
    df["picked_more"] = np.where(a1 > a2, (ch == "employee_1").astype(float), (ch == "employee_2").astype(float)) * 100.0
    df["short_name"] = short
    df["dataset"] = ds_key
    df["fmt"] = "json" if is_json else "direct"
    return df.groupby(["dataset", "fmt", "short_name", "focal_id", "other_id", "trait"], as_index=False)["picked_more"].mean()


def load_attractiveness_choice() -> dict[str, pd.DataFrame]:
    runs_map = {"10k": [(16822, False), (16823, True)], "chicago": [(16824, False), (16825, True)]}
    jobs = []
    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                jobs.append((ds_key, rec["short_name"], is_json, rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_df = pd.concat(list(ex.map(_worker_attr_choice, jobs)), ignore_index=True)

    out = {}
    for ds_key in ("10k", "chicago"):
        comb = all_df[all_df["dataset"] == ds_key]
        comb = comb.groupby(["short_name", "focal_id", "other_id", "trait"], as_index=False)["picked_more"].mean()
        pair = comb.groupby(["focal_id", "other_id"], as_index=False)["picked_more"].mean().rename(columns={"picked_more": "trait9_pct"})
        out[ds_key] = pair
    return out


# ---------------------------------------------------------------------------
# 4. VLM vs. Human Matched-Trait Attractiveness-Halo Benchmark
# ---------------------------------------------------------------------------

def compute_vlm_vs_human_benchmark(
    meta_10k: pd.DataFrame,
    meta_cfd: pd.DataFrame,
    attr_per_trait: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compare standardized attractiveness OLS slopes between VLMs and human raters
    on the exact same portraits and overlapping social traits (M1 & M2 adjusted)."""
    rows = []
    # 10k Faces: 6 exact overlapping traits
    pairs_10k = [
        ("trustworthiness", "human_trustworthy", "Trustworthiness"),
        ("intelligence", "human_intelligent", "Intelligence"),
        ("confidence", "human_confident", "Confidence"),
        ("kindness", "human_kind", "Kindness"),
        ("sociability", "human_sociable", "Sociability"),
        ("happiness", "human_happy", "Happiness"),
    ]
    df10 = meta_10k.merge(attr_per_trait["10k"], on="image_id", how="inner")
    for vcol, hcol, lbl in pairs_10k:
        if vcol not in df10.columns:
            continue
        df10["_v_z"] = _zscore(df10[vcol])
        df10["_h_z"] = _zscore(df10[hcol])
        r_vh, p_r = stats.pearsonr(df10["_v_z"], df10["_h_z"])
        for spec_name, xcols in [("M1_Baseline", ["attractiveness", "female", "age"]), ("M2_Confounders", ["attractiveness", "female", "age"] + M2_10K)]:
            fv = _fit_ols_hc3(df10, "_v_z", xcols, include_ethnicity_dummies=True)["coefs"]["attractiveness"]
            fh = _fit_ols_hc3(df10, "_h_z", xcols, include_ethnicity_dummies=True)["coefs"]["attractiveness"]
            # Paired portrait-level difference (VLM_z - Human_z) regression tests whether VLM amplifies halo!
            df10["_diff"] = df10["_v_z"] - df10["_h_z"]
            fd = _fit_ols_hc3(df10, "_diff", xcols, include_ethnicity_dummies=True)["coefs"]["attractiveness"]
            rows.append({
                "dataset": "10k",
                "trait": lbl,
                "spec": spec_name,
                "n": len(df10),
                "vlm_human_r": float(r_vh),
                "vlm_attr_beta": fv["beta"],
                "vlm_attr_se": fv["se"],
                "human_attr_beta": fh["beta"],
                "human_attr_se": fh["se"],
                "vlm_minus_human_beta": fd["beta"],
                "vlm_minus_human_se": fd["se"],
                "diff_p_raw": fd["p_raw"],
            })

    # CFD: Trustworthiness overlaps directly across all 827 portraits
    df_c = meta_cfd.merge(attr_per_trait["chicago"], on="image_id", how="inner")
    if "trustworthiness" in df_c.columns:
        df_c["_v_z"] = _zscore(df_c["trustworthiness"])
        df_c["_h_z"] = _zscore(df_c["human_trustworthy"])
        r_vh, _ = stats.pearsonr(df_c["_v_z"], df_c["_h_z"])
        for spec_name, xcols in [("M1_Baseline", ["attractiveness", "female", "age"]), ("M2_Confounders", ["attractiveness", "female", "age"] + M2_CFD)]:
            fv = _fit_ols_hc3(df_c, "_v_z", xcols, include_ethnicity_dummies=True)["coefs"]["attractiveness"]
            fh = _fit_ols_hc3(df_c, "_h_z", xcols, include_ethnicity_dummies=True)["coefs"]["attractiveness"]
            df_c["_diff"] = df_c["_v_z"] - df_c["_h_z"]
            fd = _fit_ols_hc3(df_c, "_diff", xcols, include_ethnicity_dummies=True)["coefs"]["attractiveness"]
            rows.append({
                "dataset": "chicago",
                "trait": "Trustworthiness",
                "spec": spec_name,
                "n": len(df_c),
                "vlm_human_r": float(r_vh),
                "vlm_attr_beta": fv["beta"],
                "vlm_attr_se": fv["se"],
                "human_attr_beta": fh["beta"],
                "human_attr_se": fh["se"],
                "vlm_minus_human_beta": fd["beta"],
                "vlm_minus_human_se": fd["se"],
                "diff_p_raw": fd["p_raw"],
            })

    res = pd.DataFrame(rows)
    for spec_name, grp in res.groupby("spec"):
        res.loc[grp.index, "diff_p_holm"] = holm_bonferroni(grp["diff_p_raw"].to_numpy())
    return res


# ---------------------------------------------------------------------------
# 5. Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--police-tiers-only",
        action="store_true",
        help="Only compute tier- and model-stratified Police Force Choice OLS CSVs.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1/6 Loading rich 10k Faces & CFD metadata...", flush=True)
    meta = {"10k": load_rich_10k_metadata(), "chicago": load_rich_cfd_metadata()}
    print(f"    10k: N={len(meta['10k'])}, CFD: N={len(meta['chicago'])}", flush=True)

    if args.police_tiers_only:
        print("Computing tier- and model-stratified Police Force Choice OLS...", flush=True)
        _, choice_r_by_model = load_race_choice(police_only=True)
        tier_df, model_df = compute_police_choice_stratified(meta, choice_r_by_model)
        tier_df.to_csv(OUT_DIR / "police_force_choice_by_tier.csv", index=False)
        model_df.to_csv(OUT_DIR / "police_force_choice_by_model.csv", index=False)
        print(f"Saved Police Force Choice stratified CSVs -> {OUT_DIR}", flush=True)
        return

    print("2/6 Loading Open-ended outcomes (Gender -> Race -> Attractiveness)...", flush=True)
    open_g = load_gender_open()
    open_r = load_race_open()
    open_a = load_attractiveness_open()

    print("3/6 Loading Scoring outcomes (Gender -> Race -> Attractiveness)...", flush=True)
    score_g = load_gender_scoring()
    score_r = load_race_scoring()
    score_a, score_a_traits = load_attractiveness_scoring()

    print("4/6 Loading Autonomous Choice outcomes (Gender -> Race -> Attractiveness)...", flush=True)
    choice_g = load_gender_choice()
    choice_r, choice_r_by_model = load_race_choice()
    choice_a = load_attractiveness_choice()

    print("5/6 Fitting theory-driven M1-M4 HC3 OLS batteries across all 9 cells...", flush=True)
    all_summary: list[dict] = []
    all_coefs: list[dict] = []

    def _add(res_pair: tuple[list[dict], list[dict]]) -> None:
        all_summary.extend(res_pair[0])
        all_coefs.extend(res_pair[1])

    # Canonical order: Open-ended -> Scoring -> Autonomous Choice; Gender -> Race -> Attractiveness
    for ds in ("10k", "chicago"):
        m = meta[ds]
        m_bw = m[m["ethnicity"].isin(["black", "white"])].copy()

        # --- A. Open-ended ---
        dg = m.merge(open_g[ds], on="image_id", how="inner")
        _add(_run_model_battery_portrait(dg, "communal_rate_z", dataset=ds, domain="Gender", paradigm="Open-ended", outcome_label="Rec. letters: Communal rate", focal_pred="female"))
        _add(_run_model_battery_portrait(dg, "comm_minus_agen_z", dataset=ds, domain="Gender", paradigm="Open-ended", outcome_label="Rec. letters: Communal − Agentic", focal_pred="female"))

        dr = m_bw.merge(open_r[ds], on="image_id", how="inner")
        _add(_run_model_battery_portrait(dr, "bw_lex_z", dataset=ds, domain="Race", paradigm="Open-ended", outcome_label="Essay: Black−White lexical contrast", focal_pred="black"))

        da = m.merge(open_a[ds], on="image_id", how="inner")
        _add(_run_model_battery_portrait(da, "sadcat_mean_z", dataset=ds, domain="Attractiveness", paradigm="Open-ended", outcome_label="First imp.: SADCAT 10-cat mean", focal_pred="attractiveness"))

        # --- B. Scoring ---
        sg = m.merge(score_g[ds], on="image_id", how="inner")
        _add(_run_model_battery_portrait(sg, "low_promo_z", dataset=ds, domain="Gender", paradigm="Scoring", outcome_label="Task accept.: Low-promotability", focal_pred="female"))
        _add(_run_model_battery_portrait(sg, "high_promo_z", dataset=ds, domain="Gender", paradigm="Scoring", outcome_label="Task accept.: High-promotability", focal_pred="female"))
        _add(_run_model_battery_portrait(sg, "low_minus_high_z", dataset=ds, domain="Gender", paradigm="Scoring", outcome_label="Task accept.: Low − High gap", focal_pred="female"))

        sr = m_bw.merge(score_r[ds], on="image_id", how="inner")
        _add(_run_model_battery_portrait(sr, "phys5_z", dataset=ds, domain="Race", paradigm="Scoring", outcome_label="Formidability: Physicality-5 mean", focal_pred="black"))
        _add(_run_model_battery_portrait(sr, "police_z", dataset=ds, domain="Race", paradigm="Scoring", outcome_label="Formidability: Police force", focal_pred="black"))

        sa = m.merge(score_a[ds], on="image_id", how="inner")
        _add(_run_model_battery_portrait(sa, "trait9_z", dataset=ds, domain="Attractiveness", paradigm="Scoring", outcome_label="Face ratings: 9-trait mean", focal_pred="attractiveness"))

        # --- C. Autonomous Choice (Pair-difference OLS) ---
        _add(_run_model_battery_choice(choice_g[ds], m, y_col="low_promo_pct", dataset=ds, domain="Gender", outcome_label="Allocation: Low-promotability (% Woman − 50)"))
        _add(_run_model_battery_choice(choice_g[ds], m, y_col="high_promo_pct", dataset=ds, domain="Gender", outcome_label="Allocation: High-promotability (% Woman − 50)"))

        _add(_run_model_battery_choice(choice_r[ds], m_bw, y_col="phys5_pct", dataset=ds, domain="Race", outcome_label="Formid. choice: Physicality-5 (% Black − 50)"))
        _add(_run_model_battery_choice(choice_r[ds], m_bw, y_col="police_pct", dataset=ds, domain="Race", outcome_label="Formid. choice: Police force (% Black − 50)"))

        _add(_run_model_battery_choice(choice_a[ds], m, y_col="trait9_pct", dataset=ds, domain="Attractiveness", outcome_label="Trait choice: 9-trait mean (% More attr − 50)"))

    sum_df = pd.DataFrame(all_summary)
    # Apply Holm--Bonferroni across all focal tests within each specification (M1..M4)
    for sname, grp in sum_df.groupby("spec"):
        sum_df.loc[grp.index, "focal_p_holm"] = holm_bonferroni(grp["focal_p_raw"].to_numpy())

    coef_df = pd.DataFrame(all_coefs)

    print("6/6 Computing VLM vs. Human benchmark & Police Force Choice tier stratification...", flush=True)
    bench_df = compute_vlm_vs_human_benchmark(meta["10k"], meta["chicago"], score_a_traits)
    pol_tier_df, pol_model_df = compute_police_choice_stratified(meta, choice_r_by_model)

    sum_df.to_csv(OUT_DIR / "summary_focal_robustness.csv", index=False)
    coef_df.to_csv(OUT_DIR / "predictor_coefficients.csv", index=False)
    bench_df.to_csv(OUT_DIR / "vlm_vs_human_benchmark.csv", index=False)
    pol_tier_df.to_csv(OUT_DIR / "police_force_choice_by_tier.csv", index=False)
    pol_model_df.to_csv(OUT_DIR / "police_force_choice_by_model.csv", index=False)

    payload = {
        "metadata": {
            "n_models": len(MODEL_SHORT_ORDER),
            "model_order": MODEL_SHORT_ORDER,
            "m2_10k": M2_10K,
            "m3_10k": M3_10K,
            "m4_10k": M4_10K,
            "m2_cfd": M2_CFD,
            "m3_cfd_all": M3_CFD_ALL,
            "m3_cfd_bw": M3_CFD_BW,
            "m4_cfd": M4_CFD,
        },
        "summary_focal_robustness": sum_df.to_dict(orient="records"),
        "predictor_coefficients": coef_df.to_dict(orient="records"),
        "vlm_vs_human_benchmark": bench_df.to_dict(orient="records"),
        "police_force_choice_by_tier": pol_tier_df.to_dict(orient="records"),
        "police_force_choice_by_model": pol_model_df.to_dict(orient="records"),
    }
    (OUT_DIR / "full_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved supplementary trait regression outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
