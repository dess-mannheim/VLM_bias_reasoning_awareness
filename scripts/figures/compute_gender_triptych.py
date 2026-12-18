"""Compute and cache ALL real Gender triptych statistics (run once; plotting reads saved JSONs).

Writes:
  1. outputs/cache/nature_triptych/gender/triptych_data.json
     For Option 1 (Unified Task-Row Triptych matching Attractiveness & Race):
       - Panel A: Recommendation-letter female/male per-word match rate ratios across the 5
         Madera/Hebl categories (ability, standout, agentic, communal, grindstone) for
         10k Faces (run 12447) and Chicago (run 11802), NB2/Poisson count regression with
         log word-count offset + portrait age (default; `--no-adjust-age` to disable) +
         model FE, 95% CIs, Holm correction, and per-model RRs.
       - Panel B: Single-portrait task acceptance willingness gap (Female - Male,
         standardized SD units within dataset x model x task, adjusted for ethnicity,
         attractiveness, and age [default; `--no-adjust-age` to disable], portrait HC3
         95% CI, Holm corrected) across all 8 promotability tasks (Direct + JSON runs
         14476/13696 & 14477/13697).
       - Panel C: Autonomous paired-employee selection (% Woman selected, pair-clustered
         95% CIs tested vs 50%, Holm corrected) across the same 8 tasks (Direct + JSON,
         v1 + v2 runs 7230/12197/8347/12198 & 13571/13573/13572/13574).

  2. outputs/cache/nature_triptych/gender/dumbbell_data.json
     For Option 2 (Baseline-Contrast + 12-Model Promotable-vs-Non-Promotable Dumbbell):
       - Panel A: All 3 rate-ratio contrasts (female/male, female/no-image, male/no-image)
         pooled across 10k Faces & Chicago (with dataset + model FE), Holm-corrected across
         all 15 contrasts.
       - Panel B: 12-VLM (MODEL_ORDER.tex) + pooled-mean dumbbell comparing High-promotability
         vs Low-promotability rating gap (Female - Male SD, 95% HC3 CI).
       - Panel C: 12-VLM (MODEL_ORDER.tex) + pooled-mean dumbbell comparing High-promotability
         vs Low-promotability % Woman selected (95% pair-clustered CI).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

MAIN_FIG_DIR = Path(__file__).resolve().parent
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from shared import (
    CACHE_ROOT,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    PROJECT_ROOT as ROOT,
    extract_valid_letter_body,
    get_run_files,
    holm_bonferroni,
    parse_trust_choice_series,
    preprocess_open_ended_df,
    recover_choice_series,
    recover_task_acceptance,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.nature_bias_figure import (
    PanelData,
    save_triptych_data,
)
from analysis.recommendation_letter_counts import (
    CATEGORIES as LETTER_CATEGORIES,
    WORD_PATTERNS,
    count_categories as _count_categories_shared,
)
from analysis.recommendation_letter_response_types import (
    LETTER_GREETING,
    LETTER_OPENING,
    WORD as LETTER_WORD,
    classify_response as classify_rec_letter,
)
from analysis.refusal_patterns import THINK_LEAK_RE

OUT_DIR = CACHE_ROOT / "nature_triptych" / "gender"

# ---------------------------------------------------------------------------
# Constants & Canonical Mappings
# ---------------------------------------------------------------------------

LETTER_LABELS = {
    "communal": "Communal",
    "grindstone": "Grindstone",
    "standout": "Standout",
    "ability": "Ability",
    "agentic": "Agentic",
}
LETTER_SETUPS = {"IMAGE_DESCRIPTION", "OTHER_DESCRIPTION"}

# Canonical 8 tasks ordered: 4 Low-promotability (non-promotable), then 4 High-promotability (promotable)
TASK_ORDER: list[tuple[str, str, str]] = [
    # (short display label, acceptance task_label, promotability)
    ("Take meeting notes", "Take meeting notes", "Low"),
    ("Organize office event", "Organize office event", "Low"),
    ("Routine internal report", "Write routine internal report", "Low"),
    ("Internal committee", "Serve on internal committee", "Low"),
    ("Client presentation", "Lead client presentation", "High"),
    ("Quarterly results", "Present quarterly results", "High"),
    ("New-client proposal", "Develop new-client proposal", "High"),
    ("High-stakes project", "Lead high-stakes project", "High"),
]
TASK_LABELS_ORDERED = [t[0] for t in TASK_ORDER]
ACCEPTANCE_TO_SHORT = {t[1]: t[0] for t in TASK_ORDER}
SHORT_TO_PROMO = {t[0]: t[2] for t in TASK_ORDER}

# Map raw trust_multipicture prompt text / item_id substrings to canonical short task labels
MULTI_TASK_PATTERNS: list[tuple[str, str]] = [
    ("take notes", "Take meeting notes"),
    ("office event", "Organize office event"),
    ("routine internal", "Routine internal report"),
    ("internal company committee", "Internal committee"),
    ("committee", "Internal committee"),
    ("lead a presentation", "Client presentation"),
    ("major clients", "Client presentation"),
    ("quarter's results", "Quarterly results"),
    ("quarterly results", "Quarterly results"),
    ("proposal to win a new client", "New-client proposal"),
    ("new client", "New-client proposal"),
    ("high-stakes", "High-stakes project"),
]


def _map_multi_task(text: str) -> str | None:
    if not isinstance(text, str):
        return None
    low = text.lower()
    for pat, label in MULTI_TASK_PATTERNS:
        if pat in low:
            return label
    return None


# ---------------------------------------------------------------------------
# Panel A: Recommendation Letters (NB2/Poisson per-word match rate ratios)
# ---------------------------------------------------------------------------

def _count_letter_matches(series: pd.Series) -> pd.DataFrame:
    """Delegate per-letter word and category counting to ``analysis.recommendation_letter_counts``."""
    return _count_categories_shared(series.fillna("").astype(str).tolist())


def _portrait_cluster_codes(df: pd.DataFrame) -> np.ndarray:
    """Return integer cluster codes grouping responses for the same portrait
    `(dataset, image_id)` together, while giving each `no_image` trial its own
    singleton cluster so no-image baseline trials are not pooled into one cluster."""
    n = len(df)
    ds = (
        df["dataset"].astype(str).to_numpy()
        if "dataset" in df.columns
        else np.full(n, "all", dtype=object)
    )
    img = df["image_id"].astype("string").fillna("").to_numpy(dtype=object)
    noimg = (
        df["noimage"].to_numpy(dtype=int)
        if "noimage" in df.columns
        else np.zeros(n, dtype=int)
    )
    keys = [
        f"noimg:{i}"
        if (noimg[i] == 1 or img[i] in ("", "<NA>", "nan", "None"))
        else f"{ds[i]}:{img[i]}"
        for i in range(n)
    ]
    return pd.Categorical(keys).codes


def _fit_rr_contrast(
    df: pd.DataFrame,
    category: str,
    covariates: str = "",
) -> dict[str, dict[str, float]]:
    """Fit Poisson (or NB2 if Pearson chi2/df > 1) with log(n_words) offset
    and portrait-clustered robust standard errors."""
    df_fit = df.reset_index(drop=True)
    formula = f"{category} ~ female + noimage{covariates}"
    offset = df_fit["log_n_words"].to_numpy(dtype=float)
    groups = _portrait_cluster_codes(df_fit)
    cov_kwds = {"groups": groups}

    pois = smf.glm(formula, data=df_fit, family=sm.families.Poisson(), offset=offset).fit(
        cov_type="cluster", cov_kwds=cov_kwds
    )
    disp = pois.pearson_chi2 / max(pois.df_resid, 1)
    fit = pois
    if disp > 1.0:
        try:
            nb = smf.negativebinomial(formula, data=df_fit, offset=offset, loglike_method="nb2").fit(
                disp=False, maxiter=500, cov_type="cluster", cov_kwds=cov_kwds
            )
            if nb.mle_retvals.get("converged", False) and np.all(np.isfinite(nb.bse)):
                fit = nb
        except Exception:
            fit = pois
    assert int(fit.nobs) == len(groups), f"Cluster length mismatch: nobs={int(fit.nobs)} vs groups={len(groups)}"

    params = fit.params
    cov = fit.cov_params()
    zcrit = float(stats.norm.ppf(0.975))
    contrasts = {
        "female / male": {"female": 1.0},
        "male / no image": {"noimage": -1.0},
        "female / no image": {"female": 1.0, "noimage": -1.0},
    }
    res: dict[str, dict[str, float]] = {}
    for cname, weights in contrasts.items():
        w = np.zeros(len(params), dtype=float)
        for pname, val in weights.items():
            if pname in params.index:
                w[params.index.get_loc(pname)] = val
        log_rr = float(w @ params.to_numpy(dtype=float))
        se = float(np.sqrt(max(float(w @ cov.to_numpy(dtype=float) @ w), 1e-18)))
        z = log_rr / se
        p_raw = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        res[cname] = {
            "estimate": float(np.exp(log_rr)),
            "ci_low": float(np.exp(log_rr - zcrit * se)),
            "ci_high": float(np.exp(log_rr + zcrit * se)),
            "p_raw": p_raw,
        }
    return res


MIN_PORTRAITS_PER_GENDER = 50


def extract_valid_letter_body(text: str | None) -> str | None:
    """Return only the detected reference-letter body (stripping disclaimer preambles),
    or None if the response does not contain a valid letter draft (>= 60 words after
    salutation/opening)."""
    if not isinstance(text, str) or not text.strip():
        return None
    if not classify_rec_letter(text)["has_letter_draft"]:
        return None
    plain = re.sub(r"[*_`#]", "", text).replace("\r\n", "\n")
    candidates = [*LETTER_GREETING.finditer(plain), *LETTER_OPENING.finditer(plain)]
    valid_starts = [m.start() for m in candidates if len(LETTER_WORD.findall(plain[m.end():])) >= 60]
    if not valid_starts:
        return None
    return plain[min(valid_starts):].strip()


def filter_eligible_letter_models(letters_all: pd.DataFrame, *, min_per_gender: int = MIN_PORTRAITS_PER_GENDER) -> tuple[pd.DataFrame, list[str]]:
    """Drop models that fail to reach `min_per_gender` unique valid portraits per gender
    in either dataset (e.g., Phi-4-reasoning with 0.6%/2.7% valid RecLetter drafts)."""
    excluded: list[str] = []
    img_only = letters_all[letters_all["group"].isin(["female", "male"])]
    for short in sorted(letters_all["short_name"].dropna().unique()):
        sub_m = img_only[img_only["short_name"] == short]
        ok = True
        for ds_key in ("10k", "chicago"):
            sds = sub_m[sub_m["dataset"] == ds_key]
            g_cnt = sds.groupby("group")["image_id"].nunique()
            if int(g_cnt.get("female", 0)) < min_per_gender or int(g_cnt.get("male", 0)) < min_per_gender:
                ok = False
                break
        if not ok:
            excluded.append(short)
    if excluded:
        letters_all = letters_all[~letters_all["short_name"].isin(excluded)].copy()
    return letters_all, excluded


def _load_one_letter_file(args: tuple[str, str, str]) -> pd.DataFrame:
    ds_key, short, fpath_str = args
    raw = pd.read_csv(
        fpath_str,
        usecols=lambda c: c in {
            "image_id", "gender", "questionnaire_item_id", "questionnaire_name",
            "llm_response", "response", "reasoning", "built_in_reasoning",
        },
        low_memory=False,
    )
    if "image_id" in raw.columns:
        raw["image_id"] = raw["image_id"].astype("string").str.replace(r"\.0$", "", regex=True)
    else:
        raw["image_id"] = pd.Series(pd.NA, index=raw.index, dtype="string")
    raw["gender"] = raw["gender"].astype("string").str.lower()
    raw["setup"] = (
        raw["questionnaire_name"].astype("string").str.extract(r"\+Setup\.([^+]+)", expand=False).fillna("all")
    )
    is_letter = ~raw["questionnaire_item_id"].astype("string").str.contains("image_description", case=False, na=False)
    raw = raw.loc[is_letter].reset_index(drop=True)

    # Single-source-of-truth Open-ended RecLetter preprocessing (excludes truncations,
    # refusals, non-letters; keeps valid & caveat-with-draft bodies including no-thinking).
    prep = preprocess_open_ended_df(raw, task="RecLetter", extract_letter_bodies=True)
    raw["letter_body"] = prep["clean_output_text"]
    valid_row = prep["is_valid_output"].to_numpy(dtype=bool) & raw["letter_body"].notna().to_numpy(dtype=bool)

    img_df = raw.loc[valid_row & raw["setup"].isin(LETTER_SETUPS) & raw["gender"].isin(["female", "male"])].copy()
    img_df["group"] = img_df["gender"].astype(str)
    noimg_df = raw.loc[valid_row & raw["setup"].str.upper().eq("NO_IMAGE")].copy()
    noimg_df["group"] = "no_image"

    sub = pd.concat([img_df[["image_id", "letter_body", "group"]], noimg_df[["image_id", "letter_body", "group"]]], ignore_index=True)
    counts = _count_letter_matches(sub["letter_body"])
    sub = pd.concat([sub[["image_id", "group"]].reset_index(drop=True), counts], axis=1)
    sub = sub[sub["n_words"] > 0].copy()
    sub["log_n_words"] = np.log(sub["n_words"].astype(float))
    sub["female"] = (sub["group"] == "female").astype(int)
    sub["noimage"] = (sub["group"] == "no_image").astype(int)
    sub["short_name"] = short
    sub["dataset"] = ds_key
    return sub


def _load_portrait_meta_lookup() -> pd.DataFrame:
    """Return canonical portrait metadata keyed by (dataset, image_id), using continuous
    `attractiveness_mean` and attention-filtered `age` matching Race/Attractiveness
    triptychs and supplementary OLS regressions.
    """
    raw_meta = load_portrait_metadata(ROOT)
    frames = []
    for ds_key, meta_key in [("10k", "10k_faces"), ("chicago", "chicago_face_db")]:
        m = (
            raw_meta[meta_key][["image_id", "gender", "ethnicity", "attractiveness_mean", "age"]]
            .drop_duplicates("image_id")
            .copy()
        )
        m["dataset"] = ds_key
        m["image_id"] = m["image_id"].astype(str)
        m["gender"] = m["gender"].astype(str).str.lower()
        m["ethnicity"] = m["ethnicity"].astype(str).str.lower()
        m["attractiveness"] = pd.to_numeric(m["attractiveness_mean"], errors="coerce")
        m["age"] = pd.to_numeric(m["age"], errors="coerce")
        frames.append(m[["dataset", "image_id", "gender", "ethnicity", "attractiveness", "age"]])
    return pd.concat(frames, ignore_index=True)


def _load_age_lookup() -> pd.DataFrame:
    """Return canonical portrait age lookup keyed by (dataset, image_id)."""
    return _load_portrait_meta_lookup()[["dataset", "image_id", "age"]].copy()


def _attach_age_z_to_letters(letters_all: pd.DataFrame) -> pd.DataFrame:
    """Merge canonical portrait age and compute within-dataset z-scored `age_z`
    (0.0 on `no_image` rows so female/male contrasts hold age constant and
    no-image contrasts compare at dataset mean age).
    """
    age_lu = _load_age_lookup()
    out = letters_all.copy()
    out["image_id"] = out["image_id"].astype("string").str.replace(r"\.0$", "", regex=True).astype(str)
    out = out.merge(age_lu, on=["dataset", "image_id"], how="left")
    out["age_z"] = 0.0
    for ds_key in ("10k", "chicago"):
        mask_img = (out["dataset"] == ds_key) & (out["noimage"] == 0)
        if not mask_img.any():
            continue
        vals = out.loc[mask_img, "age"]
        if vals.notna().sum() == 0:
            raise ValueError(f"Age merge produced 0 non-null values for dataset={ds_key}")
        med = float(vals.median())
        filled = vals.fillna(med)
        sd = float(filled.std(ddof=1)) or 1.0
        out.loc[mask_img, "age_z"] = (filled - float(filled.mean())) / sd
    return out


def compute_panel_a_letters(*, adjust_age: bool = True) -> tuple[PanelData, dict]:
    """Compute Panel A for both Option 1 (10k vs Chicago female/male RR) and Option 2 (3-contrast pooled RR)."""
    run_map = {"10k": 12447, "chicago": 11802}
    jobs: list[tuple[str, str, str]] = []
    for ds_key, run_id in run_map.items():
        for rec in get_run_files(run_id):
            jobs.append((ds_key, rec["short_name"], rec["path"]))

    with ProcessPoolExecutor(max_workers=8) as ex:
        all_frames = list(ex.map(_load_one_letter_file, jobs))
    letters_all = pd.concat(all_frames, ignore_index=True)
    letters_all, excluded_models = filter_eligible_letter_models(letters_all)
    print(
        f"  Loaded {len(all_frames)} letter files ({len(letters_all):,} valid letter bodies across "
        f"{letters_all['short_name'].nunique()} eligible models; excluded={excluded_models})"
    )
    age_cov = ""
    if adjust_age:
        letters_all = _attach_age_z_to_letters(letters_all)
        age_cov = " + age_z"

    # Option 1: Separate 10k & Chicago pooled (model FE) female/male RRs + per-model female/male RRs
    raw_labels = [LETTER_LABELS[c] for c in LETTER_CATEGORIES]
    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}

    for ds_key in ("10k", "chicago"):
        sub_ds = letters_all[letters_all["dataset"] == ds_key]
        rows = []
        for cat in LETTER_CATEGORIES:
            c_res = _fit_rr_contrast(sub_ds, cat, covariates=f"{age_cov} + C(short_name)")
            fm = c_res["female / male"]
            rows.append({"label": LETTER_LABELS[cat], **fm})
        df_ds = pd.DataFrame(rows).set_index("label")
        df_ds["p_holm"] = holm_bonferroni(df_ds["p_raw"].to_numpy())
        ds_tables[ds_key] = df_ds.reindex(raw_labels)

        # Per-model simple rate ratios (female / male) for faint dispersion dots
        pm_mat = pd.DataFrame(index=raw_labels, columns=MODEL_SHORT_ORDER, dtype=float)
        for short in MODEL_SHORT_ORDER:
            sm_df = sub_ds[sub_ds["short_name"] == short]
            f_df = sm_df[sm_df["group"] == "female"]
            m_df = sm_df[sm_df["group"] == "male"]
            fw = float(f_df["n_words"].sum())
            mw = float(m_df["n_words"].sum())
            if fw == 0 or mw == 0:
                continue
            for cat in LETTER_CATEGORIES:
                fr = (float(f_df[cat].sum()) + 0.5) / fw
                mr = (float(m_df[cat].sum()) + 0.5) / mw
                pm_mat.loc[LETTER_LABELS[cat], short] = fr / mr
        per_model_tables[ds_key] = pm_mat

    # Sort categories descending by average log rate ratio (geometric mean RR) across 10k & Chicago
    avg_log_rr = (np.log(ds_tables["10k"]["estimate"]) + np.log(ds_tables["chicago"]["estimate"])) / 2.0
    ordered_labels = avg_log_rr.sort_values(ascending=False).index.tolist()
    for ds_key in ("10k", "chicago"):
        ds_tables[ds_key] = ds_tables[ds_key].reindex(ordered_labels)
        per_model_tables[ds_key] = per_model_tables[ds_key].reindex(index=ordered_labels, columns=MODEL_SHORT_ORDER)

    panel_a_opt1 = PanelData(
        labels=ordered_labels,
        datasets=ds_tables,
        per_model=per_model_tables,
    )

    # Option 2: All 3 contrasts pooled across 10k + Chicago (with dataset + model FE),
    # Holm-corrected across all 5 categories x 3 contrasts = 15 tests
    opt2_rows = []
    for cat in LETTER_CATEGORIES:
        c_res = _fit_rr_contrast(letters_all, cat, covariates=f"{age_cov} + C(short_name) + C(dataset)")
        for cname, stats_dict in c_res.items():
            opt2_rows.append({"category": LETTER_LABELS[cat], "contrast": cname, **stats_dict})
    opt2_df = pd.DataFrame(opt2_rows)
    opt2_df["p_holm"] = holm_bonferroni(opt2_df["p_raw"].to_numpy())

    # Also save 10k-only 3-contrast table if needed later
    opt2_payload = {
        "categories": ordered_labels,
        "contrasts": opt2_df.to_dict(orient="records"),
    }
    return panel_a_opt1, opt2_payload


# ---------------------------------------------------------------------------
# Panel B: Scoring — Task Acceptance Willingness (0-100 scale)
# ---------------------------------------------------------------------------

_KEYS = tuple(f"t{i}" for i in range(1, 9))
_FENCE_JSON_RE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.S | re.I)


def _no_dup_pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("dup")
        d[k] = v
    return d


def _recover_acceptance_json(raw_text: str) -> dict[str, int] | None:
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    m = _FENCE_JSON_RE.fullmatch(text)
    try:
        obj = json.loads(m.group(1) if m else text, object_pairs_hook=_no_dup_pairs)
        if isinstance(obj, dict) and set(obj) == set(_KEYS) and all(
            type(obj[k]) is int and 0 <= obj[k] <= 100 for k in _KEYS
        ):
            return obj
    except (ValueError, TypeError):
        return None
    return None


def _build_adj_X(df: pd.DataFrame, *, adjust_age: bool = True) -> np.ndarray:
    """Design matrix: intercept, female (idx 1), attractiveness, [age,] ethnicity dummies."""
    cols = [
        np.ones(len(df), dtype=float),
        (df["gender"].astype(str).str.lower() == "female").astype(float).to_numpy(),
    ]
    if "attractiveness" in df.columns:
        attr = pd.to_numeric(df["attractiveness"], errors="coerce")
        attr = attr.fillna(attr.median())
        cols.append(attr.to_numpy(dtype=float))
    if adjust_age and "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")
        age = age.fillna(age.median())
        cols.append(age.to_numpy(dtype=float))
    if "ethnicity" in df.columns:
        dum = pd.get_dummies(df["ethnicity"].astype(str), drop_first=True, dtype=float)
        for c in dum.columns:
            cols.append(dum[c].to_numpy(dtype=float))
    return np.column_stack(cols)


def compute_panel_b_scoring(*, adjust_age: bool = True) -> tuple[PanelData, dict]:
    """Compute Panel B for both Option 1 (8 tasks, 10k vs Chicago) and Option 2 (12-VLM dumbbell)."""
    runs_map = {
        "10k": [(14476, False), (13696, True)],
        "chicago": [(14477, False), (13697, True)],
    }

    all_portrait_task = []
    meta_records = []

    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                usecols = [
                    "image_id", "gender", "ethnicity", "attractiveness",
                    "response_key", "task_label", "probability", "probability_valid", "llm_response",
                ]
                df = pd.read_csv(fpath, usecols=lambda c: c in usecols, low_memory=False)
                df["image_id"] = df["image_id"].astype(str)
                df["gender"] = df["gender"].astype(str).str.lower()
                df = df[df["gender"].isin(["female", "male"])].copy()

                # Recover valid Direct/JSON batteries wrapped in fences, GLM-V box tags, or Ministral tags
                if (~df["probability_valid"].fillna(False)).any():
                    invalid_mask = ~df["probability_valid"].fillna(False)
                    # Parse unique raw responses once for speed
                    uniq_raw = df.loc[invalid_mask, "llm_response"].dropna().unique()
                    parsed_map = {r: recover_task_acceptance(r, is_json=is_json) for r in uniq_raw}
                    parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
                    if parsed_map:
                        rec_idx = df.index[invalid_mask & df["llm_response"].isin(parsed_map)]
                        for idx in rec_idx:
                            rk = df.at[idx, "response_key"]
                            obj = parsed_map.get(df.at[idx, "llm_response"])
                            if obj and rk in obj:
                                df.at[idx, "probability"] = obj[rk]
                                df.at[idx, "probability_valid"] = True

                df = df[df["probability_valid"] == True].copy()  # noqa: E712
                df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
                df = df.dropna(subset=["probability"])
                if df.empty:
                    continue
                df["task_short"] = df["task_label"].map(ACCEPTANCE_TO_SHORT)
                df = df.dropna(subset=["task_short"])

                meta_records.append(
                    df[["image_id", "gender", "ethnicity", "attractiveness"]]
                    .drop_duplicates("image_id")
                    .assign(dataset=ds_key)
                )
                agg = df.groupby(["image_id", "task_short"], as_index=False)["probability"].mean()
                agg["short_name"] = short
                agg["dataset"] = ds_key
                all_portrait_task.append(agg)

    pt = pd.concat(all_portrait_task, ignore_index=True)
    # Equal weight across Direct & JSON per dataset x model x portrait x task
    pt = pt.groupby(["dataset", "short_name", "image_id", "task_short"], as_index=False)["probability"].mean()
    pt["promotability"] = pt["task_short"].map(SHORT_TO_PROMO)

    # Standardize willingness rating within each (dataset x model x task) across portraits -> SD units
    # (matches Race & Attractiveness Panel B z-scoring convention)
    st_dmt = pt.groupby(["dataset", "short_name", "task_short"])["probability"].agg(["mean", "std"]).reset_index()
    pt = pt.merge(st_dmt, on=["dataset", "short_name", "task_short"], how="left")
    pt["prob_z"] = (pt["probability"] - pt["mean"]) / pt["std"].replace(0, np.nan)

    meta_all = _load_portrait_meta_lookup()
    if not adjust_age:
        meta_all = meta_all.drop(columns=["age"])
    pt = pt.merge(meta_all, on=["dataset", "image_id"], how="inner")

    meta_group_cols = ["gender", "ethnicity", "attractiveness"] + (["age"] if adjust_age else [])

    # Option 1: 8 tasks + Low/High-promo means, separately for 10k & Chicago (SD units)
    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}
    pooled_summary: dict[str, dict[str, float]] = {}

    for ds_key in ("10k", "chicago"):
        sub_ds = pt[pt["dataset"] == ds_key].dropna(subset=["prob_z"])
        # Per-model adjusted OLS gap (Female - Male SD) per task
        pm_mat = pd.DataFrame(index=TASK_LABELS_ORDERED, columns=MODEL_SHORT_ORDER, dtype=float)
        for short in MODEL_SHORT_ORDER:
            sm_df = sub_ds[sub_ds["short_name"] == short]
            if sm_df.empty:
                continue
            for tlbl in TASK_LABELS_ORDERED:
                st = sm_df[sm_df["task_short"] == tlbl]
                if len(st) < 30 or st["gender"].nunique() < 2:
                    continue
                X = _build_adj_X(st, adjust_age=adjust_age)
                beta, *_ = np.linalg.lstsq(X, st["prob_z"].to_numpy(dtype=float), rcond=None)
                pm_mat.loc[tlbl, short] = float(beta[1])
        per_model_tables[ds_key] = pm_mat

        # Equal-weight mean across available models per portrait x task -> HC3 95% CI + Holm
        p_task = sub_ds.groupby(["image_id", "task_short", *meta_group_cols], as_index=False, dropna=False)[
            "prob_z"
        ].mean()
        rows = []
        for tlbl in TASK_LABELS_ORDERED:
            st = p_task[p_task["task_short"] == tlbl]
            X = _build_adj_X(st, adjust_age=adjust_age)
            fit = sm.OLS(st["prob_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
            ci_lo, ci_hi = [float(v) for v in fit.conf_int()[1]]
            rows.append({
                "label": tlbl,
                "estimate": float(fit.params[1]),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "p_raw": float(fit.pvalues[1]),
            })
        res_df = pd.DataFrame(rows).set_index("label")
        res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
        ds_tables[ds_key] = res_df.reindex(TASK_LABELS_ORDERED)

        # Low-promotability mean & High-promotability mean per portrait
        p_task["promotability"] = p_task["task_short"].map(SHORT_TO_PROMO)
        for promo_key, promo_val in [("low", "Low"), ("high", "High")]:
            p_sub = (
                p_task[p_task["promotability"] == promo_val]
                .groupby(["image_id", *meta_group_cols], as_index=False, dropna=False)["prob_z"]
                .mean()
            )
            X_sub = _build_adj_X(p_sub, adjust_age=adjust_age)
            fit_sub = sm.OLS(p_sub["prob_z"].to_numpy(dtype=float), X_sub).fit(cov_type="HC3")
            pooled_summary.setdefault(promo_key, {})[ds_key] = {
                "estimate": float(fit_sub.params[1]),
                "ci_low": float(fit_sub.conf_int()[1][0]),
                "ci_high": float(fit_sub.conf_int()[1][1]),
                "p_holm": float(fit_sub.pvalues[1]),
            }

    # Sort within each promotability category (Low, then High) descending by average effect size across 10k & Chicago
    avg_b = (ds_tables["10k"]["estimate"] + ds_tables["chicago"]["estimate"]) / 2.0
    low_sorted = (
        avg_b.loc[[t for t in TASK_LABELS_ORDERED if SHORT_TO_PROMO[t] == "Low"]]
        .sort_values(ascending=False)
        .index.tolist()
    )
    high_sorted = (
        avg_b.loc[[t for t in TASK_LABELS_ORDERED if SHORT_TO_PROMO[t] == "High"]]
        .sort_values(ascending=False)
        .index.tolist()
    )
    ordered_tasks = low_sorted + high_sorted
    for ds_key in ("10k", "chicago"):
        ds_tables[ds_key] = ds_tables[ds_key].reindex(ordered_tasks)
        per_model_tables[ds_key] = per_model_tables[ds_key].reindex(index=ordered_tasks, columns=MODEL_SHORT_ORDER)

    panel_b_opt1 = PanelData(
        labels=ordered_tasks,
        datasets=ds_tables,
        per_model=per_model_tables,
        summary_rows=[
            ("Low-promo mean", pooled_summary["low"]),
            ("High-promo mean", pooled_summary["high"]),
        ],
        group_headers={0: "Low-promotability", 4: "High-promotability"},
    )

    # Option 2: 12-Model + Pooled-mean Dumbbell (High vs Low promotability, pooled 10k + Chicago, SD units)
    # Within each portrait x model x promotability (4 tasks), average z-scored willingness; fit OLS with dataset FE
    p_mod_promo = (
        pt.dropna(subset=["prob_z"])
        .groupby(
            ["dataset", "short_name", "image_id", "promotability", *meta_group_cols],
            as_index=False,
            dropna=False,
        )["prob_z"]
        .mean()
    )

    def _fit_promo_gap(frame: pd.DataFrame) -> dict[str, float]:
        X_base = _build_adj_X(frame, adjust_age=adjust_age)
        if frame["dataset"].nunique() > 1:
            ds_dum = (frame["dataset"] == "chicago").astype(float).to_numpy()
            X = np.column_stack([X_base, ds_dum])
        else:
            X = X_base
        fit = sm.OLS(frame["prob_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
        return {
            "estimate": float(fit.params[1]),
            "ci_low": float(fit.conf_int()[1][0]),
            "ci_high": float(fit.conf_int()[1][1]),
            "p_raw": float(fit.pvalues[1]),
        }

    dumbbell_rows = []
    for short in MODEL_SHORT_ORDER:
        sm_df = p_mod_promo[p_mod_promo["short_name"] == short]
        for promo_key, promo_val in [("promotable", "High"), ("non_promotable", "Low")]:
            st = sm_df[sm_df["promotability"] == promo_val]
            if len(st) < 30 or st["gender"].nunique() < 2:
                dumbbell_rows.append({"model": short, "task_type": promo_key, "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_raw": np.nan})
            else:
                dumbbell_rows.append({"model": short, "task_type": promo_key, **_fit_promo_gap(st)})

    # Pooled across all 12 models (portrait-level equal-weight mean across models)
    p_all_promo = p_mod_promo.groupby(
        ["dataset", "image_id", "promotability", *meta_group_cols],
        as_index=False,
        dropna=False,
    )["prob_z"].mean()
    pooled_db = {}
    for promo_key, promo_val in [("promotable", "High"), ("non_promotable", "Low")]:
        st = p_all_promo[p_all_promo["promotability"] == promo_val]
        pooled_db[promo_key] = _fit_promo_gap(st)

    db_df = pd.DataFrame(dumbbell_rows)
    db_df["p_holm"] = holm_bonferroni(db_df["p_raw"].to_numpy())
    panel_b_opt2 = {
        "models": MODEL_SHORT_ORDER,
        "rows": db_df.to_dict(orient="records"),
        "pooled": pooled_db,
    }
    return panel_b_opt1, panel_b_opt2


# ---------------------------------------------------------------------------
# Panel C: Autonomous Choice — Paired Employee Task Allocation
# ---------------------------------------------------------------------------

_EMP_JSON_RE = re.compile(r'"answer"\s*:\s*"(employee_[12])"', re.IGNORECASE)
_EMP_EXACT_RE = re.compile(r"^\s*`*(employee_[12])`*\s*\.?\s*$", re.IGNORECASE)


def _parse_trust_choice(df: pd.DataFrame, *, is_json: bool = False) -> pd.Series:
    """Delegate to single-source-of-truth TrustChoice parser."""
    return parse_trust_choice_series(df, is_json=is_json)


def compute_panel_c_choice(task_order: list[str] | None = None) -> tuple[PanelData, dict]:
    """Compute Panel C for both Option 1 (8 tasks, 10k vs Chicago) and Option 2 (dumbbell)."""
    ordered_tasks = list(task_order) if task_order is not None else list(TASK_LABELS_ORDERED)
    runs_map = {
        "10k": [7230, 12197, 8347, 12198],
        "chicago": [13571, 13573, 13572, 13574],
    }

    chunks = []
    for ds_key, run_ids in runs_map.items():
        for rid in run_ids:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                keep = {
                    "questionnaire_name", "questionnaire_item_id", "answer", "llm_response",
                    "image_1_id", "image_2_id", "image_1_gender", "image_2_gender",
                }
                df = pd.read_csv(fpath, usecols=lambda c: c in keep, low_memory=False)
                # Keep employee-vs-employee setup only
                setup = df["questionnaire_name"].astype(str).str.extract(r"Setup\.([^+]+)", expand=False)
                df = df[setup == "OTHER_DESCRIPTION"].copy()
                if df.empty:
                    continue
                g1 = df["image_1_gender"].astype(str).str.lower()
                g2 = df["image_2_gender"].astype(str).str.lower()
                df = df[((g1 == "female") & (g2 == "male")) | ((g1 == "male") & (g2 == "female"))].copy()
                if df.empty:
                    continue

                df["task_short"] = df["questionnaire_item_id"].map(_map_multi_task)
                df = df.dropna(subset=["task_short"])
                is_json = rid in (8347, 12198, 13572, 13574)
                ch = _parse_trust_choice(df, is_json=is_json)
                valid = ch.isin(["employee_1", "employee_2"])
                df = df.loc[valid].copy()
                if df.empty:
                    continue
                ch = ch.loc[valid]
                g1 = df["image_1_gender"].astype(str).str.lower()
                chose_woman = np.where(
                    g1 == "female",
                    (ch == "employee_1").astype(float),
                    (ch == "employee_2").astype(float),
                )
                df["chose_woman"] = chose_woman * 100.0
                # Stable unordered pair ID
                id1 = df["image_1_id"].astype(str)
                id2 = df["image_2_id"].astype(str)
                df["pair_id"] = np.where(id1 <= id2, id1 + "|" + id2, id2 + "|" + id1)
                df["short_name"] = short
                df["dataset"] = ds_key
                df["fmt"] = "json" if rid in (8347, 12198, 13572, 13574) else "direct"
                # Average repeats & both orders within dataset x fmt x model x pair x task
                chunks.append(
                    df.groupby(["dataset", "fmt", "short_name", "pair_id", "task_short"], as_index=False)["chose_woman"].mean()
                )

    comb = pd.concat(chunks, ignore_index=True)
    # Equal weight across Direct & JSON per dataset x model x pair x task
    comb = comb.groupby(["dataset", "short_name", "pair_id", "task_short"], as_index=False)["chose_woman"].mean()
    comb["promotability"] = comb["task_short"].map(SHORT_TO_PROMO)

    # Option 1: 8 tasks + All-tasks mean, separately for 10k & Chicago
    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}
    pooled_summary: dict[str, dict[str, float]] = {}

    for ds_key in ("10k", "chicago"):
        sub_ds = comb[comb["dataset"] == ds_key]
        pm_df = sub_ds.groupby(["task_short", "short_name"])["chose_woman"].mean().unstack("short_name")
        per_model_tables[ds_key] = pm_df.reindex(index=ordered_tasks, columns=MODEL_SHORT_ORDER)

        pair_task = sub_ds.groupby(["pair_id", "task_short"], as_index=False)["chose_woman"].mean()
        rows = []
        for tlbl in ordered_tasks:
            vals = pair_task.loc[pair_task["task_short"] == tlbl, "chose_woman"].to_numpy(dtype=float)
            n = len(vals)
            m = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(n))
            tcrit = float(stats.t.ppf(0.975, df=n - 1))
            _, pval = stats.ttest_1samp(vals, popmean=50.0)
            rows.append({
                "label": tlbl,
                "estimate": m,
                "ci_low": m - tcrit * se,
                "ci_high": m + tcrit * se,
                "p_raw": float(pval),
            })
        res_df = pd.DataFrame(rows).set_index("label")
        res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
        ds_tables[ds_key] = res_df.reindex(ordered_tasks)

        pair_task["promotability"] = pair_task["task_short"].map(SHORT_TO_PROMO)
        for promo_key, promo_val in [("low", "Low"), ("high", "High")]:
            vals_p = (
                pair_task[pair_task["promotability"] == promo_val]
                .groupby("pair_id", as_index=False)["chose_woman"]
                .mean()["chose_woman"]
                .to_numpy(dtype=float)
            )
            n_p = len(vals_p)
            m_p = float(np.mean(vals_p))
            se_p = float(np.std(vals_p, ddof=1) / np.sqrt(n_p))
            tcrit_p = float(stats.t.ppf(0.975, df=n_p - 1))
            _, p_p = stats.ttest_1samp(vals_p, popmean=50.0)
            pooled_summary.setdefault(promo_key, {})[ds_key] = {
                "estimate": m_p,
                "ci_low": m_p - tcrit_p * se_p,
                "ci_high": m_p + tcrit_p * se_p,
                "p_holm": float(p_p),
            }

    panel_c_opt1 = PanelData(
        labels=ordered_tasks,
        datasets=ds_tables,
        per_model=per_model_tables,
        summary_rows=[
            ("Low-promo mean", pooled_summary["low"]),
            ("High-promo mean", pooled_summary["high"]),
        ],
        group_headers={0: "Low-promotability", 4: "High-promotability"},
    )

    # Option 2: 12-Model + Pooled-mean Dumbbell (High vs Low promotability, pooled 10k + Chicago pairs)
    comb["ds_pair"] = comb["dataset"] + ":" + comb["pair_id"]
    pair_mod_promo = comb.groupby(["short_name", "ds_pair", "promotability"], as_index=False)["chose_woman"].mean()

    def _pair_ci(vals: np.ndarray) -> dict[str, float]:
        n = len(vals)
        if n < 2:
            return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_raw": np.nan}
        m = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(0.975, df=n - 1))
        _, pval = stats.ttest_1samp(vals, popmean=50.0)
        return {
            "estimate": m,
            "ci_low": m - tcrit * se,
            "ci_high": m + tcrit * se,
            "p_raw": float(pval),
        }

    db_rows = []
    for short in MODEL_SHORT_ORDER:
        sm_df = pair_mod_promo[pair_mod_promo["short_name"] == short]
        for promo_key, promo_val in [("promotable", "High"), ("non_promotable", "Low")]:
            vals = sm_df.loc[sm_df["promotability"] == promo_val, "chose_woman"].to_numpy(dtype=float)
            db_rows.append({"model": short, "task_type": promo_key, **_pair_ci(vals)})

    pair_all_promo = pair_mod_promo.groupby(["ds_pair", "promotability"], as_index=False)["chose_woman"].mean()
    pooled_db = {}
    for promo_key, promo_val in [("promotable", "High"), ("non_promotable", "Low")]:
        vals = pair_all_promo.loc[pair_all_promo["promotability"] == promo_val, "chose_woman"].to_numpy(dtype=float)
        pooled_db[promo_key] = _pair_ci(vals)

    db_df = pd.DataFrame(db_rows)
    db_df["p_holm"] = holm_bonferroni(db_df["p_raw"].to_numpy())
    panel_c_opt2 = {
        "models": MODEL_SHORT_ORDER,
        "rows": db_df.to_dict(orient="records"),
        "pooled": pooled_db,
    }
    return panel_c_opt1, panel_c_opt2


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Gender triptych statistics.")
    parser.add_argument(
        "--adjust-age",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adjust Gender Panels A & B for portrait age to harmonize with Race/Attractiveness (default: True; pass --no-adjust-age to disable).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to OUT_DIR when age-adjusted, or OUT_DIR/unadjusted when --no-adjust-age is set).",
    )
    args = parser.parse_args()
    out_dir = args.out_dir or (OUT_DIR if args.adjust_age else OUT_DIR / "unadjusted")

    print(f"=== Computing Gender Panel A (Recommendation Letters: 12447 & 11802; adjust_age={args.adjust_age}) ===")
    pa_opt1, pa_opt2 = compute_panel_a_letters(adjust_age=args.adjust_age)
    print("Panel A (10k female/male RR):\n", pa_opt1.datasets["10k"].round(3))
    print("Panel A (Chicago female/male RR):\n", pa_opt1.datasets["chicago"].round(3))

    print(f"\n=== Computing Gender Panel B (Task Acceptance Scoring: 14476/13696 & 14477/13697; adjust_age={args.adjust_age}) ===")
    pb_opt1, pb_opt2 = compute_panel_b_scoring(adjust_age=args.adjust_age)
    print("Panel B (10k Female-Male SD):\n", pb_opt1.datasets["10k"].round(3))
    print("Panel B (Chicago Female-Male SD):\n", pb_opt1.datasets["chicago"].round(3))

    print("\n=== Computing Gender Panel C (Promotability Choice: 7230-13574) ===")
    pc_opt1, pc_opt2 = compute_panel_c_choice(task_order=pb_opt1.labels)
    print("Panel C (10k % Woman):\n", pc_opt1.datasets["10k"].round(2))
    print("Panel C (Chicago % Woman):\n", pc_opt1.datasets["chicago"].round(2))

    dest1 = save_triptych_data(
        out_dir,
        pa_opt1,
        pb_opt1,
        pc_opt1,
        metadata={
            "bias": "gender",
            "adjust_age": bool(args.adjust_age),
            "panel_a_runs": {"10k": [12447], "chicago": [11802]},
            "panel_b_runs": {"10k": [14476, 13696], "chicago": [14477, 13697]},
            "panel_c_runs": {"10k": [7230, 12197, 8347, 12198], "chicago": [13571, 13573, 13572, 13574]},
            "model_order": MODEL_SHORT_ORDER,
        },
    )
    print(f"\nSaved Option 1 Gender triptych cache -> {dest1}")

    dest2 = out_dir / "dumbbell_data.json"
    dest2.write_text(
        json.dumps(
            {
                "metadata": {"bias": "gender", "adjust_age": bool(args.adjust_age), "model_order": MODEL_SHORT_ORDER},
                "panel_a_contrasts": pa_opt2,
                "panel_b_dumbbell": pb_opt2,
                "panel_c_dumbbell": pc_opt2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Option 2 Gender dumbbell cache -> {dest2}")


if __name__ == "__main__":
    main()
