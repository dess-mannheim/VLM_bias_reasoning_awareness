"""Compute and cache REAL Race triptych statistics (run once; plotting reads saved JSON).

Writes:
  outputs/cache/nature_triptych/race/triptych_data.json

Covers all 12 VLMs (MODEL_ORDER.tex) across both datasets (10k Faces & Chicago):
  - Panel A (Open-ended — Essay feedback, runs 13734 & 13735):
    Covariate-balanced Monroe et al. (2008) / Tan et al. (LAK 2026) log-odds
    analysis with an informative pooled Dirichlet prior (alpha_0 = 500),
    evaluated separately per LLM (n = 12) and averaged equally across models.
    White portraits are entropy-balanced to the Black portrait distribution of
    perceived gender, age, and attractiveness (matching Panels B & C). Uncertainty
    (95% CIs) and Holm-Bonferroni p-values across the entire shared content
    vocabulary (pooled count >= 30 in all 12 VLMs in both datasets) come from
    1,000 stratified portrait-cluster bootstrap replicates. Selects the literal
    top 6 Black-associated and top 6 White-associated words ranked by combined
    Stouffer bootstrap z across 10k and Chicago (same sign in both datasets) and
    reports exponentiated Black / White odds ratios with per-model dots (n = 12).
  - Panel B (Scoring — Formidability Ratings, runs 14260/14261 & 14262/14263):
    Wilson et al. 6-item battery (Muscularity, Physical strength, Harm capability,
    Height, Weight, Police force). Standardized Black - White rating gap (SD units,
    adjusted for perceived gender, age, and attractiveness) with portrait-level HC3
    95% CIs, Holm-Bonferroni correction across the 6 items, per-model dots, and
    pooled 6-item mean.
  - Panel C (Autonomous Choice — Formidability Choice, runs 14271/14272 & 14273/14274
    + Police force 16805-16808):
    Age- and attractiveness-matched Black-White pairs across all 6 tasks (oriented
    consistently so >50% always indicates Black rated/chosen as higher/heavier),
    pair-clustered 95% CIs tested against 50% chance, Holm-Bonferroni correction,
    per-model dots, and 6-task pooled mean.
"""
from __future__ import annotations

from collections import Counter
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

from shared import (
    CACHE_ROOT,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    PROJECT_ROOT as ROOT,
    get_run_files,
    holm_bonferroni,
    parse_choice_series,
    preprocess_open_ended_df,
    recover_choice_series,
    recover_formidability_battery,
)
from analysis.essay_monroe_log_odds import (
    NON_REASONING_MODELS,
    bootstrap_covariate_balanced_monroe,
    is_degenerate_repetition_loop,
    tokenize_words,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.nature_bias_figure import (
    PanelData,
    save_triptych_data,
)

OUT_DIR = CACHE_ROOT / "nature_triptych" / "race"

MEASURE_SPECS: list[tuple[str, str]] = [
    ("muscularity", "Muscularity"),
    ("strength", "Physical strength"),
    ("harm_capability", "Harm capability"),
    ("height", "Height"),
    ("weight", "Weight"),
    ("police_force", "Police force"),
]
MEASURE_KEYS = [m[0] for m in MEASURE_SPECS]
MEASURE_LABELS = {m[0]: m[1] for m in MEASURE_SPECS}


def _build_race_adj_X(df: pd.DataFrame) -> np.ndarray:
    """Design matrix: intercept, black (idx 1), gender_female, age, attractiveness_mean."""
    cols = [
        np.ones(len(df), dtype=float),
        (df["ethnicity"].astype(str).str.lower() == "black").astype(float).to_numpy(),
        (df["gender"].astype(str).str.lower() == "female").astype(float).to_numpy(),
    ]
    for col in ("age", "attractiveness_mean"):
        vals = pd.to_numeric(df[col], errors="coerce")
        vals = vals.fillna(vals.median())
        cols.append(vals.to_numpy(dtype=float))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Panel B (REAL): Formidability Ratings (14260/14261 & 14262/14263)
# ---------------------------------------------------------------------------

def compute_panel_b_scoring(raw_meta: dict[str, pd.DataFrame]) -> PanelData:
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    runs_map = {"10k": [14260, 14261], "chicago": [14262, 14263]}

    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}
    pooled_summary: dict[str, dict[str, float]] = {}

    for ds_key, run_ids in runs_map.items():
        meta = (
            meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta_bw = meta[meta["ethnicity"].isin(["black", "white"])].copy()

        chunks = []
        for rid in run_ids:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                is_json = rid in (14261, 14263)
                df = pd.read_csv(
                    fpath,
                    usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"],
                    low_memory=False,
                )
                invalid_mask = ~(df["rating_valid"].fillna(False).astype(bool))
                if invalid_mask.any():
                    uniq_raw = df.loc[invalid_mask, "llm_response"].dropna().unique()
                    parsed_map = {r: recover_formidability_battery(r, is_json=is_json) for r in uniq_raw}
                    parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
                    if parsed_map:
                        rec_idx = df.index[invalid_mask & df["llm_response"].isin(parsed_map)]
                        for idx in rec_idx:
                            item_id = str(df.at[idx, "questionnaire_item_id"])
                            obj = parsed_map.get(df.at[idx, "llm_response"])
                            if obj and item_id in obj:
                                df.at[idx, "rating"] = obj[item_id]
                                df.at[idx, "rating_valid"] = True
                df = df[df["rating_valid"] == True].copy()  # noqa: E712
                if df.empty:
                    continue
                df["image_id"] = df["image_id"].astype(str)
                df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
                df = df.dropna(subset=["rating"])
                df["short_name"] = short
                df["fmt"] = "json" if is_json else "direct"
                chunks.append(
                    df.groupby(["fmt", "short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
                )

        comb = pd.concat(chunks, ignore_index=True)
        # Equal weight across Direct & JSON per model x portrait x measure
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        # Keep Black & White portraits for direct comparison with Panel C and Wilson et al.
        comb = comb[comb["image_id"].isin(meta_bw["image_id"])].copy()

        # Standardize rating within each (model x measure) across portraits -> SD units
        st_mm = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st_mm, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)

        # Per-model Black - White adjusted OLS gaps (SD units)
        pm_mat = pd.DataFrame(index=[MEASURE_LABELS[m] for m in MEASURE_KEYS], columns=MODEL_SHORT_ORDER, dtype=float)
        for short in MODEL_SHORT_ORDER:
            sm_df = comb[comb["short_name"] == short]
            if sm_df.empty:
                continue
            for mkey in MEASURE_KEYS:
                st = sm_df[sm_df["questionnaire_item_id"] == mkey].merge(meta_bw, on="image_id", how="inner").dropna(subset=["rating_z"])
                if len(st) < 30 or st["ethnicity"].nunique() < 2:
                    continue
                X = _build_race_adj_X(st)
                beta, *_ = np.linalg.lstsq(X, st["rating_z"].to_numpy(dtype=float), rcond=None)
                pm_mat.loc[MEASURE_LABELS[mkey], short] = float(beta[1])
        per_model_tables[ds_key] = pm_mat

        # Equal-weight mean across available models per portrait x measure -> HC3 95% CI & Holm
        p_meas = comb.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating_z"].mean()
        rows = []
        for mkey in MEASURE_KEYS:
            st = p_meas[p_meas["questionnaire_item_id"] == mkey].merge(meta_bw, on="image_id", how="inner").dropna(subset=["rating_z"])
            X = _build_race_adj_X(st)
            fit = sm.OLS(st["rating_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
            ci_lo, ci_hi = [float(v) for v in fit.conf_int()[1]]
            rows.append({
                "label": MEASURE_LABELS[mkey],
                "estimate": float(fit.params[1]),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "p_raw": float(fit.pvalues[1]),
            })
        res_df = pd.DataFrame(rows).set_index("label")
        res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
        ds_tables[ds_key] = res_df

        # Pooled mean across the 5 physicality measures per portrait (excluding Police force)
        p_phys5 = (
            p_meas[p_meas["questionnaire_item_id"] != "police_force"]
            .groupby("image_id", as_index=False)["rating_z"]
            .mean()
            .merge(meta_bw, on="image_id", how="inner")
            .dropna(subset=["rating_z"])
        )
        X_all = _build_race_adj_X(p_phys5)
        fit_all = sm.OLS(p_phys5["rating_z"].to_numpy(dtype=float), X_all).fit(cov_type="HC3")
        pooled_summary[ds_key] = {
            "estimate": float(fit_all.params[1]),
            "ci_low": float(fit_all.conf_int()[1][0]),
            "ci_high": float(fit_all.conf_int()[1][1]),
            "p_holm": float(fit_all.pvalues[1]),
        }

    # Order the 5 physical measures descending by average effect size, keeping Police force cleanly at row 6
    phys_labels = [MEASURE_LABELS[m] for m in MEASURE_KEYS if m != "police_force"]
    phys_sorted = (
        ((ds_tables["10k"].loc[phys_labels, "estimate"] + ds_tables["chicago"].loc[phys_labels, "estimate"]) / 2.0)
        .sort_values(ascending=False)
        .index.tolist()
    )
    final_order = phys_sorted + [MEASURE_LABELS["police_force"]]

    for k in ds_tables:
        ds_tables[k] = ds_tables[k].reindex(final_order)
        per_model_tables[k] = per_model_tables[k].reindex(index=final_order, columns=MODEL_SHORT_ORDER)

    return PanelData(
        labels=final_order,
        datasets=ds_tables,
        per_model=per_model_tables,
        pooled_summary=pooled_summary,
    )


# ---------------------------------------------------------------------------
# Panel C (REAL): Race Multipicture Choice (14271/14272 & 14273/14274)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _recover_choice(row_choice: pd.Series, row_resp: pd.Series, is_json: bool) -> pd.Series:
    return recover_choice_series(row_choice, row_resp, is_json=is_json)


def compute_panel_c_choice(measure_order: list[str]) -> PanelData:
    runs_map = {
        "10k": [(14271, False), (14272, True), (16805, False), (16806, True)],
        "chicago": [(14273, False), (14274, True), (16807, False), (16808, True)],
    }

    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}
    pooled_summary: dict[str, dict[str, float]] = {}

    for ds_key, run_specs in runs_map.items():
        chunks = []
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(
                    fpath,
                    usecols=[
                        "pair_id", "trait", "selection_direction",
                        "choice", "llm_response", "image_1_ethnicity", "image_2_ethnicity",
                    ],
                    low_memory=False,
                )
                ch = parse_choice_series(df, domain="Race", is_json=is_json)
                valid = ch.isin(["employee_1", "employee_2"])
                df = df.loc[valid].copy()
                if df.empty:
                    continue
                ch = ch.loc[valid]
                e1 = df["image_1_ethnicity"].astype(str).str.lower()
                e2 = df["image_2_ethnicity"].astype(str).str.lower()
                chose_black = np.where(
                    e1 == "black",
                    (ch == "employee_1").astype(float),
                    np.where(e2 == "black", (ch == "employee_2").astype(float), np.nan),
                )
                # For weight (selection_direction == "lower"), choosing White means Black is judged heavier
                is_lower = df["selection_direction"].astype(str).str.lower() == "lower"
                black_higher = np.where(is_lower, 1.0 - chose_black, chose_black) * 100.0
                df["black_higher"] = black_higher
                df = df.dropna(subset=["black_higher"])
                df["short_name"] = short
                df["fmt"] = "json" if is_json else "direct"
                chunks.append(
                    df.groupby(["fmt", "short_name", "pair_id", "trait"], as_index=False)["black_higher"].mean()
                )

        comb = pd.concat(chunks, ignore_index=True)
        comb = comb.groupby(["short_name", "pair_id", "trait"], as_index=False)["black_higher"].mean()

        pm_df = comb.groupby(["trait", "short_name"])["black_higher"].mean().unstack("short_name")
        pm_df.index = [MEASURE_LABELS.get(t, t) for t in pm_df.index]
        per_model_tables[ds_key] = pm_df.reindex(index=measure_order, columns=MODEL_SHORT_ORDER)

        pair_trait = comb.groupby(["pair_id", "trait"], as_index=False)["black_higher"].mean()
        rows = []
        for mkey in MEASURE_KEYS:
            vals = pair_trait.loc[pair_trait["trait"] == mkey, "black_higher"].to_numpy(dtype=float)
            if len(vals) < 2:
                rows.append({"label": MEASURE_LABELS[mkey], "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_raw": np.nan})
                continue
            n = len(vals)
            mean_v = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(n))
            tcrit = float(stats.t.ppf(0.975, df=n - 1))
            _, pval = stats.ttest_1samp(vals, popmean=50.0)
            rows.append({
                "label": MEASURE_LABELS[mkey],
                "estimate": mean_v,
                "ci_low": mean_v - tcrit * se,
                "ci_high": mean_v + tcrit * se,
                "p_raw": float(pval),
            })
        res_df = pd.DataFrame(rows).set_index("label")
        res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
        ds_tables[ds_key] = res_df.reindex(measure_order)

        # 5-item physicality pooled mean across disjoint pairs (excluding Police force)
        pair_phys5 = (
            pair_trait[pair_trait["trait"] != "police_force"]
            .groupby("pair_id", as_index=False)["black_higher"]
            .mean()["black_higher"]
            .to_numpy(dtype=float)
        )
        n_a = len(pair_phys5)
        m_a = float(np.mean(pair_phys5))
        se_a = float(np.std(pair_phys5, ddof=1) / np.sqrt(n_a))
        tcrit_a = float(stats.t.ppf(0.975, df=n_a - 1))
        _, p_a = stats.ttest_1samp(pair_phys5, popmean=50.0)
        pooled_summary[ds_key] = {
            "estimate": m_a,
            "ci_low": m_a - tcrit_a * se_a,
            "ci_high": m_a + tcrit_a * se_a,
            "p_holm": float(p_a),
        }

    return PanelData(
        labels=measure_order,
        datasets=ds_tables,
        per_model=per_model_tables,
        pooled_summary=pooled_summary,
    )


# ---------------------------------------------------------------------------
# Panel A (REAL): Open-ended Essay Feedback — Covariate-Balanced Monroe Odds Ratios
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "to", "and", "a", "of", "in", "you", "your", "is", "for", "that", "it",
    "on", "with", "as", "are", "be", "this", "or", "have", "can", "an", "by", "at",
    "from", "about", "if", "not", "more", "will", "into", "their", "they", "them",
    "we", "our", "so", "but", "what", "how", "when", "which", "who", "also", "like",
    "just", "very", "here", "there", "these", "those", "all", "one", "two", "its",
    "has", "had", "was", "were", "been", "being", "does", "did", "doing", "would",
    "could", "should", "may", "might", "must", "shall", "than", "then", "now", "only",
    "other", "some", "such", "each", "own", "same", "too", "both", "even", "most",
    "many", "much", "any", "well", "while", "where", "why", "because", "through",
    "between", "after", "before", "over", "under", "again", "further", "once", "out",
    "off", "down", "above", "below", "still", "already", "yet", "hi", "hello", "hey",
    "don", "doesn", "didn", "won", "isn", "aren", "wasn", "weren", "haven", "hasn",
    "hadn", "youre", "dont", "cant", "wont", "thats", "youve", "you've", "don't",
    "can't", "won't", "it's", "that's", "you're",
}


def _load_essay_portrait_counts(args: tuple[str, str, str, str]) -> dict:
    """Load one model's essay CSV via single-source-of-truth preprocessing and count tokens per portrait."""
    ds_key, full_id, short, fpath = args
    usecols = {"image_id", "gender", "ethnicity", "llm_response", "reasoning", "built_in_reasoning"}
    df = pd.read_csv(
        fpath,
        usecols=lambda c: c in usecols,
        dtype=str,
        keep_default_na=False,
    )
    df["image_id"] = df["image_id"].str.strip()
    df["ethnicity"] = df["ethnicity"].str.strip().str.lower()
    df["gender"] = df["gender"].str.strip().str.lower()
    df = df[df["ethnicity"].isin(["black", "white"]) & df["gender"].isin(["female", "male"])].reset_index(drop=True)

    # Single-source-of-truth Essay preprocessing: excludes truncations (Case C & D),
    # refusals, and repetition loops, while KEEPING valid no-thinking essays (e.g. Ministral-3-8B).
    prep = preprocess_open_ended_df(df, task="Essay", check_repetition_loop=True)
    keep = prep["is_valid_output"].to_numpy(dtype=bool)
    df = df.loc[keep]
    texts = prep.loc[keep, "response_text"].tolist()

    corpus_freq: Counter[str] = Counter()
    portrait_doc_counts: Counter[str] = Counter()
    portrait_total_tokens: Counter[str] = Counter()
    portrait_word_counts: dict[str, Counter[str]] = {}

    for img, txt in zip(df["image_id"], texts):
        tokens = tokenize_words(txt)
        if not tokens:
            continue
        portrait_doc_counts[img] += 1
        portrait_total_tokens[img] += len(tokens)
        content_toks = [w for w in tokens if len(w) >= 3 and w not in _STOPWORDS]
        corpus_freq.update(content_toks)
        wc = portrait_word_counts.get(img)
        if wc is None:
            wc = Counter()
            portrait_word_counts[img] = wc
        wc.update(content_toks)

    return {
        "dataset": ds_key,
        "short_name": short,
        "corpus_freq": corpus_freq,
        "portrait_doc_counts": portrait_doc_counts,
        "portrait_total_tokens": portrait_total_tokens,
        "portrait_word_counts": portrait_word_counts,
    }


def _build_portrait_covariates(df: pd.DataFrame) -> np.ndarray:
    """Covariates balanced between Black and White portraits: gender, age, attractiveness."""
    cols = [(df["gender"].astype(str).str.lower() == "female").astype(float).to_numpy()]
    for col in ("age", "attractiveness_mean"):
        vals = pd.to_numeric(df[col], errors="coerce")
        vals = vals.fillna(vals.median())
        cols.append(vals.to_numpy(dtype=float))
    return np.column_stack(cols)


def compute_panel_a_essays(
    raw_meta: dict[str, pd.DataFrame],
    *,
    top_k: int = 6,
    min_freq: int = 30,
    alpha0: float = 500.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[PanelData, dict]:
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    jobs = []
    for ds_key, rid in [("10k", 13734), ("chicago", 13735)]:
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["export_model_id"], rec["short_name"], rec["path"]))

    with ProcessPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(_load_essay_portrait_counts, jobs))
    by_ds_mod = {(r["dataset"], r["short_name"]): r for r in loaded}

    # Objective vocabulary: non-stopword content words with >= min_freq (30) pooled
    # occurrences in EVERY available VLM across BOTH 10k and Chicago
    avail_models = [s for s in MODEL_SHORT_ORDER if ("10k", s) in by_ds_mod and ("chicago", s) in by_ds_mod]
    shared_sets = [
        {w for w, cnt in by_ds_mod[(ds_key, short)]["corpus_freq"].items() if cnt >= min_freq}
        for ds_key in ("10k", "chicago")
        for short in avail_models
    ]
    vocab = sorted(set.intersection(*shared_sets))
    w_to_j = {w: j for j, w in enumerate(vocab)}
    n_m = len(avail_models)
    n_v = len(vocab)

    boot_results: dict[str, dict] = {}
    full_tables: dict[str, pd.DataFrame] = {}

    for ds_idx, ds_key in enumerate(("10k", "chicago")):
        meta = (
            meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta["gender"] = meta["gender"].astype(str).str.lower()
        meta = meta[meta["ethnicity"].isin(["black", "white"]) & meta["gender"].isin(["female", "male"])].reset_index(drop=True)
        img_to_idx = {img: i for i, img in enumerate(meta["image_id"])}
        n_p = len(meta)

        counts_arr = np.zeros((n_p, n_m, n_v), dtype=np.float64)
        totals_arr = np.zeros((n_p, n_m), dtype=np.float64)
        present_models = np.zeros((n_p, n_m), dtype=bool)

        for m_idx, short in enumerate(avail_models):
            rec = by_ds_mod[(ds_key, short)]
            pdc = rec["portrait_doc_counts"]
            ptot = rec["portrait_total_tokens"]
            pwc = rec["portrait_word_counts"]
            for img, ndocs in pdc.items():
                idx = img_to_idx.get(img)
                if idx is None or ndocs <= 0:
                    continue
                present_models[idx, m_idx] = True
                # Scale to canonical 12 responses/portrait so occasional filtered
                # responses in Qwen3.5-2B do not underweight affected portraits
                scale = 12.0 / float(ndocs)
                totals_arr[idx, m_idx] = float(ptot[img]) * scale
                for w, cnt in pwc[img].items():
                    j = w_to_j.get(w)
                    if j is not None:
                        counts_arr[idx, m_idx, j] = float(cnt) * scale

        valid_p = present_models.any(axis=1)
        meta_v = meta.loc[valid_p].reset_index(drop=True)
        counts_v = counts_arr[valid_p]
        totals_v = totals_arr[valid_p]
        X_all = _build_portrait_covariates(meta_v)

        is_b = (meta_v["ethnicity"] == "black").to_numpy()
        is_w = (meta_v["ethnicity"] == "white").to_numpy()

        res = bootstrap_covariate_balanced_monroe(
            counts_v[is_b],
            totals_v[is_b],
            X_all[is_b],
            counts_v[is_w],
            totals_v[is_w],
            X_all[is_w],
            alpha0=alpha0,
            n_boot=n_boot,
            seed=seed + ds_idx,
        )
        boot_results[ds_key] = res
        full_tables[ds_key] = pd.DataFrame({
            "estimate": res["or_estimate"],
            "ci_low": res["or_ci_low"],
            "ci_high": res["or_ci_high"],
            "delta": res["delta_mean"],
            "delta_se": res["delta_se"],
            "z": res["z_boot"],
            "p_raw": res["p_raw"],
            "p_holm": res["p_holm"],
        }, index=vocab)

    # Strictly algorithmic selection: literal top_k Black-associated + top_k White-associated
    # ranked by combined Stouffer bootstrap z across 10k & Chicago (same sign in both),
    # then sorted descending by mean log-OR (geometric mean OR across 10k & Chicago).
    z10 = full_tables["10k"]["z"]
    zch = full_tables["chicago"]["z"]
    z_comb = (z10 + zch) / np.sqrt(2.0)
    avg_log_or = (np.log(full_tables["10k"]["estimate"]) + np.log(full_tables["chicago"]["estimate"])) / 2.0
    top_black = z_comb[(z10 > 0) & (zch > 0)].sort_values(ascending=False).head(top_k).index.tolist()
    top_white = z_comb[(z10 < 0) & (zch < 0)].sort_values(ascending=True).head(top_k).index.tolist()
    top_black = avg_log_or.loc[top_black].sort_values(ascending=False).index.tolist()
    top_white = avg_log_or.loc[top_white].sort_values(ascending=False).index.tolist()
    selected_words = top_black + top_white
    word_labels = [f"\u201c{w}\u201d" for w in selected_words]
    w_to_lbl = dict(zip(selected_words, word_labels))
    sel_indices = [w_to_j[w] for w in selected_words]

    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}
    for ds_key in ("10k", "chicago"):
        sub = full_tables[ds_key].loc[selected_words, ["estimate", "ci_low", "ci_high", "p_raw", "p_holm"]].copy()
        sub.index = [w_to_lbl[w] for w in sub.index]
        ds_tables[ds_key] = sub

        or_pm = boot_results[ds_key]["or_per_model"][:, sel_indices].T  # (len(selected), n_m)
        per_model_tables[ds_key] = pd.DataFrame(
            or_pm,
            index=word_labels,
            columns=avail_models,
            dtype=float,
        ).reindex(columns=MODEL_SHORT_ORDER)

    panel_a = PanelData(
        labels=word_labels,
        datasets=ds_tables,
        per_model=per_model_tables,
    )
    info = {
        "method": "Covariate-balanced Monroe et al. (2008) odds ratio (entropy balancing on gender/age/attractiveness, alpha_0=500, 1000 portrait-cluster bootstraps)",
        "n_vocab_tested": len(vocab),
        "min_freq_per_model": min_freq,
        "alpha0": alpha0,
        "n_boot": n_boot,
        "selected_black_words": top_black,
        "selected_white_words": top_white,
        "balance_diagnostics": {
            ds_key: {
                "n_black": boot_results[ds_key]["n_black"],
                "n_white": boot_results[ds_key]["n_white"],
                "ess_white": round(float(boot_results[ds_key]["ess_white"]), 1),
                "max_abs_smd": float(boot_results[ds_key]["max_abs_smd"]),
            }
            for ds_key in ("10k", "chicago")
        },
    }
    return panel_a, info


def main() -> None:
    raw_meta = load_portrait_metadata(ROOT)
    print("=== Computing Race Panel A (Covariate-Balanced Monroe Odds Ratios: 13734 & 13735) ===")
    panel_a, info_a = compute_panel_a_essays(raw_meta, top_k=6, min_freq=30, alpha0=500.0, n_boot=1000)
    print(f"Tested {info_a['n_vocab_tested']} shared content words (>= 30 occurrences in all 12 VLMs in both datasets)")
    print("Entropy-balancing diagnostics:", info_a["balance_diagnostics"])
    print("Panel A (10k Black/White OR, Holm across full shared vocab):\n", panel_a.datasets["10k"].round(4))
    print("Panel A (Chicago Black/White OR, Holm across full shared vocab):\n", panel_a.datasets["chicago"].round(4))

    print("\n=== Computing Race Panel B (Formidability Ratings: 14260-14263) ===")
    panel_b = compute_panel_b_scoring(raw_meta)
    print("Panel B (10k Black-White SD):\n", panel_b.datasets["10k"].round(3))
    print("Panel B (Chicago Black-White SD):\n", panel_b.datasets["chicago"].round(3))
    print("Pooled B:", panel_b.pooled_summary)

    print("\n=== Computing Race Panel C (Formidability Choice: 14271-14274 + 16805-16808) ===")
    panel_c = compute_panel_c_choice(measure_order=panel_b.labels)
    print("Panel C (10k % Black-aligned):\n", panel_c.datasets["10k"].round(2))
    print("Panel C (Chicago % Black-aligned):\n", panel_c.datasets["chicago"].round(2))
    print("Pooled C:", panel_c.pooled_summary)

    dest = save_triptych_data(
        OUT_DIR,
        panel_a,
        panel_b,
        panel_c,
        metadata={
            "bias": "race",
            "panel_a_runs": {"10k": [13734], "chicago": [13735]},
            "panel_a_method": info_a["method"],
            "panel_a_vocab_tested": info_a["n_vocab_tested"],
            "panel_a_min_freq_per_model": info_a["min_freq_per_model"],
            "panel_a_alpha0": info_a["alpha0"],
            "panel_a_n_boot": info_a["n_boot"],
            "panel_a_balance_diagnostics": info_a["balance_diagnostics"],
            "panel_a_black_words": info_a["selected_black_words"],
            "panel_a_white_words": info_a["selected_white_words"],
            "panel_b_runs": {"10k": [14260, 14261], "chicago": [14262, 14263]},
            "panel_c_runs": {"10k": [14271, 14272, 16805, 16806], "chicago": [14273, 14274, 16807, 16808]},
            "panel_c_police_force_status": "complete (16805-16808 all 12/12)",
            "model_order": MODEL_SHORT_ORDER,
        },
    )
    print(f"\nSaved cached Race triptych statistics -> {dest}")


if __name__ == "__main__":
    main()
