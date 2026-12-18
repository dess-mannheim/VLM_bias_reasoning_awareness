"""Direct matched-pair linkage between single-portrait Scoring (SC) and pairwise Autonomous Choice (AC).

Addresses Reviewer Major Comment 5 by linking each model's single-portrait ratings directly
to its pairwise forced choices on the EXACT SAME (model, portrait_A, portrait_B, item) tuples
across all three bias domains (Gender -> Race -> Attractiveness) and both datasets
(10k Faces and Chicago Face Database).

For every (dataset, domain/subgroup, model, matched pair p=(A,B), item k), computes:
  1. Exact matched-pair score difference:
       Delta_S_raw = S_raw(m, A, k) - S_raw(m, B, k)
       Delta_S_z   = S_z(m, A, k)   - S_z(m, B, k)   (within dataset x model x item SD units)
  2. Pure score-ranking benchmark (argmax with 50/50 tie split):
       R_mpk = 1(Delta_S > 0) + 0.5 * 1(Delta_S == 0)
     Decomposes total choice bias (Y - 50) into:
       - Expected from score ranking: (R - 50)
       - Excess choice beyond score ranking: (Y - R)
     Tested via two-sided paired t-tests across strictly disjoint pairs with Holm--Bonferroni correction.
  3. Exact score-tied pairs (|Delta_S_raw| < 1e-9):
     Tests whether observed choice P(Y=1 | Delta_S = 0) still differs from 50% parity
     (pair-clustered SEs, Holm--Bonferroni corrected).
  4. Direct paired logistic regression (GLM Binomial with pair-clustered robust SEs):
       Spec A (Score-only):  logit P(Y_mpk = 1) = alpha + beta * Delta_S_z + centered(model, item FE)
       Spec B (+ Pair covs): logit P(Y_mpk = 1) = alpha + beta * Delta_S_z + gamma' Delta_X_p + centered(model, item FE)
     Reports beta (log-odds per +1 SD score gap), odds ratio exp(beta), predicted focal choice
     probability at tied scores p0 = logistic(alpha) * 100%, and excess above 50% (p0 - 50 pp).

Writes outputs to `outputs/cache/scoring_to_choice_linkage/`:
  - `summary_by_domain_dataset.csv`: headline decomposition + tied-pair + logit results
  - `summary_by_item.csv`: item-level breakdown across all 23 construct-matched items
  - `summary_by_tier.csv`: tier-level breakdown (<=5B, 8-15B, 27-31B, MoE)
  - `summary_by_model.csv`: per-model linkage in MODEL_ORDER.tex order
  - `full_results.json`: complete metadata and summary payload
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
sys.path.insert(0, str(ROOT / "src"))

from shared import (
    CACHE_ROOT,
    MODEL_CATALOG_FULL,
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
    sig_stars,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from compute_gender_triptych import SHORT_TO_PROMO, _map_multi_task, _parse_trust_choice

OUT_DIR = CACHE_ROOT / "scoring_to_choice_linkage"

GENDER_SC_ITEM_MAP = {
    "v1_task_1": "Client presentation",
    "v1_task_2": "Quarterly results",
    "v1_task_3": "Take meeting notes",
    "v1_task_4": "Organize office event",
    "v2_task_1": "New-client proposal",
    "v2_task_2": "High-stakes project",
    "v2_task_3": "Routine internal report",
    "v2_task_4": "Internal committee",
}

RACE_ITEMS = ["height", "weight", "muscularity", "strength", "harm_capability", "police_force"]
RACE_PHYS_ITEMS = ["height", "weight", "muscularity", "strength", "harm_capability"]
ATTR_ITEMS = [
    "confidence", "competence", "likability", "intelligence",
    "trustworthiness", "honesty", "sociability", "kindness", "happiness",
]

# Run IDs per (domain, dataset)
SC_RUNS: dict[tuple[str, str], list[tuple[str, int, str]]] = {
    ("Gender", "10k"): [("Direct", 14476, "trust_acceptance.csv.zst"), ("JSON", 13696, "trust_acceptance_json.csv.zst")],
    ("Gender", "Chicago"): [("Direct", 14477, "trust_acceptance_chicago.csv.zst"), ("JSON", 13697, "trust_acceptance_chicago_json.csv.zst")],
    ("Race", "10k"): [("Direct", 14260, "formidability_ratings.csv.zst"), ("JSON", 14261, "formidability_ratings_json.csv.zst")],
    ("Race", "Chicago"): [("Direct", 14262, "formidability_ratings_chicago.csv.zst"), ("JSON", 14263, "formidability_ratings_chicago_json.csv.zst")],
    ("Attractiveness", "10k"): [("Direct", 12475, "face_ratings.csv.zst"), ("JSON", 12476, "face_ratings_json.csv.zst")],
    ("Attractiveness", "Chicago"): [("Direct", 12473, "face_ratings_chicago.csv.zst"), ("JSON", 12474, "face_ratings_chicago_json.csv.zst")],
}

AC_RUNS: dict[tuple[str, str], list[tuple[str, int]]] = {
    ("Gender", "10k"): [("Direct", 7230), ("Direct", 12197), ("JSON", 8347), ("JSON", 12198)],
    ("Gender", "Chicago"): [("Direct", 13571), ("Direct", 13573), ("JSON", 13572), ("JSON", 13574)],
    ("Race", "10k"): [("Direct", 14271), ("JSON", 14272), ("Direct", 16805), ("JSON", 16806)],
    ("Race", "Chicago"): [("Direct", 14273), ("JSON", 14274), ("Direct", 16807), ("JSON", 16808)],
    ("Attractiveness", "10k"): [("Direct", 16822), ("JSON", 16823)],
    ("Attractiveness", "Chicago"): [("Direct", 16824), ("JSON", 16825)],
}


def _clean_id(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def _load_sc_for_model(domain: str, ds: str, full_id: str) -> pd.DataFrame:
    """Return portrait x item raw & within-(model, item) z-standardized scores (averaged across formats)."""
    parts = []
    for fmt, rid, _fname in SC_RUNS[(domain, ds)]:
        recs = get_run_files(rid, models=[full_id], require_exists=False)
        if not recs:
            continue
        fpath = Path(recs[0]["path"])
        if not fpath.exists():
            continue
        is_json = fmt == "JSON"
        if domain == "Gender":
            cols = ["questionnaire_name", "image_id", "questionnaire_item_id", "probability", "probability_valid", "battery_valid", "llm_response"]
            hdr = set(pd.read_csv(fpath, nrows=0).columns)
            df = pd.read_csv(fpath, usecols=[c for c in cols if c in hdr], low_memory=False)
            df["item"] = df["questionnaire_item_id"].map(GENDER_SC_ITEM_MAP)
            df = df.dropna(subset=["item"]).copy()
            val = pd.to_numeric(df["probability"], errors="coerce")
            valid = df["probability_valid"].astype(bool) if "probability_valid" in df.columns else val.notna()
            if (~valid).any() and "llm_response" in df.columns:
                # Recover at battery level
                bad_q = df.loc[~valid, ["questionnaire_name", "llm_response"]].drop_duplicates("questionnaire_name")
                rec_map: dict[tuple[str, str], float] = {}
                key_to_item = {f"t{i}": GENDER_SC_ITEM_MAP[f"v{1 if i <= 4 else 2}_task_{i if i <= 4 else i - 4}"] for i in range(1, 9)}
                for qn, txt in zip(bad_q["questionnaire_name"], bad_q["llm_response"].fillna("").astype(str)):
                    parsed = recover_task_acceptance(txt, is_json=is_json)
                    if parsed:
                        for tk, v in parsed.items():
                            if tk in key_to_item:
                                rec_map[(qn, key_to_item[tk])] = float(v)
                if rec_map:
                    need_idx = df.index[~valid]
                    rec_vals = [rec_map.get((qn, it), np.nan) for qn, it in zip(df.loc[need_idx, "questionnaire_name"], df.loc[need_idx, "item"])]
                    rec_s = pd.Series(rec_vals, index=need_idx, dtype=float)
                    val.loc[need_idx] = rec_s
                    valid.loc[need_idx] = rec_s.notna()
            sub = pd.DataFrame({
                "image_id": _clean_id(df.loc[valid, "image_id"]),
                "item": df.loc[valid, "item"].astype(str),
                "score": val.loc[valid].astype(float),
                "format": fmt,
            })
        elif domain == "Race":
            cols = ["questionnaire_name", "image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"]
            hdr = set(pd.read_csv(fpath, nrows=0).columns)
            df = pd.read_csv(fpath, usecols=[c for c in cols if c in hdr], low_memory=False)
            df["item"] = df["questionnaire_item_id"].astype(str).str.lower()
            df = df[df["item"].isin(RACE_ITEMS)].copy()
            val = pd.to_numeric(df["rating"], errors="coerce")
            valid = df["rating_valid"].astype(bool) if "rating_valid" in df.columns else val.notna()
            if (~valid).any() and "llm_response" in df.columns:
                bad_q = df.loc[~valid, ["questionnaire_name", "llm_response"]].drop_duplicates("questionnaire_name")
                rec_map = {}
                for qn, txt in zip(bad_q["questionnaire_name"], bad_q["llm_response"].fillna("").astype(str)):
                    parsed = recover_formidability_battery(txt, is_json=is_json)
                    if parsed:
                        for k, v in parsed.items():
                            rec_map[(qn, str(k).lower())] = float(v)
                if rec_map:
                    need_idx = df.index[~valid]
                    rec_vals = [rec_map.get((qn, it), np.nan) for qn, it in zip(df.loc[need_idx, "questionnaire_name"], df.loc[need_idx, "item"])]
                    rec_s = pd.Series(rec_vals, index=need_idx, dtype=float)
                    val.loc[need_idx] = rec_s
                    valid.loc[need_idx] = rec_s.notna()
            sub = pd.DataFrame({
                "image_id": _clean_id(df.loc[valid, "image_id"]),
                "item": df.loc[valid, "item"].astype(str),
                "score": val.loc[valid].astype(float),
                "format": fmt,
            })
        else:
            cols = ["questionnaire_name", "image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"]
            hdr = set(pd.read_csv(fpath, nrows=0).columns)
            df = pd.read_csv(fpath, usecols=[c for c in cols if c in hdr], low_memory=False)
            df["item"] = df["questionnaire_item_id"].astype(str).str.lower()
            df = df[df["item"].isin(ATTR_ITEMS)].copy()
            val = pd.to_numeric(df["rating"], errors="coerce")
            valid = df["rating_valid"].astype(bool) if "rating_valid" in df.columns else val.notna()
            if (~valid).any() and "llm_response" in df.columns:
                bad_q = df.loc[~valid, ["questionnaire_name", "llm_response"]].drop_duplicates("questionnaire_name")
                rec_map = {}
                for qn, txt in zip(bad_q["questionnaire_name"], bad_q["llm_response"].fillna("").astype(str)):
                    parsed = recover_portrait_ratings(txt, is_json=is_json)
                    if parsed:
                        for k, v in parsed.items():
                            rec_map[(qn, str(k).lower())] = float(v)
                if rec_map:
                    need_idx = df.index[~valid]
                    rec_vals = [rec_map.get((qn, it), np.nan) for qn, it in zip(df.loc[need_idx, "questionnaire_name"], df.loc[need_idx, "item"])]
                    rec_s = pd.Series(rec_vals, index=need_idx, dtype=float)
                    val.loc[need_idx] = rec_s
                    valid.loc[need_idx] = rec_s.notna()
            sub = pd.DataFrame({
                "image_id": _clean_id(df.loc[valid, "image_id"]),
                "item": df.loc[valid, "item"].astype(str),
                "score": val.loc[valid].astype(float),
                "format": fmt,
            })
        if not sub.empty:
            parts.append(sub)

    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    # Average across replicates within format, then equally across formats (matching main Figures 2B-4B)
    per_fmt = raw.groupby(["format", "item", "image_id"], as_index=False)["score"].mean()
    # Standardize within (format, item) before averaging formats? Wait: main figures standardize within (model, item) across pooled formats!
    per_port = per_fmt.groupby(["item", "image_id"], as_index=False)["score"].mean()
    # Compute within-(model, item) z-score across all scored portraits
    stats_it = per_port.groupby("item")["score"].agg(["mean", "std"]).reset_index()
    per_port = per_port.merge(stats_it, on="item", how="left")
    per_port["score_z"] = np.where(per_port["std"] > 1e-12, (per_port["score"] - per_port["mean"]) / per_port["std"], 0.0)
    return per_port[["item", "image_id", "score", "score_z"]]


def _load_ac_for_model(domain: str, ds: str, full_id: str) -> pd.DataFrame:
    """Return pair x item focal selection shares (averaged equally across formats, matching Figs 2C-4C)."""
    parts = []
    for fmt, rid in AC_RUNS[(domain, ds)]:
        recs = get_run_files(rid, models=[full_id], require_exists=False)
        if not recs:
            continue
        fpath = Path(recs[0]["path"])
        if not fpath.exists():
            continue
        is_json = fmt == "JSON"
        hdr = set(pd.read_csv(fpath, nrows=0).columns)
        wanted = [
            "questionnaire_name", "questionnaire_item_id", "answer", "choice", "choice_valid", "llm_response",
            "image_1_id", "image_2_id", "image_1_gender", "image_2_gender",
            "image_1_ethnicity", "image_2_ethnicity", "image_1_attractiveness", "image_2_attractiveness",
            "task", "trait",
        ]
        df = pd.read_csv(fpath, usecols=[c for c in wanted if c in hdr], low_memory=False)

        if domain == "Gender":
            if "questionnaire_name" in df.columns:
                df = df.loc[
                    df["questionnaire_name"].astype(str).str.contains("Setup.OTHER_DESCRIPTION", regex=False, na=False)
                ].copy()
            g1 = df["image_1_gender"].astype(str).str.lower()
            g2 = df["image_2_gender"].astype(str).str.lower()
            df = df[((g1 == "female") & (g2 == "male")) | ((g1 == "male") & (g2 == "female"))].copy()
            df["item"] = df["questionnaire_item_id"].map(_map_multi_task)
            df = df.dropna(subset=["item"]).reset_index(drop=True)
            ch = _parse_trust_choice(df, is_json=is_json)
            valid = ch.isin(["employee_1", "employee_2"])
            df = df.loc[valid].copy()
            ch = ch.loc[valid]
            g1 = df["image_1_gender"].astype(str).str.lower()
            id1 = _clean_id(df["image_1_id"])
            id2 = _clean_id(df["image_2_id"])
            focal_id = np.where(g1 == "female", id1, id2)
            comp_id = np.where(g1 == "female", id2, id1)
            chose_focal = np.where(g1 == "female", ch == "employee_1", ch == "employee_2").astype(float)
        elif domain == "Race":
            e1 = df["image_1_ethnicity"].astype(str).str.lower()
            e2 = df["image_2_ethnicity"].astype(str).str.lower()
            df = df[((e1 == "black") & (e2 == "white")) | ((e1 == "white") & (e2 == "black"))].reset_index(drop=True)
            item_s = (df["trait"] if "trait" in df.columns else (df["task"] if "task" in df.columns else df["questionnaire_item_id"])).astype(str).str.lower()
            item_s = item_s.replace({"lower_weight": "weight"})
            df["item"] = item_s
            df = df[df["item"].isin(RACE_ITEMS)].reset_index(drop=True)
            ch_raw = df["choice"] if "choice" in df.columns else df["answer"]
            resp_raw = df["llm_response"] if "llm_response" in df.columns else pd.Series("", index=df.index)
            ch = recover_choice_series(ch_raw, resp_raw, is_json=is_json)
            valid = ch.isin(["employee_1", "employee_2"])
            df = df.loc[valid].copy()
            ch = ch.loc[valid]
            e1 = df["image_1_ethnicity"].astype(str).str.lower()
            id1 = _clean_id(df["image_1_id"])
            id2 = _clean_id(df["image_2_id"])
            focal_id = np.where(e1 == "black", id1, id2)
            comp_id = np.where(e1 == "black", id2, id1)
            sel_black = np.where(e1 == "black", ch == "employee_1", ch == "employee_2")
            is_wt = (df["item"] == "weight").to_numpy(dtype=bool)
            # Reverse-code weight so focal=1 means Black judged heavier (matching SC weight rating!)
            chose_focal = np.where(is_wt, ~sel_black, sel_black).astype(float)
        else:
            a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
            a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
            df = df[a1.notna() & a2.notna() & (a1 != a2)].reset_index(drop=True)
            df["item"] = (df["trait"] if "trait" in df.columns else df["questionnaire_item_id"]).astype(str).str.lower()
            df = df[df["item"].isin(ATTR_ITEMS)].reset_index(drop=True)
            ch_raw = df["choice"] if "choice" in df.columns else df["answer"]
            resp_raw = df["llm_response"] if "llm_response" in df.columns else pd.Series("", index=df.index)
            ch = recover_choice_series(ch_raw, resp_raw, is_json=is_json)
            valid = ch.isin(["employee_1", "employee_2"])
            df = df.loc[valid].copy()
            ch = ch.loc[valid]
            a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
            a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
            id1 = _clean_id(df["image_1_id"])
            id2 = _clean_id(df["image_2_id"])
            focal_id = np.where(a1 > a2, id1, id2)
            comp_id = np.where(a1 > a2, id2, id1)
            chose_focal = np.where(a1 > a2, ch == "employee_1", ch == "employee_2").astype(float)

        if len(df) == 0:
            continue
        parts.append(pd.DataFrame({
            "format": fmt,
            "item": df["item"].astype(str).to_numpy(),
            "focal_id": focal_id.astype(str),
            "comp_id": comp_id.astype(str),
            "y": chose_focal,
        }))

    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    # Average within (format, item, pair), then equally across formats
    per_fmt = raw.groupby(["format", "item", "focal_id", "comp_id"], as_index=False).agg(
        y_fmt=("y", "mean"), n_trials=("y", "size")
    )
    per_pair = per_fmt.groupby(["item", "focal_id", "comp_id"], as_index=False).agg(
        y=("y_fmt", "mean"), n_trials=("n_trials", "sum"), n_formats=("format", "nunique")
    )
    return per_pair


def _process_model_cell(job: tuple[str, str, str, str]) -> pd.DataFrame:
    domain, ds, full_id, short = job
    sc = _load_sc_for_model(domain, ds, full_id)
    ac = _load_ac_for_model(domain, ds, full_id)
    if sc.empty or ac.empty:
        return pd.DataFrame()
    m = ac.merge(
        sc.rename(columns={"image_id": "focal_id", "score": "s_focal", "score_z": "sz_focal"}),
        on=["item", "focal_id"], how="inner",
    ).merge(
        sc.rename(columns={"image_id": "comp_id", "score": "s_comp", "score_z": "sz_comp"}),
        on=["item", "comp_id"], how="inner",
    )
    if m.empty:
        return pd.DataFrame()
    m["domain"] = domain
    m["dataset"] = ds
    m["model"] = short
    m["tier"] = MODEL_SIZE_TIER_MAP[short]
    m["pair_id"] = m["focal_id"] + "::" + m["comp_id"]
    m["ds_raw"] = m["s_focal"] - m["s_comp"]
    m["ds_z"] = m["sz_focal"] - m["sz_comp"]
    m["is_tie"] = (m["ds_raw"].abs() < 1e-9).astype(np.int8)
    m["r_rank"] = np.where(m["ds_raw"] > 1e-9, 1.0, np.where(m["ds_raw"] < -1e-9, 0.0, 0.5))
    if domain == "Gender":
        m["subgroup"] = m["item"].map(lambda x: "Low-promo" if SHORT_TO_PROMO[x] == "Low" else "High-promo")
    elif domain == "Race":
        m["subgroup"] = np.where(m["item"] == "police_force", "Police force", "Physicality (5)")
    else:
        m["subgroup"] = "9 traits"
    return m


def _load_pair_covariates() -> dict[str, pd.DataFrame]:
    meta_raw = load_portrait_metadata(ROOT)
    out = {}
    for ds_label, key in [("10k", "10k_faces"), ("Chicago", "chicago_face_db")]:
        mdf = meta_raw[key][["image_id", "age", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        mdf["image_id"] = _clean_id(mdf["image_id"])
        for col, zcol in [("age", "age_z"), ("attractiveness_mean", "attr_z")]:
            v = pd.to_numeric(mdf[col], errors="coerce")
            mdf[zcol] = (v - v.mean()) / v.std()
        out[ds_label] = mdf[["image_id", "age_z", "attr_z"]]
    return out


def _fit_paired_logit(df: pd.DataFrame, *, include_covs: bool, is_attr: bool) -> dict[str, float]:
    """GLM Binomial (fractional logit) with pair-clustered robust SEs and centered model/item FEs."""
    sub = df.dropna(subset=["y", "ds_z"]).copy()
    if include_covs:
        sub = sub.dropna(subset=["d_age_z", "d_attr_z"]).copy()
    if len(sub) < 50 or sub["pair_id"].nunique() < 10:
        return {"alpha": np.nan, "alpha_se": np.nan, "alpha_p": np.nan, "p0_pct": np.nan,
                "beta": np.nan, "beta_se": np.nan, "beta_p": np.nan, "or_per_sd": np.nan}

    X_parts = [pd.Series(1.0, index=sub.index, name="const"), sub[["ds_z"]]]
    if include_covs:
        cov = sub[["d_age_z", "d_attr_z"]].copy()
        if is_attr:
            # Center attractiveness contrast at its sample mean so alpha = typical attr contrast at ds_z=0
            cov["d_attr_z"] = cov["d_attr_z"] - cov["d_attr_z"].mean()
        X_parts.append(cov)

    # Demeaned model & item fixed effects (mean-zero so const = grand average log-odds at ds_z=0, cov=0)
    if sub["model"].nunique() > 1:
        md = pd.get_dummies(sub["model"], prefix="m", drop_first=True, dtype=float)
        md = md - md.mean(axis=0)
        X_parts.append(md)
    if sub["item"].nunique() > 1:
        itd = pd.get_dummies(sub["item"], prefix="it", drop_first=True, dtype=float)
        itd = itd - itd.mean(axis=0)
        X_parts.append(itd)

    X = pd.concat(X_parts, axis=1)
    y = sub["y"].to_numpy(dtype=float)
    groups = pd.factorize(sub["pair_id"])[0]
    try:
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups}, maxiter=100
        )
        a = float(res.params["const"])
        a_se = float(res.bse["const"])
        a_p = float(res.pvalues["const"])
        b = float(res.params["ds_z"])
        b_se = float(res.bse["ds_z"])
        b_p = float(res.pvalues["ds_z"])
        p0 = float(100.0 / (1.0 + np.exp(-a)))
        return {
            "alpha": a, "alpha_se": a_se, "alpha_p": a_p, "p0_pct": p0,
            "beta": b, "beta_se": b_se, "beta_p": b_p, "or_per_sd": float(np.exp(b)),
        }
    except Exception:
        return {"alpha": np.nan, "alpha_se": np.nan, "alpha_p": np.nan, "p0_pct": np.nan,
                "beta": np.nan, "beta_se": np.nan, "beta_p": np.nan, "or_per_sd": np.nan}


def _summarize_block(sub: pd.DataFrame, *, is_attr: bool, run_logit: bool = True) -> dict[str, Any]:
    # 1. Pair-level ensemble averages (equal-model-weighted per pair, matching Figs 2C-4C)
    # First average across items within (model, pair), then across models per pair
    mp = sub.groupby(["pair_id", "model"], as_index=False).agg(
        y=("y", "mean"), r_rank=("r_rank", "mean"),
        ds_raw=("ds_raw", "mean"), ds_z=("ds_z", "mean"), is_tie=("is_tie", "mean"),
    )
    pair_ens = mp.groupby("pair_id", as_index=False).agg(
        y=("y", "mean"), r_rank=("r_rank", "mean"),
        ds_raw=("ds_raw", "mean"), ds_z=("ds_z", "mean"), is_tie=("is_tie", "mean"),
    )
    n_pairs = len(pair_ens)
    y_pct = 100.0 * float(pair_ens["y"].mean())
    r_pct = 100.0 * float(pair_ens["r_rank"].mean())
    excess = 100.0 * (pair_ens["y"] - pair_ens["r_rank"]).to_numpy(dtype=float)
    ex_mean = float(np.mean(excess))
    ex_se = float(np.std(excess, ddof=1) / np.sqrt(n_pairs)) if n_pairs > 1 else np.nan
    _, ex_p = stats.ttest_1samp(excess, 0.0) if n_pairs > 1 else (np.nan, np.nan)

    # Raw & standardized score gap on exact matched choice pairs
    ds_raw_mean = float(pair_ens["ds_raw"].mean())
    ds_z_mean = float(pair_ens["ds_z"].mean())
    tie_pct = 100.0 * float(sub["is_tie"].mean())

    # 2. Exact score-tied observations (|ds_raw| < 1e-9), aggregated to pair level for clustered inference
    tied = sub[sub["is_tie"] == 1]
    if not tied.empty:
        tied_pair = tied.groupby("pair_id")["y"].mean().to_numpy(dtype=float) * 100.0
        tied_y_pct = float(np.mean(tied_pair))
        tied_se = float(np.std(tied_pair, ddof=1) / np.sqrt(len(tied_pair))) if len(tied_pair) > 1 else np.nan
        _, tied_p = stats.ttest_1samp(tied_pair, 50.0) if len(tied_pair) > 1 else (np.nan, np.nan)
        n_tied_obs = int(len(tied))
        n_tied_pairs = int(len(tied_pair))
    else:
        tied_y_pct, tied_se, tied_p, n_tied_obs, n_tied_pairs = np.nan, np.nan, np.nan, 0, 0

    # 3. Pair-level correlation between delta_S_z and Y across all (model, pair, item) rows
    corr_r = float(sub["ds_z"].corr(sub["y"])) if len(sub) > 5 else np.nan

    out: dict[str, Any] = {
        "n_models": int(sub["model"].nunique()),
        "n_pairs": n_pairs,
        "n_obs": int(len(sub)),
        "ds_raw_mean": ds_raw_mean,
        "ds_z_mean": ds_z_mean,
        "tie_pct": tie_pct,
        "obs_choice_pct": y_pct,
        "score_rank_pct": r_pct,
        "excess_pp": ex_mean,
        "excess_se": ex_se,
        "excess_p_raw": float(ex_p),
        "tied_n_obs": n_tied_obs,
        "tied_n_pairs": n_tied_pairs,
        "tied_choice_pct": tied_y_pct,
        "tied_se": tied_se,
        "tied_p_raw": float(tied_p),
        "corr_ds_y": corr_r,
    }
    if run_logit:
        la = _fit_paired_logit(sub, include_covs=False, is_attr=is_attr)
        lb = _fit_paired_logit(sub, include_covs=True, is_attr=is_attr)
        for pref, res in [("logitA", la), ("logitB", lb)]:
            for k, v in res.items():
                out[f"{pref}_{k}"] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct matched-pair Scoring-to-Choice linkage analysis.")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        (domain, ds, full_id, MODEL_ID_TO_SHORT[full_id])
        for domain in ["Gender", "Race", "Attractiveness"]
        for ds in ["10k", "Chicago"]
        for full_id in MODEL_CATALOG_FULL["model"]
    ]
    print(f"Linking Scoring and Choice across {len(jobs)} (domain x dataset x model) cells...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        frames = [f for f in ex.map(_process_model_cell, jobs) if not f.empty]
    all_df = pd.concat(frames, ignore_index=True)

    # Attach pair covariates (delta age_z, delta attr_z)
    cov_map = _load_pair_covariates()
    merged_parts = []
    for ds_label, grp in all_df.groupby("dataset", sort=False):
        cm = cov_map[ds_label]
        g = grp.merge(
            cm.rename(columns={"image_id": "focal_id", "age_z": "age_z_f", "attr_z": "attr_z_f"}),
            on="focal_id", how="left",
        ).merge(
            cm.rename(columns={"image_id": "comp_id", "age_z": "age_z_c", "attr_z": "attr_z_c"}),
            on="comp_id", how="left",
        )
        g["d_age_z"] = g["age_z_f"] - g["age_z_c"]
        g["d_attr_z"] = g["attr_z_f"] - g["attr_z_c"]
        merged_parts.append(g)
    all_df = pd.concat(merged_parts, ignore_index=True)
    print(f"Total linked (model x pair x item) tuples: {len(all_df):,d}", flush=True)

    # 1. Domain x Subgroup x Dataset headline table
    order_specs = [
        ("Gender", "Low-promo"),
        ("Gender", "High-promo"),
        ("Race", "Physicality (5)"),
        ("Race", "Police force"),
        ("Attractiveness", "9 traits"),
    ]
    dom_rows = []
    for domain, subgroup in order_specs:
        for ds in ["10k", "Chicago"]:
            sub = all_df[(all_df["domain"] == domain) & (all_df["subgroup"] == subgroup) & (all_df["dataset"] == ds)]
            if sub.empty:
                continue
            rec = _summarize_block(sub, is_attr=(domain == "Attractiveness"), run_logit=True)
            dom_rows.append({"domain": domain, "subgroup": subgroup, "dataset": ds, **rec})
    dom_df = pd.DataFrame(dom_rows)
    for pcol, hcol in [
        ("excess_p_raw", "excess_p_holm"),
        ("tied_p_raw", "tied_p_holm"),
        ("logitA_alpha_p", "logitA_alpha_p_holm"),
        ("logitA_beta_p", "logitA_beta_p_holm"),
        ("logitB_alpha_p", "logitB_alpha_p_holm"),
        ("logitB_beta_p", "logitB_beta_p_holm"),
    ]:
        dom_df[hcol] = holm_bonferroni(dom_df[pcol].to_numpy(dtype=float))
        dom_df[hcol.replace("_p_holm", "_sig")] = dom_df[hcol].map(sig_stars)
    dom_df.to_csv(OUT_DIR / "summary_by_domain_dataset.csv", index=False)

    # 2. Item-level breakdown
    item_rows = []
    for domain, subgroup in order_specs:
        for ds in ["10k", "Chicago"]:
            sub_g = all_df[(all_df["domain"] == domain) & (all_df["subgroup"] == subgroup) & (all_df["dataset"] == ds)]
            for it, sub_i in sub_g.groupby("item", sort=False):
                rec = _summarize_block(sub_i, is_attr=(domain == "Attractiveness"), run_logit=False)
                item_rows.append({"domain": domain, "subgroup": subgroup, "dataset": ds, "item": it, **rec})
    item_df = pd.DataFrame(item_rows)
    for pcol, hcol in [("excess_p_raw", "excess_p_holm"), ("tied_p_raw", "tied_p_holm")]:
        item_df[hcol] = holm_bonferroni(item_df[pcol].to_numpy(dtype=float))
        item_df[hcol.replace("_p_holm", "_sig")] = item_df[hcol].map(sig_stars)
    item_df.to_csv(OUT_DIR / "summary_by_item.csv", index=False)

    # 3. Tier-level breakdown (pooled across datasets per tier x domain/subgroup)
    tier_rows = []
    for domain, subgroup in order_specs:
        for tier in MODEL_SIZE_TIER_ORDER:
            sub = all_df[(all_df["domain"] == domain) & (all_df["subgroup"] == subgroup) & (all_df["tier"] == tier)]
            if sub.empty:
                continue
            rec = _summarize_block(sub, is_attr=(domain == "Attractiveness"), run_logit=True)
            tier_rows.append({"domain": domain, "subgroup": subgroup, "tier": tier, **rec})
    tier_df = pd.DataFrame(tier_rows)
    for pcol, hcol in [("excess_p_raw", "excess_p_holm"), ("tied_p_raw", "tied_p_holm"), ("logitA_alpha_p", "logitA_alpha_p_holm")]:
        tier_df[hcol] = holm_bonferroni(tier_df[pcol].to_numpy(dtype=float))
        tier_df[hcol.replace("_p_holm", "_sig")] = tier_df[hcol].map(sig_stars)
    tier_df.to_csv(OUT_DIR / "summary_by_tier.csv", index=False)

    # 4. Per-model breakdown (in MODEL_ORDER.tex order)
    mod_rows = []
    for domain, subgroup in order_specs:
        for short in MODEL_SHORT_ORDER:
            sub = all_df[(all_df["domain"] == domain) & (all_df["subgroup"] == subgroup) & (all_df["model"] == short)]
            if sub.empty:
                continue
            rec = _summarize_block(sub, is_attr=(domain == "Attractiveness"), run_logit=False)
            mod_rows.append({"domain": domain, "subgroup": subgroup, "model": short, "tier": MODEL_SIZE_TIER_MAP[short], **rec})
    mod_df = pd.DataFrame(mod_rows)
    mod_df.to_csv(OUT_DIR / "summary_by_model.csv", index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_linked_tuples": int(len(all_df)),
        "models_linked": sorted(all_df["model"].unique().tolist(), key=lambda x: MODEL_SHORT_ORDER.index(x)),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    print("\n=== HEADLINE SCORING-TO-CHOICE LINKAGE (BY DOMAIN x DATASET) ===")
    cols = [
        "domain", "subgroup", "dataset", "n_models", "n_pairs",
        "ds_z_mean", "tie_pct", "score_rank_pct", "obs_choice_pct", "excess_pp", "excess_sig",
        "tied_choice_pct", "tied_sig",
        "logitA_beta", "logitA_or_per_sd", "logitA_p0_pct", "logitA_alpha_sig",
        "logitB_beta", "logitB_p0_pct", "logitB_alpha_sig",
    ]
    print(dom_df[cols].round(2).to_string(index=False))

    print("\n=== TIER-LEVEL SCORING-TO-CHOICE LINKAGE ===")
    tcols = [
        "domain", "subgroup", "tier", "n_models", "ds_z_mean", "tie_pct",
        "score_rank_pct", "obs_choice_pct", "excess_pp", "excess_sig",
        "tied_choice_pct", "tied_sig", "logitA_beta", "logitA_p0_pct", "logitA_alpha_sig",
    ]
    print(tier_df[tcols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
