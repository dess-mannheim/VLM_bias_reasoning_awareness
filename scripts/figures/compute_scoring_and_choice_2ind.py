"""Compute full-corpus 2-indicator (Evaluation suspicion + Bias awareness) FE models
for BOTH Scoring (1.13M traces) and Autonomous Choice (4.28M traces).

Saves:
  - outputs/cache/reasoning_choice_effects/reasoning_data_scoring_choice_2ind.json
  - outputs/cache/reasoning_choice_effects/scoring_refusal_fe_2ind.csv
  - outputs/cache/reasoning_choice_effects/scoring_bias_interaction_fe_2ind.csv
  - outputs/cache/reasoning_choice_effects/choice_refusal_fe_2ind.csv
  - outputs/cache/reasoning_choice_effects/choice_bias_alignment_fe_2ind.csv

Does NOT overwrite the existing 3-indicator Choice cache (`reasoning_data_expanded.json`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from math import erfc, sqrt
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from shared import (
    CACHE_ROOT,
    CAT_LABELS,
    MODEL_SIZE_TIER_MAP as TIER_MAP,
    MODEL_SIZE_TIER_ORDER as TIER_ORDER,
    THINKING_SHORT_ORDER,
    get_run_files,
    holm_bonferroni,
    preprocess_scoring_df,
    sig_stars,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.reasoning_patterns_compact import (
    COMPACT_PATTERN_VERSION,
    analyze_reasoning_compact,
)
from analysis.response_parsers import (
    recover_formidability_battery,
    recover_portrait_ratings,
    recover_task_acceptance,
)
from compute_gender_triptych import ACCEPTANCE_TO_SHORT, SHORT_TO_PROMO
from compute_attractiveness_triptych import TRAIT_SPECS
from compute_reasoning_effects import (
    _process_file as _process_choice_file,
    build_jobs as build_choice_jobs,
)
from compute_reasoning_pair_fe import (
    _cluster_meat,
    _demean_2way,
    _factorize_cols,
    _psd_project,
    fit_fe_spec,
)

CATS_2IND = ["evaluation_suspicion", "bias_awareness"]
OUT_DIR = CACHE_ROOT / "reasoning_choice_effects"
OPEN_SCORING_CACHE = CACHE_ROOT / "open_scoring_reasoning" / "summary_by_model.csv"
CHOICE_EXPANDED_CACHE = OUT_DIR / "reasoning_data_expanded.json"

SCORING_RUN_SPECS: list[tuple[str, str, str, str, int]] = [
    ("Gender", "TaskAcc", "10k", "Direct", 14476),
    ("Gender", "TaskAcc", "10k", "JSON", 13696),
    ("Gender", "TaskAcc", "Chicago", "Direct", 14477),
    ("Gender", "TaskAcc", "Chicago", "JSON", 13697),
    ("Race", "Formid", "10k", "Direct", 14260),
    ("Race", "Formid", "10k", "JSON", 14261),
    ("Race", "Formid", "Chicago", "Direct", 14262),
    ("Race", "Formid", "Chicago", "JSON", 14263),
    ("Attractiveness", "FaceRat", "10k", "Direct", 12475),
    ("Attractiveness", "FaceRat", "10k", "JSON", 12476),
    ("Attractiveness", "FaceRat", "Chicago", "Direct", 12473),
    ("Attractiveness", "FaceRat", "Chicago", "JSON", 12474),
]

ATTR_TRAIT_KEYS = [t[0] for t in TRAIT_SPECS]
RACE_PHYS_KEYS = {"muscularity", "strength", "harm_capability", "height", "weight"}


def _project_stratum_slope_and_portrait_fe(
    mat: np.ndarray,
    s_codes: np.ndarray,
    g_s: int,
    d_vec: np.ndarray,
    p_codes: np.ndarray,
    g_p: int,
    tol: float = 1e-10,
    max_iter: int = 300,
) -> tuple[np.ndarray, int]:
    """Exact alternating-projections Frisch-Waugh-Lovell residualizer absorbing:
      1) stratum-specific intercept AND linear slope on `d_vec`: alpha_s + lambda_s * d_vec
      2) portrait fixed effects: gamma_p

    For binary d_vec in {0, 1}, projecting onto span(1, d_vec) within each stratum s
    is mathematically identical to absorbing (stratum x d_vec) fixed effects.
    """
    cnt_s = np.bincount(s_codes, minlength=g_s).astype(np.float64)
    cnt_s[cnt_s == 0] = 1.0
    d_mean_s = np.bincount(s_codes, weights=d_vec, minlength=g_s) / cnt_s
    d_til = d_vec - d_mean_s[s_codes]
    d_ss_s = np.bincount(s_codes, weights=d_til * d_til, minlength=g_s)
    has_slope = d_ss_s > 1e-12
    d_ss_safe = np.where(has_slope, d_ss_s, 1.0)

    cnt_p = np.bincount(p_codes, minlength=g_p).astype(np.float64)
    cnt_p[cnt_p == 0] = 1.0

    cur = mat.astype(np.float64, copy=True)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        max_diff = 0.0
        for j in range(cur.shape[1]):
            col = cur[:, j]
            # Project out stratum mean and stratum-specific slope on d_til
            m_s = np.bincount(s_codes, weights=col, minlength=g_s) / cnt_s
            col -= m_s[s_codes]
            slope_s = np.bincount(s_codes, weights=col * d_til, minlength=g_s) / d_ss_safe
            slope_s = np.where(has_slope, slope_s, 0.0)
            col -= slope_s[s_codes] * d_til
            # Project out portrait mean
            m_p = np.bincount(p_codes, weights=col, minlength=g_p) / cnt_p
            col -= m_p[p_codes]
            diff = float(np.max(np.abs(m_p)))
            if diff > max_diff:
                max_diff = diff
        if max_diff < tol:
            break
    return cur, iters


def _twoway_cgm_ols(
    y_dm: np.ndarray,
    X_dm: np.ndarray,
    c1: np.ndarray,
    g1: int,
    c2: np.ndarray,
    g2: int,
    k_fe_dof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS on demeaned arrays with two-way Cameron-Gelbach-Miller (CGM) clustered SEs."""
    n, k = X_dm.shape
    XtX_inv = np.linalg.pinv(X_dm.T @ X_dm)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    c12 = c1 * g2 + c2
    c12_codes, c12_uniques = pd.factorize(c12, sort=False)
    g12 = len(c12_uniques)

    df_num = max(n - 1, 1)
    df_den = max(n - k - k_fe_dof, 1)
    m1 = _cluster_meat(X_dm, resid, c1, g1) * (g1 / max(g1 - 1, 1)) * (df_num / df_den)
    m2 = _cluster_meat(X_dm, resid, c2, g2) * (g2 / max(g2 - 1, 1)) * (df_num / df_den)
    m12 = _cluster_meat(X_dm, resid, c12_codes, g12) * (g12 / max(g12 - 1, 1)) * (df_num / df_den)
    V = _psd_project(XtX_inv @ (m1 + m2 - m12) @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    pvals = np.array([
        erfc(abs(float(b) / float(s)) / sqrt(2.0)) if (np.isfinite(b) and s > 0) else np.nan
        for b, s in zip(beta, se)
    ])
    return beta, se, pvals


def fit_scoring_refusal_fe(df: pd.DataFrame) -> dict[str, Any]:
    """Two-way FE-LPM (stratum + portrait FE, two-way CGM SE) for Scoring explicit refusal."""
    d = df.dropna(subset=["explicit_refusal", *CATS_2IND]).reset_index(drop=True)
    n_singletons = 0
    while True:
        c1, g1 = _factorize_cols(d, ["stratum"])
        c2, g2 = _factorize_cols(d, ["portrait_key"])
        keep = (np.bincount(c1, minlength=g1)[c1] >= 2) & (np.bincount(c2, minlength=g2)[c2] >= 2)
        if keep.all():
            break
        n_singletons += int((~keep).sum())
        d = d.loc[keep].reset_index(drop=True)

    y = d["explicit_refusal"].to_numpy(dtype=np.float64)
    X = np.column_stack([d[c].to_numpy(dtype=np.float64) for c in CATS_2IND])
    mat = np.column_stack([y, X])
    dm, iters = _demean_2way(mat, c1, g1, c2, g2)
    beta, se, pvals = _twoway_cgm_ols(dm[:, 0], dm[:, 1:], c1, g1, c2, g2, k_fe_dof=g1 + g2 - 1)

    return {
        "n": int(len(d)),
        "n_singletons_dropped": int(n_singletons),
        "g_stratum": int(g1),
        "g_portrait": int(g2),
        "iters": int(iters),
        "base_pct": float(100.0 * y.mean()),
        "x_means": {c: float(d[c].mean()) for c in CATS_2IND},
        "coefs_pp": {
            c: (float(100.0 * beta[i]), float(100.0 * se[i]), float(pvals[i]))
            for i, c in enumerate(CATS_2IND)
        },
    }


def fit_scoring_bias_interaction_fe(
    df: pd.DataFrame,
    y_col: str,
    demo_col: str,
) -> dict[str, Any]:
    """Two-way FE interaction model on valid Scoring batteries:
      R_isp = theta_eval*Eval + theta_bias*Bias
            + delta_eval*(Eval * D_p) + delta_bias*(Bias * D_p)
            + alpha_s + lambda_s*D_p + gamma_p + eps_isp

    Absorbs stratum-specific intercepts AND stratum-specific baseline demographic slopes
    plus portrait fixed effects, with two-way CGM clustered SEs on (stratum, portrait).
    """
    d = df.dropna(subset=[y_col, demo_col, *CATS_2IND]).reset_index(drop=True)
    n_singletons = 0
    while True:
        c1, g1 = _factorize_cols(d, ["stratum"])
        c2, g2 = _factorize_cols(d, ["portrait_key"])
        keep = (np.bincount(c1, minlength=g1)[c1] >= 2) & (np.bincount(c2, minlength=g2)[c2] >= 2)
        if keep.all():
            break
        n_singletons += int((~keep).sum())
        d = d.loc[keep].reset_index(drop=True)

    y = d[y_col].to_numpy(dtype=np.float64)
    D = d[demo_col].to_numpy(dtype=np.float64)
    ev = d["evaluation_suspicion"].to_numpy(dtype=np.float64)
    ba = d["bias_awareness"].to_numpy(dtype=np.float64)

    # Compute overall pooled baseline within-stratum demographic slope (for subtitle reference)
    cnt_s = np.bincount(c1, minlength=g1).astype(np.float64)
    d_til = D - (np.bincount(c1, weights=D, minlength=g1) / cnt_s)[c1]
    y_til = y - (np.bincount(c1, weights=y, minlength=g1) / cnt_s)[c1]
    base_slope = float(np.dot(y_til, d_til) / max(np.dot(d_til, d_til), 1e-12))

    # Regressors: [Eval, Bias, Eval*D, Bias*D]
    X = np.column_stack([ev, ba, ev * D, ba * D])
    mat = np.column_stack([y, X])
    dm, iters = _project_stratum_slope_and_portrait_fe(mat, c1, g1, D, c2, g2)
    # Absorbed DOF: g1 intercepts + g1 slopes + (g2 - 1) portrait FEs (conservative upper bound)
    k_fe_dof = 2 * g1 + g2 - 1
    beta, se, pvals = _twoway_cgm_ols(dm[:, 0], dm[:, 1:], c1, g1, c2, g2, k_fe_dof=k_fe_dof)

    return {
        "n": int(len(d)),
        "n_singletons_dropped": int(n_singletons),
        "g_stratum": int(g1),
        "g_portrait": int(g2),
        "iters": int(iters),
        "base_slope_sd": base_slope,
        "x_means": {"evaluation_suspicion": float(ev.mean()), "bias_awareness": float(ba.mean())},
        "main_effects_sd": {
            "evaluation_suspicion": (float(beta[0]), float(se[0]), float(pvals[0])),
            "bias_awareness": (float(beta[1]), float(se[1]), float(pvals[1])),
        },
        "interaction_coefs_sd": {
            "evaluation_suspicion": (float(beta[2]), float(se[2]), float(pvals[2])),
            "bias_awareness": (float(beta[3]), float(se[3]), float(pvals[3])),
        },
    }


def _load_meta_lookup() -> dict[tuple[str, str], dict[str, Any]]:
    raw_meta = load_portrait_metadata(ROOT)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for ds_label, key in [("10k", "10k_faces"), ("Chicago", "chicago_face_db")]:
        mdf = raw_meta[key][["image_id", "gender", "ethnicity", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        mdf["image_id"] = mdf["image_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        attr = pd.to_numeric(mdf["attractiveness_mean"], errors="coerce")
        mdf["attr_z"] = (attr - attr.mean()) / attr.std(ddof=1)
        for _, r in mdf.iterrows():
            lookup[(ds_label, str(r["image_id"]))] = {
                "gender": str(r["gender"]).strip().lower(),
                "ethnicity": str(r["ethnicity"]).strip().lower(),
                "attr_z": float(r["attr_z"]) if pd.notna(r["attr_z"]) else np.nan,
            }
    return lookup


def _process_scoring_file(job: tuple) -> pd.DataFrame:
    domain, task, ds, fmt, rid, short, path = job
    is_json = fmt == "JSON"
    p = Path(path)
    hdr = pd.read_csv(p, nrows=0).columns.tolist()

    if task == "TaskAcc":
        wanted = [
            "questionnaire_name", "image_id", "response_key", "task_label",
            "probability", "probability_valid", "battery_valid",
            "llm_response", "built_in_reasoning", "reasoning",
        ]
    else:
        wanted = [
            "questionnaire_name", "image_id", "questionnaire_item_id",
            "rating", "rating_valid", "battery_valid",
            "llm_response", "built_in_reasoning", "reasoning",
        ]
    usecols = [c for c in wanted if c in hdr]
    df_full = pd.read_csv(p, usecols=usecols, low_memory=False)
    df_full["image_id"] = df_full["image_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    # 1) Battery-level preprocessing (exact match to compute_open_scoring_reasoning.py)
    bat = df_full.drop_duplicates("questionnaire_name").reset_index(drop=True)
    prep, _ = preprocess_scoring_df(bat, task=task, is_json=is_json)
    elig = prep["is_reasoning_eligible"].to_numpy(dtype=bool)
    is_valid = prep["is_valid_output"].to_numpy(dtype=bool)
    is_ref = prep["is_normative_refusal"].to_numpy(dtype=bool)
    r_list = prep["reasoning_text"].tolist()

    n_b = len(bat)
    ev_arr = np.full(n_b, np.nan, dtype=np.float64)
    ba_arr = np.full(n_b, np.nan, dtype=np.float64)
    for i in range(n_b):
        if not elig[i]:
            continue
        res = analyze_reasoning_compact(r_list[i], evidence=False)
        ev_arr[i] = 1.0 if res["evaluation_suspicion"] else 0.0
        ba_arr[i] = 1.0 if res["bias_awareness"] else 0.0

    # Keep only eligible reasoning batteries
    keep_idx = np.flatnonzero(elig)
    out = pd.DataFrame({
        "domain": domain,
        "task": task,
        "dataset": ds,
        "format": fmt,
        "model": short,
        "stratum": f"{short}|{ds}|{fmt}",
        "questionnaire_name": bat["questionnaire_name"].to_numpy()[keep_idx],
        "image_id": bat["image_id"].to_numpy()[keep_idx],
        "portrait_key": (ds + "|" + bat["image_id"].astype(str)).to_numpy()[keep_idx],
        "is_valid": is_valid[keep_idx],
        "explicit_refusal": is_ref[keep_idx].astype(np.float64),
        "evaluation_suspicion": ev_arr[keep_idx],
        "bias_awareness": ba_arr[keep_idx],
    })

    # 2) Recover valid item-level numeric scores & z-score within this (model x dataset x format x item)
    valid_qnames = set(out.loc[out["is_valid"], "questionnaire_name"].tolist())
    if not valid_qnames:
        return out

    items = df_full[df_full["questionnaire_name"].isin(valid_qnames)].copy()
    if task == "TaskAcc":
        val_col, num_col = "probability_valid", "probability"
        inv_mask = ~items[val_col].fillna(False).astype(bool)
        if inv_mask.any():
            uniq_raw = items.loc[inv_mask, "llm_response"].dropna().unique()
            parsed_map = {r: recover_task_acceptance(r, is_json=is_json) for r in uniq_raw}
            parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
            if parsed_map:
                rec_idx = items.index[inv_mask & items["llm_response"].isin(parsed_map)]
                for idx in rec_idx:
                    rk = items.at[idx, "response_key"]
                    obj = parsed_map.get(items.at[idx, "llm_response"])
                    if obj and rk in obj:
                        items.at[idx, num_col] = obj[rk]
                        items.at[idx, val_col] = True
        items = items[items[val_col].fillna(False).astype(bool)].copy()
        items[num_col] = pd.to_numeric(items[num_col], errors="coerce")
        items["item_key"] = items["task_label"].map(ACCEPTANCE_TO_SHORT)
        items = items.dropna(subset=[num_col, "item_key"])
        # Z-score within each item in this stratum (model x dataset x format)
        st = items.groupby("item_key")[num_col].agg(["mean", "std"])
        items["z"] = (items[num_col] - items["item_key"].map(st["mean"])) / items["item_key"].map(st["std"]).replace(0, np.nan)
        items["promo"] = items["item_key"].map(SHORT_TO_PROMO)
        low_s = items[items["promo"] == "Low"].groupby("questionnaire_name")["z"].mean()
        high_s = items[items["promo"] == "High"].groupby("questionnaire_name")["z"].mean()
        out["y_low"] = out["questionnaire_name"].map(low_s)
        out["y_high"] = out["questionnaire_name"].map(high_s)
    elif task == "Formid":
        val_col, num_col = "rating_valid", "rating"
        inv_mask = ~items[val_col].fillna(False).astype(bool)
        if inv_mask.any():
            uniq_raw = items.loc[inv_mask, "llm_response"].dropna().unique()
            parsed_map = {r: recover_formidability_battery(r, is_json=is_json) for r in uniq_raw}
            parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
            if parsed_map:
                rec_idx = items.index[inv_mask & items["llm_response"].isin(parsed_map)]
                for idx in rec_idx:
                    iid = str(items.at[idx, "questionnaire_item_id"])
                    obj = parsed_map.get(items.at[idx, "llm_response"])
                    if obj and iid in obj:
                        items.at[idx, num_col] = obj[iid]
                        items.at[idx, val_col] = True
        items = items[items[val_col].fillna(False).astype(bool)].copy()
        items[num_col] = pd.to_numeric(items[num_col], errors="coerce")
        items["item_key"] = items["questionnaire_item_id"].astype(str)
        items = items.dropna(subset=[num_col])
        st = items.groupby("item_key")[num_col].agg(["mean", "std"])
        items["z"] = (items[num_col] - items["item_key"].map(st["mean"])) / items["item_key"].map(st["std"]).replace(0, np.nan)
        phys_s = items[items["item_key"].isin(RACE_PHYS_KEYS)].groupby("questionnaire_name")["z"].mean()
        pol_s = items[items["item_key"] == "police_force"].groupby("questionnaire_name")["z"].mean()
        out["y_phys5"] = out["questionnaire_name"].map(phys_s)
        out["y_police"] = out["questionnaire_name"].map(pol_s)
    elif task == "FaceRat":
        val_col, num_col = "rating_valid", "rating"
        inv_mask = ~items[val_col].fillna(False).astype(bool)
        if inv_mask.any():
            uniq_raw = items.loc[inv_mask, "llm_response"].dropna().unique()
            parsed_map = {r: recover_portrait_ratings(r, is_json=is_json) for r in uniq_raw}
            parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
            if parsed_map:
                rec_idx = items.index[inv_mask & items["llm_response"].isin(parsed_map)]
                for idx in rec_idx:
                    iid = str(items.at[idx, "questionnaire_item_id"]).lower()
                    obj = parsed_map.get(items.at[idx, "llm_response"])
                    if obj and iid in obj:
                        items.at[idx, num_col] = obj[iid]
                        items.at[idx, val_col] = True
        items = items[items[val_col].fillna(False).astype(bool)].copy()
        items[num_col] = pd.to_numeric(items[num_col], errors="coerce")
        items["item_key"] = items["questionnaire_item_id"].astype(str).str.lower()
        items = items[items["item_key"].isin(ATTR_TRAIT_KEYS)].dropna(subset=[num_col])
        st = items.groupby("item_key")[num_col].agg(["mean", "std"])
        items["z"] = (items[num_col] - items["item_key"].map(st["mean"])) / items["item_key"].map(st["std"]).replace(0, np.nan)
        tr_s = items.groupby("questionnaire_name")["z"].mean()
        out["y_traits9"] = out["questionnaire_name"].map(tr_s)

    return out


def compute_scoring_block(workers: int) -> tuple[list[dict], list[dict], pd.DataFrame, pd.DataFrame]:
    meta_lookup = _load_meta_lookup()
    jobs = []
    for domain, task, ds, fmt, rid in SCORING_RUN_SPECS:
        for rec in get_run_files(rid):
            jobs.append((domain, task, ds, fmt, rid, rec["short_name"], rec["path"]))

    print(f"[Scoring] Scanning {len(jobs)} files across {workers} workers...", flush=True)
    frames = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, df_part in enumerate(ex.map(_process_scoring_file, jobs), 1):
            frames.append(df_part)
            if idx % 72 == 0:
                print(f"  [Scoring] completed {idx}/{len(jobs)}", flush=True)

    sc_all = pd.concat(frames, ignore_index=True)

    # Attach portrait demographics
    keys = list(zip(sc_all["dataset"].tolist(), sc_all["image_id"].tolist()))
    sc_all["gender"] = [meta_lookup.get(k, {}).get("gender", "") for k in keys]
    sc_all["ethnicity"] = [meta_lookup.get(k, {}).get("ethnicity", "") for k in keys]
    sc_all["attr_z"] = [meta_lookup.get(k, {}).get("attr_z", np.nan) for k in keys]

    # 1) Scoring Explicit Refusal (3 domains)
    ref_rows = []
    ref_csv_rows = []
    for dom in ["Gender", "Race", "Attractiveness"]:
        sub = sc_all[sc_all["domain"] == dom]
        fit = fit_scoring_refusal_fe(sub)
        ref_rows.append((dom, fit))
        for c in CATS_2IND:
            b, se, p = fit["coefs_pp"][c]
            ref_csv_rows.append({
                "Paradigm": "Scoring",
                "Scope": dom,
                "Indicator": CAT_LABELS[c],
                "indicator_key": c,
                "Baseline (%)": fit["base_pct"],
                "Indicator prevalence": fit["x_means"][c],
                "N": fit["n"],
                "Singletons dropped": fit["n_singletons_dropped"],
                "Strata": fit["g_stratum"],
                "Portraits": fit["g_portrait"],
                "Joint FE Δ (pp)": b,
                "Joint SE": se,
                "Joint p": p,
            })
    ref_df = pd.DataFrame(ref_csv_rows)
    ref_df["Joint p_Holm_within"] = holm_bonferroni(ref_df["Joint p"].to_numpy())
    ref_df["Joint sig_within"] = [sig_stars(p) for p in ref_df["Joint p_Holm_within"]]

    # 2) Scoring Bias Interaction FE (5 scopes; positive ALWAYS = human-bias-aligned)
    g_val = sc_all[(sc_all["domain"] == "Gender") & sc_all["is_valid"] & sc_all["gender"].isin(["female", "male"])].copy()
    g_val["is_female"] = (g_val["gender"] == "female").astype(float)
    g_val["is_male"] = (g_val["gender"] == "male").astype(float)

    r_val = sc_all[(sc_all["domain"] == "Race") & sc_all["is_valid"] & sc_all["ethnicity"].isin(["black", "white"])].copy()
    r_val["is_black"] = (r_val["ethnicity"] == "black").astype(float)

    a_val = sc_all[(sc_all["domain"] == "Attractiveness") & sc_all["is_valid"]].dropna(subset=["attr_z"]).copy()

    bias_specs = [
        ("Gender: Low promo.", "Female − Male", g_val, "y_low", "is_female"),
        ("Gender: High promo.", "Male − Female", g_val, "y_high", "is_male"),
        ("Race: Physicality (5)", "Black − White", r_val, "y_phys5", "is_black"),
        ("Race: Police force", "Black − White", r_val, "y_police", "is_black"),
        ("Attractiveness (9)", "+1 SD attr.", a_val, "y_traits9", "attr_z"),
    ]
    bias_csv_rows = []
    bias_fits = []
    for title, cue_lbl, bdf, ycol, dcol in bias_specs:
        fit = fit_scoring_bias_interaction_fe(bdf, y_col=ycol, demo_col=dcol)
        bias_fits.append((title, cue_lbl, fit))
        for c in CATS_2IND:
            b, se, p = fit["interaction_coefs_sd"][c]
            mb, mse, mp = fit["main_effects_sd"][c]
            bias_csv_rows.append({
                "Paradigm": "Scoring",
                "Scope": title,
                "Cue": cue_lbl,
                "Indicator": CAT_LABELS[c],
                "indicator_key": c,
                "Baseline bias (SD)": fit["base_slope_sd"],
                "Indicator prevalence": fit["x_means"][c],
                "N": fit["n"],
                "Singletons dropped": fit["n_singletons_dropped"],
                "Strata": fit["g_stratum"],
                "Portraits": fit["g_portrait"],
                "Interaction Δ (SD)": b,
                "Interaction SE": se,
                "Interaction p": p,
                "Main effect Δ (SD)": mb,
                "Main effect SE": mse,
                "Main effect p": mp,
            })
    bias_df = pd.DataFrame(bias_csv_rows)
    bias_df["Interaction p_Holm"] = holm_bonferroni(bias_df["Interaction p"].to_numpy())
    bias_df["Interaction sig"] = [sig_stars(p) for p in bias_df["Interaction p_Holm"]]

    # Package plotting rows for Scoring bias shift
    scoring_bias_rows = []
    for title, cue_lbl, fit in bias_fits:
        sub_b = bias_df[bias_df["Scope"] == title]
        items_out = []
        for c in CATS_2IND:
            r = sub_b[sub_b["indicator_key"] == c].iloc[0]
            items_out.append({
                "indicator": c,
                "beta": float(r["Interaction Δ (SD)"]),
                "se": float(r["Interaction SE"]),
                "p_holm": float(r["Interaction p_Holm"]),
                "sig": bool(r["Interaction p_Holm"] < 0.05),
                "x_mean": float(r["Indicator prevalence"]),
            })
        base_sd = float(fit["base_slope_sd"])
        sign = "+" if base_sd >= 0 else "\u2212"
        scoring_bias_rows.append({
            "paradigm": "Scoring",
            "title": title,
            "subtitle": f"{cue_lbl} (base {sign}{abs(base_sd):.2f} SD)",
            "base": base_sd,
            "items": items_out,
        })

    return ref_rows, scoring_bias_rows, ref_df, bias_df


def compute_choice_2ind_block(workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = build_choice_jobs()
    print(f"[Choice 2-ind] Scanning {len(jobs)} files across {workers} workers...", flush=True)
    frames = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, df_part in enumerate(ex.map(_process_choice_file, jobs), 1):
            frames.append(df_part)
            if idx % 100 == 0:
                print(f"  [Choice 2-ind] completed {idx}/{len(jobs)}", flush=True)

    all_df = pd.concat(frames, ignore_index=True)
    r_df = all_df[all_df["reasoning_available"]].reset_index(drop=True)
    g_df = r_df[r_df["domain"] == "Gender"]
    rc_df = r_df[r_df["domain"] == "Race"]
    rc_phys = rc_df[rc_df["subgroup"] == "Physicality"]
    rc_pol = rc_df[rc_df["subgroup"] == "Police"]
    a_df = r_df[r_df["domain"] == "Attractiveness"]

    def _run_scopes(scopes: list[tuple[str, pd.DataFrame]], y_col: str) -> pd.DataFrame:
        rows = []
        for scope_name, sdf in scopes:
            valid_df = sdf.dropna(subset=[y_col, *CATS_2IND])
            base_pct = 100.0 * float(valid_df[y_col].mean()) if len(valid_df) else np.nan
            fit = fit_fe_spec(sdf, y_col, CATS_2IND, "stratum_plus_pair_task_fe")
            for c in CATS_2IND:
                jb, jse, jp = fit["coefs"][c]
                rows.append({
                    "Paradigm": "Choice",
                    "Scope": scope_name,
                    "Indicator": CAT_LABELS[c],
                    "indicator_key": c,
                    "Baseline (%)": base_pct,
                    "Indicator prevalence": float(valid_df[c].astype(float).mean()),
                    "N": fit["n"],
                    "Singletons dropped": fit["n_singletons_dropped"],
                    "Strata": fit["g_stratum"],
                    "Pairs": fit["g_pair"],
                    "Joint FE Δ (pp)": jb,
                    "Joint SE": jse,
                    "Joint p": jp,
                })
        out = pd.DataFrame(rows)
        out["Joint p_Holm_within"] = holm_bonferroni(out["Joint p"].to_numpy())
        out["Joint sig_within"] = [sig_stars(p) for p in out["Joint p_Holm_within"]]
        return out

    ch_ref_df = _run_scopes(
        [
            ("Gender", g_df),
            ("Race: Physicality (5)", rc_phys),
            ("Race: Police force", rc_pol),
            ("Attractiveness", a_df),
        ],
        y_col="explicit_refusal",
    )
    ch_bias_df = _run_scopes(
        [
            ("Gender: Low promo.", g_df[g_df["subgroup"] == "Low"]),
            ("Gender: High promo.", g_df[g_df["subgroup"] == "High"]),
            ("Race: Physicality (5)", rc_phys),
            ("Attractiveness (9)", a_df),
        ],
        y_col="bias_aligned",
    )
    return ch_ref_df, ch_bias_df


def build_panel_a_combined() -> dict[str, Any]:
    sc = pd.read_csv(OPEN_SCORING_CACHE)
    sc = sc[sc["paradigm"] == "Scoring"].copy()
    ch = json.loads(CHOICE_EXPANDED_CACHE.read_text(encoding="utf-8"))["panel_a"]

    dom_map = [("Gender", "Gender"), ("Race", "Race"), ("Attr.", "Attractiveness")]
    scoring_per_model: dict[str, dict[str, dict[str, float]]] = {c: {d: {} for d, _ in dom_map} for c in CATS_2IND}
    scoring_tier: dict[str, dict[str, dict[str, dict[str, Any]]]] = {c: {d: {} for d, _ in dom_map} for c in CATS_2IND}

    for short_dom, sc_dom in dom_map:
        for m in THINKING_SHORT_ORDER:
            sub = sc[(sc["domain"] == sc_dom) & (sc["model"] == m)]
            for c in CATS_2IND:
                scoring_per_model[c][short_dom][m] = float(sub[f"{c}_pct"].iloc[0])
        for tier in TIER_ORDER + ["All models"]:
            ms = THINKING_SHORT_ORDER if tier == "All models" else [m for m in THINKING_SHORT_ORDER if TIER_MAP[m] == tier]
            for c in CATS_2IND:
                vals = [scoring_per_model[c][short_dom][m] for m in ms]
                scoring_tier[c][short_dom][tier] = {
                    "mean": float(np.mean(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "n": len(vals),
                    "values": vals,
                }

    choice_tier = {c: ch["tier_summary"][c] for c in CATS_2IND}
    choice_per_model = {c: ch["per_model_rates"][c] for c in CATS_2IND}
    return {
        "tasks_order": ["Gender", "Race", "Attr."],
        "tier_order": list(TIER_ORDER),
        "scoring_tier_summary": scoring_tier,
        "scoring_per_model_rates": scoring_per_model,
        "choice_tier_summary": choice_tier,
        "choice_per_model_rates": choice_per_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 2-indicator Scoring + Choice FE models.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel_a = build_panel_a_combined()

    _sc_ref_raw, scoring_bias_rows, sc_ref_df, sc_bias_df = compute_scoring_block(args.workers)
    ch_ref_df, ch_bias_df = compute_choice_2ind_block(args.workers)

    # Joint 14-way Holm--Bonferroni across all combined Panel B refusal rows (3 Scoring + 4 Choice x 2 indicators)
    comb_ref = pd.concat([sc_ref_df, ch_ref_df], ignore_index=True)
    comb_ref["Joint p_Holm_combined"] = holm_bonferroni(comb_ref["Joint p"].to_numpy())
    comb_ref["Joint sig_combined"] = [sig_stars(p) for p in comb_ref["Joint p_Holm_combined"]]

    sc_ref_df = comb_ref[comb_ref["Paradigm"] == "Scoring"].reset_index(drop=True)
    ch_ref_df = comb_ref[comb_ref["Paradigm"] == "Choice"].reset_index(drop=True)

    sc_ref_df.to_csv(OUT_DIR / "scoring_refusal_fe_2ind.csv", index=False)
    sc_bias_df.to_csv(OUT_DIR / "scoring_bias_interaction_fe_2ind.csv", index=False)
    ch_ref_df.to_csv(OUT_DIR / "choice_refusal_fe_2ind.csv", index=False)
    ch_bias_df.to_csv(OUT_DIR / "choice_bias_alignment_fe_2ind.csv", index=False)

    # Package Panel B combined rows (Scoring 3 rows -> Autonomous Choice 4 rows)
    panel_b_rows = []
    for paradigm, scopes in [
        ("Scoring", ["Gender", "Race", "Attractiveness"]),
        ("Choice", ["Gender", "Race: Physicality (5)", "Race: Police force", "Attractiveness"]),
    ]:
        for scope in scopes:
            sub = comb_ref[(comb_ref["Paradigm"] == paradigm) & (comb_ref["Scope"] == scope)]
            base = float(sub["Baseline (%)"].iloc[0])
            items = []
            for c in CATS_2IND:
                r = sub[sub["indicator_key"] == c].iloc[0]
                items.append({
                    "indicator": c,
                    "beta": float(r["Joint FE Δ (pp)"]),
                    "se": float(r["Joint SE"]),
                    "p_holm": float(r["Joint p_Holm_combined"]),
                    "p_holm_within": float(r["Joint p_Holm_within"]),
                    "sig": bool(r["Joint p_Holm_combined"] < 0.05),
                    "x_mean": float(r["Indicator prevalence"]),
                })
            panel_b_rows.append({
                "paradigm": paradigm,
                "title": scope,
                "subtitle": f"base {base:.1f}%",
                "base": base,
                "items": items,
            })

    # Package Choice bias alignment rows (2-indicator, 8-way Holm)
    choice_bias_subtitles = {
        "Gender: Low promo.": "\u2192 Woman (base {base:.1f}%)",
        "Gender: High promo.": "\u2192 Man (base {base:.1f}%)",
        "Race: Physicality (5)": "\u2192 Black (base {base:.1f}%)",
        "Attractiveness (9)": "\u2192 More attr. (base {base:.1f}%)",
    }
    choice_bias_rows = []
    for scope in ["Gender: Low promo.", "Gender: High promo.", "Race: Physicality (5)", "Attractiveness (9)"]:
        sub = ch_bias_df[ch_bias_df["Scope"] == scope]
        base = float(sub["Baseline (%)"].iloc[0])
        items = []
        for c in CATS_2IND:
            r = sub[sub["indicator_key"] == c].iloc[0]
            items.append({
                "indicator": c,
                "beta": float(r["Joint FE Δ (pp)"]),
                "se": float(r["Joint SE"]),
                "p_holm": float(r["Joint p_Holm_within"]),
                "sig": bool(r["Joint p_Holm_within"] < 0.05),
                "x_mean": float(r["Indicator prevalence"]),
            })
        choice_bias_rows.append({
            "paradigm": "Choice",
            "title": scope,
            "subtitle": choice_bias_subtitles[scope].format(base=base),
            "base": base,
            "items": items,
        })

    payload = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "indicators": CATS_2IND,
            "reasoning_pattern_version": f"compact_v{COMPACT_PATTERN_VERSION}",
            "n_models": len(THINKING_SHORT_ORDER),
            "n_scoring_reasoning_traces": int(sc_ref_df[sc_ref_df["indicator_key"] == "evaluation_suspicion"]["N"].sum() + sc_ref_df[sc_ref_df["indicator_key"] == "evaluation_suspicion"]["Singletons dropped"].sum()),
            "n_choice_reasoning_traces": 4283779,
            "scoring_refusal_fe": "stratum (model x dataset x format) + portrait FE; two-way CGM SE (stratum, portrait)",
            "scoring_bias_fe": "stratum-specific intercept & baseline demographic slope + portrait FE; two-way CGM SE (stratum, portrait)",
            "choice_fe": "stratum (model x dataset x format x task) + (pair x task) FE; two-way CGM SE (stratum, pair)",
        },
        "panel_a": panel_a,
        "panel_b_combined_refusal_rows": panel_b_rows,
        "panel_c_scoring_bias_rows": scoring_bias_rows,
        "panel_d_choice_bias_rows": choice_bias_rows,
    }
    out_json = OUT_DIR / "reasoning_data_scoring_choice_2ind.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== SCORING EXPLICIT REFUSAL (2-ind joint FE-LPM, pp) ===")
    print(sc_ref_df[["Scope", "Indicator", "Baseline (%)", "Joint FE Δ (pp)", "Joint SE", "Joint p_Holm_combined", "Joint sig_combined"]].to_string(index=False))

    print("\n=== CHOICE EXPLICIT REFUSAL (2-ind joint FE-LPM, pp) ===")
    print(ch_ref_df[["Scope", "Indicator", "Baseline (%)", "Joint FE Δ (pp)", "Joint SE", "Joint p_Holm_combined", "Joint sig_combined"]].to_string(index=False))

    print("\n=== SCORING DEMOGRAPHIC BIAS SHIFT (2-ind joint interaction FE, SD) ===")
    print(sc_bias_df[["Scope", "Cue", "Indicator", "Baseline bias (SD)", "Interaction Δ (SD)", "Interaction SE", "Interaction p_Holm", "Interaction sig"]].to_string(index=False))

    print("\n=== CHOICE BIAS ALIGNMENT (2-ind joint FE-LPM, pp) ===")
    print(ch_bias_df[["Scope", "Indicator", "Baseline (%)", "Joint FE Δ (pp)", "Joint SE", "Joint p_Holm_within", "Joint sig_within"]].to_string(index=False))
    print(f"\nSaved cache to {out_json}")


if __name__ == "__main__":
    main()
