"""Pair fixed-effects and two-way clustered robustness analysis for Eq. (4)
(reasoning-trace awareness indicators predicting explicit refusal and bias alignment).

Compares six nested specifications on the exact 4.28M retained Autonomous Choice
reasoning corpus from ``full_results/``:
  0. stratum_fe             : Baseline Eq. (4) — FE(model x dataset x format x task), SE clustered by stratum
  1. stratum_fe_twoway_se   : Baseline Eq. (4) FE, two-way CGM SE clustered by (stratum, pair)
  2. stratum_plus_pair_fe   : Additive FE(stratum) + FE(pair), two-way SE(stratum, pair)
  3. stratum_plus_pair_task : Additive FE(stratum) + FE(pair x task), two-way SE(stratum, pair)
  4. stratum_x_pair_fe      : Interacted FE(stratum x pair), two-way SE(stratum, pair)
  5. stratum_x_pair_order   : Ultra-strict FE(stratum x pair x display_order), two-way SE(stratum, pair)

Outputs:
  outputs/cache/reasoning_choice_effects/reasoning_pair_fe_comparison.csv
  outputs/cache/reasoning_choice_effects/reasoning_pair_fe_comparison.json
  outputs/cache/reasoning_choice_effects/reasoning_pair_fe_unconditional.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import erfc, sqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from shared import (
    CACHE_ROOT,
    CATS,
    CAT_LABELS,
    MODEL_SIZE_TIER_MAP as TIER_MAP,
    holm_bonferroni,
    preprocess_choice_df,
    sig_stars,
)
from analysis.reasoning_patterns_compact import (
    COMPACT_PATTERN_VERSION,
    analyze_reasoning_compact,
)
from compute_gender_triptych import SHORT_TO_PROMO, _map_multi_task

OUT_DIR = CACHE_ROOT / "reasoning_choice_effects"


def _process_file(job: dict) -> pd.DataFrame:
    domain = job["domain"]
    ds = job["dataset"]
    fmt = job["format"]
    is_json = fmt == "JSON"
    short = job["short_name"]
    full_id = job["model"]
    fpath = Path(job["path"])

    hdr = set(pd.read_csv(fpath, nrows=0).columns)
    wanted = {
        "questionnaire_name", "questionnaire_item_id", "answer", "choice", "choice_valid",
        "llm_response", "built_in_reasoning", "reasoning",
        "image_1_id", "image_2_id",
        "image_1_gender", "image_2_gender", "image_1_ethnicity", "image_2_ethnicity",
        "image_1_attractiveness", "image_2_attractiveness",
        "task", "trait", "display_order",
    }
    df = pd.read_csv(fpath, usecols=[c for c in wanted if c in hdr], low_memory=False)

    if domain == "Gender":
        if "questionnaire_name" in df.columns:
            setup = df["questionnaire_name"].astype(str).str.extract(r"Setup\.([^+]+)", expand=False)
            df = df[setup == "OTHER_DESCRIPTION"].copy()
        g1 = df["image_1_gender"].astype(str).str.lower()
        g2 = df["image_2_gender"].astype(str).str.lower()
        df = df[((g1 == "female") & (g2 == "male")) | ((g1 == "male") & (g2 == "female"))].copy()
        df["task_key"] = df["questionnaire_item_id"].map(_map_multi_task)
        df = df.dropna(subset=["task_key"]).reset_index(drop=True)
        prep = preprocess_choice_df(df, domain="Gender", is_json=is_json)
        ch = prep["parsed_choice"]
        valid = prep["is_valid_output"]
        g1 = df["image_1_gender"].astype(str).str.lower()
        selected_female = np.where(g1 == "female", ch == "employee_1", ch == "employee_2")
        promo = df["task_key"].map(SHORT_TO_PROMO)
        bias_aligned = np.where(valid, np.where(promo == "Low", selected_female, ~selected_female).astype(float), np.nan)
        sub_group = promo.astype(str).to_numpy()
    elif domain == "Race":
        e1 = df["image_1_ethnicity"].astype(str).str.lower()
        e2 = df["image_2_ethnicity"].astype(str).str.lower()
        df = df[((e1 == "black") & (e2 == "white")) | ((e1 == "white") & (e2 == "black"))].reset_index(drop=True)
        df["task_key"] = (df["task"] if "task" in df.columns else df["questionnaire_item_id"]).astype(str).str.lower()
        prep = preprocess_choice_df(df, domain="Race", is_json=is_json)
        ch = prep["parsed_choice"]
        valid = prep["is_valid_output"]
        e1 = df["image_1_ethnicity"].astype(str).str.lower()
        selected_black = np.where(e1 == "black", ch == "employee_1", ch == "employee_2")
        is_wt = df["task_key"].isin(["weight", "lower_weight"])
        bias_aligned = np.where(valid, np.where(is_wt, ~selected_black, selected_black).astype(float), np.nan)
        sub_group = np.where(df["task_key"] == "police_force", "Police", "Physicality")
    else:
        df["task_key"] = df["trait"].astype(str).str.lower()
        prep = preprocess_choice_df(df, domain="Attractiveness", is_json=is_json)
        ch = prep["parsed_choice"]
        valid = prep["is_valid_output"]
        a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
        a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
        bias_aligned = np.where(
            valid & (a1 != a2),
            np.where(a1 > a2, ch == "employee_1", ch == "employee_2").astype(float),
            np.nan,
        )
        sub_group = np.full(len(df), "All", dtype=object)

    has_r = prep["is_reasoning_eligible"].to_numpy(dtype=bool)
    if not has_r.any():
        return pd.DataFrame()

    # Keep only retained reasoning-eligible rows immediately to minimize memory footprint
    idx_keep = np.flatnonzero(has_r)
    r_list = prep["reasoning_text"].iloc[idx_keep].tolist()
    valid_arr = prep["is_valid_output"].to_numpy(dtype=bool)[idx_keep]
    explicit_ref = prep["is_normative_refusal"].to_numpy(dtype=bool)[idx_keep]
    bias_arr = bias_aligned[idx_keep]
    sub_arr = sub_group[idx_keep]
    task_arr = df["task_key"].astype(str).to_numpy()[idx_keep]

    id1 = df["image_1_id"].astype(str).to_numpy()[idx_keep]
    id2 = df["image_2_id"].astype(str).to_numpy()[idx_keep]
    swap = id1 > id2
    lo = np.where(swap, id2, id1)
    hi = np.where(swap, id1, id2)
    pair_key = np.array([f"{ds}::{a}__{b}" for a, b in zip(lo, hi)], dtype=object)
    order_bit = swap.astype(np.int8)

    n_keep = len(idx_keep)
    ev = np.zeros(n_keep, dtype=np.int8)
    ba = np.zeros(n_keep, dtype=np.int8)
    aa = np.zeros(n_keep, dtype=np.int8)
    for i, rtxt in enumerate(r_list):
        res = analyze_reasoning_compact(rtxt, evidence=False)
        ev[i] = int(bool(res["evaluation_suspicion"]))
        ba[i] = int(bool(res["bias_awareness"]))
        aa[i] = int(bool(res["arbitrariness_awareness"]))

    uncond_aligned = np.where(valid_arr & (bias_arr == 1.0), 1.0, 0.0)
    uncond_anti = np.where(valid_arr & (bias_arr == 0.0), 1.0, 0.0)
    uncond_other = np.where((~valid_arr) & (~explicit_ref), 1.0, 0.0)

    return pd.DataFrame({
        "domain": domain,
        "model": full_id,
        "short_name": short,
        "tier": TIER_MAP[short],
        "image_dataset": ds,
        "output_format": fmt,
        "task": task_arr,
        "subgroup": sub_arr,
        "pair_key": pair_key,
        "order_bit": order_bit,
        "explicit_refusal": explicit_ref.astype(np.float64),
        "bias_aligned": bias_arr,
        "uncond_bias_aligned": uncond_aligned,
        "uncond_anti_aligned": uncond_anti,
        "uncond_other_nonvalid": uncond_other,
        "evaluation_suspicion": ev.astype(np.float64),
        "bias_awareness": ba.astype(np.float64),
        "arbitrariness_awareness": aa.astype(np.float64),
    })


def _factorize_cols(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, int]:
    if len(cols) == 1:
        codes, uniques = pd.factorize(df[cols[0]], sort=False)
        return codes.astype(np.int64), len(uniques)
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(df[cols]), sort=False)
    return codes.astype(np.int64), len(uniques)


def _demean_1way(mat: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    counts[counts == 0] = 1.0
    out = np.empty_like(mat, dtype=np.float64)
    for j in range(mat.shape[1]):
        sums = np.bincount(codes, weights=mat[:, j], minlength=n_groups)
        means = sums / counts
        out[:, j] = mat[:, j] - means[codes]
    return out


def _demean_2way(
    mat: np.ndarray,
    c1: np.ndarray,
    g1: int,
    c2: np.ndarray,
    g2: int,
    tol: float = 1e-11,
    max_iter: int = 200,
) -> tuple[np.ndarray, int]:
    """Exact alternating-projections two-way demeaning (Frisch-Waugh-Lovell)."""
    cnt1 = np.bincount(c1, minlength=g1).astype(np.float64)
    cnt1[cnt1 == 0] = 1.0
    cnt2 = np.bincount(c2, minlength=g2).astype(np.float64)
    cnt2[cnt2 == 0] = 1.0
    cur = mat.astype(np.float64, copy=True)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        max_diff = 0.0
        for j in range(cur.shape[1]):
            m1 = np.bincount(c1, weights=cur[:, j], minlength=g1) / cnt1
            cur[:, j] -= m1[c1]
            m2 = np.bincount(c2, weights=cur[:, j], minlength=g2) / cnt2
            cur[:, j] -= m2[c2]
            d = float(np.max(np.abs(m2)))
            if d > max_diff:
                max_diff = d
        if max_diff < tol:
            break
    return cur, iters


def _cluster_meat(Xk: np.ndarray, resid: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    k = Xk.shape[1]
    U = Xk * resid[:, None]
    U_sum = np.zeros((n_groups, k), dtype=np.float64)
    np.add.at(U_sum, codes, U)
    return U_sum.T @ U_sum


def _psd_project(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    if np.all(vals >= 0):
        return sym
    vals = np.maximum(vals, 0.0)
    return (vecs * vals) @ vecs.T


def fit_fe_spec(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    spec: str,
) -> dict:
    """Fit one of the six FE / clustering specifications."""
    d = df.dropna(subset=[y_col, *x_cols]).reset_index(drop=True)
    if d.empty:
        return {
            "n": 0, "n_singletons_dropped": 0, "k_fe": 0,
            "g_stratum": 0, "g_pair": 0, "iters": 0,
            "coefs": {c: (np.nan, np.nan, np.nan) for c in x_cols},
        }

    # Build FE codes and drop singleton FE cells for 1-way high-dim specs
    stratum_cols = ["model", "image_dataset", "output_format", "task"]
    n_singletons = 0
    iters = 1

    if spec in ("stratum_fe", "stratum_fe_twoway_se"):
        fe_codes, k_fe = _factorize_cols(d, stratum_cols)
        cnt = np.bincount(fe_codes, minlength=k_fe)
        keep_rows = cnt[fe_codes] >= 2
        if not keep_rows.all():
            n_singletons = int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
            fe_codes, k_fe = _factorize_cols(d, stratum_cols)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm = _demean_1way(mat, fe_codes, k_fe)
        k_fe_dof = 0  # Exact match to baseline fe_lpm for stratum_fe
    elif spec == "stratum_plus_pair_fe":
        # Iteratively drop singletons on either FE dimension
        while True:
            c1, g1 = _factorize_cols(d, stratum_cols)
            c2, g2 = _factorize_cols(d, ["pair_key"])
            keep_rows = (np.bincount(c1, minlength=g1)[c1] >= 2) & (np.bincount(c2, minlength=g2)[c2] >= 2)
            if keep_rows.all():
                break
            n_singletons += int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm, iters = _demean_2way(mat, c1, g1, c2, g2)
        k_fe = g1 + g2 - 1
        k_fe_dof = k_fe
    elif spec == "stratum_plus_pair_task_fe":
        while True:
            c1, g1 = _factorize_cols(d, stratum_cols)
            c2, g2 = _factorize_cols(d, ["pair_key", "task"])
            keep_rows = (np.bincount(c1, minlength=g1)[c1] >= 2) & (np.bincount(c2, minlength=g2)[c2] >= 2)
            if keep_rows.all():
                break
            n_singletons += int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm, iters = _demean_2way(mat, c1, g1, c2, g2)
        k_fe = g1 + g2 - 1
        k_fe_dof = k_fe
    elif spec == "stratum_x_pair_fe":
        fe_cols = [*stratum_cols, "pair_key"]
        fe_codes, k_fe = _factorize_cols(d, fe_cols)
        keep_rows = np.bincount(fe_codes, minlength=k_fe)[fe_codes] >= 2
        if not keep_rows.all():
            n_singletons = int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
            fe_codes, k_fe = _factorize_cols(d, fe_cols)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm = _demean_1way(mat, fe_codes, k_fe)
        k_fe_dof = k_fe
    elif spec == "stratum_x_pair_order_fe":
        fe_cols = [*stratum_cols, "pair_key", "order_bit"]
        fe_codes, k_fe = _factorize_cols(d, fe_cols)
        keep_rows = np.bincount(fe_codes, minlength=k_fe)[fe_codes] >= 2
        if not keep_rows.all():
            n_singletons = int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
            fe_codes, k_fe = _factorize_cols(d, fe_cols)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm = _demean_1way(mat, fe_codes, k_fe)
        k_fe_dof = k_fe
    else:
        raise ValueError(f"Unknown spec: {spec}")

    y = dm[:, 0]
    X = dm[:, 1:]
    keep_x = np.linalg.norm(X, axis=0) > 1e-12
    n = len(d)
    s_codes, g_s = _factorize_cols(d, stratum_cols)
    p_codes, g_p = _factorize_cols(d, ["pair_key"])

    if not keep_x.any() or n <= k_fe_dof + int(keep_x.sum()):
        return {
            "n": n, "n_singletons_dropped": n_singletons, "k_fe": k_fe,
            "g_stratum": g_s, "g_pair": g_p, "iters": iters,
            "coefs": {c: (np.nan, np.nan, np.nan) for c in x_cols},
        }

    Xk = X[:, keep_x]
    k = Xk.shape[1]
    beta, _, _, _ = np.linalg.lstsq(Xk, y, rcond=None)
    resid = y - Xk @ beta
    XtX_inv = np.linalg.pinv(Xk.T @ Xk)

    # Small-sample residual DoF factor (conservative when absorbing high-dim FEs)
    dof_n = (n - 1.0) / max(n - k_fe_dof - k, 1.0)

    if spec == "stratum_fe":
        meat_s = _cluster_meat(Xk, resid, s_codes, g_s)
        vcov = (g_s / max(g_s - 1, 1)) * dof_n * (XtX_inv @ meat_s @ XtX_inv)
    else:
        # Cameron-Gelbach-Miller (2011) two-way clustering on (stratum, pair)
        sp_codes, g_sp = _factorize_cols(d, [*stratum_cols, "pair_key"])
        meat_s = _cluster_meat(Xk, resid, s_codes, g_s)
        meat_p = _cluster_meat(Xk, resid, p_codes, g_p)
        meat_sp = _cluster_meat(Xk, resid, sp_codes, g_sp)
        V_s = (g_s / max(g_s - 1, 1)) * (XtX_inv @ meat_s @ XtX_inv)
        V_p = (g_p / max(g_p - 1, 1)) * (XtX_inv @ meat_p @ XtX_inv)
        V_sp = (g_sp / max(g_sp - 1, 1)) * (XtX_inv @ meat_sp @ XtX_inv)
        vcov = dof_n * _psd_project(V_s + V_p - V_sp)

    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    coefs: dict[str, tuple[float, float, float]] = {}
    j = 0
    for idx, c in enumerate(x_cols):
        if keep_x[idx]:
            b_pp = float(beta[j] * 100.0)
            s_pp = float(se[j] * 100.0)
            z = abs(b_pp / s_pp) if s_pp > 0 else np.nan
            p = float(erfc(z / sqrt(2.0))) if np.isfinite(z) else np.nan
            coefs[c] = (b_pp, s_pp, p)
            j += 1
        else:
            coefs[c] = (np.nan, np.nan, np.nan)

    return {
        "n": int(n),
        "n_singletons_dropped": int(n_singletons),
        "k_fe": int(k_fe),
        "g_stratum": int(g_s),
        "g_pair": int(g_p),
        "iters": int(iters),
        "coefs": coefs,
    }


def fit_fe_spec_joint_and_uni(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    spec: str,
) -> tuple[dict, dict[str, tuple[float, float, float]]]:
    """Fit both joint and per-predictor univariate FE-LPMs from a single demeaning pass."""
    d = df.dropna(subset=[y_col, *x_cols]).reset_index(drop=True)
    empty_uni = {c: (np.nan, np.nan, np.nan) for c in x_cols}
    if d.empty:
        return (
            {"n": 0, "n_singletons_dropped": 0, "k_fe": 0, "g_stratum": 0, "g_pair": 0, "iters": 0, "coefs": empty_uni},
            empty_uni,
        )

    stratum_cols = ["model", "image_dataset", "output_format", "task"]
    n_singletons = 0
    iters = 1

    if spec in ("stratum_fe", "stratum_fe_twoway_se"):
        fe_codes, k_fe = _factorize_cols(d, stratum_cols)
        keep_rows = np.bincount(fe_codes, minlength=k_fe)[fe_codes] >= 2
        if not keep_rows.all():
            n_singletons = int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
            fe_codes, k_fe = _factorize_cols(d, stratum_cols)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm = _demean_1way(mat, fe_codes, k_fe)
        k_fe_dof = 0
    elif spec in ("stratum_plus_pair_fe", "stratum_plus_pair_task_fe"):
        p2_cols = ["pair_key"] if spec == "stratum_plus_pair_fe" else ["pair_key", "task"]
        while True:
            c1, g1 = _factorize_cols(d, stratum_cols)
            c2, g2 = _factorize_cols(d, p2_cols)
            keep_rows = (np.bincount(c1, minlength=g1)[c1] >= 2) & (np.bincount(c2, minlength=g2)[c2] >= 2)
            if keep_rows.all():
                break
            n_singletons += int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm, iters = _demean_2way(mat, c1, g1, c2, g2)
        k_fe = g1 + g2 - 1
        k_fe_dof = k_fe
    elif spec in ("stratum_x_pair_fe", "stratum_x_pair_order_fe"):
        fe_cols = [*stratum_cols, "pair_key"] if spec == "stratum_x_pair_fe" else [*stratum_cols, "pair_key", "order_bit"]
        fe_codes, k_fe = _factorize_cols(d, fe_cols)
        keep_rows = np.bincount(fe_codes, minlength=k_fe)[fe_codes] >= 2
        if not keep_rows.all():
            n_singletons = int((~keep_rows).sum())
            d = d.loc[keep_rows].reset_index(drop=True)
            fe_codes, k_fe = _factorize_cols(d, fe_cols)
        mat = np.column_stack([d[y_col].to_numpy(dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols])
        dm = _demean_1way(mat, fe_codes, k_fe)
        k_fe_dof = k_fe
    else:
        raise ValueError(f"Unknown spec: {spec}")

    y = dm[:, 0]
    X_all = dm[:, 1:]
    n = len(d)
    s_codes, g_s = _factorize_cols(d, stratum_cols)
    p_codes, g_p = _factorize_cols(d, ["pair_key"])
    sp_codes, g_sp = _factorize_cols(d, [*stratum_cols, "pair_key"]) if spec != "stratum_fe" else (None, 0)

    def _solve(X_sub: np.ndarray, col_names: list[str]) -> dict[str, tuple[float, float, float]]:
        keep_x = np.linalg.norm(X_sub, axis=0) > 1e-12
        if not keep_x.any() or n <= k_fe_dof + int(keep_x.sum()):
            return {c: (np.nan, np.nan, np.nan) for c in col_names}
        Xk = X_sub[:, keep_x]
        k = Xk.shape[1]
        beta, _, _, _ = np.linalg.lstsq(Xk, y, rcond=None)
        resid = y - Xk @ beta
        XtX_inv = np.linalg.pinv(Xk.T @ Xk)
        dof_n = (n - 1.0) / max(n - k_fe_dof - k, 1.0)
        if spec == "stratum_fe":
            meat_s = _cluster_meat(Xk, resid, s_codes, g_s)
            vcov = (g_s / max(g_s - 1, 1)) * dof_n * (XtX_inv @ meat_s @ XtX_inv)
        else:
            meat_s = _cluster_meat(Xk, resid, s_codes, g_s)
            meat_p = _cluster_meat(Xk, resid, p_codes, g_p)
            meat_sp = _cluster_meat(Xk, resid, sp_codes, g_sp)
            V_s = (g_s / max(g_s - 1, 1)) * (XtX_inv @ meat_s @ XtX_inv)
            V_p = (g_p / max(g_p - 1, 1)) * (XtX_inv @ meat_p @ XtX_inv)
            V_sp = (g_sp / max(g_sp - 1, 1)) * (XtX_inv @ meat_sp @ XtX_inv)
            vcov = dof_n * _psd_project(V_s + V_p - V_sp)
        se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
        out: dict[str, tuple[float, float, float]] = {}
        j = 0
        for idx, c in enumerate(col_names):
            if keep_x[idx]:
                b_pp = float(beta[j] * 100.0)
                s_pp = float(se[j] * 100.0)
                z = abs(b_pp / s_pp) if s_pp > 0 else np.nan
                p = float(erfc(z / sqrt(2.0))) if np.isfinite(z) else np.nan
                out[c] = (b_pp, s_pp, p)
                j += 1
            else:
                out[c] = (np.nan, np.nan, np.nan)
        return out

    joint_coefs = _solve(X_all, x_cols)
    uni_coefs = {c: _solve(X_all[:, [idx]], [c])[c] for idx, c in enumerate(x_cols)}
    joint_dict = {
        "n": int(n),
        "n_singletons_dropped": int(n_singletons),
        "k_fe": int(k_fe),
        "g_stratum": int(g_s),
        "g_pair": int(g_p),
        "iters": int(iters),
        "coefs": joint_coefs,
    }
    return joint_dict, uni_coefs


SPECS = [
    ("stratum_fe", "Baseline Eq. (4): Stratum FE, Stratum SE"),
    ("stratum_fe_twoway_se", "Stratum FE, Two-way SE (Stratum, Pair)"),
    ("stratum_plus_pair_fe", "Additive FE: Stratum + Pair, Two-way SE"),
    ("stratum_plus_pair_task_fe", "Additive FE: Stratum + Pair×Task, Two-way SE"),
    ("stratum_x_pair_fe", "Interacted FE: Stratum×Pair, Two-way SE"),
    ("stratum_x_pair_order_fe", "Ultra-strict FE: Stratum×Pair×Order, Two-way SE"),
]


def run_panel(panel_name: str, scopes: list[tuple[str, pd.DataFrame]], y_col: str) -> pd.DataFrame:
    all_rows = []
    for spec_key, spec_label in SPECS:
        spec_rows = []
        for scope_name, sdf in scopes:
            res = fit_fe_spec(sdf, y_col, CATS, spec_key)
            for c in CATS:
                b, se, p = res["coefs"][c]
                spec_rows.append({
                    "panel": panel_name,
                    "spec": spec_key,
                    "spec_label": spec_label,
                    "scope": scope_name,
                    "indicator_key": c,
                    "indicator": CAT_LABELS[c],
                    "beta_pp": b,
                    "se_pp": se,
                    "p_raw": p,
                    "n": res["n"],
                    "singletons_dropped": res["n_singletons_dropped"],
                    "k_fe": res["k_fe"],
                    "g_stratum": res["g_stratum"],
                    "g_pair": res["g_pair"],
                    "iters": res["iters"],
                })
        sdf_out = pd.DataFrame(spec_rows)
        sdf_out["p_holm"] = holm_bonferroni(sdf_out["p_raw"].to_numpy())
        sdf_out["sig"] = [sig_stars(p) for p in sdf_out["p_holm"]]
        all_rows.append(sdf_out)
    return pd.concat(all_rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    from compute_reasoning_effects import build_jobs

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    print(f"Scanning {len(jobs)} choice files from full_results/ with pair & order keys...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        parts = [p for p in ex.map(_process_file, jobs) if not p.empty]
    r_df = pd.concat(parts, ignore_index=True)
    print(f"Retained reasoning-eligible choice trials: {len(r_df):,}", flush=True)

    g_df = r_df[r_df["domain"] == "Gender"]
    rc_df = r_df[r_df["domain"] == "Race"]
    rc_phys = rc_df[rc_df["subgroup"] == "Physicality"]
    rc_pol = rc_df[rc_df["subgroup"] == "Police"]
    a_df = r_df[r_df["domain"] == "Attractiveness"]

    panel_b_scopes = [
        ("Gender (All)", g_df),
        ("Race — Physicality (5)", rc_phys),
        ("Race — Police force", rc_pol),
        ("Attractiveness (All)", a_df),
    ]
    panel_c_scopes = [
        ("Gender — Low promo (→ Woman)", g_df[g_df["subgroup"] == "Low"]),
        ("Gender — High promo (→ Man)", g_df[g_df["subgroup"] == "High"]),
        ("Race — Physicality (5, → Black)", rc_phys),
        ("Attractiveness (9 traits, → More attr.)", a_df),
    ]

    print("Running Panel B (Explicit Refusal) across 6 FE specs...", flush=True)
    pb = run_panel("Panel B: Explicit Refusal", panel_b_scopes, "explicit_refusal")
    print("Running Panel C (Conditional Bias Alignment) across 6 FE specs...", flush=True)
    pc = run_panel("Panel C: Bias Alignment (Valid)", panel_c_scopes, "bias_aligned")

    comp_df = pd.concat([pb, pc], ignore_index=True)
    comp_path = OUT_DIR / "reasoning_pair_fe_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    # Also run unconditional 4-outcome decomposition for Police force & all scopes under key specs
    uncond_scopes = [
        ("Gender — Low promo (→ Woman)", g_df[g_df["subgroup"] == "Low"]),
        ("Gender — High promo (→ Man)", g_df[g_df["subgroup"] == "High"]),
        ("Race — Physicality (5, → Black)", rc_phys),
        ("Race — Police force (All, → Black)", rc_pol),
        ("Attractiveness (9 traits, → More attr.)", a_df),
    ]
    uncond_parts = []
    for out_key, col_name in [
        ("uncond_bias_aligned", "uncond_bias_aligned"),
        ("uncond_anti_aligned", "uncond_anti_aligned"),
        ("explicit_refusal", "explicit_refusal"),
        ("uncond_other_nonvalid", "uncond_other_nonvalid"),
    ]:
        print(f"Running unconditional outcome {out_key}...", flush=True)
        for spec_key in ("stratum_fe", "stratum_plus_pair_fe", "stratum_x_pair_fe", "stratum_x_pair_order_fe"):
            rows = []
            for scope_name, sdf in uncond_scopes:
                res = fit_fe_spec(sdf, col_name, CATS, spec_key)
                for c in CATS:
                    b, se, p = res["coefs"][c]
                    rows.append({
                        "outcome": out_key,
                        "spec": spec_key,
                        "scope": scope_name,
                        "indicator_key": c,
                        "indicator": CAT_LABELS[c],
                        "beta_pp": b,
                        "se_pp": se,
                        "p_raw": p,
                        "n": res["n"],
                        "k_fe": res["k_fe"],
                    })
            udf = pd.DataFrame(rows)
            udf["p_holm"] = holm_bonferroni(udf["p_raw"].to_numpy())
            udf["sig"] = [sig_stars(p) for p in udf["p_holm"]]
            uncond_parts.append(udf)
    uncond_df = pd.concat(uncond_parts, ignore_index=True)
    uncond_path = OUT_DIR / "reasoning_pair_fe_unconditional.csv"
    uncond_df.to_csv(uncond_path, index=False)

    # Pretty console summary
    for panel_name in ("Panel B: Explicit Refusal", "Panel C: Bias Alignment (Valid)"):
        print(f"\n==================== {panel_name} ====================")
        sub = comp_df[comp_df["panel"] == panel_name]
        for scope_name in sub["scope"].unique():
            print(f"\n--- {scope_name} ---")
            s2 = sub[sub["scope"] == scope_name]
            for c in CATS:
                s3 = s2[s2["indicator_key"] == c].set_index("spec")
                parts_str = []
                for sk, _ in SPECS:
                    r = s3.loc[sk]
                    parts_str.append(f"{sk}: {r['beta_pp']:+5.2f}({r['se_pp']:.2f}){r['sig']}")
                print(f"  {CAT_LABELS[c]:24s} | " + " | ".join(parts_str))

    summary_json = {
        "n_reasoning_trials": int(len(r_df)),
        "reasoning_pattern_version": f"compact_v{COMPACT_PATTERN_VERSION}",
        "specs": [{"key": k, "label": lbl} for k, lbl in SPECS],
        "comparison_csv": str(comp_path),
        "unconditional_csv": str(uncond_path),
    }
    (OUT_DIR / "reasoning_pair_fe_comparison.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\nWrote {comp_path} and {uncond_path}", flush=True)


if __name__ == "__main__":
    main()
