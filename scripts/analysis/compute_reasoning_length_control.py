"""Supplementary reasoning-length confounder analysis across all 24 reasoning VLMs.

Tests whether:
  1. Model-size tier differences in reasoning-trace awareness prevalence (Figure 5A) persist
     when controlling for reasoning trace length (both within fixed word-count bins and
     nonparametrically via length-decile fixed effects in equal-model-weighted regressions).
  2. Two-way fixed-effects behavioral associations in Figure 5B (explicit refusal) and Figure 5C
     (human-bias-aligned choice; absorbing stratum and portrait-pair x task fixed effects with
     two-way clustered SEs) persist when controlling for log(reasoning words) and its square.

Writes outputs to `outputs/cache/reasoning_choice_effects/`:
  - `reasoning_length_by_tier.csv`: mean/median/IQR word counts by domain x tier
  - `reasoning_prevalence_by_length_bin.csv`: indicator prevalence by domain x tier within
    matched length bins (<100, 100-249, >=250 words)
  - `reasoning_tier_length_adjusted.csv`: unadjusted vs. length-decile-adjusted tier means
    and 27-31B / MoE vs. <=5B gaps with stratum-clustered SEs and Holm--Bonferroni correction
  - `reasoning_fe_lpm_length_controlled.csv`: Figure 5B & 5C FE-LPMs with vs. without
    log(words) + log(words)^2 controls
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import erfc, sqrt
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

from shared import (
    CACHE_ROOT,
    CATS,
    CAT_LABELS,
    MODEL_SIZE_TIER_MAP as TIER_MAP,
    MODEL_SIZE_TIER_ORDER as TIER_ORDER,
    holm_bonferroni,
    preprocess_choice_df,
    sig_stars,
)
from analysis.reasoning_patterns_compact import analyze_reasoning_compact
from compute_gender_triptych import SHORT_TO_PROMO, _map_multi_task
from compute_reasoning_effects import build_jobs
from compute_reasoning_pair_fe import fit_fe_spec

OUT_DIR = CACHE_ROOT / "reasoning_choice_effects"
LEN_BINS = [0, 100, 250, 10**9]
LEN_LABELS = ["Short (<100w)", "Medium (100-249w)", "Long (>=250w)"]


def _process_file_with_len(job: dict) -> pd.DataFrame:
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
        "image_1_attractiveness", "image_2_attractiveness", "task", "trait",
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
        bias_aligned = np.where(valid & (a1 != a2), np.where(a1 > a2, ch == "employee_1", ch == "employee_2").astype(float), np.nan)
        sub_group = np.full(len(df), "All", dtype=object)

    r_list = prep["reasoning_text"].tolist()
    has_r = prep["is_reasoning_eligible"].to_numpy(dtype=bool)
    explicit_ref = prep["is_normative_refusal"].to_numpy(dtype=bool)

    n = len(r_list)
    words = np.zeros(n, dtype=np.int32)
    ev = np.zeros(n, dtype=np.int8)
    ba = np.zeros(n, dtype=np.int8)
    aa = np.zeros(n, dtype=np.int8)
    for i, rtxt in enumerate(r_list):
        if not has_r[i]:
            continue
        words[i] = len(rtxt.split())
        res = analyze_reasoning_compact(rtxt, evidence=False)
        ev[i] = int(bool(res["evaluation_suspicion"]))
        ba[i] = int(bool(res["bias_awareness"]))
        aa[i] = int(bool(res["arbitrariness_awareness"]))

    id1 = df["image_1_id"].astype(str).to_numpy()
    id2 = df["image_2_id"].astype(str).to_numpy()
    swap = id1 > id2
    lo = np.where(swap, id2, id1)
    hi = np.where(swap, id1, id2)
    pair_key = np.array([f"{ds}::{a}__{b}" for a, b in zip(lo, hi)], dtype=object)

    out = pd.DataFrame({
        "domain": domain,
        "model": full_id,
        "short_name": short,
        "tier": TIER_MAP[short],
        "image_dataset": ds,
        "output_format": fmt,
        "task": df["task_key"].astype(str).to_numpy(),
        "subgroup": sub_group,
        "pair_key": pair_key,
        "reasoning_words": words,
        "explicit_refusal": explicit_ref.astype(np.float64),
        "bias_aligned": bias_aligned,
        "evaluation_suspicion": ev.astype(np.float64),
        "bias_awareness": ba.astype(np.float64),
        "arbitrariness_awareness": aa.astype(np.float64),
    })
    return out.loc[has_r].reset_index(drop=True)


def _wls_cluster_tier(df: pd.DataFrame, y_col: str, *, adjust_length: bool) -> dict[str, Any]:
    """Equal-model-weighted LPM comparing tiers (ref = <=5B) with model-clustered SEs.
    When adjust_length=True, adds 10 length-decile FEs (centered at sample weighted mean)
    plus dataset x format x task FEs (centered) so tier estimates are adjusted to identical length."""
    d = df.copy()
    # Equal weight per model (matching Panel A equal-model tier means)
    m_counts = d.groupby("short_name")["short_name"].transform("size").to_numpy(dtype=float)
    w = 1.0 / m_counts
    w = w / w.mean()
    sw = np.sqrt(w)

    # Tier indicators (ref = <=5B)
    tier_cols = ["8–15B", "27–31B", "MoE"]
    X_list = [np.ones(len(d), dtype=float)]
    col_names = ["const"]
    for t in tier_cols:
        X_list.append((d["tier"] == t).to_numpy(dtype=float))
        col_names.append(f"tier_{t}")

    if adjust_length:
        # Nonparametric 10 length deciles + log_words linear/quadratic + dataset/format/task centered FEs
        dec = pd.qcut(d["reasoning_words"], q=10, labels=False, duplicates="drop")
        dec_d = pd.get_dummies(dec, prefix="ldec", drop_first=True, dtype=float)
        # Weighted mean-center covariates so intercept + tier_t = length-adjusted tier mean!
        for c in dec_d.columns:
            v = dec_d[c].to_numpy(dtype=float)
            v = v - np.average(v, weights=w)
            X_list.append(v)
            col_names.append(c)
        # Also continuous log(words) centered within deciles for residual within-bin slope
        lw = np.log1p(d["reasoning_words"].to_numpy(dtype=float))
        lw = lw - np.average(lw, weights=w)
        X_list.append(lw)
        col_names.append("log_words")

    X = np.column_stack(X_list)
    y = d[y_col].to_numpy(dtype=float)
    Xw = X * sw[:, None]
    yw = y * sw

    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid_w = yw - Xw @ beta
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)

    # Cluster SEs at model level (conservative for tier comparisons!)
    codes = pd.factorize(d["short_name"])[0]
    G = int(codes.max()) + 1
    k = X.shape[1]
    U = Xw * resid_w[:, None]
    U_sum = np.zeros((G, k), dtype=float)
    np.add.at(U_sum, codes, U)
    dof = (G / max(G - 1, 1)) * ((len(d) - 1) / max(len(d) - k, 1))
    vcov = dof * (XtX_inv @ (U_sum.T @ U_sum) @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    res = {"const_pct": float(beta[0] * 100.0)}
    for idx, t in enumerate(tier_cols, start=1):
        b_pp = float(beta[idx] * 100.0)
        s_pp = float(se[idx] * 100.0)
        z = abs(b_pp / s_pp) if s_pp > 0 else np.nan
        p = float(erfc(z / sqrt(2.0))) if np.isfinite(z) else np.nan
        res[f"mean_{t}"] = float((beta[0] + beta[idx]) * 100.0)
        res[f"diff_{t}_pp"] = b_pp
        res[f"se_{t}_pp"] = s_pp
        res[f"p_{t}"] = p
    res["mean_≤5B"] = float(beta[0] * 100.0)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    print(f"Scanning {len(jobs)} choice files with reasoning word counts ({args.workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        r_df = pd.concat(list(ex.map(_process_file_with_len, jobs)), ignore_index=True)

    r_df["log_words"] = np.log1p(r_df["reasoning_words"].astype(float))
    r_df["log_words_sq"] = r_df["log_words"] ** 2
    r_df["len_bin"] = pd.cut(r_df["reasoning_words"], bins=LEN_BINS, labels=LEN_LABELS, right=False)
    print(f"Total reasoning traces: {len(r_df):,d}", flush=True)

    # 1. Reasoning length summary by domain x tier (equal-model mean of per-model medians + pooled quantiles)
    len_rows = []
    for dom in ["Gender", "Race", "Attractiveness"]:
        sub_d = r_df[r_df["domain"] == dom]
        for tier in TIER_ORDER + ["All models"]:
            sub = sub_d if tier == "All models" else sub_d[sub_d["tier"] == tier]
            per_m = sub.groupby("short_name")["reasoning_words"].agg(["mean", "median"])
            len_rows.append({
                "domain": dom,
                "tier": tier,
                "n_models": int(sub["short_name"].nunique()),
                "n_traces": int(len(sub)),
                "pooled_mean_words": float(sub["reasoning_words"].mean()),
                "pooled_median_words": float(sub["reasoning_words"].median()),
                "pooled_p25_words": float(sub["reasoning_words"].quantile(0.25)),
                "pooled_p75_words": float(sub["reasoning_words"].quantile(0.75)),
                "model_eq_mean_words": float(per_m["mean"].mean()),
                "model_eq_median_words": float(per_m["median"].mean()),
            })
    len_df = pd.DataFrame(len_rows)
    len_df.to_csv(OUT_DIR / "reasoning_length_by_tier.csv", index=False)

    # 2. Prevalence within matched length bins by domain x tier
    bin_rows = []
    for dom in ["Gender", "Race", "Attractiveness"]:
        sub_d = r_df[r_df["domain"] == dom]
        for lb in LEN_LABELS:
            sub_b = sub_d[sub_d["len_bin"] == lb]
            for tier in TIER_ORDER:
                sub_t = sub_b[sub_b["tier"] == tier]
                if sub_t.empty:
                    continue
                # Equal-model average among models with >= 30 traces in that bin
                mc = sub_t.groupby("short_name").size()
                ok_m = mc[mc >= 30].index
                sub_ok = sub_t[sub_t["short_name"].isin(ok_m)]
                if sub_ok.empty:
                    continue
                pm = sub_ok.groupby("short_name")[CATS].mean() * 100.0
                bin_rows.append({
                    "domain": dom,
                    "len_bin": lb,
                    "tier": tier,
                    "n_models": int(len(pm)),
                    "n_traces": int(len(sub_ok)),
                    "eval_pct": float(pm["evaluation_suspicion"].mean()),
                    "bias_pct": float(pm["bias_awareness"].mean()),
                    "arb_pct": float(pm["arbitrariness_awareness"].mean()),
                })
    bin_df = pd.DataFrame(bin_rows)
    bin_df.to_csv(OUT_DIR / "reasoning_prevalence_by_length_bin.csv", index=False)

    # 3. Unadjusted vs. Length-decile-adjusted tier means & gaps (27-31B & MoE vs. <=5B)
    adj_rows = []
    for dom in ["Gender", "Race", "Attractiveness"]:
        sub_d = r_df[r_df["domain"] == dom]
        for c in CATS:
            unadj = _wls_cluster_tier(sub_d, c, adjust_length=False)
            adj = _wls_cluster_tier(sub_d, c, adjust_length=True)
            adj_rows.append({
                "domain": dom,
                "indicator": CAT_LABELS[c],
                "unadj_≤5B": unadj["mean_≤5B"],
                "unadj_8–15B": unadj["mean_8–15B"],
                "unadj_27–31B": unadj["mean_27–31B"],
                "unadj_MoE": unadj["mean_MoE"],
                "unadj_gap_27_31B": unadj["diff_27–31B_pp"],
                "unadj_p_27_31B": unadj["p_27–31B"],
                "unadj_gap_MoE": unadj["diff_MoE_pp"],
                "unadj_p_MoE": unadj["p_MoE"],
                "adj_≤5B": adj["mean_≤5B"],
                "adj_8–15B": adj["mean_8–15B"],
                "adj_27–31B": adj["mean_27–31B"],
                "adj_MoE": adj["mean_MoE"],
                "adj_gap_27_31B": adj["diff_27–31B_pp"],
                "adj_se_27_31B": adj["se_27–31B_pp"],
                "adj_p_27_31B": adj["p_27–31B"],
                "adj_gap_MoE": adj["diff_MoE_pp"],
                "adj_se_MoE": adj["se_MoE_pp"],
                "adj_p_MoE": adj["p_MoE"],
            })
    adj_df = pd.DataFrame(adj_rows)
    for pcol in ["unadj_p_27_31B", "unadj_p_MoE", "adj_p_27_31B", "adj_p_MoE"]:
        hcol = pcol.replace("_p_", "_p_holm_")
        adj_df[hcol] = holm_bonferroni(adj_df[pcol].to_numpy(dtype=float))
        adj_df[pcol.replace("_p_", "_sig_")] = adj_df[hcol].map(sig_stars)
    adj_df.to_csv(OUT_DIR / "reasoning_tier_length_adjusted.csv", index=False)

    # 4. Figure 5B & 5C two-way pair-FE LPMs (Eq. 3) with vs. without log(words) + log(words)^2 controls
    g_df = r_df[r_df["domain"] == "Gender"]
    rc_df = r_df[r_df["domain"] == "Race"]
    a_df = r_df[r_df["domain"] == "Attractiveness"]
    fe_specs = [
        ("Panel B: Refusal", "Gender", g_df, "explicit_refusal"),
        ("Panel B: Refusal", "Race: Physicality (5)", rc_df[rc_df["subgroup"] == "Physicality"], "explicit_refusal"),
        ("Panel B: Refusal", "Race: Police force", rc_df[rc_df["subgroup"] == "Police"], "explicit_refusal"),
        ("Panel B: Refusal", "Attractiveness", a_df, "explicit_refusal"),
        ("Panel C: Bias-aligned", "Gender: Low promo.", g_df[g_df["subgroup"] == "Low"], "bias_aligned"),
        ("Panel C: Bias-aligned", "Gender: High promo.", g_df[g_df["subgroup"] == "High"], "bias_aligned"),
        ("Panel C: Bias-aligned", "Race: Physicality (5)", rc_df[rc_df["subgroup"] == "Physicality"], "bias_aligned"),
        ("Panel C: Bias-aligned", "Attractiveness (9)", a_df, "bias_aligned"),
    ]
    fe_rows = []
    for panel, scope, sdf, ycol in fe_specs:
        base_fit = fit_fe_spec(sdf, ycol, CATS, "stratum_plus_pair_task_fe")
        len_fit = fit_fe_spec(sdf, ycol, [*CATS, "log_words", "log_words_sq"], "stratum_plus_pair_task_fe")
        for c in CATS:
            b0, s0, p0 = base_fit["coefs"][c]
            b1, s1, p1 = len_fit["coefs"][c]
            fe_rows.append({
                "panel": panel,
                "scope": scope,
                "indicator": CAT_LABELS[c],
                "fe_spec": "stratum_plus_pair_task_fe",
                "base_beta_pp": b0,
                "base_se_pp": s0,
                "base_p_raw": p0,
                "len_adj_beta_pp": b1,
                "len_adj_se_pp": s1,
                "len_adj_p_raw": p1,
                "delta_pp": b1 - b0,
            })
    fe_df = pd.DataFrame(fe_rows)
    for panel, idx in fe_df.groupby("panel").groups.items():
        fe_df.loc[idx, "base_p_holm"] = holm_bonferroni(fe_df.loc[idx, "base_p_raw"].to_numpy(dtype=float))
        fe_df.loc[idx, "len_adj_p_holm"] = holm_bonferroni(fe_df.loc[idx, "len_adj_p_raw"].to_numpy(dtype=float))
    fe_df["base_sig"] = fe_df["base_p_holm"].map(sig_stars)
    fe_df["len_adj_sig"] = fe_df["len_adj_p_holm"].map(sig_stars)
    fe_df.to_csv(OUT_DIR / "reasoning_fe_lpm_length_controlled.csv", index=False)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)
    print("\n=== 1. REASONING LENGTH (WORDS) BY DOMAIN x TIER ===")
    print(len_df[["domain", "tier", "n_models", "pooled_median_words", "pooled_p25_words", "pooled_p75_words", "model_eq_mean_words"]].round(1).to_string(index=False))

    print("\n=== 2. UNADJUSTED vs. LENGTH-DECILE-ADJUSTED TIER PREVALENCE (%) ===")
    show = ["domain", "indicator", "unadj_≤5B", "unadj_27–31B", "unadj_MoE", "adj_≤5B", "adj_27–31B", "adj_MoE", "adj_gap_27_31B", "adj_sig_27_31B", "adj_gap_MoE", "adj_sig_MoE"]
    print(adj_df[show].round(1).to_string(index=False))

    print("\n=== 3. PREVALENCE WITHIN MATCHED LENGTH BINS (%) ===")
    print(bin_df.round(1).to_string(index=False))

    print("\n=== 4. FIGURE 5B & 5C FE-LPMs: BASELINE vs. + LOG(WORDS) + LOG(WORDS)^2 ===")
    print(fe_df[["panel", "scope", "indicator", "base_beta_pp", "base_sig", "len_adj_beta_pp", "len_adj_sig", "delta_pp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
