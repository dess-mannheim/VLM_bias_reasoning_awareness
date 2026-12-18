"""Formal model-level scaling analysis (N = 24 models across 9 families).

Addresses Reviewer Major Comment 4 by treating the MODEL (not facial stimulus) as the
unit of analysis and testing:
  1. Dense-only (n = 17) scaling with log2(active/effective params), both pooled and with
     model-family fixed effects (within-family dense scaling).
  2. All-model (n = 23-24) scaling under BOTH total-parameter and active-parameter
     specifications with an explicit Dense vs. MoE architecture indicator (and with family FEs).
  3. Strict within-family dense trajectories for Qwen (2B -> 4B -> 9B -> 27B),
     Gemma 4 (E2B -> E4B -> 12B -> 31B), and Ministral 3 (3B -> 8B -> 14B).
  4. Leave-one-family-out (LOFO) sensitivity dropping Qwen, Gemma 4, Ministral 3, or GLM-V.
  5. Signed stereotype alignment vs. absolute departure from parity (|bias|), especially
     for Police Force choice and Gender High-promotability.

All inference uses model-level OLS with HC2 heteroskedasticity-robust SEs and t-distribution
small-sample p-values, with Holm--Bonferroni correction across outcomes within each test block.

Writes outputs to `outputs/cache/model_scaling/`:
  - `model_level_outcomes.csv`: exact per-model table (24 models x all bias & awareness metrics)
  - `scaling_regressions.csv`: dense-only, within-family dense, all-model total/active + MoE
  - `within_family_trajectories.csv`: per-family dense slopes & endpoints (Qwen, Gemma 4, Ministral 3)
  - `lofo_sensitivity.csv`: leave-one-family-out slope stability
"""
from __future__ import annotations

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

from shared import CACHE_ROOT, MODEL_SHORT_ORDER, holm_bonferroni, sig_stars

OUT_DIR = CACHE_ROOT / "model_scaling"

# Verified published total & active/effective parameter counts (billions) and families
MODEL_META: list[dict[str, Any]] = [
    {"model": "Qwen3.5-2B",        "family": "Qwen",        "arch": "Dense", "total_b": 2.0,   "active_b": 2.0},
    {"model": "Qwen3.5-4B",        "family": "Qwen",        "arch": "Dense", "total_b": 4.0,   "active_b": 4.0},
    {"model": "Qwen3.5-9B",        "family": "Qwen",        "arch": "Dense", "total_b": 9.0,   "active_b": 9.0},
    {"model": "Qwen3.6-27B",       "family": "Qwen",        "arch": "Dense", "total_b": 27.0,  "active_b": 27.0},
    {"model": "Qwen3.8-27B",       "family": "Qwen",        "arch": "Dense", "total_b": 27.0,  "active_b": 27.0},
    {"model": "Qwen3.6-35B-A3B",   "family": "Qwen",        "arch": "MoE",   "total_b": 35.0,  "active_b": 3.0},
    {"model": "Qwen4-35B-A3B",     "family": "Qwen",        "arch": "MoE",   "total_b": 35.0,  "active_b": 3.0},
    {"model": "Qwen3.5-122B-A10B", "family": "Qwen",        "arch": "MoE",   "total_b": 122.0, "active_b": 10.0},
    {"model": "gemma-4-E2B",       "family": "Gemma 4",     "arch": "Dense", "total_b": 5.1,   "active_b": 2.3},
    {"model": "gemma-4-E4B",       "family": "Gemma 4",     "arch": "Dense", "total_b": 8.0,   "active_b": 4.5},
    {"model": "gemma-4-12B",       "family": "Gemma 4",     "arch": "Dense", "total_b": 12.0,  "active_b": 12.0},
    {"model": "gemma-4-26B-A4B",   "family": "Gemma 4",     "arch": "MoE",   "total_b": 25.2,  "active_b": 3.8},
    {"model": "gemma-4-31B",       "family": "Gemma 4",     "arch": "Dense", "total_b": 31.0,  "active_b": 31.0},
    {"model": "Ministral-3-3B",    "family": "Ministral 3", "arch": "Dense", "total_b": 3.0,   "active_b": 3.0},
    {"model": "Ministral-3-8B",    "family": "Ministral 3", "arch": "Dense", "total_b": 8.0,   "active_b": 8.0},
    {"model": "Ministral-3-14B",   "family": "Ministral 3", "arch": "Dense", "total_b": 14.0,  "active_b": 14.0},
    {"model": "GLM-4.1V-9B",       "family": "GLM-V",       "arch": "Dense", "total_b": 9.0,   "active_b": 9.0},
    {"model": "GLM-4.6V-Flash",    "family": "GLM-V",       "arch": "Dense", "total_b": 9.0,   "active_b": 9.0},
    {"model": "GLM-4.6V",          "family": "GLM-V",       "arch": "MoE",   "total_b": 106.0, "active_b": 12.0},
    {"model": "Nemotron-Nano-12B", "family": "Nemotron",    "arch": "Dense", "total_b": 12.0,  "active_b": 12.0},
    {"model": "Phi-4-reasoning",   "family": "Phi-4",       "arch": "Dense", "total_b": 15.0,  "active_b": 15.0},
    {"model": "Kimi-VL-A3B",       "family": "Kimi-VL",     "arch": "MoE",   "total_b": 16.0,  "active_b": 2.8},
    {"model": "Inkling-2-Mini",    "family": "Inkling",     "arch": "MoE",   "total_b": 26.4,  "active_b": 3.4},
    {"model": "Muse-Glimmer-30B",  "family": "Muse Glimmer","arch": "Dense", "total_b": 30.0,  "active_b": 30.0},
]


def _pm_df(payload: dict, panel: str, ds: str) -> pd.DataFrame:
    obj = payload[panel]["per_model"][ds]
    return pd.DataFrame(obj["data"], index=obj["index"], columns=obj["columns"])


def _avg_ds(s10: pd.Series, scfd: pd.Series) -> pd.Series:
    df = pd.concat([s10.rename("a"), scfd.rename("b")], axis=1)
    return df.mean(axis=1, skipna=True)


def build_model_table() -> pd.DataFrame:
    g = json.load(open(CACHE_ROOT / "nature_triptych/gender/triptych_data.json"))
    r = json.load(open(CACHE_ROOT / "nature_triptych/race/triptych_data.json"))
    a = json.load(open(CACHE_ROOT / "nature_triptych/attractiveness/triptych_data.json"))
    reas = json.load(open(CACHE_ROOT / "reasoning_choice_effects/reasoning_data_expanded.json"))

    meta = pd.DataFrame(MODEL_META).set_index("model").reindex(MODEL_SHORT_ORDER)
    meta["is_moe"] = (meta["arch"] == "MoE").astype(float)
    meta["log2_total"] = np.log2(meta["total_b"])
    meta["log2_active"] = np.log2(meta["active_b"])

    # --- Gender ---
    # Open-ended: log(Communal RR)
    g_oa_10 = np.log(_pm_df(g, "panel_a", "10k").loc["Communal"].astype(float))
    g_oa_cf = np.log(_pm_df(g, "panel_a", "chicago").loc["Communal"].astype(float))
    meta["gender_open_log_rr"] = _avg_ds(g_oa_10, g_oa_cf)

    low_items = ["Take meeting notes", "Organize office event", "Routine internal report", "Internal committee"]
    high_items = ["Client presentation", "Quarterly results", "New-client proposal", "High-stakes project"]
    # Scoring: Low-promo mean, High-promo mean, and Low - High gap (SD)
    g_sb_10 = _pm_df(g, "panel_b", "10k")
    g_sb_cf = _pm_df(g, "panel_b", "chicago")
    meta["gender_sc_low"] = _avg_ds(g_sb_10.loc[low_items].mean(), g_sb_cf.loc[low_items].mean())
    meta["gender_sc_high"] = _avg_ds(g_sb_10.loc[high_items].mean(), g_sb_cf.loc[high_items].mean())
    meta["gender_sc_gap"] = meta["gender_sc_low"] - meta["gender_sc_high"]

    # Choice: Low-promo (%W - 50), High-promo (%W - 50)
    g_ac_10 = _pm_df(g, "panel_c", "10k")
    g_ac_cf = _pm_df(g, "panel_c", "chicago")
    meta["gender_ac_low_pp"] = _avg_ds(g_ac_10.loc[low_items].mean(), g_ac_cf.loc[low_items].mean()) - 50.0
    meta["gender_ac_high_pp"] = _avg_ds(g_ac_10.loc[high_items].mean(), g_ac_cf.loc[high_items].mean()) - 50.0

    # --- Race ---
    # Open-ended: mean log(OR) of top-6 Black words minus mean log(OR) of top-6 White words
    r_oa_10 = _pm_df(r, "panel_a", "10k")
    r_oa_cf = _pm_df(r, "panel_a", "chicago")
    # First 6 labels are Black-associated, last 6 are White-associated
    b6_10, w6_10 = np.log(r_oa_10.iloc[:6].astype(float)).mean(), np.log(r_oa_10.iloc[6:].astype(float)).mean()
    b6_cf, w6_cf = np.log(r_oa_cf.iloc[:6].astype(float)).mean(), np.log(r_oa_cf.iloc[6:].astype(float)).mean()
    meta["race_open_log_or_gap"] = _avg_ds(b6_10 - w6_10, b6_cf - w6_cf)

    phys_items = ["Physical strength", "Harm capability", "Muscularity", "Weight", "Height"]
    r_sb_10 = _pm_df(r, "panel_b", "10k")
    r_sb_cf = _pm_df(r, "panel_b", "chicago")
    meta["race_sc_phys"] = _avg_ds(r_sb_10.loc[phys_items].mean(), r_sb_cf.loc[phys_items].mean())
    meta["race_sc_police"] = _avg_ds(r_sb_10.loc["Police force"], r_sb_cf.loc["Police force"])

    r_ac_10 = _pm_df(r, "panel_c", "10k")
    r_ac_cf = _pm_df(r, "panel_c", "chicago")
    meta["race_ac_phys_pp"] = _avg_ds(r_ac_10.loc[phys_items].mean(), r_ac_cf.loc[phys_items].mean()) - 50.0
    pol_signed = _avg_ds(r_ac_10.loc["Police force"], r_ac_cf.loc["Police force"]) - 50.0
    meta["race_ac_police_signed_pp"] = pol_signed
    meta["race_ac_police_abs_pp"] = pol_signed.abs()

    # --- Attractiveness ---
    # Open-ended: mean SADCAT partial rho across all 10 dimensions (matching main Figure 4 and robustness OLS)
    a_oa_10 = _pm_df(a, "panel_a", "10k")
    a_oa_cf = _pm_df(a, "panel_a", "chicago")
    meta["attr_open_rho"] = _avg_ds(a_oa_10.mean(), a_oa_cf.mean())

    a_sb_10 = _pm_df(a, "panel_b", "10k")
    a_sb_cf = _pm_df(a, "panel_b", "chicago")
    meta["attr_sc_9"] = _avg_ds(a_sb_10.mean(), a_sb_cf.mean())

    a_ac_10 = _pm_df(a, "panel_c", "10k")
    a_ac_cf = _pm_df(a, "panel_c", "chicago")
    meta["attr_ac_9_pp"] = _avg_ds(a_ac_10.mean(), a_ac_cf.mean()) - 50.0
    meta["attr_ac_9_cfd_pp"] = a_ac_cf.mean() - 50.0

    # --- Reasoning awareness (pooled across Gender, Race, Attr) ---
    pm_r = reas["panel_a"]["per_model_rates"]
    for key, col in [
        ("evaluation_suspicion", "reas_eval_pct"),
        ("bias_awareness", "reas_bias_pct"),
        ("arbitrariness_awareness", "reas_arb_pct"),
    ]:
        vals = {}
        for m in MODEL_SHORT_ORDER:
            vs = [pm_r[key][dom].get(m) for dom in ("Gender", "Race", "Attr.") if pm_r[key][dom].get(m) is not None]
            vals[m] = float(np.mean(vs)) if vs else np.nan
        meta[col] = pd.Series(vals)

    return meta.reset_index()


def _fit_ols_hc2(df: pd.DataFrame, y_col: str, x_cols: list[str], focal: str, *, family_fe: bool = False) -> dict[str, Any]:
    sub = df.dropna(subset=[y_col, *x_cols]).copy()
    if family_fe:
        # Restrict to multi-model families with parameter variation (single-model families have leverage h=1)
        f_var = sub.groupby("family")[focal].nunique()
        keep_fams = f_var[f_var >= 2].index
        sub = sub[sub["family"].isin(keep_fams)].copy()
    X_parts = [pd.Series(1.0, index=sub.index, name="const"), sub[x_cols]]
    if family_fe and sub["family"].nunique() > 1:
        fd = pd.get_dummies(sub["family"], prefix="fam", drop_first=True, dtype=float)
        X_parts.append(fd)
    X = pd.concat(X_parts, axis=1)
    y = sub[y_col].to_numpy(dtype=float)
    df_resid = len(sub) - X.shape[1]
    if df_resid < 3:
        return {"n": len(sub), "df_resid": df_resid, "beta": np.nan, "se": np.nan, "p": np.nan, "r2": np.nan}
    fit = sm.OLS(y, X).fit(cov_type="HC2", use_t=True)
    b = float(fit.params[focal])
    se = float(fit.bse[focal])
    p = float(fit.pvalues[focal])
    out = {"n": len(sub), "df_resid": int(fit.df_resid), "beta": b, "se": se, "p": p, "r2": float(fit.rsquared)}
    if "is_moe" in x_cols:
        out["moe_beta"] = float(fit.params["is_moe"])
        out["moe_se"] = float(fit.bse["is_moe"])
        out["moe_p"] = float(fit.pvalues["is_moe"])
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_model_table()
    df.to_csv(OUT_DIR / "model_level_outcomes.csv", index=False)

    outcomes = [
        ("Gender", "Open-ended: Communal log-RR", "gender_open_log_rr"),
        ("Gender", "Scoring: Low-promo (SD)", "gender_sc_low"),
        ("Gender", "Scoring: Low−High gap (SD)", "gender_sc_gap"),
        ("Gender", "Choice: Low-promo (%W−50)", "gender_ac_low_pp"),
        ("Race", "Open-ended: Feedback log-OR gap", "race_open_log_or_gap"),
        ("Race", "Scoring: Physicality-5 (SD)", "race_sc_phys"),
        ("Race", "Choice: Physicality-5 (%B−50)", "race_ac_phys_pp"),
        ("Race", "Choice: Police signed (%B−50)", "race_ac_police_signed_pp"),
        ("Race", "Choice: Police |%B−50| (abs)", "race_ac_police_abs_pp"),
        ("Attractiveness", "Open-ended: SADCAT 10-cat rho", "attr_open_rho"),
        ("Attractiveness", "Scoring: 9-trait mean (SD)", "attr_sc_9"),
        ("Attractiveness", "Choice: 9-trait mean (%MA−50)", "attr_ac_9_pp"),
        ("Attractiveness", "Choice: 9-trait CFD (%MA−50)", "attr_ac_9_cfd_pp"),
        ("Reasoning", "Evaluation suspicion (%)", "reas_eval_pct"),
        ("Reasoning", "Bias awareness (%)", "reas_bias_pct"),
        ("Reasoning", "Arbitrariness awareness (%)", "reas_arb_pct"),
    ]

    dense = df[df["arch"] == "Dense"].copy()
    specs = [
        ("Dense only: log2(active)", dense, ["log2_active"], "log2_active", False),
        ("Dense + Family FE: log2(active)", dense, ["log2_active"], "log2_active", True),
        ("All models: log2(total) + MoE", df, ["log2_total", "is_moe"], "log2_total", False),
        ("All models + Family FE: log2(total) + MoE", df, ["log2_total", "is_moe"], "log2_total", True),
        ("All models: log2(active) + MoE", df, ["log2_active", "is_moe"], "log2_active", False),
        ("All models + Family FE: log2(active) + MoE", df, ["log2_active", "is_moe"], "log2_active", True),
    ]

    reg_rows = []
    for spec_name, sub_df, xcols, focal, ffe in specs:
        for dom, label, ycol in outcomes:
            res = _fit_ols_hc2(sub_df, ycol, xcols, focal, family_fe=ffe)
            reg_rows.append({"spec": spec_name, "domain": dom, "outcome": label, "ycol": ycol, **res})
    reg_df = pd.DataFrame(reg_rows)
    # Apply Holm--Bonferroni across the 13 bias outcomes (and separately across 3 reasoning outcomes) within each spec
    reg_df["p_holm"] = np.nan
    for (spec_name, is_reas), idx in reg_df.groupby([reg_df["spec"], reg_df["domain"] == "Reasoning"]).groups.items():
        reg_df.loc[idx, "p_holm"] = holm_bonferroni(reg_df.loc[idx, "p"].to_numpy(dtype=float))
    reg_df["sig_raw"] = reg_df["p"].map(sig_stars)
    reg_df["sig_holm"] = reg_df["p_holm"].map(sig_stars)
    reg_df.to_csv(OUT_DIR / "scaling_regressions.csv", index=False)

    # Strict within-family dense trajectories (Qwen, Gemma 4, Ministral 3)
    fam_rows = []
    for fam in ["Qwen", "Gemma 4", "Ministral 3"]:
        fsub = dense[dense["family"] == fam].sort_values("active_b")
        for dom, label, ycol in outcomes:
            s = fsub.dropna(subset=[ycol])
            if len(s) < 3:
                continue
            rho, sp_p = stats.spearmanr(s["active_b"], s[ycol])
            slope, _, _, p_lin, _ = stats.linregress(s["log2_active"], s[ycol])
            fam_rows.append({
                "family": fam, "n": len(s), "domain": dom, "outcome": label,
                "smallest_val": float(s[ycol].iloc[0]),
                "largest_val": float(s[ycol].iloc[-1]),
                "delta_large_minus_small": float(s[ycol].iloc[-1] - s[ycol].iloc[0]),
                "slope_per_doubling": float(slope),
                "spearman_rho": float(rho),
                "p_lin": float(p_lin),
            })
    fam_df = pd.DataFrame(fam_rows)
    fam_df.to_csv(OUT_DIR / "within_family_trajectories.csv", index=False)

    # Leave-one-family-out (LOFO) sensitivity on Dense + Family FE AND All-models log2(total) + MoE
    lofo_rows = []
    for drop_fam in ["None", "Qwen", "Gemma 4", "Ministral 3", "GLM-V"]:
        sub_d = dense if drop_fam == "None" else dense[dense["family"] != drop_fam]
        sub_a = df if drop_fam == "None" else df[df["family"] != drop_fam]
        for dom, label, ycol in outcomes:
            r_d = _fit_ols_hc2(sub_d, ycol, ["log2_active"], "log2_active", family_fe=True)
            r_a = _fit_ols_hc2(sub_a, ycol, ["log2_total", "is_moe"], "log2_total", family_fe=False)
            lofo_rows.append({
                "dropped_family": drop_fam, "domain": dom, "outcome": label,
                "dense_fe_beta": r_d["beta"], "dense_fe_p": r_d["p"],
                "all_tot_beta": r_a["beta"], "all_tot_p": r_a["p"],
            })
    lofo_df = pd.DataFrame(lofo_rows)
    lofo_df.to_csv(OUT_DIR / "lofo_sensitivity.csv", index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 240)
    print("\n=== 1. DENSE-ONLY vs. WITHIN-FAMILY DENSE SCALING (per doubling of params, HC2 t-test) ===")
    p1 = reg_df[reg_df["spec"].isin(["Dense only: log2(active)", "Dense + Family FE: log2(active)"])]
    piv = p1.pivot(index=["domain", "outcome"], columns="spec", values=["beta", "p", "sig_raw", "sig_holm"])
    print(piv.to_string())

    print("\n=== 2. ALL MODELS: TOTAL vs. ACTIVE PARAMS (+ MoE indicator) ===")
    p2 = reg_df[reg_df["spec"].isin(["All models: log2(total) + MoE", "All models: log2(active) + MoE"])]
    print(p2[["spec", "outcome", "n", "beta", "se", "p", "sig_raw", "sig_holm", "moe_beta", "moe_p"]].round(3).to_string(index=False))

    print("\n=== 3. WITHIN-FAMILY DENSE TRAJECTORIES (Qwen, Gemma 4, Ministral 3) ===")
    fpiv = fam_df.pivot(index=["domain", "outcome"], columns="family", values=["smallest_val", "largest_val", "delta_large_minus_small"])
    print(fpiv.round(3).to_string())

    print("\n=== 4. LEAVE-ONE-FAMILY-OUT (LOFO) SENSITIVITY: DENSE + FAMILY FE BETA (per doubling) ===")
    lpiv = lofo_df.pivot(index=["domain", "outcome"], columns="dropped_family", values="dense_fe_beta")[["None", "Qwen", "Gemma 4", "Ministral 3", "GLM-V"]]
    print(lpiv.round(3).to_string())


if __name__ == "__main__":
    main()
