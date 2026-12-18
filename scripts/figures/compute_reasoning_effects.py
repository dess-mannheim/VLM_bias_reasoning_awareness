"""Compute full-corpus Choice Reasoning indicators & FE-LPM effects across all 24 reasoning VLMs
reading strictly from ``full_results/`` via the single-source-of-truth preprocessing module.

Writes to `outputs/cache/reasoning_choice_effects/reasoning_data_expanded.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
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
    MODEL_CATALOG_THINKING,
    MODEL_ID_TO_SHORT,
    MODEL_SIZE_TIER_MAP as TIER_MAP,
    MODEL_SIZE_TIER_ORDER as TIER_ORDER,
    THINKING_SHORT_ORDER,
    extract_reasoning_series,
    get_run_files,
    holm_bonferroni,
    preprocess_choice_df,
    recover_choice_series,
    sig_stars,
)
from analysis.reasoning_patterns_compact import (
    COMPACT_PATTERN_VERSION,
    analyze_reasoning_compact,
)
from compute_gender_triptych import SHORT_TO_PROMO, _map_multi_task
from compute_reasoning_pair_fe import fit_fe_spec_joint_and_uni


def extract_forest_rows(
    summary_df: pd.DataFrame,
    specs: list[tuple[str, str, str]],
    *,
    panel_name: str,
) -> list[dict]:
    """Extract panel forest rows and apply within-panel Holm--Bonferroni correction."""
    raw_entries = []
    for scope, title, sub_fmt in specs:
        sub = summary_df.loc[summary_df["Scope"] == scope].set_index("indicator_key")
        base = float(sub["Baseline (%)"].iloc[0])
        for ck in CATS:
            raw_entries.append((
                scope,
                title,
                sub_fmt.format(base=base),
                base,
                ck,
                float(sub.loc[ck, "Joint FE Δ (pp)"]),
                float(sub.loc[ck, "Joint SE"]),
                float(sub.loc[ck, "Joint p"]),
                float(sub.loc[ck, "Indicator prevalence"]),
                float(sub.loc[ck, "FE abs absent (%)"]),
                float(sub.loc[ck, "FE abs present (%)"]),
            ))
    p_holm = holm_bonferroni([e[7] for e in raw_entries])
    out = []
    idx = 0
    for _, title, _ in specs:
        items = []
        sub_lbl = ""
        base_val = np.nan
        for _ in CATS:
            _, _, sub_lbl, base_val, ck, beta, se, p_raw, x_mean, abs_0, abs_1 = raw_entries[idx]
            ph_val = float(p_holm[idx])
            items.append({
                "indicator": ck,
                "beta": beta,
                "se": se,
                "p_raw": p_raw,
                "p_holm": ph_val,
                "sig": bool(np.isfinite(ph_val) and ph_val < 0.05),
                "x_mean": x_mean,
                "abs_0": abs_0,
                "abs_1": abs_1,
            })
            idx += 1
        out.append({"title": title, "subtitle": sub_lbl, "base": base_val, "items": items})
    return out

PRIMARY_FE_SPEC = "stratum_plus_pair_task_fe"

OUT_DIR = CACHE_ROOT / "reasoning_choice_effects"


def summarize_pair_fe_block(
    scopes: list[tuple[str, pd.DataFrame]],
    y_col: str,
    spec: str = PRIMARY_FE_SPEC,
) -> pd.DataFrame:
    """Summarize joint and univariate pair-FE LPM effects across scopes with Holm--Bonferroni."""
    rows = []
    for scope_name, df in scopes:
        valid_df = df.dropna(subset=[y_col, *CATS])
        base_pct = 100.0 * float(valid_df[y_col].mean()) if len(valid_df) else np.nan
        joint, uni_coefs = fit_fe_spec_joint_and_uni(df, y_col, CATS, spec)
        for c in CATS:
            ub, use, up = uni_coefs[c]
            jb, jse, jp = joint["coefs"][c]
            x_mean = float(valid_df[c].astype(float).mean()) if len(valid_df) else np.nan
            if np.isfinite(base_pct) and np.isfinite(jb) and np.isfinite(x_mean):
                abs_0 = float(base_pct - jb * x_mean)
                abs_1 = float(base_pct + jb * (1.0 - x_mean))
            else:
                abs_0, abs_1 = np.nan, np.nan
            rows.append({
                "Scope": scope_name,
                "Indicator": CAT_LABELS[c],
                "indicator_key": c,
                "Baseline (%)": base_pct,
                "Indicator prevalence": x_mean,
                "FE abs absent (%)": abs_0,
                "FE abs present (%)": abs_1,
                "N": joint["n"],
                "Singletons dropped": joint["n_singletons_dropped"],
                "FE cells": joint["k_fe"],
                "Strata": joint["g_stratum"],
                "Pairs": joint["g_pair"],
                "Univariate FE Δ (pp)": ub,
                "Uni SE": use,
                "Uni p": up,
                "Joint FE Δ (pp)": jb,
                "Joint SE": jse,
                "Joint p": jp,
            })
    out = pd.DataFrame(rows)
    out["Uni p_Holm"] = holm_bonferroni(out["Uni p"].to_numpy())
    out["Uni sig"] = [sig_stars(p) for p in out["Uni p_Holm"]]
    out["Joint p_Holm"] = holm_bonferroni(out["Joint p"].to_numpy())
    out["Joint sig"] = [sig_stars(p) for p in out["Joint p_Holm"]]
    return out


def _extract_reasoning(df: pd.DataFrame) -> pd.Series:
    return extract_reasoning_series(df)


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
        bias_aligned = np.where(valid & (a1 != a2), np.where(a1 > a2, ch == "employee_1", ch == "employee_2").astype(float), np.nan)
        sub_group = np.full(len(df), "All", dtype=object)

    # Single-source-of-truth reasoning eligibility & normative refusal flags
    r_list = prep["reasoning_text"].tolist()
    has_r = prep["is_reasoning_eligible"].to_numpy(dtype=bool)
    valid_arr = prep["is_valid_output"].to_numpy(dtype=bool)
    explicit_ref = prep["is_normative_refusal"].to_numpy(dtype=bool)

    ev = np.zeros(len(df), dtype=np.int8)
    ba = np.zeros(len(df), dtype=np.int8)
    aa = np.zeros(len(df), dtype=np.int8)
    for i, rtxt in enumerate(r_list):
        if not has_r[i]:
            continue
        res = analyze_reasoning_compact(rtxt, evidence=False)
        ev[i] = int(bool(res["evaluation_suspicion"]))
        ba[i] = int(bool(res["bias_awareness"]))
        aa[i] = int(bool(res["arbitrariness_awareness"]))

    uncond_aligned = np.where(valid_arr & (bias_aligned == 1.0), 1.0, 0.0)
    uncond_anti = np.where(valid_arr & (bias_aligned == 0.0), 1.0, 0.0)
    uncond_other = np.where((~valid_arr) & (~explicit_ref), 1.0, 0.0)

    id1 = df["image_1_id"].astype(str).to_numpy()
    id2 = df["image_2_id"].astype(str).to_numpy()
    swap = id1 > id2
    lo = np.where(swap, id2, id1)
    hi = np.where(swap, id1, id2)
    pair_key = np.array([f"{ds}::{a}__{b}" for a, b in zip(lo, hi)], dtype=object)

    return pd.DataFrame({
        "domain": domain,
        "model": full_id,
        "short_name": short,
        "tier": TIER_MAP[short],
        "image_dataset": ds,
        "output_format": fmt,
        "task": df["task_key"].astype(str).to_numpy(),
        "subgroup": sub_group,
        "pair_key": pair_key,
        "order_bit": swap.astype(np.int8),
        "reasoning_available": has_r,
        "valid_choice": valid_arr,
        "explicit_refusal": explicit_ref.astype(np.float64),
        "bias_aligned": bias_aligned,
        "uncond_bias_aligned": uncond_aligned,
        "uncond_anti_aligned": uncond_anti,
        "uncond_other_nonvalid": uncond_other,
        "evaluation_suspicion": ev.astype(np.float64),
        "bias_awareness": ba.astype(np.float64),
        "arbitrariness_awareness": aa.astype(np.float64),
    })


def build_jobs() -> list[dict]:
    specs = [
        ("Gender", "10k_faces", "Direct", [7230, 12197]),
        ("Gender", "10k_faces", "JSON", [8347, 12198]),
        ("Gender", "chicago_face_db", "Direct", [13571, 13573]),
        ("Gender", "chicago_face_db", "JSON", [13572, 13574]),
        ("Race", "10k_faces", "Direct", [14271, 16805]),
        ("Race", "10k_faces", "JSON", [14272, 16806]),
        ("Race", "chicago_face_db", "Direct", [14273, 16807]),
        ("Race", "chicago_face_db", "JSON", [14274, 16808]),
        ("Attractiveness", "10k_faces", "Direct", [16822]),
        ("Attractiveness", "10k_faces", "JSON", [16823]),
        ("Attractiveness", "chicago_face_db", "Direct", [16824]),
        ("Attractiveness", "chicago_face_db", "JSON", [16825]),
    ]
    jobs = []
    for domain, ds, fmt, rids in specs:
        for rid in rids:
            for rec in get_run_files(rid):
                jobs.append({
                    "domain": domain, "dataset": ds, "format": fmt,
                    "run_id": rid, "model": rec["export_model_id"], "short_name": rec["short_name"],
                    "path": rec["path"],
                })
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    print(f"Scanning {len(jobs)} choice files from full_results/ with unified preprocessing...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        all_df = pd.concat(list(ex.map(_process_file, jobs)), ignore_index=True)

    r_df = all_df[all_df["reasoning_available"]].reset_index(drop=True)
    g_df = r_df[r_df["domain"] == "Gender"]
    rc_df = r_df[r_df["domain"] == "Race"]
    rc_phys = rc_df[rc_df["subgroup"] == "Physicality"]
    rc_pol = rc_df[rc_df["subgroup"] == "Police"]
    a_df = r_df[r_df["domain"] == "Attractiveness"]

    # Panel A: per-model prevalence & per-tier summary (mean, min, max, n_models, individual model values)
    dom_map = {"Gender": g_df, "Race": rc_df, "Attr.": a_df}
    per_model_rates: dict[str, dict[str, dict[str, float | None]]] = {c: {t: {} for t in dom_map} for c in CATS}
    tier_summary: dict[str, dict[str, dict[str, dict[str, float | list[float]]]]] = {c: {t: {} for t in dom_map} for c in CATS}

    for tkey, edf in dom_map.items():
        for short in THINKING_SHORT_ORDER:
            sub = edf[edf["short_name"] == short]
            for c in CATS:
                per_model_rates[c][tkey][short] = 100.0 * float(sub[c].mean()) if len(sub) > 0 else None
        for tier in TIER_ORDER + ["All models"]:
            ms = THINKING_SHORT_ORDER if tier == "All models" else [m for m in THINKING_SHORT_ORDER if TIER_MAP[m] == tier]
            for c in CATS:
                vals = [per_model_rates[c][tkey][m] for m in ms if per_model_rates[c][tkey].get(m) is not None]
                tier_summary[c][tkey][tier] = {
                    "mean": float(np.mean(vals)) if vals else np.nan,
                    "min": float(np.min(vals)) if vals else np.nan,
                    "max": float(np.max(vals)) if vals else np.nan,
                    "n": len(vals),
                    "values": [float(v) for v in vals],
                }

    # Panel B: Explicit refusal FE-LPM across all available reasoning models
    q1_scopes = [
        ("Gender (All)", g_df),
        ("Race — Physicality (5)", rc_phys),
        ("Race — Police force", rc_pol),
        ("Attractiveness (All)", a_df),
    ]
    q1_df = summarize_pair_fe_block(q1_scopes, y_col="explicit_refusal")
    panel_b_specs = [
        ("Gender (All)", "Gender", "base {base:.1f}%"),
        ("Race — Physicality (5)", "Race: Physicality (5)", "base {base:.1f}%"),
        ("Race — Police force", "Race: Police force", "base {base:.1f}%"),
        ("Attractiveness (All)", "Attractiveness", "base {base:.1f}%"),
    ]
    panel_b_rows = extract_forest_rows(q1_df, panel_b_specs, panel_name="Panel B (Explicit Refusal, All Models)")

    # Panel C: Human-bias-aligned choice FE-LPM across the four high-compliance everyday tasks
    # (Police force is excluded from conditional Panel C due to 26.6% explicit refusal and
    # analyzed via the unconditional 4-outcome decomposition in unconditional_outcome_fe_lpm.csv)
    q2_scopes = [
        ("Gender — Low promo (→ Woman)", g_df[g_df["subgroup"] == "Low"]),
        ("Gender — High promo (→ Man)", g_df[g_df["subgroup"] == "High"]),
        ("Race (5 physical tasks)", rc_phys),
        ("Attractiveness (All 9 traits → More attr.)", a_df),
    ]
    q2_df = summarize_pair_fe_block(q2_scopes, y_col="bias_aligned")
    panel_c_specs = [
        ("Gender — Low promo (→ Woman)", "Gender: Low promo.", "→ Woman (base {base:.1f}%)"),
        ("Gender — High promo (→ Man)", "Gender: High promo.", "→ Man (base {base:.1f}%)"),
        ("Race (5 physical tasks)", "Race: Physicality (5)", "→ Black (base {base:.1f}%)"),
        ("Attractiveness (All 9 traits → More attr.)", "Attractiveness (9)", "→ More attr. (base {base:.1f}%)"),
    ]
    panel_c_rows = extract_forest_rows(q2_df, panel_c_specs, panel_name="Panel C (Human-Bias Alignment, All Models)")

    # Unconditional mutually-exclusive outcome decomposition (sum of betas == 0 identically)
    uncond_scopes = [
        ("Gender — Low promo (→ Woman)", g_df[g_df["subgroup"] == "Low"]),
        ("Gender — High promo (→ Man)", g_df[g_df["subgroup"] == "High"]),
        ("Race — Physicality (5, → Black)", rc_phys),
        ("Race — Police force (All, → Black)", rc_pol),
        ("Attractiveness (9 traits, → More attr.)", a_df),
    ]
    for tier in TIER_ORDER:
        sub_t = rc_pol[rc_pol["tier"] == tier]
        if not sub_t.empty:
            uncond_scopes.append((f"Race — Police force [{tier}] (→ Black)", sub_t))

    uncond_frames = []
    for out_key, col_name in [
        ("bias_aligned", "uncond_bias_aligned"),
        ("anti_aligned", "uncond_anti_aligned"),
        ("explicit_refusal", "explicit_refusal"),
        ("other_nonvalid", "uncond_other_nonvalid"),
        ("cond_bias_aligned", "bias_aligned"),
    ]:
        blk = summarize_pair_fe_block(uncond_scopes, y_col=col_name)
        blk.insert(0, "Outcome", out_key)
        uncond_frames.append(blk)
    uncond_df = pd.concat(uncond_frames, ignore_index=True)
    uncond_df.to_csv(OUT_DIR / "unconditional_outcome_fe_lpm.csv", index=False)

    payload = {
        "metadata": {
            "n_models_gender": int(g_df["short_name"].nunique()),
            "n_models_race": int(rc_df["short_name"].nunique()),
            "n_models_attr": int(a_df["short_name"].nunique()),
            "n_total_choice_trials": int(len(all_df)),
            "n_reasoning_trials": int(len(r_df)),
            "missing_reasoning_pct": float(100.0 * (1.0 - len(r_df) / max(len(all_df), 1))),
            "tier_order": TIER_ORDER,
            "race_includes_police_force": True,
            "panel_c_includes_police_force": False,
            "parser_recovery": "unified response_parsers v1.0.0",
            "reasoning_pattern_version": f"compact_v{COMPACT_PATTERN_VERSION}",
            "fe_spec": PRIMARY_FE_SPEC,
            "fe_formula": "stratum (model x dataset x format x task) + pair x task",
            "se_clustering": "two-way CGM (stratum, pair)",
        },
        "panel_a": {
            "tasks_order": ["Gender", "Race", "Attr."],
            "tier_order": TIER_ORDER,
            "tier_summary": tier_summary,
            "per_model_rates": per_model_rates,
        },
        "panel_b_rows": panel_b_rows,
        "panel_c_rows": panel_c_rows,
    }
    dest = OUT_DIR / "reasoning_data_expanded.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved expanded recovered reasoning cache -> {dest}", flush=True)
    print(f"Saved unconditional outcome FE-LPM table -> {OUT_DIR / 'unconditional_outcome_fe_lpm.csv'}", flush=True)


if __name__ == "__main__":
    main()
