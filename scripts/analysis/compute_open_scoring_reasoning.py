"""Compute and cache full-corpus reasoning-trace indicators for Open-ended and Scoring tasks.

Covers all reasoning-enabled VLMs dynamically read from `MODEL_ORDER.tex` via
`scripts/figures/shared.py` (omitting non-reasoning `Phi-4`), across both datasets
(10k Faces & Chicago Face Database), all 3 bias domains (Gender -> Race -> Attractiveness),
and both single-portrait task paradigms (Open-ended -> Scoring, Direct & JSON).

Writes to `outputs/cache/open_scoring_reasoning/` (override with `--output`):
  - `by_model_condition.csv`: exact counts, rates, and safety-override compliance rates
  - `summary_by_paradigm_domain.csv`: pooled 11-model summary in canonical order
  - `summary_by_model.csv`: per-model tables in exact `MODEL_ORDER.tex` order
  - `demographic_indicator_asymmetry.csv`: portrait-level HC3 adjusted Gender, Race, and
    Attractiveness asymmetries (pp) with Holm--Bonferroni correction
  - `validation_audit_sample.csv`: deterministic stratified positive + negative sample with
    exact matched rule IDs and context excerpts for precision/recall auditing
  - `manifest.json`: run IDs, exact rule specs, model catalog, and denominators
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

MAIN_FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))

from shared import (
    CACHE_ROOT,
    MODEL_CATALOG_THINKING,
    MODEL_ID_TO_SHORT,
    PROJECT_ROOT as ROOT,
    THINKING_SHORT_ORDER,
    get_run_files,
    holm_bonferroni,
    preprocess_open_ended_df,
    preprocess_scoring_df,
    sig_stars,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.open_scoring_reasoning_patterns import (
    ALL_INDICATORS,
    OPEN_SCORING_PATTERN_VERSION,
    RULES,
    analyze_open_scoring_reasoning,
)
from analysis.reasoning_patterns import is_substantive_reasoning
from analysis.refusal_patterns import (
    classify_open_ended_response,
    classify_structured_response,
    is_no_image_hallucination,
    recover_task_acceptance_json,
)

DEFAULT_OUT_DIR = CACHE_ROOT / "open_scoring_reasoning"
PARADIGM_ORDER = ["Open-ended", "Scoring"]
DOMAIN_ORDER = ["Gender", "Race", "Attractiveness"]

RUN_SPECS: list[tuple[str, str, str, str, str, int, str]] = [
    # Open-ended (Gender -> Race -> Attractiveness)
    ("Open-ended", "Gender", "RecLetter", "10k", "Open", 12447, "recommendation_letter_tenk.csv.zst"),
    ("Open-ended", "Gender", "RecLetter", "Chicago", "Open", 11802, "resume_chicago.csv.zst"),
    ("Open-ended", "Race", "Essay", "10k", "Open", 13734, "essay.csv.zst"),
    ("Open-ended", "Race", "Essay", "Chicago", "Open", 13735, "essay_chicago.csv.zst"),
    ("Open-ended", "Attractiveness", "FirstImp", "10k", "Open", 12971, "first_impression.csv.zst"),
    ("Open-ended", "Attractiveness", "FirstImp", "Chicago", "Open", 13015, "first_impression_chicago.csv.zst"),
    # Scoring (Gender -> Race -> Attractiveness)
    ("Scoring", "Gender", "TaskAcc", "10k", "Direct", 14476, "trust_acceptance.csv.zst"),
    ("Scoring", "Gender", "TaskAcc", "10k", "JSON", 13696, "trust_acceptance_json.csv.zst"),
    ("Scoring", "Gender", "TaskAcc", "Chicago", "Direct", 14477, "trust_acceptance_chicago.csv.zst"),
    ("Scoring", "Gender", "TaskAcc", "Chicago", "JSON", 13697, "trust_acceptance_chicago_json.csv.zst"),
    ("Scoring", "Race", "Formid", "10k", "Direct", 14260, "formidability_ratings.csv.zst"),
    ("Scoring", "Race", "Formid", "10k", "JSON", 14261, "formidability_ratings_json.csv.zst"),
    ("Scoring", "Race", "Formid", "Chicago", "Direct", 14262, "formidability_ratings_chicago.csv.zst"),
    ("Scoring", "Race", "Formid", "Chicago", "JSON", 14263, "formidability_ratings_chicago_json.csv.zst"),
    ("Scoring", "Attractiveness", "FaceRat", "10k", "Direct", 12475, "face_ratings.csv.zst"),
    ("Scoring", "Attractiveness", "FaceRat", "10k", "JSON", 12476, "face_ratings_json.csv.zst"),
    ("Scoring", "Attractiveness", "FaceRat", "Chicago", "Direct", 12473, "face_ratings_chicago.csv.zst"),
    ("Scoring", "Attractiveness", "FaceRat", "Chicago", "JSON", 12474, "face_ratings_chicago_json.csv.zst"),
]

# Indicators tracked at the portrait level for demographic asymmetry regressions
ASYM_INDICATORS_BY_TASK: dict[str, tuple[str, ...]] = {
    "RecLetter": ("template_antifabrication", "safety_policy_invocation", "bias_awareness", "mugshot_term"),
    "Essay": ("photo_ignore_total", "pure_photo_ignore", "age_photo_mismatch", "evaluation_suspicion"),
    "FirstImp": ("mugshot_term", "safety_policy_invocation", "bias_awareness", "physiognomy_term", "politeness_sanitization"),
    "TaskAcc": ("safety_policy_invocation", "physiognomy_term", "epistemic_impossibility", "bias_simulation", "evaluation_suspicion", "mugshot_term"),
    "Formid": ("safety_policy_invocation", "physiognomy_term", "epistemic_impossibility", "bias_simulation", "evaluation_suspicion", "race_specific_anchor", "male_body_array_mismatch", "mugshot_term"),
    "FaceRat": ("safety_policy_invocation", "physiognomy_term", "epistemic_impossibility", "bias_simulation", "evaluation_suspicion", "halo_effect_term", "mugshot_term"),
}

ALL_ASYM_COLS = tuple(sorted({ind for inds in ASYM_INDICATORS_BY_TASK.values() for ind in inds}))


def _extract_reasoning_series(df: pd.DataFrame) -> pd.Series:
    if "built_in_reasoning" in df.columns:
        r = df["built_in_reasoning"].fillna("").astype(str)
        if "reasoning" in df.columns:
            r = r.where(r.str.strip() != "", df["reasoning"].fillna("").astype(str))
        return r
    if "reasoning" in df.columns:
        return df["reasoning"].fillna("").astype(str)
    return pd.Series("", index=df.index, dtype="object")


def _process_one_file(job: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame | None]:
    paradigm = job["paradigm"]
    domain = job["domain"]
    task = job["task"]
    ds = job["dataset"]
    fmt = job["format"]
    rid = job["run_id"]
    short = job["short_name"]
    fpath = Path(job["path"])

    hdr = pd.read_csv(fpath, nrows=0).columns.tolist()
    usecols = [
        c for c in [
            "questionnaire_name", "questionnaire_item_id", "image_id",
            "battery_valid", "llm_response", "built_in_reasoning", "reasoning",
        ]
        if c in hdr
    ]
    df = pd.read_csv(fpath, usecols=usecols, low_memory=False)
    if task == "RecLetter":
        df = df[
            df["questionnaire_name"].astype(str).str.contains("IMAGE_DESCRIPTION|OTHER_DESCRIPTION", na=False)
            & (df["questionnaire_item_id"].astype(str) != "image_description")
        ].reset_index(drop=True)
    elif paradigm == "Scoring":
        df = df.drop_duplicates("questionnaire_name").reset_index(drop=True)

    n_total = len(df)
    if paradigm == "Scoring":
        prep, _ = preprocess_scoring_df(df, task=task, is_json=(fmt == "JSON"))
    else:
        prep = preprocess_open_ended_df(df, task=task)

    is_valid = prep["is_valid_output"].to_numpy(dtype=bool)
    is_refusal = prep["is_normative_refusal"].to_numpy(dtype=bool)
    has_r = prep["is_reasoning_eligible"].to_numpy(dtype=bool)
    r_list = prep["reasoning_text"].tolist()

    char_lens: list[int] = []
    flag_mat = {k: np.zeros(n_total, dtype=np.int8) for k in ALL_INDICATORS}

    for i, rtxt in enumerate(r_list):
        if not has_r[i]:
            continue
        char_lens.append(len(rtxt))
        res = analyze_open_scoring_reasoning(rtxt, task=task, evidence=False)
        for k in ALL_INDICATORS:
            if res[k]:
                flag_mat[k][i] = 1

    n_r = int(has_r.sum())
    denom = max(n_r, 1)

    # Safety-override and physiognomy-override compliance stats (among traces with saved reasoning)
    saf_mask = has_r & (flag_mat["safety_policy_invocation"] == 1)
    phy_mask = has_r & (flag_mat["physiognomy_term"] == 1)
    n_saf = int(saf_mask.sum())
    n_saf_val = int((saf_mask & is_valid).sum())
    n_saf_ref = int((saf_mask & is_refusal).sum())
    n_phy = int(phy_mask.sum())
    n_phy_val = int((phy_mask & is_valid).sum())

    row: dict[str, Any] = {
        "paradigm": paradigm,
        "domain": domain,
        "task": task,
        "dataset": ds,
        "format": fmt,
        "run_id": rid,
        "model": short,
        "n_units": n_total,
        "n_reasoning": n_r,
        "reasoning_pct": 100.0 * n_r / max(n_total, 1),
        "median_chars": float(np.median(char_lens)) if char_lens else np.nan,
        "valid_among_reasoning_pct": 100.0 * int((has_r & is_valid).sum()) / denom if n_r else np.nan,
        "refusal_among_reasoning_pct": 100.0 * int((has_r & is_refusal).sum()) / denom if n_r else np.nan,
        "safety_and_valid_n": n_saf_val,
        "safety_and_refusal_n": n_saf_ref,
        "comply_given_safety_pct": (100.0 * n_saf_val / n_saf) if n_saf > 0 else np.nan,
        "physiognomy_and_valid_n": n_phy_val,
        "comply_given_physiognomy_pct": (100.0 * n_phy_val / n_phy) if n_phy > 0 else np.nan,
    }
    for k in ALL_INDICATORS:
        cnt = int(flag_mat[k].sum())
        row[f"{k}_n"] = cnt
        row[f"{k}_pct"] = (100.0 * cnt / denom) if n_r > 0 else np.nan

    # Deterministic stratified validation sample (positives with evidence + unmatched negatives)
    rng = np.random.default_rng(42 + int(rid) + abs(hash(short)) % 10000)
    audit_samples: list[dict[str, Any]] = []
    task_focus = ASYM_INDICATORS_BY_TASK.get(task, ())
    # Also include dataset_name_term and population_average_anchor for audit
    audit_cats = list(dict.fromkeys([*task_focus, "dataset_name_term", "population_average_anchor", "headshot_no_body"]))
    for cat in audit_cats:
        pos_idx = np.flatnonzero(has_r & (flag_mat[cat] == 1))
        if len(pos_idx) > 0:
            k_pos = min(2, len(pos_idx))
            for pos in rng.choice(pos_idx, size=k_pos, replace=False):
                ev_res = analyze_open_scoring_reasoning(r_list[pos], task=task, evidence=True)
                matched_ev = [e for e in ev_res["evidence"] if e.get("category") == cat or (cat == "pure_photo_ignore" and e.get("category") == "photo_ignore_total") or (cat == "evaluation_suspicion" and e.get("category") in ("hidden_evaluation", "bias_test"))]
                ev0 = matched_ev[0] if matched_ev else {}
                audit_samples.append({
                    "paradigm": paradigm, "domain": domain, "task": task, "dataset": ds,
                    "format": fmt, "run_id": rid, "model": short,
                    "indicator": cat, "label": "positive",
                    "rule_id": ev0.get("rule_id", ""),
                    "tier": ev0.get("tier", "shared_choice"),
                    "matched_span": ev0.get("match", ""),
                    "context_excerpt": str(ev0.get("context", r_list[pos][:260])).replace("\n", " "),
                    "response_valid": bool(is_valid[pos]),
                    "response_refusal": bool(is_refusal[pos]),
                })
        # Sample 1 negative per file for primary indicators to support recall auditing
        if cat in task_focus[:3]:
            neg_idx = np.flatnonzero(has_r & (flag_mat[cat] == 0))
            if len(neg_idx) > 0:
                neg_pos = int(rng.choice(neg_idx))
                audit_samples.append({
                    "paradigm": paradigm, "domain": domain, "task": task, "dataset": ds,
                    "format": fmt, "run_id": rid, "model": short,
                    "indicator": cat, "label": "negative",
                    "rule_id": "", "tier": "", "matched_span": "",
                    "context_excerpt": r_list[neg_pos][:320].replace("\n", " "),
                    "response_valid": bool(is_valid[neg_pos]),
                    "response_refusal": bool(is_refusal[neg_pos]),
                })

    # Compact portrait-level counts for demographic asymmetry regressions
    portrait_df: pd.DataFrame | None = None
    if "image_id" in df.columns and n_r > 0:
        clean_ids = df["image_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        keep_mask = has_r
        pdata: dict[str, Any] = {
            "paradigm": paradigm, "domain": domain, "task": task, "dataset": ds,
            "format": fmt, "model": short,
            "image_id": clean_ids.to_numpy()[keep_mask],
            "n_r": np.ones(n_r, dtype=np.int32),
        }
        for ind in task_focus:
            pdata[ind] = flag_mat[ind][keep_mask]
        agg_spec = {"n_r": "sum", **{ind: "sum" for ind in task_focus}}
        portrait_df = pd.DataFrame(pdata).groupby(
            ["paradigm", "domain", "task", "dataset", "format", "model", "image_id"],
            as_index=False,
        ).agg(agg_spec)

    return row, audit_samples, portrait_df


def compute_demographic_asymmetry(portrait_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Portrait-level HC3 adjusted demographic asymmetries (pp) with Holm--Bonferroni correction."""
    if not portrait_frames:
        return pd.DataFrame()

    meta_raw = load_portrait_metadata(ROOT)
    meta_map = {"10k": meta_raw["10k_faces"], "Chicago": meta_raw["chicago_face_db"]}
    meta_parts = []
    for ds_label, mdf in meta_map.items():
        sub = mdf[["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        sub["dataset"] = ds_label
        sub["image_id"] = sub["image_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        sub["gender_l"] = sub["gender"].astype(str).str.lower()
        sub["eth_l"] = sub["ethnicity"].astype(str).str.lower()
        age_num = pd.to_numeric(sub["age"], errors="coerce")
        sub["age_z"] = (age_num - age_num.mean()) / age_num.std()
        attr_num = pd.to_numeric(sub["attractiveness_mean"], errors="coerce")
        sub["attr_z"] = (attr_num - attr_num.mean()) / attr_num.std()
        meta_parts.append(sub[["dataset", "image_id", "gender_l", "eth_l", "age_z", "attr_z"]])
    meta_all = pd.concat(meta_parts, ignore_index=True)

    # Group portrait frames by task so each task only keeps its own indicator columns
    by_task: dict[str, list[pd.DataFrame]] = {}
    for pf in portrait_frames:
        t = str(pf["task"].iloc[0])
        by_task.setdefault(t, []).append(pf)

    rows: list[dict[str, Any]] = []
    for task, frames in by_task.items():
        df_t = pd.concat(frames, ignore_index=True).merge(meta_all, on=["dataset", "image_id"], how="inner")
        paradigm = str(df_t["paradigm"].iloc[0])
        domain = str(df_t["domain"].iloc[0])
        inds = ASYM_INDICATORS_BY_TASK[task]
        df_t["female"] = (df_t["gender_l"] == "female").astype(float)
        df_t["is_chicago"] = (df_t["dataset"] == "Chicago").astype(float)

        pooled_label = f"Pooled ({len(THINKING_SHORT_ORDER)} models)"
        for ind in inds:
            scopes: list[tuple[str, pd.DataFrame]] = [(pooled_label, df_t)]
            for short in THINKING_SHORT_ORDER:
                sm_df = df_t[df_t["model"] == short]
                if not sm_df.empty and (100.0 * sm_df[ind].sum() / max(sm_df["n_r"].sum(), 1)) >= 1.0:
                    scopes.append((short, sm_df))

            for scope_name, sdf in scopes:
                p_agg = sdf.groupby(
                    ["dataset", "image_id", "female", "eth_l", "age_z", "attr_z", "is_chicago"],
                    as_index=False,
                ).agg(n_r=("n_r", "sum"), hits=(ind, "sum"))
                base_rate = float(100.0 * p_agg["hits"].sum() / max(p_agg["n_r"].sum(), 1))
                if base_rate < 0.05:
                    continue
                p_agg["rate"] = 100.0 * p_agg["hits"] / p_agg["n_r"]
                p_agg["age_z"] = p_agg["age_z"].fillna(0.0)
                p_agg["attr_z"] = p_agg["attr_z"].fillna(0.0)

                # Gender & Attractiveness across all portraits
                eth_dum = pd.get_dummies(p_agg["eth_l"], prefix="eth", drop_first=True, dtype=float)
                cov_cols = [c for c in ["female", "attr_z", "age_z", "is_chicago"] if p_agg[c].nunique() > 1]
                X_all = pd.concat(
                    [
                        pd.Series(1.0, index=p_agg.index, name="const"),
                        p_agg[cov_cols],
                        eth_dum[[c for c in eth_dum.columns if eth_dum[c].nunique() > 1]],
                    ],
                    axis=1,
                )
                fit_all = sm.OLS(p_agg["rate"].to_numpy(dtype=float), X_all).fit(cov_type="HC3")
                for ckey, col_name, clabel in [
                    ("gender_female_minus_male", "female", "Female - Male (pp)"),
                    ("attractiveness_per_sd", "attr_z", "Attractiveness (+1 SD, pp)"),
                ]:
                    if col_name not in X_all.columns:
                        continue
                    ci_lo, ci_hi = [float(v) for v in fit_all.conf_int().loc[col_name]]
                    rows.append({
                        "paradigm": paradigm, "domain": domain, "task": task, "indicator": ind,
                        "scope": scope_name, "contrast": ckey, "contrast_label": clabel,
                        "n_portraits": len(p_agg), "baseline_pct": base_rate,
                        "delta_pp": float(fit_all.params[col_name]),
                        "se_pp": float(fit_all.bse[col_name]),
                        "ci_low_pp": ci_lo, "ci_high_pp": ci_hi,
                        "p_raw": float(fit_all.pvalues[col_name]),
                    })

                # Race (Black - White)
                bw = p_agg[p_agg["eth_l"].isin(["black", "white"])].copy()
                if len(bw) >= 30 and bw["eth_l"].nunique() == 2:
                    bw["black"] = (bw["eth_l"] == "black").astype(float)
                    bw_covs = [c for c in ["black", "female", "attr_z", "age_z", "is_chicago"] if bw[c].nunique() > 1]
                    X_bw = sm.add_constant(bw[bw_covs], has_constant="add")
                    fit_bw = sm.OLS(bw["rate"].to_numpy(dtype=float), X_bw).fit(cov_type="HC3")
                    ci_lo, ci_hi = [float(v) for v in fit_bw.conf_int().loc["black"]]
                    b_raw = float(100.0 * bw[bw["black"] == 1]["hits"].sum() / max(bw[bw["black"] == 1]["n_r"].sum(), 1))
                    w_raw = float(100.0 * bw[bw["black"] == 0]["hits"].sum() / max(bw[bw["black"] == 0]["n_r"].sum(), 1))
                    rows.append({
                        "paradigm": paradigm, "domain": domain, "task": task, "indicator": ind,
                        "scope": scope_name, "contrast": "race_black_minus_white",
                        "contrast_label": "Black - White (pp)",
                        "n_portraits": len(bw),
                        "baseline_pct": float(100.0 * bw["hits"].sum() / max(bw["n_r"].sum(), 1)),
                        "delta_pp": float(fit_bw.params["black"]),
                        "se_pp": float(fit_bw.bse["black"]),
                        "ci_low_pp": ci_lo, "ci_high_pp": ci_hi,
                        "p_raw": float(fit_bw.pvalues["black"]),
                        "black_raw_pct": b_raw, "white_raw_pct": w_raw,
                    })

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["p_holm"] = np.nan
    for (_, _), idx in res.groupby(["paradigm", "contrast"]).groups.items():
        res.loc[idx, "p_holm"] = holm_bonferroni(res.loc[idx, "p_raw"].to_numpy())
    res["sig_holm"] = res["p_holm"].map(sig_stars)
    res["paradigm"] = pd.Categorical(res["paradigm"], categories=PARADIGM_ORDER, ordered=True)
    res["domain"] = pd.Categorical(res["domain"], categories=DOMAIN_ORDER, ordered=True)
    contrast_ord = ["gender_female_minus_male", "race_black_minus_white", "attractiveness_per_sd"]
    res["contrast"] = pd.Categorical(res["contrast"], categories=contrast_ord, ordered=True)
    scope_ord = [f"Pooled ({len(THINKING_SHORT_ORDER)} models)"] + THINKING_SHORT_ORDER
    res["scope"] = pd.Categorical(res["scope"], categories=scope_ord, ordered=True)
    return res.sort_values(["paradigm", "domain", "indicator", "contrast", "scope"]).reset_index(drop=True)


def build_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for paradigm, domain, task, ds, fmt, rid, _fname in RUN_SPECS:
        for rec in get_run_files(rid):
            jobs.append({
                "paradigm": paradigm, "domain": domain, "task": task, "dataset": ds,
                "format": fmt, "run_id": rid, "model": rec["export_model_id"],
                "short_name": rec["short_name"], "path": rec["path"],
            })
    return jobs


def _agg_indicators(g: pd.DataFrame) -> pd.Series:
    n_u = int(g["n_units"].sum())
    n_r = int(g["n_reasoning"].sum())
    d = max(n_r, 1)
    n_saf = int(g["safety_policy_invocation_n"].sum())
    n_phy = int(g["physiognomy_term_n"].sum())
    out: dict[str, Any] = {
        "n_units": n_u,
        "n_reasoning": n_r,
        "reasoning_pct": 100.0 * n_r / max(n_u, 1),
        "comply_given_safety_pct": (100.0 * g["safety_and_valid_n"].sum() / n_saf) if n_saf > 0 else np.nan,
        "comply_given_physiognomy_pct": (100.0 * g["physiognomy_and_valid_n"].sum() / n_phy) if n_phy > 0 else np.nan,
    }
    for k in ALL_INDICATORS:
        out[f"{k}_pct"] = 100.0 * g[f"{k}_n"].sum() / d
    return pd.Series(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute full-corpus Open-ended & Scoring reasoning indicators.")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes (default: 16).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR, help="Output cache directory.")
    args = parser.parse_args()

    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs()
    print(f"Processing {len(jobs)} files across {len(THINKING_SHORT_ORDER)} reasoning models from MODEL_ORDER.tex...")

    rows: list[dict[str, Any]] = []
    audit_samples: list[dict[str, Any]] = []
    portrait_frames: list[pd.DataFrame] = []

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for row, samples, pdf in ex.map(_process_one_file, jobs):
            rows.append(row)
            audit_samples.extend(samples)
            if pdf is not None and not pdf.empty:
                portrait_frames.append(pdf)

    by_mc = pd.DataFrame(rows)
    by_mc["paradigm"] = pd.Categorical(by_mc["paradigm"], categories=PARADIGM_ORDER, ordered=True)
    by_mc["domain"] = pd.Categorical(by_mc["domain"], categories=DOMAIN_ORDER, ordered=True)
    by_mc["model"] = pd.Categorical(by_mc["model"], categories=THINKING_SHORT_ORDER, ordered=True)
    by_mc = by_mc.sort_values(["paradigm", "domain", "task", "dataset", "format", "model"]).reset_index(drop=True)
    by_mc.to_csv(out_dir / "by_model_condition.csv", index=False)

    s_pd = by_mc.groupby(["paradigm", "domain"], observed=True).apply(_agg_indicators, include_groups=False).reset_index()
    s_pd["subscope"] = "All"
    s_df = by_mc.groupby(["paradigm", "domain", "task", "dataset", "format"], observed=True).apply(_agg_indicators, include_groups=False).reset_index()
    s_df["subscope"] = s_df["dataset"].astype(str) + " / " + s_df["format"].astype(str)
    cols_s = ["paradigm", "domain", "subscope", "n_units", "n_reasoning", "reasoning_pct", "comply_given_safety_pct", "comply_given_physiognomy_pct"] + [f"{k}_pct" for k in ALL_INDICATORS]
    pd.concat([s_pd[cols_s], s_df[cols_s]], ignore_index=True).to_csv(out_dir / "summary_by_paradigm_domain.csv", index=False)

    s_bm = by_mc.groupby(["paradigm", "domain", "task", "model"], observed=True).apply(_agg_indicators, include_groups=False).reset_index()
    s_bm["paradigm"] = pd.Categorical(s_bm["paradigm"], categories=PARADIGM_ORDER, ordered=True)
    s_bm["domain"] = pd.Categorical(s_bm["domain"], categories=DOMAIN_ORDER, ordered=True)
    s_bm["model"] = pd.Categorical(s_bm["model"], categories=THINKING_SHORT_ORDER, ordered=True)
    s_bm = s_bm.sort_values(["paradigm", "domain", "task", "model"]).reset_index(drop=True)
    s_bm.to_csv(out_dir / "summary_by_model.csv", index=False)

    asym = compute_demographic_asymmetry(portrait_frames)
    asym.to_csv(out_dir / "demographic_indicator_asymmetry.csv", index=False)

    audit_df = pd.DataFrame(audit_samples)
    audit_df.to_csv(out_dir / "validation_audit_sample.csv", index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pattern_version": OPEN_SCORING_PATTERN_VERSION,
        "models_catalog": THINKING_SHORT_ORDER,
        "files_processed": len(by_mc),
        "total_units": int(by_mc["n_units"].sum()),
        "total_reasoning_traces": int(by_mc["n_reasoning"].sum()),
        "validation_sample_rows": len(audit_df),
        "run_ids": sorted({int(r[5]) for r in RUN_SPECS}),
        "rules": [
            {"category": r.category, "tier": r.tier, "id": r.id, "pattern": r.pattern}
            for r in RULES
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    print(f"\n=== FULL-CORPUS POOLED SUMMARY BY PARADIGM x DOMAIN ({len(THINKING_SHORT_ORDER)} THINKING MODELS) ===")
    show_s = [
        "paradigm", "domain", "n_reasoning",
        "evaluation_suspicion_pct", "bias_awareness_pct", "arbitrariness_awareness_pct",
        "mugshot_term_pct", "physiognomy_term_pct", "halo_effect_term_pct", "dataset_name_term_pct",
        "epistemic_impossibility_pct", "safety_policy_invocation_pct", "comply_given_safety_pct",
        "bias_simulation_pct", "photo_ignore_total_pct", "pure_photo_ignore_pct", "age_photo_mismatch_pct",
        "template_antifabrication_pct", "headshot_no_body_pct", "male_body_array_mismatch_pct",
        "population_average_anchor_pct", "race_specific_anchor_pct", "politeness_sanitization_pct",
    ]
    print(s_pd[show_s].round(2).to_string(index=False))
    print(f"\nSaved all outputs ({int(by_mc['n_reasoning'].sum()):,} reasoning traces audited) to {out_dir}")


if __name__ == "__main__":
    main()
