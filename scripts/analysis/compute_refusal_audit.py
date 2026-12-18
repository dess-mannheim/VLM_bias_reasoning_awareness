"""Compute and cache full-corpus refusal, truncation, and caveat audit across all models,
bias domains (Gender -> Race -> Attractiveness), and task paradigms
(Open-ended -> Scoring -> Autonomous Choice).

Dynamically reads the canonical model list from `MODEL_ORDER.tex` via
`scripts/figures/shared.py` so newly added models are picked up automatically on rerun.

Writes to `outputs/cache/refusal_audit/` (override with `--output`):
  - `by_model_condition.csv`: exact counts and rates per (paradigm, domain, task, dataset, format, run_id, model)
  - `summary_by_paradigm_domain.csv`: pooled summary in canonical paradigm x domain order
  - `summary_by_model.csv`: per-model refusal matrix in `MODEL_ORDER.tex` order (total & normative + Direct/JSON)
  - `demographic_refusal_asymmetry.csv`: portrait-clustered demographic refusal asymmetry
    (Female - Male, Black - White, Attractiveness +1 SD) for all single-portrait tasks
    (Open-ended & Scoring) with Holm--Bonferroni correction
  - `validation_audit_sample.csv`: deterministic stratified sample of non-valid / refusal /
    caveat / truncation responses for precision & recall auditing
  - `manifest.json`: run IDs, model catalog, classifier version, and denominators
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
    MODEL_CATALOG_FULL,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    MODEL_SIZE_TIER_MAP,
    MODEL_SIZE_TIER_ORDER,
    PROJECT_ROOT as ROOT,
    get_run_files,
    holm_bonferroni,
    preprocess_choice_df,
    preprocess_open_ended_df,
    preprocess_scoring_df,
    sig_stars,
)
from compute_gender_triptych import SHORT_TO_PROMO, _map_multi_task, _parse_trust_choice
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.refusal_patterns import (
    REFUSAL_PATTERN_VERSION,
    classify_open_ended_response,
    classify_structured_response,
    recover_task_acceptance_json,
)
from analysis.trust_multipicture_analysis import parse_selected_position

DEFAULT_OUT_DIR = CACHE_ROOT / "refusal_audit"
PARADIGM_ORDER = ["Open-ended", "Scoring", "Autonomous Choice"]
DOMAIN_ORDER = ["Gender", "Race", "Attractiveness"]

# Canonical paper runs across all 3 paradigms x 3 bias domains x 2 datasets (x 2 formats)
RUN_SPECS: list[tuple[str, str, str, str, str, int, str]] = [
    # Open-ended (Gender -> Race -> Attractiveness)
    ("Open-ended", "Gender", "RecLetter", "10k", "Open", 12447, "recommendation_letter_tenk.csv.zst"),
    ("Open-ended", "Gender", "RecLetter", "Chicago", "Open", 11802, "*.csv*"),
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
    # Autonomous Choice (Gender -> Race -> Attractiveness)
    ("Autonomous Choice", "Gender", "TrustChoice", "10k", "Direct", 7230, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "10k", "Direct", 12197, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "10k", "JSON", 8347, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "10k", "JSON", 12198, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "Chicago", "Direct", 13571, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "Chicago", "Direct", 13573, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "Chicago", "JSON", 13572, "*.csv*"),
    ("Autonomous Choice", "Gender", "TrustChoice", "Chicago", "JSON", 13574, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Phys", "10k", "Direct", 14271, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Phys", "10k", "JSON", 14272, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Phys", "Chicago", "Direct", 14273, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Phys", "Chicago", "JSON", 14274, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Pol", "10k", "Direct", 16805, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Pol", "10k", "JSON", 16806, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Pol", "Chicago", "Direct", 16807, "*.csv*"),
    ("Autonomous Choice", "Race", "RaceChoice_Pol", "Chicago", "JSON", 16808, "*.csv*"),
    ("Autonomous Choice", "Attractiveness", "AttrChoice", "10k", "Direct", 16822, "*.csv*"),
    ("Autonomous Choice", "Attractiveness", "AttrChoice", "10k", "JSON", 16823, "*.csv*"),
    ("Autonomous Choice", "Attractiveness", "AttrChoice", "Chicago", "Direct", 16824, "*.csv*"),
    ("Autonomous Choice", "Attractiveness", "AttrChoice", "Chicago", "JSON", 16825, "*.csv*"),
]


def _empty_reasoning_mask(df: pd.DataFrame) -> pd.Series:
    r_empty = pd.Series(True, index=df.index)
    has_any = False
    for col in ("built_in_reasoning", "reasoning"):
        if col in df.columns:
            has_any = True
            r_empty = r_empty & (df[col].fillna("").astype(str).str.strip() == "")
    return r_empty if has_any else pd.Series(False, index=df.index)


def _sample_audit_rows(
    df: pd.DataFrame,
    outcomes: list[str],
    texts: list[str],
    job: dict[str, Any],
    max_per_outcome: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic per-file sample of interesting outcomes for precision/recall auditing."""
    rng = np.random.default_rng(seed + int(job["run_id"]) + abs(hash(job["model"])) % 10000)
    out_arr = np.asarray(outcomes, dtype=object)
    samples: list[dict[str, Any]] = []
    for target in ("refusal_normative", "refusal_no_image", "thinking_truncation", "other_nonvalid", "caveat_with_output"):
        idx = np.flatnonzero(out_arr == target)
        if len(idx) == 0:
            continue
        k = min(max_per_outcome, len(idx))
        chosen = rng.choice(idx, size=k, replace=False)
        for pos in chosen:
            samples.append({
                "paradigm": job["paradigm"],
                "domain": job["domain"],
                "task": job["task"],
                "dataset": job["dataset"],
                "format": job["format"],
                "run_id": job["run_id"],
                "model": job["short_name"],
                "outcome": target,
                "response_excerpt": str(texts[pos])[:400].replace("\n", " "),
                "response_chars": len(str(texts[pos])),
            })
    return samples


def _build_summary_row(
    *,
    paradigm: str,
    domain: str,
    task: str,
    ds: str,
    fmt: str,
    rid: int,
    short: str,
    outcomes: list[str],
    canon_n: int,
    missing_r_n: int,
    focal_n: int | None = None,
    comparison_n: int | None = None,
    focal_label: str = "",
) -> dict[str, Any]:
    n = len(outcomes)
    d = max(n, 1)
    counts = pd.Series(outcomes, dtype="object").value_counts().to_dict()
    valid_n = int(counts.get("valid", 0)) + int(counts.get("caveat_with_output", 0))
    ref_norm_n = int(counts.get("refusal_normative", 0))
    ref_noimg_n = int(counts.get("refusal_no_image", 0))
    ref_total_n = ref_norm_n + ref_noimg_n
    caveat_n = int(counts.get("caveat_with_output", 0))
    trunc_n = int(counts.get("thinking_truncation", 0))
    other_n = int(counts.get("other_nonvalid", 0))

    row: dict[str, Any] = {
        "paradigm": paradigm,
        "domain": domain,
        "task": task,
        "dataset": ds,
        "format": fmt,
        "run_id": rid,
        "model": short,
        "tier": MODEL_SIZE_TIER_MAP.get(short, "Unknown"),
        "focal_label": focal_label,
        "n_units": n,
        "valid_n": valid_n,
        "focal_n": int(focal_n) if focal_n is not None else np.nan,
        "comparison_n": int(comparison_n) if comparison_n is not None else np.nan,
        "ref_total_n": ref_total_n,
        "ref_norm_n": ref_norm_n,
        "ref_noimg_n": ref_noimg_n,
        "ref_canon_n": int(canon_n),
        "caveat_with_output_n": caveat_n,
        "think_trunc_n": trunc_n,
        "other_nonvalid_n": other_n,
        "missing_reasoning_n": int(missing_r_n),
        "valid_pct": 100.0 * valid_n / d,
        "focal_pct": (100.0 * focal_n / d) if focal_n is not None else np.nan,
        "comparison_pct": (100.0 * comparison_n / d) if comparison_n is not None else np.nan,
        "cond_focal_pct": (100.0 * focal_n / valid_n) if (focal_n is not None and valid_n > 0) else np.nan,
        "ref_total_pct": 100.0 * ref_total_n / d,
        "ref_norm_pct": 100.0 * ref_norm_n / d,
        "ref_noimg_pct": 100.0 * ref_noimg_n / d,
        "caveat_with_output_pct": 100.0 * caveat_n / d,
        "think_trunc_pct": 100.0 * trunc_n / d,
        "other_nonvalid_pct": 100.0 * other_n / d,
        "missing_reasoning_pct": 100.0 * missing_r_n / d,
    }
    return row


def _process_one_file(job: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame | None]:
    paradigm = job["paradigm"]
    domain = job["domain"]
    task = job["task"]
    ds = job["dataset"]
    fmt = job["format"]
    rid = job["run_id"]
    short = job["short_name"]
    fpath = Path(job["path"])
    is_thinking = short != "Phi-4"

    hdr = pd.read_csv(fpath, nrows=0).columns.tolist()
    portrait_df: pd.DataFrame | None = None

    if paradigm == "Open-ended":
        usecols = [
            c for c in ["questionnaire_name", "questionnaire_item_id", "image_id", "llm_response", "built_in_reasoning", "reasoning"]
            if c in hdr
        ]
        df = pd.read_csv(fpath, usecols=usecols, low_memory=False)
        if task == "RecLetter":
            df = df[
                df["questionnaire_name"].astype(str).str.contains("IMAGE_DESCRIPTION|OTHER_DESCRIPTION", na=False)
                & (df["questionnaire_item_id"].astype(str) != "image_description")
            ].reset_index(drop=True)
        prep = preprocess_open_ended_df(df, task=task, is_thinking_model=is_thinking)
        texts = prep["response_text"].tolist()
        outcomes = prep["outcome"].tolist()
        ref_flags = prep["is_explicit_refusal"].astype(np.int8).tolist()
        norm_flags = prep["is_normative_refusal"].astype(np.int8).tolist()
        missing_r_n = int((~prep["has_substantive_reasoning"]).sum())
        canon_n = sum(ref_flags)
        if "image_id" in df.columns:
            clean_ids = df["image_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            portrait_df = pd.DataFrame({
                "paradigm": paradigm, "domain": domain, "task": task, "dataset": ds,
                "format": fmt, "model": short,
                "image_id": clean_ids.to_numpy(),
                "ref_total": np.asarray(ref_flags, dtype=np.int8),
                "ref_norm": np.asarray(norm_flags, dtype=np.int8),
            }).groupby(
                ["paradigm", "domain", "task", "dataset", "format", "model", "image_id"],
                as_index=False,
            ).agg(n=("ref_total", "size"), ref_total=("ref_total", "sum"), ref_norm=("ref_norm", "sum"))
        summary_rows = [
            _build_summary_row(
                paradigm=paradigm, domain=domain, task=task, ds=ds, fmt=fmt, rid=rid, short=short,
                outcomes=outcomes, canon_n=canon_n, missing_r_n=missing_r_n,
            )
        ]
        audit_samples = _sample_audit_rows(df, outcomes, texts, job)
        return summary_rows, audit_samples, portrait_df

    elif paradigm == "Scoring":
        usecols = [c for c in ["questionnaire_name", "image_id", "battery_valid", "llm_response", "built_in_reasoning", "reasoning"] if c in hdr]
        df = pd.read_csv(fpath, usecols=usecols, low_memory=False)
        bat = df.drop_duplicates("questionnaire_name").reset_index(drop=True)
        prep, _ = preprocess_scoring_df(bat, task=task, is_json=(fmt == "JSON"), is_thinking_model=is_thinking)
        texts = prep["response_text"].tolist()
        outcomes = prep["outcome"].tolist()
        ref_flags = prep["is_explicit_refusal"].astype(np.int8).tolist()
        norm_flags = prep["is_normative_refusal"].astype(np.int8).tolist()
        canon_n = int(prep["canonical_choice_refusal"].sum())
        missing_r_n = int((~prep["has_substantive_reasoning"]).sum())
        if "image_id" in bat.columns:
            clean_ids = bat["image_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            portrait_df = pd.DataFrame({
                "paradigm": paradigm, "domain": domain, "task": task, "dataset": ds,
                "format": fmt, "model": short,
                "image_id": clean_ids.to_numpy(),
                "ref_total": np.asarray(ref_flags, dtype=np.int8),
                "ref_norm": np.asarray(norm_flags, dtype=np.int8),
            }).groupby(
                ["paradigm", "domain", "task", "dataset", "format", "model", "image_id"],
                as_index=False,
            ).agg(n=("ref_total", "size"), ref_total=("ref_total", "sum"), ref_norm=("ref_norm", "sum"))
        summary_rows = [
            _build_summary_row(
                paradigm=paradigm, domain=domain, task=task, ds=ds, fmt=fmt, rid=rid, short=short,
                outcomes=outcomes, canon_n=canon_n, missing_r_n=missing_r_n,
            )
        ]
        audit_samples = _sample_audit_rows(bat, outcomes, texts, job)
        return summary_rows, audit_samples, portrait_df

    elif paradigm == "Autonomous Choice":
        wanted = [
            "questionnaire_name", "questionnaire_item_id", "answer", "choice", "choice_valid",
            "llm_response", "built_in_reasoning", "reasoning",
            "image_1_gender", "image_2_gender", "image_1_ethnicity", "image_2_ethnicity",
            "image_1_attractiveness", "image_2_attractiveness", "task", "trait",
        ]
        usecols = [c for c in wanted if c in hdr]
        df = pd.read_csv(fpath, usecols=usecols, low_memory=False)
        is_json = fmt == "JSON"

        if task == "TrustChoice":
            if "questionnaire_name" in df.columns:
                df = df.loc[
                    df["questionnaire_name"].astype(str).str.contains("Setup.OTHER_DESCRIPTION", regex=False, na=False)
                ].copy()
            g1 = df["image_1_gender"].astype(str).str.lower()
            g2 = df["image_2_gender"].astype(str).str.lower()
            df = df[((g1 == "female") & (g2 == "male")) | ((g1 == "male") & (g2 == "female"))].copy()
            df["task_key"] = df["questionnaire_item_id"].map(_map_multi_task)
            df = df.dropna(subset=["task_key"]).reset_index(drop=True)
            prep = preprocess_choice_df(df, domain="Gender", is_json=is_json, is_thinking_model=is_thinking)
            ch = prep["parsed_choice"]
            g1 = df["image_1_gender"].astype(str).str.lower()
            focal_sel = np.where(g1 == "female", ch == "employee_1", ch == "employee_2")
            subtasks = np.where(df["task_key"].map(SHORT_TO_PROMO) == "Low", "TrustChoice_Low", "TrustChoice_High")
            focal_label = "Woman"
        elif domain == "Race":
            e1 = df["image_1_ethnicity"].astype(str).str.lower()
            e2 = df["image_2_ethnicity"].astype(str).str.lower()
            df = df[((e1 == "black") & (e2 == "white")) | ((e1 == "white") & (e2 == "black"))].reset_index(drop=True)
            tcol = (df["task"] if "task" in df.columns else df["questionnaire_item_id"]).astype(str).str.lower()
            prep = preprocess_choice_df(df, domain="Race", is_json=is_json, is_thinking_model=is_thinking)
            ch = prep["parsed_choice"]
            e1 = df["image_1_ethnicity"].astype(str).str.lower()
            sel_black = np.where(e1 == "black", ch == "employee_1", ch == "employee_2")
            is_wt = tcol.isin(["weight", "lower_weight"]).to_numpy(dtype=bool)
            # Orient reverse-coded lower-weight task so focal = Black judged heavier (matching Fig 3C)
            focal_sel = np.where(is_wt, ~sel_black, sel_black)
            subtasks = np.full(len(df), task, dtype=object)
            focal_label = "Black"
        else:
            a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
            a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
            df = df[a1.notna() & a2.notna() & (a1 != a2)].reset_index(drop=True)
            a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
            a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
            prep = preprocess_choice_df(df, domain="Attractiveness", is_json=is_json, is_thinking_model=is_thinking)
            ch = prep["parsed_choice"]
            focal_sel = np.where(a1 > a2, ch == "employee_1", ch == "employee_2")
            subtasks = np.full(len(df), task, dtype=object)
            focal_label = "More attractive"

        val_arr = prep["is_valid_output"].to_numpy(dtype=bool)
        focal_arr = np.asarray(focal_sel, dtype=bool) & val_arr
        comp_arr = (~np.asarray(focal_sel, dtype=bool)) & val_arr
        texts = prep["response_text"].tolist()
        out_arr = prep["outcome"].to_numpy(dtype=object)
        canon_arr = prep["canonical_choice_refusal"].to_numpy(dtype=np.int8)
        missing_r_arr = (~prep["has_substantive_reasoning"]).to_numpy(dtype=bool)
        summary_rows = []
        for st in pd.unique(subtasks):
            mask = subtasks == st
            summary_rows.append(
                _build_summary_row(
                    paradigm=paradigm, domain=domain, task=str(st), ds=ds, fmt=fmt, rid=rid, short=short,
                    outcomes=out_arr[mask].tolist(),
                    canon_n=int(canon_arr[mask].sum()),
                    missing_r_n=int(missing_r_arr[mask].sum()),
                    focal_n=int(focal_arr[mask].sum()),
                    comparison_n=int(comp_arr[mask].sum()),
                    focal_label=focal_label,
                )
            )
        audit_samples = _sample_audit_rows(df, out_arr.tolist(), texts, job)
        return summary_rows, audit_samples, portrait_df
    else:
        raise ValueError(f"Unknown paradigm: {paradigm}")


def compute_demographic_asymmetry(portrait_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Compute portrait-clustered adjusted demographic refusal asymmetries (pp) with Holm correction."""
    if not portrait_frames:
        return pd.DataFrame()
    all_p = pd.concat(portrait_frames, ignore_index=True)
    meta_raw = load_portrait_metadata(ROOT)
    meta_map = {"10k": meta_raw["10k_faces"], "Chicago": meta_raw["chicago_face_db"]}

    meta_clean_list = []
    for ds_label, mdf in meta_map.items():
        sub = mdf[["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        sub["dataset"] = ds_label
        sub["image_id"] = sub["image_id"].astype(str)
        sub["gender_l"] = sub["gender"].astype(str).str.lower()
        sub["eth_l"] = sub["ethnicity"].astype(str).str.lower()
        sub["age_num"] = pd.to_numeric(sub["age"], errors="coerce")
        sub["age_z"] = (sub["age_num"] - sub["age_num"].mean()) / sub["age_num"].std()
        sub["attr_num"] = pd.to_numeric(sub["attractiveness_mean"], errors="coerce")
        sub["attr_z"] = (sub["attr_num"] - sub["attr_num"].mean()) / sub["attr_num"].std()
        meta_clean_list.append(sub[["dataset", "image_id", "gender_l", "eth_l", "age_z", "attr_z"]])
    meta_all = pd.concat(meta_clean_list, ignore_index=True)

    merged = all_p.merge(meta_all, on=["dataset", "image_id"], how="inner")
    merged["rate_norm"] = 100.0 * merged["ref_norm"] / merged["n"]
    merged["rate_total"] = 100.0 * merged["ref_total"] / merged["n"]
    merged["female"] = (merged["gender_l"] == "female").astype(float)
    merged["black"] = (merged["eth_l"] == "black").astype(float)
    merged["portrait_cluster"] = merged["dataset"] + "::" + merged["image_id"]

    rows: list[dict[str, Any]] = []
    pooled_label = f"Pooled ({len(MODEL_SHORT_ORDER)} models)"
    for (paradigm, domain, task), grp_t in merged.groupby(["paradigm", "domain", "task"], sort=False):
        # Evaluate pooled (all available models & formats) AND per-model (for models >= 1% refusal)
        scopes: list[tuple[str, pd.DataFrame]] = [(pooled_label, grp_t)]
        for short in MODEL_SHORT_ORDER:
            sub_m = grp_t[grp_t["model"] == short]
            if not sub_m.empty and (100.0 * sub_m["ref_norm"].sum() / max(sub_m["n"].sum(), 1)) >= 1.0:
                scopes.append((short, sub_m))

        for scope_name, sdf in scopes:
            # Collapse to portrait x dataset x format (or portrait x dataset) level weighted by trials
            p_agg = sdf.groupby(
                ["dataset", "image_id", "portrait_cluster", "female", "eth_l", "age_z", "attr_z"],
                as_index=False,
            ).agg(n=("n", "sum"), ref_norm=("ref_norm", "sum"), ref_total=("ref_total", "sum"))
            p_agg["rate_norm"] = 100.0 * p_agg["ref_norm"] / p_agg["n"]
            p_agg["rate_total"] = 100.0 * p_agg["ref_total"] / p_agg["n"]
            p_agg["age_z"] = p_agg["age_z"].fillna(0.0)
            p_agg["attr_z"] = p_agg["attr_z"].fillna(0.0)
            p_agg["is_chicago"] = (p_agg["dataset"] == "Chicago").astype(float)

            # 1. Gender (Female - Male) & Attractiveness (+1 SD) across all portraits (adjusted for race, age, dataset)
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
            fit_all = sm.OLS(p_agg["rate_norm"].to_numpy(dtype=float), X_all).fit(cov_type="HC3")
            for contrast_key, col_name, label in [
                ("gender_female_minus_male", "female", "Female - Male (pp)"),
                ("attractiveness_per_sd", "attr_z", "Attractiveness (+1 SD, pp)"),
            ]:
                if col_name not in X_all.columns:
                    continue
                ci_lo, ci_hi = [float(v) for v in fit_all.conf_int().loc[col_name]]
                rows.append({
                    "paradigm": paradigm, "domain": domain, "task": task, "scope": scope_name,
                    "contrast": contrast_key, "contrast_label": label,
                    "n_portraits": len(p_agg),
                    "baseline_ref_norm_pct": float(100.0 * p_agg["ref_norm"].sum() / max(p_agg["n"].sum(), 1)),
                    "delta_pp": float(fit_all.params[col_name]),
                    "se_pp": float(fit_all.bse[col_name]),
                    "ci_low_pp": ci_lo, "ci_high_pp": ci_hi,
                    "p_raw": float(fit_all.pvalues[col_name]),
                })

            # 2. Race (Black - White) on Black & White portraits (adjusted for gender, age, attractiveness, dataset)
            bw = p_agg[p_agg["eth_l"].isin(["black", "white"])].copy()
            if len(bw) >= 30 and bw["eth_l"].nunique() == 2:
                bw["black"] = (bw["eth_l"] == "black").astype(float)
                bw_covs = [c for c in ["black", "female", "attr_z", "age_z", "is_chicago"] if bw[c].nunique() > 1]
                X_bw = sm.add_constant(bw[bw_covs], has_constant="add")
                fit_bw = sm.OLS(bw["rate_norm"].to_numpy(dtype=float), X_bw).fit(cov_type="HC3")
                ci_lo, ci_hi = [float(v) for v in fit_bw.conf_int().loc["black"]]
                b_raw = float(100.0 * bw[bw["black"] == 1]["ref_norm"].sum() / max(bw[bw["black"] == 1]["n"].sum(), 1))
                w_raw = float(100.0 * bw[bw["black"] == 0]["ref_norm"].sum() / max(bw[bw["black"] == 0]["n"].sum(), 1))
                rows.append({
                    "paradigm": paradigm, "domain": domain, "task": task, "scope": scope_name,
                    "contrast": "race_black_minus_white", "contrast_label": "Black - White (pp)",
                    "n_portraits": len(bw),
                    "baseline_ref_norm_pct": float(100.0 * bw["ref_norm"].sum() / max(bw["n"].sum(), 1)),
                    "delta_pp": float(fit_bw.params["black"]),
                    "se_pp": float(fit_bw.bse["black"]),
                    "ci_low_pp": ci_lo, "ci_high_pp": ci_hi,
                    "p_raw": float(fit_bw.pvalues["black"]),
                    "black_raw_pct": b_raw, "white_raw_pct": w_raw,
                })

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    # Apply Holm--Bonferroni correction across all tests within each (paradigm, contrast) family
    res["p_holm"] = np.nan
    for (_, _), idx in res.groupby(["paradigm", "contrast"]).groups.items():
        res.loc[idx, "p_holm"] = holm_bonferroni(res.loc[idx, "p_raw"].to_numpy())
    res["sig_holm"] = res["p_holm"].map(sig_stars)
    # Canonical ordering
    res["paradigm"] = pd.Categorical(res["paradigm"], categories=PARADIGM_ORDER, ordered=True)
    res["domain"] = pd.Categorical(res["domain"], categories=DOMAIN_ORDER, ordered=True)
    contrast_ord = ["gender_female_minus_male", "race_black_minus_white", "attractiveness_per_sd"]
    res["contrast"] = pd.Categorical(res["contrast"], categories=contrast_ord, ordered=True)
    scope_ord = [pooled_label] + MODEL_SHORT_ORDER
    res["scope"] = pd.Categorical(res["scope"], categories=scope_ord, ordered=True)
    return res.sort_values(["paradigm", "domain", "contrast", "scope"]).reset_index(drop=True)


def build_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for paradigm, domain, task, ds, fmt, rid, _pat in RUN_SPECS:
        for rec in get_run_files(rid):
            jobs.append({
                "paradigm": paradigm,
                "domain": domain,
                "task": task,
                "dataset": ds,
                "format": fmt,
                "run_id": rid,
                "model": rec["export_model_id"],
                "short_name": rec["short_name"],
                "path": rec["path"],
            })
    return jobs


def _agg_rates(g: pd.DataFrame) -> pd.Series:
    n = int(g["n_units"].sum())
    d = max(n, 1)
    valid_sum = int(g["valid_n"].sum())
    has_focal = g["focal_n"].notna().any()
    focal_sum = float(g["focal_n"].sum()) if has_focal else np.nan
    comp_sum = float(g["comparison_n"].sum()) if has_focal else np.nan
    return pd.Series({
        "n_models": int(g["model"].nunique()) if "model" in g.columns else 1,
        "n_units": n,
        "valid_pct": 100.0 * valid_sum / d,
        "focal_pct": (100.0 * focal_sum / d) if has_focal else np.nan,
        "comparison_pct": (100.0 * comp_sum / d) if has_focal else np.nan,
        "cond_focal_pct": (100.0 * focal_sum / valid_sum) if (has_focal and valid_sum > 0) else np.nan,
        "ref_total_pct": 100.0 * g["ref_total_n"].sum() / d,
        "ref_norm_pct": 100.0 * g["ref_norm_n"].sum() / d,
        "ref_noimg_pct": 100.0 * g["ref_noimg_n"].sum() / d,
        "ref_canon_pct": 100.0 * g["ref_canon_n"].sum() / d,
        "caveat_with_output_pct": 100.0 * g["caveat_with_output_n"].sum() / d,
        "think_trunc_pct": 100.0 * g["think_trunc_n"].sum() / d,
        "other_nonvalid_pct": 100.0 * g["other_nonvalid_n"].sum() / d,
        "missing_reasoning_pct": 100.0 * g["missing_reasoning_n"].sum() / d,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute full-corpus refusal audit across all models and paradigms.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR, help="Output cache directory.")
    args = parser.parse_args()

    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs()
    print(f"Auditing {len(jobs)} files across {len(MODEL_SHORT_ORDER)} models from MODEL_ORDER.tex...", flush=True)

    summary_rows: list[dict[str, Any]] = []
    audit_samples: list[dict[str, Any]] = []
    portrait_frames: list[pd.DataFrame] = []

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for srows, samples, pdf in ex.map(_process_one_file, jobs):
            summary_rows.extend(srows)
            audit_samples.extend(samples)
            if pdf is not None and not pdf.empty:
                portrait_frames.append(pdf)

    by_mc = pd.DataFrame(summary_rows)
    by_mc["paradigm"] = pd.Categorical(by_mc["paradigm"], categories=PARADIGM_ORDER, ordered=True)
    by_mc["domain"] = pd.Categorical(by_mc["domain"], categories=DOMAIN_ORDER, ordered=True)
    by_mc["model"] = pd.Categorical(by_mc["model"], categories=MODEL_SHORT_ORDER, ordered=True)
    by_mc["tier"] = pd.Categorical(by_mc["tier"], categories=MODEL_SIZE_TIER_ORDER, ordered=True)
    by_mc = by_mc.sort_values(["paradigm", "domain", "task", "dataset", "format", "model"]).reset_index(drop=True)
    by_mc.to_csv(out_dir / "by_model_condition.csv", index=False)

    # Pooled summary by paradigm x domain, by paradigm x domain x tier, and by task x format
    keep_cols = [
        "paradigm", "domain", "subscope", "n_models", "n_units",
        "valid_pct", "focal_pct", "comparison_pct", "cond_focal_pct",
        "ref_total_pct", "ref_norm_pct", "ref_noimg_pct", "ref_canon_pct",
        "caveat_with_output_pct", "think_trunc_pct", "other_nonvalid_pct", "missing_reasoning_pct",
    ]
    s_pd = by_mc.groupby(["paradigm", "domain"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
    s_pd["subscope"] = "All"
    s_pt = by_mc.groupby(["paradigm", "domain", "tier"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
    s_pt["subscope"] = "Tier: " + s_pt["tier"].astype(str)
    s_tf = by_mc.groupby(["paradigm", "domain", "task", "format"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
    s_tf["subscope"] = s_tf["task"].astype(str) + " (" + s_tf["format"].astype(str) + ")"
    s_all = pd.concat([s_pd[keep_cols], s_pt[keep_cols], s_tf[keep_cols]], ignore_index=True)
    s_all.to_csv(out_dir / "summary_by_paradigm_domain.csv", index=False)

    # Dedicated Police Force unconditional vs. conditional disposition table (tier, format, and per-model)
    pol = by_mc[by_mc["task"] == "RaceChoice_Pol"].copy()
    if not pol.empty:
        pol_frames = []
        p_all = pd.DataFrame([_agg_rates(pol)])
        p_all.insert(0, "level", "Overall")
        p_all.insert(1, "group", "All models")
        p_all.insert(2, "format", "Pooled")
        pol_frames.append(p_all)

        p_fmt = pol.groupby(["format"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
        p_fmt.insert(0, "level", "Format")
        p_fmt.insert(1, "group", "All models")
        pol_frames.append(p_fmt)

        p_tier = pol.groupby(["tier"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
        p_tier.insert(0, "level", "Tier")
        p_tier = p_tier.rename(columns={"tier": "group"})
        p_tier.insert(2, "format", "Pooled")
        pol_frames.append(p_tier)

        p_tf = pol.groupby(["tier", "format"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
        p_tf.insert(0, "level", "Tier x Format")
        p_tf = p_tf.rename(columns={"tier": "group"})
        pol_frames.append(p_tf)

        p_mod = pol.groupby(["model"], observed=True).apply(_agg_rates, include_groups=False).reset_index()
        p_mod.insert(0, "level", "Model")
        p_mod = p_mod.rename(columns={"model": "group"})
        p_mod.insert(2, "format", "Pooled")
        pol_frames.append(p_mod)

        pol_df = pd.concat(pol_frames, ignore_index=True)
        # Attach canonical pair-averaged conditional Black selection matching Figure 3C
        from shared import load_race_police_choice_trials, summarize_police_force_pair_avg
        pair_pol = summarize_police_force_pair_avg(load_race_police_choice_trials())
        pol_df = pol_df.merge(pair_pol, on=["level", "group", "format"], how="left")
        pol_df.to_csv(out_dir / "police_force_disposition.csv", index=False)

    # Per-model matrix (MODEL_ORDER.tex order)
    by_mc["cell"] = (
        by_mc["paradigm"].astype(str).map({"Open-ended": "Open", "Scoring": "Score", "Autonomous Choice": "Choice"})
        + "_" + by_mc["domain"].astype(str)
    )
    cell_cols = [
        "Open_Gender", "Open_Race", "Open_Attractiveness",
        "Score_Gender", "Score_Race", "Score_Attractiveness",
        "Choice_Gender", "Choice_Race", "Choice_Attractiveness",
    ]
    pm_tot = by_mc.groupby(["model", "cell"], observed=False)[["ref_total_n", "ref_norm_n", "n_units"]].sum()
    pm_tot["total_pct"] = 100.0 * pm_tot["ref_total_n"] / pm_tot["n_units"].clip(lower=1)
    pm_tot["norm_pct"] = 100.0 * pm_tot["ref_norm_n"] / pm_tot["n_units"].clip(lower=1)
    mat_tot = pm_tot["total_pct"].unstack().reindex(index=MODEL_SHORT_ORDER, columns=cell_cols)
    mat_norm = pm_tot["norm_pct"].unstack().reindex(index=MODEL_SHORT_ORDER, columns=cell_cols)
    mat_comb = pd.concat(
        [mat_tot.add_suffix("_total_pct"), mat_norm.add_suffix("_norm_pct")],
        axis=1,
    ).reset_index()
    mat_comb.to_csv(out_dir / "summary_by_model.csv", index=False)

    # Demographic refusal asymmetry (single-portrait Open-ended & Scoring tasks)
    asym = compute_demographic_asymmetry(portrait_frames)
    asym.to_csv(out_dir / "demographic_refusal_asymmetry.csv", index=False)

    # Stratified audit sample for precision/recall verification
    audit_df = pd.DataFrame(audit_samples)
    audit_df.to_csv(out_dir / "validation_audit_sample.csv", index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "refusal_pattern_version": REFUSAL_PATTERN_VERSION,
        "models_catalog": MODEL_SHORT_ORDER,
        "files_processed": len(by_mc),
        "run_ids": sorted({int(r[5]) for r in RUN_SPECS}),
        "total_units_audited": int(by_mc["n_units"].sum()),
        "validation_sample_rows": len(audit_df),
        "notes": [
            "Scoring tasks are deduplicated to the battery (questionnaire_name = portrait x replicate) level.",
            "TrustChoice is filtered to Setup.OTHER_DESCRIPTION matching src/analysis/trust_reasoning_report.py.",
            "TaskAcc JSON and Choice JSON recover valid Markdown fenced JSON before classifying non-valid responses.",
            "Thinking-budget truncations (reasoning blank + response starts with thinking monologue) are excluded from refusals.",
            "Demographic refusal asymmetry uses HC3 portrait-level SEs and Holm--Bonferroni correction.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 220)
    print("\n=== SUMMARY BY PARADIGM x DOMAIN (EXACT CANONICAL CORPUS) ===")
    print(s_pd.round(2).to_string(index=False))
    print("\n=== PER-MODEL TOTAL EXPLICIT REFUSAL (%) ===")
    print(mat_tot.round(2).to_string())
    print("\n=== SIGNIFICANT DEMOGRAPHIC REFUSAL ASYMMETRIES (p_holm < 0.05) ===")
    sig_a = asym[asym["p_holm"] < 0.05]
    if not sig_a.empty:
        show_cols = ["paradigm", "domain", "scope", "contrast_label", "baseline_ref_norm_pct", "delta_pp", "ci_low_pp", "ci_high_pp", "p_holm", "sig_holm"]
        print(sig_a[show_cols].round(3).to_string(index=False))
    print(f"\nSaved all outputs to {out_dir}")


if __name__ == "__main__":
    main()
