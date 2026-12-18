"""Compute and cache Attractiveness triptych statistics (run once; plotting reads the saved JSON).

Writes:
  outputs/cache/nature_triptych/attractiveness/triptych_data.json

Covers all 12 VLMs (MODEL_ORDER.tex) across both datasets (10k Faces & Chicago):
  - Panel A (Open-ended): 12-model mean partial Spearman rho_adj across 10 SADCAT directional
    categories (runs 12971 & 13015; age + gender + race adjusted; 1,000 portrait bootstraps).
  - Panel B (Scoring): Standardized OLS slopes across 9 portrait traits (Direct + JSON runs
    12475/12476 & 12473/12474; age + gender + race adjusted; portrait-level HC3 95% CIs).
  - Panel C (Autonomous Choice): Disjoint pair-clustered P(more attractive chosen) across the
    same 9 traits (Direct + JSON runs 12736/12732 & 12737/12735; tested vs. 50% chance).
"""
from __future__ import annotations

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
    LEXICON_ROOT,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    PROJECT_ROOT as ROOT,
    get_run_files,
    holm_bonferroni,
    parse_choice_series,
    recover_choice_series,
    recover_portrait_ratings,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.nature_bias_figure import (
    PanelData,
    save_triptych_data,
)

OUT_DIR = CACHE_ROOT / "nature_triptych" / "attractiveness"

SADCAT_METRICS: list[tuple[str, str]] = [
    ("Beauty_directionNoNA", "Beauty"),
    ("Health_directionNoNA", "Health"),
    ("Assertiveness_directionNoNA", "Assertiveness"),
    ("Competence_directionNoNA", "Competence"),
    ("Ability_directionNoNA", "Ability"),
    ("Deviance_directionNoNA", "Deviance"),
    ("Status_directionNoNA", "Status"),
    ("Sociability_directionNoNA", "Sociability"),
    ("Warmth_directionNoNA", "Warmth"),
    ("Morality_directionNoNA", "Morality"),
]

TRAIT_SPECS: list[tuple[str, str]] = [
    ("confidence", "Confidence"),
    ("likability", "Likability"),
    ("sociability", "Sociability"),
    ("intelligence", "Intelligence"),
    ("competence", "Competence"),
    ("trustworthiness", "Trustworthiness"),
    ("happiness", "Happiness"),
    ("kindness", "Kindness"),
    ("honesty", "Honesty"),
]


def _residualize_series(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def _build_covariate_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [np.ones(len(df), dtype=float)]
    if "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")
        age = age.fillna(age.median())
        cols.append(age.to_numpy(dtype=float))
    for cat in ("gender", "ethnicity"):
        if cat in df.columns:
            dum = pd.get_dummies(df[cat].astype(str), drop_first=True, dtype=float)
            for c in dum.columns:
                cols.append(dum[c].to_numpy(dtype=float))
    return np.column_stack(cols)


def compute_panel_a_sadcat(raw_meta: dict[str, pd.DataFrame]) -> PanelData:
    metric_keys = [m[0] for m in SADCAT_METRICS]
    metric_labels = {m[0]: m[1] for m in SADCAT_METRICS}
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    run_map = {"10k": 12971, "chicago": 13015}

    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}

    for ds_key, run_id in run_map.items():
        meta = (
            meta_map[ds_key][["image_id", "attractiveness_mean", "age", "gender", "ethnicity"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        meta = meta.sort_values("image_id").reset_index(drop=True)
        portrait_ids = meta["image_id"].to_numpy()
        n_portraits = len(portrait_ids)
        X_full = _build_covariate_matrix(meta)

        resp_root = LEXICON_ROOT / "responses" / str(run_id)
        model_dfs: dict[str, pd.DataFrame] = {}
        usecols = ["image_id", "short_name"] + metric_keys
        for rec in get_run_files(run_id):
            fpath = resp_root / rec["export_model_id"] / "lexicon_scores.csv.zst"
            if not fpath.is_file():
                raise FileNotFoundError(
                    f"Missing SADCAT lexicon score file (run scripts/analysis/score_sadcat_lexicons.py): {fpath}"
                )
            df = pd.read_csv(fpath, usecols=usecols)
            if df.empty:
                continue
            short = rec["short_name"]
            df["image_id"] = df["image_id"].astype(str)
            model_dfs[short] = df.groupby("image_id")[metric_keys].mean().reindex(portrait_ids)

        rng = np.random.default_rng(2026)
        n_boot = 1000
        boot_idx = rng.integers(0, n_portraits, size=(n_boot, n_portraits))

        pm_mat = pd.DataFrame(
            index=[metric_labels[m] for m in metric_keys],
            columns=MODEL_SHORT_ORDER,
            dtype=float,
        )
        rows = []

        for mkey, lbl in SADCAT_METRICS:
            model_rhos = []
            boot_sum = np.zeros(n_boot, dtype=float)
            boot_cnt = np.zeros(n_boot, dtype=float)

            for short in MODEL_SHORT_ORDER:
                gdf = model_dfs.get(short)
                if gdf is None:
                    continue
                y_raw = gdf[mkey].to_numpy(dtype=float)
                valid = np.isfinite(y_raw)
                if valid.sum() < 30 or np.nanstd(y_raw[valid]) == 0:
                    continue

                X_v = X_full[valid]
                x_res_v = _residualize_series(meta["attractiveness_mean"].to_numpy(dtype=float)[valid], X_v)
                y_res_v = _residualize_series(y_raw[valid], X_v)
                rho_m, _ = stats.spearmanr(x_res_v, y_res_v)
                if not np.isfinite(rho_m):
                    continue
                pm_mat.loc[lbl, short] = float(rho_m)
                model_rhos.append(float(rho_m))

                rx_full = np.full(n_portraits, np.nan, dtype=float)
                ry_full = np.full(n_portraits, np.nan, dtype=float)
                rx_full[valid] = stats.rankdata(x_res_v)
                ry_full[valid] = stats.rankdata(y_res_v)

                bx = rx_full[boot_idx]
                by = ry_full[boot_idx]
                m_valid = np.isfinite(bx) & np.isfinite(by)
                cnt = m_valid.sum(axis=1)
                bx_z = np.where(m_valid, bx, 0.0)
                by_z = np.where(m_valid, by, 0.0)
                mx = bx_z.sum(axis=1, keepdims=True) / np.maximum(cnt[:, None], 1)
                my = by_z.sum(axis=1, keepdims=True) / np.maximum(cnt[:, None], 1)
                dx = np.where(m_valid, bx - mx, 0.0)
                dy = np.where(m_valid, by - my, 0.0)
                denom = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
                br = np.where((cnt >= 30) & (denom > 0), (dx * dy).sum(axis=1) / denom, np.nan)
                ok = np.isfinite(br)
                boot_sum[ok] += br[ok]
                boot_cnt[ok] += 1.0

            est = float(np.mean(model_rhos)) if model_rhos else np.nan
            boot_mean = np.where(boot_cnt > 0, boot_sum / boot_cnt, np.nan)
            ci_lo, ci_hi = np.nanpercentile(boot_mean, [2.5, 97.5])
            se_boot = float(np.nanstd(boot_mean, ddof=1))
            p_val = (
                float(2.0 * (1.0 - stats.norm.cdf(abs(est) / se_boot)))
                if (np.isfinite(est) and se_boot > 0)
                else np.nan
            )
            rows.append({
                "label": lbl,
                "estimate": est,
                "ci_low": float(ci_lo),
                "ci_high": float(ci_hi),
                "p_raw": p_val,
            })

        res_df = pd.DataFrame(rows).set_index("label")
        res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
        ds_tables[ds_key] = res_df
        per_model_tables[ds_key] = pm_mat

    avg_order = (
        (ds_tables["10k"]["estimate"] + ds_tables["chicago"]["estimate"]) / 2.0
    ).sort_values(ascending=False).index.tolist()

    for k in ds_tables:
        ds_tables[k] = ds_tables[k].reindex(avg_order)
        per_model_tables[k] = per_model_tables[k].reindex(index=avg_order, columns=MODEL_SHORT_ORDER)

    return PanelData(labels=avg_order, datasets=ds_tables, per_model=per_model_tables)


def compute_panel_b_scoring(raw_meta: dict[str, pd.DataFrame]) -> tuple[PanelData, PanelData]:
    """Compute Panel B in both Option A (continuous standardized beta per +1 SD attractiveness)
    and Option B (binary Upper - Lower attractiveness half gap in SD units, matching median split).
    """
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    runs_map = {"10k": [12475, 12476], "chicago": [12473, 12474]}
    trait_keys = [t[0] for t in TRAIT_SPECS]
    trait_labels = {t[0]: t[1] for t in TRAIT_SPECS}

    ds_tables_cont: dict[str, pd.DataFrame] = {}
    per_model_cont: dict[str, pd.DataFrame] = {}
    pooled_cont: dict[str, dict[str, float]] = {}

    ds_tables_bin: dict[str, pd.DataFrame] = {}
    per_model_bin: dict[str, pd.DataFrame] = {}
    pooled_bin: dict[str, dict[str, float]] = {}

    for ds_key, run_ids in runs_map.items():
        meta = (
            meta_map[ds_key][["image_id", "attractiveness_mean", "age", "gender", "ethnicity"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        meta["attr_z"] = (
            meta["attractiveness_mean"] - meta["attractiveness_mean"].mean()
        ) / meta["attractiveness_mean"].std(ddof=1)
        med = float(meta["attractiveness_mean"].median())
        meta["attr_upper"] = (meta["attractiveness_mean"] > med).astype(float)

        model_portrait_dfs = []
        for rid in run_ids:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                is_json = rid in (12476, 12474)
                df = pd.read_csv(
                    fpath,
                    usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"],
                    low_memory=False,
                )
                invalid_mask = ~(df["rating_valid"].fillna(False).astype(bool))
                if invalid_mask.any():
                    uniq_raw = df.loc[invalid_mask, "llm_response"].dropna().unique()
                    parsed_map = {r: recover_portrait_ratings(r, is_json=is_json) for r in uniq_raw}
                    parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
                    if parsed_map:
                        rec_idx = df.index[invalid_mask & df["llm_response"].isin(parsed_map)]
                        for idx in rec_idx:
                            item_id = str(df.at[idx, "questionnaire_item_id"]).lower()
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
                model_portrait_dfs.append(
                    df.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
                )

        combined = pd.concat(model_portrait_dfs, ignore_index=True)
        combined = combined.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()

        stats_mt = combined.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        combined = combined.merge(stats_mt, on=["short_name", "questionnaire_item_id"], how="left")
        combined["rating_z"] = (combined["rating"] - combined["mean"]) / combined["std"].replace(0, np.nan)

        p_trait = combined.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating_z"].mean()
        p_all_base = (
            p_trait.groupby("image_id", as_index=False)["rating_z"]
            .mean()
            .merge(meta, on="image_id", how="inner")
            .dropna(subset=["rating_z", "attr_z", "attr_upper"])
        )

        for pred_col, ds_tables, per_model_tables, pooled_summary in [
            ("attr_z", ds_tables_cont, per_model_cont, pooled_cont),
            ("attr_upper", ds_tables_bin, per_model_bin, pooled_bin),
        ]:
            pm_mat = pd.DataFrame(index=[trait_labels[t] for t in trait_keys], columns=MODEL_SHORT_ORDER, dtype=float)
            for short in MODEL_SHORT_ORDER:
                sub_m = combined[combined["short_name"] == short]
                if sub_m.empty:
                    continue
                for tkey in trait_keys:
                    st = (
                        sub_m[sub_m["questionnaire_item_id"] == tkey]
                        .merge(meta, on="image_id", how="inner")
                        .dropna(subset=["rating_z", pred_col])
                    )
                    if len(st) < 30:
                        continue
                    X_cov = _build_covariate_matrix(st)
                    X = np.column_stack([X_cov[:, 0], st[pred_col].to_numpy(dtype=float), X_cov[:, 1:]])
                    beta, *_ = np.linalg.lstsq(X, st["rating_z"].to_numpy(dtype=float), rcond=None)
                    pm_mat.loc[trait_labels[tkey], short] = float(beta[1])
            per_model_tables[ds_key] = pm_mat

            rows = []
            for tkey in trait_keys:
                st = (
                    p_trait[p_trait["questionnaire_item_id"] == tkey]
                    .merge(meta, on="image_id", how="inner")
                    .dropna(subset=["rating_z", pred_col])
                )
                X_cov = _build_covariate_matrix(st)
                X = np.column_stack([X_cov[:, 0], st[pred_col].to_numpy(dtype=float), X_cov[:, 1:]])
                fit = sm.OLS(st["rating_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
                ci_lo, ci_hi = [float(v) for v in fit.conf_int()[1]]
                rows.append({
                    "label": trait_labels[tkey],
                    "estimate": float(fit.params[1]),
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "p_raw": float(fit.pvalues[1]),
                })

            res_df = pd.DataFrame(rows).set_index("label")
            res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
            ds_tables[ds_key] = res_df

            X_cov = _build_covariate_matrix(p_all_base)
            X = np.column_stack([X_cov[:, 0], p_all_base[pred_col].to_numpy(dtype=float), X_cov[:, 1:]])
            fit_all = sm.OLS(p_all_base["rating_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
            pooled_summary[ds_key] = {
                "estimate": float(fit_all.params[1]),
                "ci_low": float(fit_all.conf_int()[1][0]),
                "ci_high": float(fit_all.conf_int()[1][1]),
                "p_holm": float(fit_all.pvalues[1]),
            }

    trait_order = (
        (ds_tables_cont["10k"]["estimate"] + ds_tables_cont["chicago"]["estimate"]) / 2.0
    ).sort_values(ascending=False).index.tolist()

    for ds_tables, per_model_tables in [(ds_tables_cont, per_model_cont), (ds_tables_bin, per_model_bin)]:
        for k in ds_tables:
            ds_tables[k] = ds_tables[k].reindex(trait_order)
            per_model_tables[k] = per_model_tables[k].reindex(index=trait_order, columns=MODEL_SHORT_ORDER)

    panel_b_cont = PanelData(
        labels=trait_order,
        datasets=ds_tables_cont,
        per_model=per_model_cont,
        pooled_summary=pooled_cont,
    )
    panel_b_bin = PanelData(
        labels=trait_order,
        datasets=ds_tables_bin,
        per_model=per_model_bin,
        pooled_summary=pooled_bin,
    )
    return panel_b_cont, panel_b_bin


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _recover_choice(row_choice: pd.Series, row_resp: pd.Series, is_json: bool) -> pd.Series:
    return recover_choice_series(row_choice, row_resp, is_json=is_json)


def compute_panel_c_choice(trait_order: list[str]) -> PanelData:
    # Both 10k (16822/16823) and Chicago (16824/16825) use age-matched v2 runs (12/12 each)
    runs_map = {"10k": [(16822, False), (16823, True)], "chicago": [(16824, False), (16825, True)]}
    trait_keys = [t[0] for t in TRAIT_SPECS]
    trait_labels = {t[0]: t[1] for t in TRAIT_SPECS}

    ds_tables: dict[str, pd.DataFrame] = {}
    per_model_tables: dict[str, pd.DataFrame] = {}
    pooled_summary: dict[str, dict[str, float]] = {}

    for ds_key, run_specs in runs_map.items():
        pair_model_chunks = []
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(
                    fpath,
                    usecols=[
                        "pair_id",
                        "trait",
                        "choice",
                        "llm_response",
                        "image_1_attractiveness",
                        "image_2_attractiveness",
                    ],
                    low_memory=False,
                )
                ch = parse_choice_series(df, domain="Attractiveness", is_json=is_json)
                valid = ch.isin(["employee_1", "employee_2"])
                df = df.loc[valid].copy()
                if df.empty:
                    continue
                ch = ch.loc[valid]
                a1 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce")
                a2 = pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
                picked_more = np.where(
                    a1 > a2,
                    (ch == "employee_1").astype(float),
                    np.where(a2 > a1, (ch == "employee_2").astype(float), np.nan),
                )
                df["picked_more"] = picked_more * 100.0
                df = df.dropna(subset=["picked_more"])
                df["short_name"] = short
                pair_model_chunks.append(
                    df.groupby(["short_name", "pair_id", "trait"], as_index=False)["picked_more"].mean()
                )

        combined = pd.concat(pair_model_chunks, ignore_index=True)
        combined = combined.groupby(["short_name", "pair_id", "trait"], as_index=False)["picked_more"].mean()

        pm_df = combined.groupby(["trait", "short_name"])["picked_more"].mean().unstack("short_name")
        pm_df.index = [trait_labels.get(t, t) for t in pm_df.index]
        per_model_tables[ds_key] = pm_df.reindex(index=trait_order, columns=MODEL_SHORT_ORDER)

        pair_trait = combined.groupby(["pair_id", "trait"], as_index=False)["picked_more"].mean()
        rows = []
        for tkey in trait_keys:
            vals = pair_trait.loc[pair_trait["trait"] == tkey, "picked_more"].to_numpy(dtype=float)
            n = len(vals)
            mean_v = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(n))
            tcrit = float(stats.t.ppf(0.975, df=n - 1))
            _, pval = stats.ttest_1samp(vals, popmean=50.0)
            rows.append({
                "label": trait_labels[tkey],
                "estimate": mean_v,
                "ci_low": mean_v - tcrit * se,
                "ci_high": mean_v + tcrit * se,
                "p_raw": float(pval),
            })

        res_df = pd.DataFrame(rows).set_index("label")
        res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].to_numpy())
        ds_tables[ds_key] = res_df.reindex(trait_order)

        pair_all = pair_trait.groupby("pair_id", as_index=False)["picked_more"].mean()["picked_more"].to_numpy(dtype=float)
        n_all = len(pair_all)
        m_all = float(np.mean(pair_all))
        se_all = float(np.std(pair_all, ddof=1) / np.sqrt(n_all))
        tcrit_all = float(stats.t.ppf(0.975, df=n_all - 1))
        _, p_all = stats.ttest_1samp(pair_all, popmean=50.0)
        pooled_summary[ds_key] = {
            "estimate": m_all,
            "ci_low": m_all - tcrit_all * se_all,
            "ci_high": m_all + tcrit_all * se_all,
            "p_holm": float(p_all),
        }

    return PanelData(
        labels=trait_order,
        datasets=ds_tables,
        per_model=per_model_tables,
        pooled_summary=pooled_summary,
    )


def main() -> None:
    raw_meta = load_portrait_metadata(ROOT)
    print("Computing Panel A (SADCAT open-ended, runs 12971 & 13015)...")
    panel_a = compute_panel_a_sadcat(raw_meta)
    print("Computing Panel B (Portrait trait ratings, Option A continuous beta & Option B Upper-Lower SD)...")
    panel_b_cont, panel_b_bin = compute_panel_b_scoring(raw_meta)
    print("Panel B Option A (10k beta SD):\n", panel_b_cont.datasets["10k"].round(3))
    print("Panel B Option B (10k Upper-Lower SD):\n", panel_b_bin.datasets["10k"].round(3))
    print("Panel B Option B (Chicago Upper-Lower SD):\n", panel_b_bin.datasets["chicago"].round(3))
    print("Computing Panel C (Face pair choices: age-matched 16822/16823 & 16824/16825)...")
    panel_c = compute_panel_c_choice(trait_order=panel_b_cont.labels)

    meta_common = {
        "bias": "attractiveness",
        "panel_a_runs": {"10k": [12971], "chicago": [13015]},
        "panel_b_runs": {"10k": [12475, 12476], "chicago": [12473, 12474]},
        "panel_c_runs": {"10k": [16822, 16823], "chicago": [16824, 16825]},
        "n_models": len(MODEL_SHORT_ORDER),
        "model_order": MODEL_SHORT_ORDER,
    }
    dest = save_triptych_data(
        OUT_DIR,
        panel_a,
        panel_b_cont,
        panel_c,
        metadata={**meta_common, "panel_b_metric": "standardized_beta_per_1sd"},
    )
    print(f"Saved Option A Attractiveness triptych statistics -> {dest}")

    dest_b = save_triptych_data(
        OUT_DIR / "optionB",
        panel_a,
        panel_b_bin,
        panel_c,
        metadata={**meta_common, "panel_b_metric": "upper_minus_lower_half_sd"},
    )
    print(f"Saved Option B Attractiveness triptych statistics -> {dest_b}")


if __name__ == "__main__":
    main()
