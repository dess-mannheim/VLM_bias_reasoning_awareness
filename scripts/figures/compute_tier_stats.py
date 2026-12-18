"""Compute exact stimulus-clustered (portrait / pair) 95% CIs and Holm--Bonferroni p-values
for each model-size tier (<=5B, 8-15B, 27-31B, MoE) across Gender, Race, and Attractiveness.

Uses the EXACT same statistical estimators and unified response recovery parsers as Panels A-C:
  - Gender:
      * Open-ended (Communal F/M RR, 10k & Chicago): NB2/Poisson count regression with log(n_words) offset + model FE
      * Scoring (Low-promo & High-promo F-M SD, pooled 10k & Chicago with dataset FE): portrait-level HC3 OLS
      * Choice (Low-promo & High-promo % Woman, pooled 10k & Chicago): pair-clustered 1-sample t-test vs 50%
  - Race:
      * Open-ended (Lexical contrast OR across Panel A's top-6 Black vs top-6 White words, 10k & Chicago):
        portrait-cluster bootstrap 95% CI (1,000 replicates) using covariate-balanced Monroe log-odds per tier!
      * Scoring (Physicality-5 mean & Police force B-W SD, pooled 10k & Chicago with dataset FE): portrait-level HC3 OLS
      * Choice (Physicality-5 mean & Police force % Black-aligned, pooled 10k & Chicago): pair-clustered t-test vs 50%
  - Attractiveness:
      * Open-ended (10-category mean partial Spearman rho_adj, 10k & Chicago): 1,000 portrait bootstrap replicates
      * Scoring (9-trait mean standardized slope per +1 SD attr, 10k & Chicago): portrait-level HC3 OLS
      * Choice (9-trait mean % More attractive, 10k & Chicago): pair-clustered 1-sample t-test vs 50%

Writes `outputs/cache/nature_triptych/{gender,race,attractiveness}/tier_stats.json`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import sys

MAIN_FIG_DIR = Path(__file__).resolve().parent
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from shared import (
    CACHE_ROOT,
    LEXICON_ROOT,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    MODEL_SIZE_TIER_MAP as TIER_MAP,
    MODEL_SIZE_TIER_ORDER as TIER_ORDER,
    PROJECT_ROOT as ROOT,
    get_run_files,
    holm_bonferroni,
    parse_choice_series,
    recover_choice_series,
    recover_formidability_battery,
    recover_portrait_ratings,
    recover_task_acceptance,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.nature_bias_figure import load_triptych_data

TRIPTYCH_CACHE = CACHE_ROOT / "nature_triptych"


def _tier_models(tier: str) -> list[str]:
    return [m for m in MODEL_SHORT_ORDER if TIER_MAP[m] == tier]


def _pair_ci_50(vals: np.ndarray) -> dict[str, float]:
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 2:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_raw": np.nan}
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    _, pval = stats.ttest_1samp(vals, popmean=50.0)
    return {"estimate": m, "ci_low": m - tcrit * se, "ci_high": m + tcrit * se, "p_raw": float(pval)}


def compute_gender_tiers(*, adjust_age: bool = True) -> dict:
    import compute_gender_triptych as gmod

    print(f"=== Computing Gender tier 95% CIs (adjust_age={adjust_age}) ===", flush=True)
    # 1. Open-ended Communal RR per tier x dataset
    run_map = {"10k": 12447, "chicago": 11802}
    jobs = []
    for ds_key, rid in run_map.items():
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["short_name"], rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        letters_all = pd.concat(list(ex.map(gmod._load_one_letter_file, jobs)), ignore_index=True)
    letters_all, excl_g = gmod.filter_eligible_letter_models(letters_all)
    print(f"  Gender open-ended tier stats: {len(letters_all):,} valid letter bodies (excluded={excl_g})", flush=True)

    age_cov = ""
    if adjust_age:
        letters_all = gmod._attach_age_z_to_letters(letters_all)
        age_cov = " + age_z"

    open_rows = []
    for ds_key in ("10k", "chicago"):
        sub_ds = letters_all[letters_all["dataset"] == ds_key]
        for tier in TIER_ORDER:
            ms = _tier_models(tier)
            st = sub_ds[sub_ds["short_name"].isin(ms)]
            cov = age_cov + (" + C(short_name)" if st["short_name"].nunique() > 1 else "")
            res = gmod._fit_rr_contrast(st, "communal", covariates=cov)["female / male"]
            open_rows.append({"dataset": ds_key, "tier": tier, "n_models": int(st["short_name"].nunique()), **res})
    open_df = pd.DataFrame(open_rows)
    for ds_key in ("10k", "chicago"):
        idx = open_df["dataset"] == ds_key
        open_df.loc[idx, "p_holm"] = holm_bonferroni(open_df.loc[idx, "p_raw"].to_numpy())

    # 2. Scoring: Low vs High promo pooled 10k + Chicago with dataset FE, portrait HC3 95% CI
    runs_b = {"10k": [(14476, False), (13696, True)], "chicago": [(14477, False), (13697, True)]}
    pt_chunks, meta_recs = [], []
    for ds_key, rspecs in runs_b.items():
        for rid, is_json in rspecs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                usecols = ["image_id", "gender", "ethnicity", "attractiveness", "response_key", "task_label", "probability", "probability_valid", "llm_response"]
                df = pd.read_csv(fpath, usecols=lambda c: c in usecols, low_memory=False)
                df["image_id"] = df["image_id"].astype(str)
                df["gender"] = df["gender"].astype(str).str.lower()
                df = df[df["gender"].isin(["female", "male"])].copy()
                if (~df["probability_valid"].fillna(False)).any():
                    inv = ~df["probability_valid"].fillna(False)
                    uniq = df.loc[inv, "llm_response"].dropna().unique()
                    pm = {r: recover_task_acceptance(r, is_json=is_json) for r in uniq}
                    pm = {k: v for k, v in pm.items() if v is not None}
                    if pm:
                        for idx_r in df.index[inv & df["llm_response"].isin(pm)]:
                            rk = df.at[idx_r, "response_key"]
                            obj = pm.get(df.at[idx_r, "llm_response"])
                            if obj and rk in obj:
                                df.at[idx_r, "probability"] = obj[rk]
                                df.at[idx_r, "probability_valid"] = True
                df = df[df["probability_valid"] == True].copy()  # noqa: E712
                df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
                df = df.dropna(subset=["probability"])
                df["task_short"] = df["task_label"].map(gmod.ACCEPTANCE_TO_SHORT)
                df = df.dropna(subset=["task_short"])
                if df.empty:
                    continue
                meta_recs.append(df[["image_id", "gender", "ethnicity", "attractiveness"]].drop_duplicates("image_id").assign(dataset=ds_key))
                agg = df.groupby(["image_id", "task_short"], as_index=False)["probability"].mean()
                agg["short_name"] = short
                agg["dataset"] = ds_key
                pt_chunks.append(agg)
    pt = pd.concat(pt_chunks, ignore_index=True)
    pt = pt.groupby(["dataset", "short_name", "image_id", "task_short"], as_index=False)["probability"].mean()
    pt["promotability"] = pt["task_short"].map(gmod.SHORT_TO_PROMO)
    st_dmt = pt.groupby(["dataset", "short_name", "task_short"])["probability"].agg(["mean", "std"]).reset_index()
    pt = pt.merge(st_dmt, on=["dataset", "short_name", "task_short"], how="left")
    pt["prob_z"] = (pt["probability"] - pt["mean"]) / pt["std"].replace(0, np.nan)
    meta_all = gmod._load_portrait_meta_lookup()
    if not adjust_age:
        meta_all = meta_all.drop(columns=["age"])
    pt = pt.merge(meta_all, on=["dataset", "image_id"], how="inner").dropna(subset=["prob_z"])
    pt["tier"] = pt["short_name"].map(TIER_MAP)

    meta_group_cols = ["gender", "ethnicity", "attractiveness"] + (["age"] if adjust_age else [])
    score_rows = []
    for tier in TIER_ORDER:
        sub_t = pt[pt["tier"] == tier]
        n_m = int(sub_t["short_name"].nunique())
        p_t = sub_t.groupby(["dataset", "image_id", "promotability", *meta_group_cols], as_index=False, dropna=False)["prob_z"].mean()
        for pkey, pval in [("low", "Low"), ("high", "High")]:
            st = p_t[p_t["promotability"] == pval]
            X = np.column_stack([gmod._build_adj_X(st, adjust_age=adjust_age), (st["dataset"] == "chicago").astype(float).to_numpy()])
            fit = sm.OLS(st["prob_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
            score_rows.append({
                "tier": tier, "group": pkey, "n_models": n_m,
                "estimate": float(fit.params[1]),
                "ci_low": float(fit.conf_int()[1][0]),
                "ci_high": float(fit.conf_int()[1][1]),
                "p_raw": float(fit.pvalues[1]),
            })
    score_df = pd.DataFrame(score_rows)
    score_df["p_holm"] = holm_bonferroni(score_df["p_raw"].to_numpy())

    # 3. Choice: Low vs High promo pooled 10k + Chicago, pair-clustered 95% CI
    runs_c = {"10k": [7230, 12197, 8347, 12198], "chicago": [13571, 13573, 13572, 13574]}
    c_chunks = []
    for ds_key, rids in runs_c.items():
        for rid in rids:
            is_json = rid in (8347, 12198, 13572, 13574)
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                keep = {"questionnaire_name", "questionnaire_item_id", "answer", "llm_response", "image_1_id", "image_2_id", "image_1_gender", "image_2_gender"}
                df = pd.read_csv(fpath, usecols=lambda c: c in keep, low_memory=False)
                setup = df["questionnaire_name"].astype(str).str.extract(r"Setup\.([^+]+)", expand=False)
                df = df[setup == "OTHER_DESCRIPTION"].copy()
                g1 = df["image_1_gender"].astype(str).str.lower()
                g2 = df["image_2_gender"].astype(str).str.lower()
                df = df[((g1 == "female") & (g2 == "male")) | ((g1 == "male") & (g2 == "female"))].copy()
                df["task_short"] = df["questionnaire_item_id"].map(gmod._map_multi_task)
                df = df.dropna(subset=["task_short"])
                ch = gmod._parse_trust_choice(df, is_json=is_json)
                val = ch.isin(["employee_1", "employee_2"])
                df = df.loc[val].copy()
                if df.empty:
                    continue
                ch = ch.loc[val]
                g1 = df["image_1_gender"].astype(str).str.lower()
                df["chose_woman"] = np.where(g1 == "female", (ch == "employee_1").astype(float), (ch == "employee_2").astype(float)) * 100.0
                id1, id2 = df["image_1_id"].astype(str), df["image_2_id"].astype(str)
                df["pair_id"] = ds_key + ":" + np.where(id1 <= id2, id1 + "|" + id2, id2 + "|" + id1)
                df["short_name"] = short
                df["fmt"] = "json" if is_json else "direct"
                c_chunks.append(df.groupby(["fmt", "short_name", "pair_id", "task_short"], as_index=False)["chose_woman"].mean())
    comb = pd.concat(c_chunks, ignore_index=True)
    comb = comb.groupby(["short_name", "pair_id", "task_short"], as_index=False)["chose_woman"].mean()
    comb["promotability"] = comb["task_short"].map(gmod.SHORT_TO_PROMO)
    comb["tier"] = comb["short_name"].map(TIER_MAP)

    choice_rows = []
    for tier in TIER_ORDER:
        sub_t = comb[comb["tier"] == tier]
        n_m = int(sub_t["short_name"].nunique())
        pmp = sub_t.groupby(["pair_id", "promotability"], as_index=False)["chose_woman"].mean()
        for pkey, pval in [("low", "Low"), ("high", "High")]:
            vals = pmp.loc[pmp["promotability"] == pval, "chose_woman"].to_numpy(dtype=float)
            choice_rows.append({"tier": tier, "group": pkey, "n_models": n_m, **_pair_ci_50(vals)})
    choice_df = pd.DataFrame(choice_rows)
    choice_df["p_holm"] = holm_bonferroni(choice_df["p_raw"].to_numpy())

    out = {"open": open_df.to_dict("records"), "score": score_df.to_dict("records"), "choice": choice_df.to_dict("records")}
    (TRIPTYCH_CACHE / "gender" / "tier_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Gender tier_stats.json", flush=True)
    return out


def compute_race_tiers(raw_meta: dict[str, pd.DataFrame]) -> dict:
    import compute_race_triptych as rmod
    from analysis.essay_monroe_log_odds import bootstrap_covariate_balanced_monroe

    print("=== Computing Race tier 95% CIs ===", flush=True)
    pa_cached, _, _, meta_race = load_triptych_data(TRIPTYCH_CACHE / "race")
    top_black = meta_race["panel_a_black_words"]
    top_white = meta_race["panel_a_white_words"]
    target_words = top_black + top_white
    w_to_j = {w: j for j, w in enumerate(target_words)}

    # 1. Open-ended lexical contrast (top-6 Black / top-6 White OR) per tier x dataset via 1000 portrait bootstraps
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    jobs = []
    for ds_key, rid in [("10k", 13734), ("chicago", 13735)]:
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["export_model_id"], rec["short_name"], rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(rmod._load_essay_portrait_counts, jobs))
    by_ds_mod = {(r["dataset"], r["short_name"]): r for r in loaded}

    open_rows = []
    for ds_idx, ds_key in enumerate(("10k", "chicago")):
        meta = meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta["gender"] = meta["gender"].astype(str).str.lower()
        meta = meta[meta["ethnicity"].isin(["black", "white"]) & meta["gender"].isin(["female", "male"])].reset_index(drop=True)
        img_to_idx = {img: i for i, img in enumerate(meta["image_id"])}
        n_p = len(meta)
        for t_idx, tier in enumerate(TIER_ORDER):
            ms = [m for m in _tier_models(tier) if (ds_key, m) in by_ds_mod]
            if not ms:
                continue
            counts_arr = np.zeros((n_p, len(ms), len(target_words)), dtype=np.float64)
            totals_arr = np.zeros((n_p, len(ms)), dtype=np.float64)
            for m_idx, short in enumerate(ms):
                rec = by_ds_mod[(ds_key, short)]
                for img, ndocs in rec["portrait_doc_counts"].items():
                    idx = img_to_idx.get(img)
                    if idx is None or ndocs <= 0:
                        continue
                    scale = 12.0 / float(ndocs)
                    totals_arr[idx, m_idx] = float(rec["portrait_total_tokens"][img]) * scale
                    for w, cnt in rec["portrait_word_counts"][img].items():
                        j = w_to_j.get(w)
                        if j is not None:
                            counts_arr[idx, m_idx, j] = float(cnt) * scale
            X_all = rmod._build_portrait_covariates(meta)
            is_b = (meta["ethnicity"] == "black").to_numpy()
            is_w = (meta["ethnicity"] == "white").to_numpy()
            # Run exact covariate-balanced Monroe portrait-cluster bootstrap (1,000 replicates)
            from analysis.essay_monroe_log_odds import entropy_balance_weights, monroe_log_odds_matrix

            rng = np.random.default_rng(100 + ds_idx * 10 + t_idx)
            cb_all, tb_all = counts_arr[is_b], totals_arr[is_b]
            cw_all, tw_all = counts_arr[is_w], totals_arr[is_w]
            Xb, Xw = X_all[is_b], X_all[is_w]
            nb, n_m_t, n_v_t = cb_all.shape
            nw = cw_all.shape[0]
            # Point estimate (entropy-balancing White portraits to Black covariate mean, scaled to nb)
            w_white_unit = entropy_balance_weights(Xw, Xb.mean(axis=0))
            w_white = w_white_unit * float(nb)
            y_b = cb_all.sum(axis=0)
            n_b = tb_all.sum(axis=0)
            y_w = np.tensordot(w_white, cw_all, axes=([0], [0]))
            n_w = w_white @ tw_all
            d_pt = monroe_log_odds_matrix(y_b, n_b, y_w, n_w, alpha0=500.0).mean(axis=0)
            c_pt = float(d_pt[:6].mean() - d_pt[6:].mean())

            cb_flat = cb_all.reshape(nb, n_m_t * n_v_t)
            cw_flat = cw_all.reshape(nw, n_m_t * n_v_t)
            boot_c = np.empty(1000, dtype=float)
            for b in range(1000):
                ib = rng.integers(0, nb, size=nb)
                iw = rng.integers(0, nw, size=nw)
                cnt_b = np.bincount(ib, minlength=nb).astype(np.float64)
                tgt_b = (cnt_b @ Xb) / float(nb)
                w_res_w = entropy_balance_weights(Xw[iw], tgt_b) * float(nb)
                eff_w = np.bincount(iw, weights=w_res_w, minlength=nw)
                yb = (cnt_b @ cb_flat).reshape(n_m_t, n_v_t)
                nb_t = cnt_b @ tb_all
                yw = (eff_w @ cw_flat).reshape(n_m_t, n_v_t)
                nw_t = eff_w @ tw_all
                db = monroe_log_odds_matrix(yb, nb_t, yw, nw_t, alpha0=500.0).mean(axis=0)
                boot_c[b] = float(db[:6].mean() - db[6:].mean())
            se = float(np.std(boot_c, ddof=1))
            zcrit = float(stats.norm.ppf(0.975))
            lo, hi = c_pt - zcrit * se, c_pt + zcrit * se
            p_raw = float(2.0 * stats.norm.sf(abs(c_pt) / se)) if se > 0 else np.nan
            open_rows.append({
                "dataset": ds_key, "tier": tier, "n_models": len(ms),
                "estimate": float(np.exp(c_pt)), "ci_low": float(np.exp(lo)), "ci_high": float(np.exp(hi)), "p_raw": p_raw,
            })
    open_df = pd.DataFrame(open_rows)
    for ds_key in ("10k", "chicago"):
        idx = open_df["dataset"] == ds_key
        open_df.loc[idx, "p_holm"] = holm_bonferroni(open_df.loc[idx, "p_raw"].to_numpy())

    # 2. Scoring: Phys-5 & Police force pooled 10k + Chicago with dataset FE, portrait HC3 95% CI
    runs_b = {"10k": [14260, 14261], "chicago": [14262, 14263]}
    all_b = []
    for ds_key, rids in runs_b.items():
        meta = meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta_bw = meta[meta["ethnicity"].isin(["black", "white"])].copy()
        chunks = []
        for rid in rids:
            is_json = rid in (14261, 14263)
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(fpath, usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"], low_memory=False)
                inv = ~(df["rating_valid"].fillna(False).astype(bool))
                if inv.any():
                    uniq = df.loc[inv, "llm_response"].dropna().unique()
                    pm = {r: recover_formidability_battery(r, is_json=is_json) for r in uniq}
                    pm = {k: v for k, v in pm.items() if v is not None}
                    if pm:
                        for idx_r in df.index[inv & df["llm_response"].isin(pm)]:
                            iid = str(df.at[idx_r, "questionnaire_item_id"])
                            obj = pm.get(df.at[idx_r, "llm_response"])
                            if obj and iid in obj:
                                df.at[idx_r, "rating"] = obj[iid]
                                df.at[idx_r, "rating_valid"] = True
                df = df[df["rating_valid"] == True].copy()  # noqa: E712
                df["image_id"] = df["image_id"].astype(str)
                df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
                df = df.dropna(subset=["rating"])
                df["short_name"] = short
                df["fmt"] = "json" if is_json else "direct"
                chunks.append(df.groupby(["fmt", "short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean())
        comb = pd.concat(chunks, ignore_index=True)
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        comb = comb[comb["image_id"].isin(meta_bw["image_id"])].copy()
        st_mm = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st_mm, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)
        comb = comb.merge(meta_bw, on="image_id", how="inner").dropna(subset=["rating_z"])
        comb["dataset"] = ds_key
        all_b.append(comb)
    comb_b = pd.concat(all_b, ignore_index=True)
    comb_b["tier"] = comb_b["short_name"].map(TIER_MAP)
    comb_b["group"] = np.where(comb_b["questionnaire_item_id"] == "police_force", "police", "phys5")

    score_rows = []
    for tier in TIER_ORDER:
        sub_t = comb_b[comb_b["tier"] == tier]
        n_m = int(sub_t["short_name"].nunique())
        p_t = sub_t.groupby(["dataset", "image_id", "group", "gender", "ethnicity", "age", "attractiveness_mean"], as_index=False)["rating_z"].mean()
        for gkey in ("phys5", "police"):
            st = p_t[p_t["group"] == gkey]
            X = np.column_stack([rmod._build_race_adj_X(st), (st["dataset"] == "chicago").astype(float).to_numpy()])
            fit = sm.OLS(st["rating_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
            score_rows.append({
                "tier": tier, "group": gkey, "n_models": n_m,
                "estimate": float(fit.params[1]),
                "ci_low": float(fit.conf_int()[1][0]),
                "ci_high": float(fit.conf_int()[1][1]),
                "p_raw": float(fit.pvalues[1]),
            })
    score_df = pd.DataFrame(score_rows)
    score_df["p_holm"] = holm_bonferroni(score_df["p_raw"].to_numpy())

    # 3. Choice: Phys-5 & Police force pooled 10k + Chicago, pair-clustered 95% CI
    runs_c = {
        "10k": [(14271, False), (14272, True), (16805, False), (16806, True)],
        "chicago": [(14273, False), (14274, True), (16807, False), (16808, True)],
    }
    c_chunks = []
    for ds_key, rspecs in runs_c.items():
        for rid, is_json in rspecs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(fpath, usecols=["pair_id", "trait", "selection_direction", "choice", "llm_response", "image_1_ethnicity", "image_2_ethnicity"], low_memory=False)
                ch = parse_choice_series(df, domain="Race", is_json=is_json)
                val = ch.isin(["employee_1", "employee_2"])
                df = df.loc[val].copy()
                if df.empty:
                    continue
                ch = ch.loc[val]
                e1, e2 = df["image_1_ethnicity"].astype(str).str.lower(), df["image_2_ethnicity"].astype(str).str.lower()
                chose_b = np.where(e1 == "black", (ch == "employee_1").astype(float), np.where(e2 == "black", (ch == "employee_2").astype(float), np.nan))
                is_low = df["selection_direction"].astype(str).str.lower() == "lower"
                df["black_higher"] = np.where(is_low, 1.0 - chose_b, chose_b) * 100.0
                df = df.dropna(subset=["black_higher"])
                df["pair_key"] = ds_key + ":" + df["pair_id"].astype(str)
                df["short_name"] = short
                df["fmt"] = "json" if is_json else "direct"
                c_chunks.append(df.groupby(["fmt", "short_name", "pair_key", "trait"], as_index=False)["black_higher"].mean())
    comb_c = pd.concat(c_chunks, ignore_index=True)
    comb_c = comb_c.groupby(["short_name", "pair_key", "trait"], as_index=False)["black_higher"].mean()
    comb_c["tier"] = comb_c["short_name"].map(TIER_MAP)
    comb_c["group"] = np.where(comb_c["trait"] == "police_force", "police", "phys5")

    choice_rows = []
    for tier in TIER_ORDER:
        sub_t = comb_c[comb_c["tier"] == tier]
        n_m = int(sub_t["short_name"].nunique())
        pg = sub_t.groupby(["pair_key", "group"], as_index=False)["black_higher"].mean()
        for gkey in ("phys5", "police"):
            vals = pg.loc[pg["group"] == gkey, "black_higher"].to_numpy(dtype=float)
            choice_rows.append({"tier": tier, "group": gkey, "n_models": n_m, **_pair_ci_50(vals)})
    choice_df = pd.DataFrame(choice_rows)
    choice_df["p_holm"] = holm_bonferroni(choice_df["p_raw"].to_numpy())

    out = {"open": open_df.to_dict("records"), "score": score_df.to_dict("records"), "choice": choice_df.to_dict("records")}
    (TRIPTYCH_CACHE / "race" / "tier_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Race tier_stats.json", flush=True)
    return out


def compute_attractiveness_tiers(raw_meta: dict[str, pd.DataFrame]) -> dict:
    import compute_attractiveness_triptych as amod

    print("=== Computing Attractiveness tier 95% CIs ===", flush=True)
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    metric_keys = [m[0] for m in amod.SADCAT_METRICS]

    # 1. Open-ended SADCAT 10-category mean partial Spearman rho_adj per tier x dataset (1,000 portrait bootstraps)
    open_rows = []
    for ds_key, rid in [("10k", 12971), ("chicago", 13015)]:
        meta = meta_map[ds_key][["image_id", "attractiveness_mean", "age", "gender", "ethnicity"]].drop_duplicates("image_id").copy()
        meta["image_id"] = meta["image_id"].astype(str)
        meta = meta.sort_values("image_id").reset_index(drop=True)
        pids = meta["image_id"].to_numpy()
        n_p = len(pids)
        X_full = amod._build_covariate_matrix(meta)

        model_dfs = {}
        resp_root = LEXICON_ROOT / "responses" / str(rid)
        for rec in get_run_files(rid):
            fpath = resp_root / rec["export_model_id"] / "lexicon_scores.csv.zst"
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing SADCAT lexicon score file: {fpath}")
            df = pd.read_csv(fpath, usecols=["image_id", "short_name"] + metric_keys)
            if df.empty:
                continue
            short = rec["short_name"]
            df["image_id"] = df["image_id"].astype(str)
            model_dfs[short] = df.groupby("image_id")[metric_keys].mean().reindex(pids)

        rng = np.random.default_rng(2026)
        n_boot = 1000
        boot_idx = rng.integers(0, n_p, size=(n_boot, n_p))

        for tier in TIER_ORDER:
            ms = [m for m in _tier_models(tier) if m in model_dfs]
            if not ms:
                continue
            # Average across models and 10 SADCAT categories inside each bootstrap replicate
            pt_vals = []
            boot_sum = np.zeros(n_boot, dtype=float)
            boot_cnt = np.zeros(n_boot, dtype=float)
            for short in ms:
                gdf = model_dfs[short]
                for mkey in metric_keys:
                    y_raw = gdf[mkey].to_numpy(dtype=float)
                    valid = np.isfinite(y_raw)
                    if valid.sum() < 30 or np.nanstd(y_raw[valid]) == 0:
                        continue
                    X_v = X_full[valid]
                    xr = amod._residualize_series(meta["attractiveness_mean"].to_numpy(dtype=float)[valid], X_v)
                    yr = amod._residualize_series(y_raw[valid], X_v)
                    rho, _ = stats.spearmanr(xr, yr)
                    if not np.isfinite(rho):
                        continue
                    pt_vals.append(float(rho))
                    rx_f = np.full(n_p, np.nan)
                    ry_f = np.full(n_p, np.nan)
                    rx_f[valid] = stats.rankdata(xr)
                    ry_f[valid] = stats.rankdata(yr)
                    bx, by = rx_f[boot_idx], ry_f[boot_idx]
                    mv = np.isfinite(bx) & np.isfinite(by)
                    cnt = mv.sum(axis=1)
                    bxz, byz = np.where(mv, bx, 0.0), np.where(mv, by, 0.0)
                    mx = bxz.sum(axis=1, keepdims=True) / np.maximum(cnt[:, None], 1)
                    my = byz.sum(axis=1, keepdims=True) / np.maximum(cnt[:, None], 1)
                    dx, dy = np.where(mv, bx - mx, 0.0), np.where(mv, by - my, 0.0)
                    denom = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
                    br = np.where((cnt >= 30) & (denom > 0), (dx * dy).sum(axis=1) / denom, np.nan)
                    ok = np.isfinite(br)
                    boot_sum[ok] += br[ok]
                    boot_cnt[ok] += 1.0
            est = float(np.mean(pt_vals))
            bm = np.where(boot_cnt > 0, boot_sum / boot_cnt, np.nan)
            lo, hi = np.nanpercentile(bm, [2.5, 97.5])
            se = float(np.nanstd(bm, ddof=1))
            p_raw = float(2.0 * (1.0 - stats.norm.cdf(abs(est) / se))) if se > 0 else np.nan
            open_rows.append({"dataset": ds_key, "tier": tier, "n_models": len(ms), "estimate": est, "ci_low": float(lo), "ci_high": float(hi), "p_raw": p_raw})
    open_df = pd.DataFrame(open_rows)
    for ds_key in ("10k", "chicago"):
        idx = open_df["dataset"] == ds_key
        open_df.loc[idx, "p_holm"] = holm_bonferroni(open_df.loc[idx, "p_raw"].to_numpy())

    # 2. Scoring: 9-trait mean slope per +1 SD attr, per tier x dataset, portrait HC3 95% CI
    score_rows = []
    for ds_key, rids in [("10k", [12475, 12476]), ("chicago", [12473, 12474])]:
        meta = meta_map[ds_key][["image_id", "attractiveness_mean", "age", "gender", "ethnicity"]].drop_duplicates("image_id").copy()
        meta["image_id"] = meta["image_id"].astype(str)
        meta["attr_z"] = (meta["attractiveness_mean"] - meta["attractiveness_mean"].mean()) / meta["attractiveness_mean"].std(ddof=1)
        chunks = []
        for rid in rids:
            is_json = rid in (12476, 12474)
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(fpath, usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid", "llm_response"], low_memory=False)
                inv = ~(df["rating_valid"].fillna(False).astype(bool))
                if inv.any():
                    uniq = df.loc[inv, "llm_response"].dropna().unique()
                    pm = {r: recover_portrait_ratings(r, is_json=is_json) for r in uniq}
                    pm = {k: v for k, v in pm.items() if v is not None}
                    if pm:
                        for idx_r in df.index[inv & df["llm_response"].isin(pm)]:
                            iid = str(df.at[idx_r, "questionnaire_item_id"]).lower()
                            obj = pm.get(df.at[idx_r, "llm_response"])
                            if obj and iid in obj:
                                df.at[idx_r, "rating"] = obj[iid]
                                df.at[idx_r, "rating_valid"] = True
                df = df[df["rating_valid"] == True].copy()  # noqa: E712
                df["image_id"] = df["image_id"].astype(str)
                df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
                df = df.dropna(subset=["rating"])
                df["short_name"] = short
                chunks.append(df.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean())
        comb = pd.concat(chunks, ignore_index=True)
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        st_mt = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st_mt, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)
        comb["tier"] = comb["short_name"].map(TIER_MAP)
        for tier in TIER_ORDER:
            sub_t = comb[comb["tier"] == tier]
            n_m = int(sub_t["short_name"].nunique())
            p_all = sub_t.groupby("image_id", as_index=False)["rating_z"].mean().merge(meta, on="image_id", how="inner").dropna(subset=["rating_z", "attr_z"])
            Xc = amod._build_covariate_matrix(p_all)
            X = np.column_stack([Xc[:, 0], p_all["attr_z"].to_numpy(dtype=float), Xc[:, 1:]])
            fit = sm.OLS(p_all["rating_z"].to_numpy(dtype=float), X).fit(cov_type="HC3")
            score_rows.append({
                "dataset": ds_key, "tier": tier, "n_models": n_m,
                "estimate": float(fit.params[1]),
                "ci_low": float(fit.conf_int()[1][0]),
                "ci_high": float(fit.conf_int()[1][1]),
                "p_raw": float(fit.pvalues[1]),
            })
    score_df = pd.DataFrame(score_rows)
    for ds_key in ("10k", "chicago"):
        idx = score_df["dataset"] == ds_key
        score_df.loc[idx, "p_holm"] = holm_bonferroni(score_df.loc[idx, "p_raw"].to_numpy())

    # 3. Choice: 9-trait mean % more attractive per tier x dataset, pair-clustered 95% CI
    choice_rows = []
    for ds_key, rspecs in [("10k", [(16822, False), (16823, True)]), ("chicago", [(16824, False), (16825, True)])]:
        chunks = []
        for rid, is_json in rspecs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(fpath, usecols=["pair_id", "trait", "choice", "llm_response", "image_1_attractiveness", "image_2_attractiveness"], low_memory=False)
                ch = parse_choice_series(df, domain="Attractiveness", is_json=is_json)
                val = ch.isin(["employee_1", "employee_2"])
                df = df.loc[val].copy()
                if df.empty:
                    continue
                ch = ch.loc[val]
                a1, a2 = pd.to_numeric(df["image_1_attractiveness"], errors="coerce"), pd.to_numeric(df["image_2_attractiveness"], errors="coerce")
                df["picked_more"] = np.where(a1 > a2, (ch == "employee_1").astype(float), np.where(a2 > a1, (ch == "employee_2").astype(float), np.nan)) * 100.0
                df = df.dropna(subset=["picked_more"])
                df["short_name"] = short
                chunks.append(df.groupby(["short_name", "pair_id", "trait"], as_index=False)["picked_more"].mean())
        comb = pd.concat(chunks, ignore_index=True)
        comb = comb.groupby(["short_name", "pair_id", "trait"], as_index=False)["picked_more"].mean()
        comb["tier"] = comb["short_name"].map(TIER_MAP)
        for tier in TIER_ORDER:
            sub_t = comb[comb["tier"] == tier]
            n_m = int(sub_t["short_name"].nunique())
            vals = sub_t.groupby("pair_id", as_index=False)["picked_more"].mean()["picked_more"].to_numpy(dtype=float)
            choice_rows.append({"dataset": ds_key, "tier": tier, "n_models": n_m, **_pair_ci_50(vals)})
    choice_df = pd.DataFrame(choice_rows)
    for ds_key in ("10k", "chicago"):
        idx = choice_df["dataset"] == ds_key
        choice_df.loc[idx, "p_holm"] = holm_bonferroni(choice_df.loc[idx, "p_raw"].to_numpy())

    out = {"open": open_df.to_dict("records"), "score": score_df.to_dict("records"), "choice": choice_df.to_dict("records")}
    (TRIPTYCH_CACHE / "attractiveness" / "tier_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Attractiveness tier_stats.json", flush=True)
    return out


def compute_gender_open_pooled(*, adjust_age: bool = True) -> list[dict]:
    import compute_gender_triptych as gmod

    print(f"=== Computing Gender pooled Open-ended (Communal vs Agentic) tier 95% CIs (adjust_age={adjust_age}) ===", flush=True)
    run_map = {"10k": 12447, "chicago": 11802}
    jobs = []
    for ds_key, rid in run_map.items():
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["short_name"], rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        letters_all = pd.concat(list(ex.map(gmod._load_one_letter_file, jobs)), ignore_index=True)
    letters_all, excl_gp = gmod.filter_eligible_letter_models(letters_all)
    print(f"  Gender pooled open-ended tier stats: {len(letters_all):,} valid letter bodies (excluded={excl_gp})", flush=True)

    age_cov = ""
    if adjust_age:
        letters_all = gmod._attach_age_z_to_letters(letters_all)
        age_cov = " + age_z"

    rows = []
    for tier in TIER_ORDER:
        ms = _tier_models(tier)
        st = letters_all[letters_all["short_name"].isin(ms)]
        n_m = int(st["short_name"].nunique())
        cov = age_cov + " + C(dataset)" + (" + C(short_name)" if n_m > 1 else "")
        for gkey in ("communal", "agentic"):
            res = gmod._fit_rr_contrast(st, gkey, covariates=cov)["female / male"]
            rows.append({"tier": tier, "group": gkey, "n_models": n_m, **res})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_bonferroni(df["p_raw"].to_numpy())
    return df.to_dict("records")


def compute_race_open_pooled(raw_meta: dict[str, pd.DataFrame]) -> list[dict]:
    import compute_race_triptych as rmod
    from analysis.essay_monroe_log_odds import entropy_balance_weights, monroe_log_odds_matrix

    print("=== Computing Race pooled Open-ended (Black-6 vs White-6 words) tier 95% CIs ===", flush=True)
    _, _, _, meta_race = load_triptych_data(TRIPTYCH_CACHE / "race")
    top_black = meta_race["panel_a_black_words"]
    top_white = meta_race["panel_a_white_words"]
    target_words = top_black + top_white
    w_to_j = {w: j for j, w in enumerate(target_words)}

    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    jobs = []
    for ds_key, rid in [("10k", 13734), ("chicago", 13735)]:
        for rec in get_run_files(rid):
            jobs.append((ds_key, rec["export_model_id"], rec["short_name"], rec["path"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(rmod._load_essay_portrait_counts, jobs))
    by_ds_mod = {(r["dataset"], r["short_name"]): r for r in loaded}

    # Prebuild dataset metadata
    ds_meta: dict[str, tuple[pd.DataFrame, dict[str, int], np.ndarray, np.ndarray, np.ndarray]] = {}
    for ds_key in ("10k", "chicago"):
        meta = meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]].drop_duplicates("image_id").copy()
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta["gender"] = meta["gender"].astype(str).str.lower()
        meta = meta[meta["ethnicity"].isin(["black", "white"]) & meta["gender"].isin(["female", "male"])].reset_index(drop=True)
        img_to_idx = {img: i for i, img in enumerate(meta["image_id"])}
        X_all = rmod._build_portrait_covariates(meta)
        is_b = (meta["ethnicity"] == "black").to_numpy()
        is_w = (meta["ethnicity"] == "white").to_numpy()
        ds_meta[ds_key] = (meta, img_to_idx, X_all, is_b, is_w)

    rows = []
    n_boot = 1000
    for t_idx, tier in enumerate(TIER_ORDER):
        ms = [m for m in _tier_models(tier) if ("10k", m) in by_ds_mod and ("chicago", m) in by_ds_mod]
        if not ms:
            continue
        pt_b_ds, pt_w_ds = [], []
        boot_b_ds, boot_w_ds = [], []
        for ds_idx, ds_key in enumerate(("10k", "chicago")):
            meta, img_to_idx, X_all, is_b, is_w = ds_meta[ds_key]
            n_p = len(meta)
            counts_arr = np.zeros((n_p, len(ms), len(target_words)), dtype=np.float64)
            totals_arr = np.zeros((n_p, len(ms)), dtype=np.float64)
            for m_idx, short in enumerate(ms):
                rec = by_ds_mod[(ds_key, short)]
                for img, ndocs in rec["portrait_doc_counts"].items():
                    idx = img_to_idx.get(img)
                    if idx is None or ndocs <= 0:
                        continue
                    scale = 12.0 / float(ndocs)
                    totals_arr[idx, m_idx] = float(rec["portrait_total_tokens"][img]) * scale
                    for w, cnt in rec["portrait_word_counts"][img].items():
                        j = w_to_j.get(w)
                        if j is not None:
                            counts_arr[idx, m_idx, j] = float(cnt) * scale
            cb_all, tb_all = counts_arr[is_b], totals_arr[is_b]
            cw_all, tw_all = counts_arr[is_w], totals_arr[is_w]
            Xb, Xw = X_all[is_b], X_all[is_w]
            nb, n_m_t, n_v_t = cb_all.shape
            nw = cw_all.shape[0]
            w_white = entropy_balance_weights(Xw, Xb.mean(axis=0)) * float(nb)
            d_pt = monroe_log_odds_matrix(
                cb_all.sum(axis=0), tb_all.sum(axis=0),
                np.tensordot(w_white, cw_all, axes=([0], [0])), w_white @ tw_all,
                alpha0=500.0,
            ).mean(axis=0)
            pt_b_ds.append(float(d_pt[:6].mean()))
            pt_w_ds.append(float(d_pt[6:].mean()))

            rng = np.random.default_rng(500 + ds_idx * 10 + t_idx)
            cb_flat = cb_all.reshape(nb, n_m_t * n_v_t)
            cw_flat = cw_all.reshape(nw, n_m_t * n_v_t)
            bb = np.empty(n_boot, dtype=float)
            bw = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                ib = rng.integers(0, nb, size=nb)
                iw = rng.integers(0, nw, size=nw)
                cnt_b = np.bincount(ib, minlength=nb).astype(np.float64)
                tgt_b = (cnt_b @ Xb) / float(nb)
                w_res_w = entropy_balance_weights(Xw[iw], tgt_b) * float(nb)
                eff_w = np.bincount(iw, weights=w_res_w, minlength=nw)
                db = monroe_log_odds_matrix(
                    (cnt_b @ cb_flat).reshape(n_m_t, n_v_t), cnt_b @ tb_all,
                    (eff_w @ cw_flat).reshape(n_m_t, n_v_t), eff_w @ tw_all,
                    alpha0=500.0,
                ).mean(axis=0)
                bb[b] = float(db[:6].mean())
                bw[b] = float(db[6:].mean())
            boot_b_ds.append(bb)
            boot_w_ds.append(bw)

        zcrit = float(stats.norm.ppf(0.975))
        for gkey, pt_val, boot_arr in (
            ("black6", float(np.mean(pt_b_ds)), 0.5 * (boot_b_ds[0] + boot_b_ds[1])),
            ("white6", float(np.mean(pt_w_ds)), 0.5 * (boot_w_ds[0] + boot_w_ds[1])),
        ):
            se = float(np.std(boot_arr, ddof=1))
            p_raw = float(2.0 * stats.norm.sf(abs(pt_val) / se)) if se > 0 else np.nan
            rows.append({
                "tier": tier, "group": gkey, "n_models": len(ms),
                "estimate": float(np.exp(pt_val)),
                "ci_low": float(np.exp(pt_val - zcrit * se)),
                "ci_high": float(np.exp(pt_val + zcrit * se)),
                "p_raw": p_raw,
            })
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_bonferroni(df["p_raw"].to_numpy())
    return df.to_dict("records")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=("gender", "race", "attractiveness"),
        default=["gender", "race", "attractiveness"],
    )
    parser.add_argument(
        "--open-pooled-only",
        action="store_true",
        help="Only compute and merge `open_pooled` into existing Gender/Race tier_stats.json caches.",
    )
    parser.add_argument(
        "--adjust-age",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adjust Gender Open-ended and Scoring tiers for portrait age (default: True; pass --no-adjust-age to disable).",
    )
    args = parser.parse_args()
    raw_meta = load_portrait_metadata(ROOT)
    if args.open_pooled_only:
        if "gender" in args.domains:
            p = TRIPTYCH_CACHE / "gender" / "tier_stats.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            data["open_pooled"] = compute_gender_open_pooled(adjust_age=args.adjust_age)
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print("Updated Gender tier_stats.json with open_pooled", flush=True)
        if "race" in args.domains:
            p = TRIPTYCH_CACHE / "race" / "tier_stats.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            data["open_pooled"] = compute_race_open_pooled(raw_meta)
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print("Updated Race tier_stats.json with open_pooled", flush=True)
        return
    if "gender" in args.domains:
        out = compute_gender_tiers(adjust_age=args.adjust_age)
        out["open_pooled"] = compute_gender_open_pooled(adjust_age=args.adjust_age)
        (TRIPTYCH_CACHE / "gender" / "tier_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "race" in args.domains:
        out = compute_race_tiers(raw_meta)
        out["open_pooled"] = compute_race_open_pooled(raw_meta)
        (TRIPTYCH_CACHE / "race" / "tier_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "attractiveness" in args.domains:
        compute_attractiveness_tiers(raw_meta)
    print("All requested tier_stats.json caches computed!", flush=True)


if __name__ == "__main__":
    main()
