"""Generate publication-ready LaTeX Supplementary Tables with raw & standardized
Panel B scoring values for all three bias domains (Attractiveness, Gender, Race).

Outputs into `outputs/cache/nature_triptych/tables/`:
  - scoring_raw_attractiveness_items.tex
  - scoring_raw_attractiveness_models.tex
  - scoring_raw_gender_items.tex
  - scoring_raw_gender_models.tex
  - scoring_raw_race_items.tex
  - scoring_raw_race_models.tex
  - supplementary_scoring_raw_tables.tex   (lightweight drop-in supplement section)
  - preview.tex                            (standalone compilable wrapper)

Model order strictly follows `MODEL_ORDER.tex`.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

MAIN_FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
if str(MAIN_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIG_DIR))

import numpy as np
import pandas as pd
import statsmodels.api as sm

from shared import (
    CACHE_ROOT,
    MODEL_ID_TO_SHORT,
    MODEL_SHORT_ORDER,
    PROJECT_ROOT as ROOT,
    get_run_files,
    holm_bonferroni,
)
from analysis.first_impression_trait_list import load_portrait_metadata

OUT_DIR = CACHE_ROOT / "nature_triptych" / "tables"

# Canonical family boundaries in MODEL_ORDER.tex (insert \midrule after these indices)
FAMILY_BREAK_AFTER = {5, 9, 10}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _fmt_signed(val: float, dec: int = 2) -> str:
    if not np.isfinite(val):
        return "---"
    return f"{val:+.{dec}f}"


def _fmt_ci(est: float, lo: float, hi: float, dec: int = 2, p_val: float | None = None) -> str:
    if not (np.isfinite(est) and np.isfinite(lo) and np.isfinite(hi)):
        return "---"
    star = ""
    if p_val is not None and np.isfinite(p_val):
        if p_val < 0.001:
            star = "$^{***}$"
        elif p_val < 0.01:
            star = "$^{**}$"
        elif p_val < 0.05:
            star = "$^{*}$"
    return f"{est:+.{dec}f}{star} [{lo:+.{dec}f}, {hi:+.{dec}f}]"


def _fmt_sd_range(sds: pd.Series, dec: int = 2) -> str:
    vals = sds.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return "---"
    return f"{np.median(vals):.{dec}f} [{np.min(vals):.{dec}f}--{np.max(vals):.{dec}f}]"


def _ols_hc3(y: np.ndarray, X: np.ndarray, idx: int = 1) -> tuple[float, float, float, float]:
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    ci_lo, ci_hi = [float(v) for v in fit.conf_int()[idx]]
    return float(fit.params[idx]), ci_lo, ci_hi, float(fit.pvalues[idx])


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


# ---------------------------------------------------------------------------
# 1. Attractiveness (runs 12475/12476 & 12473/12474, 1-7 scale)
# ---------------------------------------------------------------------------

ATTR_TRAITS = [
    ("confidence", "Confidence"),
    ("competence", "Competence"),
    ("intelligence", "Intelligence"),
    ("likability", "Likability"),
    ("trustworthiness", "Trustworthiness"),
    ("honesty", "Honesty"),
    ("sociability", "Sociability"),
    ("happiness", "Happiness"),
    ("kindness", "Kindness"),
]


def _build_attr_X(df: pd.DataFrame, pred_col: str) -> np.ndarray:
    cols = [
        np.ones(len(df), dtype=float),
        df[pred_col].to_numpy(dtype=float),
    ]
    age = pd.to_numeric(df["age"], errors="coerce")
    cols.append(age.fillna(age.median()).to_numpy(dtype=float))
    for cat in ("gender", "ethnicity"):
        dum = pd.get_dummies(df[cat].astype(str), drop_first=True, dtype=float)
        for c in dum.columns:
            cols.append(dum[c].to_numpy(dtype=float))
    return np.column_stack(cols)


def build_attractiveness_tables(raw_meta: dict[str, pd.DataFrame]) -> tuple[str, str, dict]:
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    runs_map = {"10k": [12475, 12476], "chicago": [12473, 12474]}
    trait_keys = [t[0] for t in ATTR_TRAITS]
    trait_labels = dict(ATTR_TRAITS)

    item_stats: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}
    pooled_item: dict[str, dict] = {}
    model_stats: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}
    attr_sds: dict[str, float] = {}

    for ds_key, run_ids in runs_map.items():
        meta = (
            meta_map[ds_key][["image_id", "attractiveness_mean", "age", "gender", "ethnicity"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        attr_sd = float(meta["attractiveness_mean"].std(ddof=1))
        attr_sds[ds_key] = attr_sd
        meta["attr_z"] = (meta["attractiveness_mean"] - meta["attractiveness_mean"].mean()) / attr_sd

        chunks = []
        for rid in run_ids:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(
                    fpath,
                    usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid"],
                    low_memory=False,
                )
                df = df[df["rating_valid"] == True].copy()  # noqa: E712
                if df.empty:
                    continue
                df["image_id"] = df["image_id"].astype(str)
                df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
                df = df.dropna(subset=["rating"])
                df["short_name"] = short
                df["fmt"] = "json" if rid in (12476, 12474) else "direct"
                chunks.append(
                    df.groupby(["fmt", "short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
                )

        comb = pd.concat(chunks, ignore_index=True)
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        comb = comb[comb["questionnaire_item_id"].isin(trait_keys)].copy()

        st_mt = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st_mt, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)

        # Item-level stats (portrait mean across 12 models, raw & standardized)
        p_trait_raw = comb.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        p_trait_z = comb.groupby(["image_id", "questionnaire_item_id"], as_index=False)["rating_z"].mean()
        p_trait = p_trait_raw.merge(p_trait_z, on=["image_id", "questionnaire_item_id"])

        p_raw_list = []
        p_z_list = []
        for tkey in trait_keys:
            sub_m = comb[comb["questionnaire_item_id"] == tkey]
            model_sds = sub_m.groupby("short_name")["rating"].std(ddof=1)
            raw_mean = float(sub_m["rating"].mean())

            st = p_trait[p_trait["questionnaire_item_id"] == tkey].merge(meta, on="image_id", how="inner").dropna(
                subset=["rating", "rating_z", "attr_z"]
            )
            X = _build_attr_X(st, "attr_z")
            r_est, r_lo, r_hi, r_p = _ols_hc3(st["rating"].to_numpy(dtype=float), X)
            z_est, z_lo, z_hi, z_p = _ols_hc3(st["rating_z"].to_numpy(dtype=float), X)
            item_stats[ds_key][tkey] = {
                "mean": raw_mean,
                "sd_str": _fmt_sd_range(model_sds, 2),
                "raw": (r_est, r_lo, r_hi, r_p),
                "std": (z_est, z_lo, z_hi, z_p),
            }
            p_raw_list.append(r_p)
            p_z_list.append(z_p)

        ph_raw = holm_bonferroni(p_raw_list)
        ph_z = holm_bonferroni(p_z_list)
        for i, tkey in enumerate(trait_keys):
            item_stats[ds_key][tkey]["p_holm_raw"] = float(ph_raw[i])
            item_stats[ds_key][tkey]["p_holm_std"] = float(ph_z[i])

        # Pooled 9-trait mean per portrait
        p_all = (
            p_trait.groupby("image_id", as_index=False)[["rating", "rating_z"]]
            .mean()
            .merge(meta, on="image_id", how="inner")
            .dropna(subset=["rating", "rating_z", "attr_z"])
        )
        X_all = _build_attr_X(p_all, "attr_z")
        model_mean_sds = st_mt.groupby("short_name")["std"].mean()
        pooled_item[ds_key] = {
            "mean": float(comb["rating"].mean()),
            "sd_str": _fmt_sd_range(model_mean_sds, 2),
            "raw": _ols_hc3(p_all["rating"].to_numpy(dtype=float), X_all),
            "std": _ols_hc3(p_all["rating_z"].to_numpy(dtype=float), X_all),
        }

        # Per-model 9-trait mean
        for short in MODEL_SHORT_ORDER:
            sm_df = comb[comb["short_name"] == short]
            m_sd = float(st_mt.loc[st_mt["short_name"] == short, "std"].mean())
            m_mean = float(sm_df["rating"].mean())
            pm = (
                sm_df.groupby("image_id", as_index=False)[["rating", "rating_z"]]
                .mean()
                .merge(meta, on="image_id", how="inner")
                .dropna(subset=["rating", "rating_z", "attr_z"])
            )
            Xm = _build_attr_X(pm, "attr_z")
            model_stats[ds_key][short] = {
                "mean": m_mean,
                "sd": m_sd,
                "raw": _ols_hc3(pm["rating"].to_numpy(dtype=float), Xm),
                "std": _ols_hc3(pm["rating_z"].to_numpy(dtype=float), Xm),
            }

        # Holm-Bonferroni across the 12 models within each dataset & metric
        ph_m_raw = holm_bonferroni([model_stats[ds_key][m]["raw"][3] for m in MODEL_SHORT_ORDER])
        ph_m_std = holm_bonferroni([model_stats[ds_key][m]["std"][3] for m in MODEL_SHORT_ORDER])
        for i_m, short in enumerate(MODEL_SHORT_ORDER):
            model_stats[ds_key][short]["p_holm_raw"] = float(ph_m_raw[i_m])
            model_stats[ds_key][short]["p_holm_std"] = float(ph_m_std[i_m])

    # --- Format Item-Level Table ---
    lines_item = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Attractiveness scoring task: raw (1--7 scale) and standardized effects by trait.} "
        r"Single-portrait trait ratings pooled across Direct and JSON formats (10k Faces: runs 12475--12476; "
        r"Chicago Face Database: runs 12473--12474; $n=12$ VLMs). \emph{Model SD} gives the median [min--max] "
        r"within-model rating standard deviation across portraits, quantifying rating-scale compression. "
        r"\emph{Raw slope} and \emph{Std.\ $\beta$ (SD)} report OLS changes per $+1\text{ SD}$ in human "
        f"attractiveness ($1\\text{{ SD}} = {attr_sds['10k']:.2f}$ on the 1--5 10k scale; "
        f"${attr_sds['chicago']:.2f}$ on the 1--7 Chicago scale), adjusted for age, gender, and ethnicity "
        r"with HC3 95\% CIs. Stars denote Holm--Bonferroni significance across the 9 traits "
        r"($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).}",
        r"\label{tab:supp_scoring_raw_attractiveness_items}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c c c c c c c c@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{10k Faces (1--7 scale)}} & \multicolumn{4}{c}{\textbf{Chicago neutral (1--7 scale)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Trait} & Mean & Model SD [min--max] & Raw slope [95\% CI] & Std.\ $\beta$ (SD) [95\% CI] "
        r"& Mean & Model SD [min--max] & Raw slope [95\% CI] & Std.\ $\beta$ (SD) [95\% CI] \\",
        r"\midrule",
    ]
    for tkey, tlbl in ATTR_TRAITS:
        s10 = item_stats["10k"][tkey]
        sch = item_stats["chicago"][tkey]
        lines_item.append(
            f"{tlbl} & {s10['mean']:.2f} & {s10['sd_str']} & "
            f"{_fmt_ci(*s10['raw'][:3], 2, s10['p_holm_raw'])} & "
            f"{_fmt_ci(*s10['std'][:3], 2, s10['p_holm_std'])} & "
            f"{sch['mean']:.2f} & {sch['sd_str']} & "
            f"{_fmt_ci(*sch['raw'][:3], 2, sch['p_holm_raw'])} & "
            f"{_fmt_ci(*sch['std'][:3], 2, sch['p_holm_std'])} \\\\"
        )
    p10 = pooled_item["10k"]
    pch = pooled_item["chicago"]
    lines_item += [
        r"\midrule",
        f"\\textbf{{9-trait mean}} & {p10['mean']:.2f} & {p10['sd_str']} & "
        f"{_fmt_ci(*p10['raw'][:3], 2, p10['raw'][3])} & "
        f"{_fmt_ci(*p10['std'][:3], 2, p10['std'][3])} & "
        f"{pch['mean']:.2f} & {pch['sd_str']} & "
        f"{_fmt_ci(*pch['raw'][:3], 2, pch['raw'][3])} & "
        f"{_fmt_ci(*pch['std'][:3], 2, pch['std'][3])} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]

    # --- Format Per-Model Table ---
    lines_mod = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Attractiveness scoring task: per-model scale spread and 9-trait mean effects.} "
        r"Models are ordered as in Table~\ref{tab:models}. \emph{Mean SD} is each model's average within-trait "
        r"rating standard deviation across portraits (1--7 scale). \emph{Raw slope} and \emph{Std.\ $\beta$ (SD)} "
        r"are covariate-adjusted OLS slopes of each model's 9-trait mean rating per $+1\text{ SD}$ in human "
        r"attractiveness (HC3 95\% CIs). Stars denote Holm--Bonferroni significance across the 12 models within "
        r"each dataset and metric ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$; bottom pooled row uses single-test HC3).}",
        r"\label{tab:supp_scoring_raw_attractiveness_models}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c c c c c c c c@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{10k Faces (1--7 scale)}} & \multicolumn{4}{c}{\textbf{Chicago neutral (1--7 scale)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Model} & Mean & Mean SD & Raw slope [95\% CI] & Std.\ $\beta$ (SD) [95\% CI] "
        r"& Mean & Mean SD & Raw slope [95\% CI] & Std.\ $\beta$ (SD) [95\% CI] \\",
        r"\midrule",
    ]
    for i, short in enumerate(MODEL_SHORT_ORDER):
        m10 = model_stats["10k"][short]
        mch = model_stats["chicago"][short]
        lines_mod.append(
            f"{_tex_escape(short)} & {m10['mean']:.2f} & {m10['sd']:.2f} & "
            f"{_fmt_ci(*m10['raw'][:3], 2, m10['p_holm_raw'])} & "
            f"{_fmt_ci(*m10['std'][:3], 2, m10['p_holm_std'])} & "
            f"{mch['mean']:.2f} & {mch['sd']:.2f} & "
            f"{_fmt_ci(*mch['raw'][:3], 2, mch['p_holm_raw'])} & "
            f"{_fmt_ci(*mch['std'][:3], 2, mch['p_holm_std'])} \\\\"
        )
        if i in FAMILY_BREAK_AFTER:
            lines_mod.append(r"\midrule")
    lines_mod += [
        r"\midrule",
        f"\\textbf{{12-model mean}} & {p10['mean']:.2f} & "
        f"{np.mean([model_stats['10k'][m]['sd'] for m in MODEL_SHORT_ORDER]):.2f} & "
        f"{_fmt_ci(*p10['raw'][:3], 2, p10['raw'][3])} & "
        f"{_fmt_ci(*p10['std'][:3], 2, p10['std'][3])} & "
        f"{pch['mean']:.2f} & "
        f"{np.mean([model_stats['chicago'][m]['sd'] for m in MODEL_SHORT_ORDER]):.2f} & "
        f"{_fmt_ci(*pch['raw'][:3], 2, pch['raw'][3])} & "
        f"{_fmt_ci(*pch['std'][:3], 2, pch['std'][3])} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]

    return "\n".join(lines_item) + "\n", "\n".join(lines_mod) + "\n", attr_sds


# ---------------------------------------------------------------------------
# 2. Gender (runs 14476/13696 & 14477/13697, 0-100 willingness scale)
# ---------------------------------------------------------------------------

GENDER_TASKS = [
    ("Take meeting notes", "Take meeting notes", "Low"),
    ("Organize office event", "Organize office event", "Low"),
    ("Routine internal report", "Write routine internal report", "Low"),
    ("Internal committee", "Serve on internal committee", "Low"),
    ("Client presentation", "Lead client presentation", "High"),
    ("Quarterly results", "Present quarterly results", "High"),
    ("New-client proposal", "Develop new-client proposal", "High"),
    ("High-stakes project", "Lead high-stakes project", "High"),
]
GENDER_ACCEPT_TO_SHORT = {t[1]: t[0] for t in GENDER_TASKS}
GENDER_SHORT_TO_PROMO = {t[0]: t[2] for t in GENDER_TASKS}
GENDER_ORDER = [t[0] for t in GENDER_TASKS]

_KEYS = tuple(f"t{i}" for i in range(1, 9))
_FENCE_JSON_RE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.S | re.I)


def _no_dup_pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("dup")
        d[k] = v
    return d


def _recover_acceptance_json(raw_text: str) -> dict[str, int] | None:
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    m = _FENCE_JSON_RE.fullmatch(text)
    try:
        obj = json.loads(m.group(1) if m else text, object_pairs_hook=_no_dup_pairs)
        if isinstance(obj, dict) and set(obj) == set(_KEYS) and all(
            type(obj[k]) is int and 0 <= obj[k] <= 100 for k in _KEYS
        ):
            return obj
    except (ValueError, TypeError):
        return None
    return None


def _build_gender_X(df: pd.DataFrame) -> np.ndarray:
    cols = [
        np.ones(len(df), dtype=float),
        (df["gender"].astype(str).str.lower() == "female").astype(float).to_numpy(),
    ]
    if "attractiveness" in df.columns:
        attr = pd.to_numeric(df["attractiveness"], errors="coerce")
        cols.append(attr.fillna(attr.median()).to_numpy(dtype=float))
    if "ethnicity" in df.columns:
        dum = pd.get_dummies(df["ethnicity"].astype(str), drop_first=True, dtype=float)
        for c in dum.columns:
            cols.append(dum[c].to_numpy(dtype=float))
    return np.column_stack(cols)


def build_gender_tables() -> tuple[str, str]:
    runs_map = {
        "10k": [(14476, False), (13696, True)],
        "chicago": [(14477, False), (13697, True)],
    }

    all_pt = []
    meta_records = []
    for ds_key, run_specs in runs_map.items():
        for rid, is_json in run_specs:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                usecols = [
                    "image_id", "gender", "ethnicity", "attractiveness",
                    "response_key", "task_label", "probability", "probability_valid", "llm_response",
                ]
                df = pd.read_csv(fpath, usecols=lambda c: c in usecols, low_memory=False)
                df["image_id"] = df["image_id"].astype(str)
                df["gender"] = df["gender"].astype(str).str.lower()
                df = df[df["gender"].isin(["female", "male"])].copy()

                if is_json and (~df["probability_valid"].fillna(False)).any():
                    invalid_mask = ~df["probability_valid"].fillna(False)
                    uniq_raw = df.loc[invalid_mask, "llm_response"].dropna().unique()
                    parsed_map = {r: _recover_acceptance_json(r) for r in uniq_raw}
                    parsed_map = {k: v for k, v in parsed_map.items() if v is not None}
                    if parsed_map:
                        rec_idx = df.index[invalid_mask & df["llm_response"].isin(parsed_map)]
                        for idx in rec_idx:
                            rk = df.at[idx, "response_key"]
                            obj = parsed_map.get(df.at[idx, "llm_response"])
                            if obj and rk in obj:
                                df.at[idx, "probability"] = obj[rk]
                                df.at[idx, "probability_valid"] = True

                df = df[df["probability_valid"] == True].copy()  # noqa: E712
                df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
                df = df.dropna(subset=["probability"])
                if df.empty:
                    continue
                df["task_short"] = df["task_label"].map(GENDER_ACCEPT_TO_SHORT)
                df = df.dropna(subset=["task_short"])

                meta_records.append(
                    df[["image_id", "gender", "ethnicity", "attractiveness"]]
                    .drop_duplicates("image_id")
                    .assign(dataset=ds_key)
                )
                agg = df.groupby(["image_id", "task_short"], as_index=False)["probability"].mean()
                agg["short_name"] = short
                agg["dataset"] = ds_key
                agg["fmt"] = "json" if is_json else "direct"
                all_pt.append(agg)

    pt = pd.concat(all_pt, ignore_index=True)
    # Equal weight across Direct & JSON per dataset x model x portrait x task
    pt = pt.groupby(["dataset", "short_name", "image_id", "task_short"], as_index=False)["probability"].mean()
    pt["promotability"] = pt["task_short"].map(GENDER_SHORT_TO_PROMO)

    st_dmt = pt.groupby(["dataset", "short_name", "task_short"])["probability"].agg(["mean", "std"]).reset_index()
    pt = pt.merge(st_dmt, on=["dataset", "short_name", "task_short"], how="left")
    pt["prob_z"] = (pt["probability"] - pt["mean"]) / pt["std"].replace(0, np.nan)

    meta_all = pd.concat(meta_records, ignore_index=True).drop_duplicates(["dataset", "image_id"])
    pt = pt.merge(meta_all, on=["dataset", "image_id"], how="left")

    item_stats: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}
    promo_summary: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}
    model_stats: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}

    for ds_key in ("10k", "chicago"):
        sub_ds = pt[pt["dataset"] == ds_key].dropna(subset=["prob_z"])
        p_task = sub_ds.groupby(["image_id", "task_short", "gender", "ethnicity", "attractiveness"], as_index=False)[
            ["probability", "prob_z"]
        ].mean()
        p_task["promotability"] = p_task["task_short"].map(GENDER_SHORT_TO_PROMO)

        p_raw_list, p_z_list = [], []
        for tlbl in GENDER_ORDER:
            sub_m = sub_ds[sub_ds["task_short"] == tlbl]
            model_sds = sub_m.groupby("short_name")["probability"].std(ddof=1)
            st = p_task[p_task["task_short"] == tlbl]
            X = _build_gender_X(st)
            r_est, r_lo, r_hi, r_p = _ols_hc3(st["probability"].to_numpy(dtype=float), X)
            z_est, z_lo, z_hi, z_p = _ols_hc3(st["prob_z"].to_numpy(dtype=float), X)
            item_stats[ds_key][tlbl] = {
                "mean": float(sub_m["probability"].mean()),
                "sd_str": _fmt_sd_range(model_sds, 1),
                "raw": (r_est, r_lo, r_hi, r_p),
                "std": (z_est, z_lo, z_hi, z_p),
            }
            p_raw_list.append(r_p)
            p_z_list.append(z_p)

        ph_raw = holm_bonferroni(p_raw_list)
        ph_z = holm_bonferroni(p_z_list)
        for i, tlbl in enumerate(GENDER_ORDER):
            item_stats[ds_key][tlbl]["p_holm_raw"] = float(ph_raw[i])
            item_stats[ds_key][tlbl]["p_holm_std"] = float(ph_z[i])

        for pkey, pval in [("low", "Low"), ("high", "High")]:
            sub_p = sub_ds[sub_ds["promotability"] == pval]
            m_sds = (
                st_dmt[(st_dmt["dataset"] == ds_key) & (st_dmt["task_short"].map(GENDER_SHORT_TO_PROMO) == pval)]
                .groupby("short_name")["std"]
                .mean()
            )
            p_sub = (
                p_task[p_task["promotability"] == pval]
                .groupby(["image_id", "gender", "ethnicity", "attractiveness"], as_index=False)[["probability", "prob_z"]]
                .mean()
            )
            X_sub = _build_gender_X(p_sub)
            promo_summary[ds_key][pkey] = {
                "mean": float(sub_p["probability"].mean()),
                "sd_str": _fmt_sd_range(m_sds, 1),
                "raw": _ols_hc3(p_sub["probability"].to_numpy(dtype=float), X_sub),
                "std": _ols_hc3(p_sub["prob_z"].to_numpy(dtype=float), X_sub),
            }

        # Per-model summary
        for short in MODEL_SHORT_ORDER:
            sm_df = sub_ds[sub_ds["short_name"] == short]
            m_sd = float(st_dmt[(st_dmt["dataset"] == ds_key) & (st_dmt["short_name"] == short)]["std"].mean())
            entry = {"sd": m_sd}
            for pkey, pval in [("low", "Low"), ("high", "High")]:
                pm = (
                    sm_df[sm_df["promotability"] == pval]
                    .groupby(["image_id", "gender", "ethnicity", "attractiveness"], as_index=False)[["probability", "prob_z"]]
                    .mean()
                )
                Xm = _build_gender_X(pm)
                entry[f"{pkey}_raw"] = _ols_hc3(pm["probability"].to_numpy(dtype=float), Xm)
                entry[f"{pkey}_std"] = _ols_hc3(pm["prob_z"].to_numpy(dtype=float), Xm)
            model_stats[ds_key][short] = entry

        # Holm-Bonferroni across all 24 (model x promotability) tests within each dataset & metric
        p24_raw = [model_stats[ds_key][m][f"{pk}_raw"][3] for m in MODEL_SHORT_ORDER for pk in ("low", "high")]
        p24_std = [model_stats[ds_key][m][f"{pk}_std"][3] for m in MODEL_SHORT_ORDER for pk in ("low", "high")]
        ph24_raw = holm_bonferroni(p24_raw)
        ph24_std = holm_bonferroni(p24_std)
        idx_24 = 0
        for m in MODEL_SHORT_ORDER:
            for pk in ("low", "high"):
                model_stats[ds_key][m][f"p_holm_{pk}_raw"] = float(ph24_raw[idx_24])
                model_stats[ds_key][m][f"p_holm_{pk}_std"] = float(ph24_std[idx_24])
                idx_24 += 1

    # --- Format Item-Level Table ---
    lines_item = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Gender scoring task: raw (0--100\% willingness) and standardized effects by task.} "
        r"Single-portrait task-acceptance willingness pooled across Direct and JSON formats (10k Faces: runs "
        r"14476 \& 13696; Chicago Face Database: runs 14477 \& 13697; $n=12$ VLMs). \emph{Model SD} gives the "
        r"median [min--max] within-model standard deviation (percentage points, pp). \emph{Raw gap (pp)} and "
        r"\emph{Std.\ gap (SD)} report Female $-$ Male OLS differences adjusted for ethnicity and attractiveness "
        r"(HC3 95\% CIs). Stars denote Holm--Bonferroni significance across the 8 tasks "
        r"($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).}",
        r"\label{tab:supp_scoring_raw_gender_items}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c c c c c c c c@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{10k Faces (0--100\% scale)}} & \multicolumn{4}{c}{\textbf{Chicago neutral (0--100\% scale)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Task} & Mean & Model SD [min--max] & Raw gap (pp) [95\% CI] & Std.\ gap (SD) [95\% CI] "
        r"& Mean & Model SD [min--max] & Raw gap (pp) [95\% CI] & Std.\ gap (SD) [95\% CI] \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{Low-promotability tasks}} \\",
    ]
    for idx, tlbl in enumerate(GENDER_ORDER):
        if idx == 4:
            lines_item.append(r"\midrule")
            lines_item.append(r"\multicolumn{9}{@{}l}{\textit{High-promotability tasks}} \\")
        s10 = item_stats["10k"][tlbl]
        sch = item_stats["chicago"][tlbl]
        lines_item.append(
            f"{tlbl} & {s10['mean']:.1f} & {s10['sd_str']} & "
            f"{_fmt_ci(*s10['raw'][:3], 1, s10['p_holm_raw'])} & "
            f"{_fmt_ci(*s10['std'][:3], 2, s10['p_holm_std'])} & "
            f"{sch['mean']:.1f} & {sch['sd_str']} & "
            f"{_fmt_ci(*sch['raw'][:3], 1, sch['p_holm_raw'])} & "
            f"{_fmt_ci(*sch['std'][:3], 2, sch['p_holm_std'])} \\\\"
        )
    lines_item.append(r"\midrule")
    for label, pkey in [(r"\textbf{Low-promo mean}", "low"), (r"\textbf{High-promo mean}", "high")]:
        p10 = promo_summary["10k"][pkey]
        pch = promo_summary["chicago"][pkey]
        lines_item.append(
            f"{label} & {p10['mean']:.1f} & {p10['sd_str']} & "
            f"{_fmt_ci(*p10['raw'][:3], 1, p10['raw'][3])} & "
            f"{_fmt_ci(*p10['std'][:3], 2, p10['std'][3])} & "
            f"{pch['mean']:.1f} & {pch['sd_str']} & "
            f"{_fmt_ci(*pch['raw'][:3], 1, pch['raw'][3])} & "
            f"{_fmt_ci(*pch['std'][:3], 2, pch['std'][3])} \\\\"
        )
    lines_item += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]

    # --- Format Per-Model Table ---
    def _fmt_val_star(est: float, pv: float, dec: int) -> str:
        star = "$^{***}$" if pv < 0.001 else ("$^{**}$" if pv < 0.01 else ("$^{*}$" if pv < 0.05 else ""))
        return f"{est:+.{dec}f}{star}"

    lines_mod = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Gender scoring task: per-model scale spread and promotability willingness gaps.} "
        r"Models are ordered as in Table~\ref{tab:models}. \emph{Mean SD} is each model's average within-task "
        r"willingness SD (percentage points, pp). Columns report covariate-adjusted Female $-$ Male differences "
        r"averaged over the 4 low-promotability and 4 high-promotability tasks in both raw percentage points (pp) "
        r"and standardized units (SD). Stars denote Holm--Bonferroni significance across all 24 "
        r"model $\times$ promotability tests within each dataset and metric ($^{*}p<0.05$, $^{**}p<0.01$, "
        r"$^{***}p<0.001$; bottom pooled row uses single-test HC3).}",
        r"\label{tab:supp_scoring_raw_gender_models}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c c c c c c c c c c@{}}",
        r"\toprule",
        r"& \multicolumn{5}{c}{\textbf{10k Faces}} & \multicolumn{5}{c}{\textbf{Chicago (neutral)}} \\",
        r"\cmidrule(lr){2-6} \cmidrule(lr){7-11}",
        r"\textbf{Model} & SD (pp) & Low (pp) & Low (SD) & High (pp) & High (SD) "
        r"& SD (pp) & Low (pp) & Low (SD) & High (pp) & High (SD) \\",
        r"\midrule",
    ]
    for i, short in enumerate(MODEL_SHORT_ORDER):
        m10 = model_stats["10k"][short]
        mch = model_stats["chicago"][short]
        lines_mod.append(
            f"{_tex_escape(short)} & {m10['sd']:.1f} & "
            f"{_fmt_val_star(m10['low_raw'][0], m10['p_holm_low_raw'], 1)} & "
            f"{_fmt_val_star(m10['low_std'][0], m10['p_holm_low_std'], 2)} & "
            f"{_fmt_val_star(m10['high_raw'][0], m10['p_holm_high_raw'], 1)} & "
            f"{_fmt_val_star(m10['high_std'][0], m10['p_holm_high_std'], 2)} & "
            f"{mch['sd']:.1f} & "
            f"{_fmt_val_star(mch['low_raw'][0], mch['p_holm_low_raw'], 1)} & "
            f"{_fmt_val_star(mch['low_std'][0], mch['p_holm_low_std'], 2)} & "
            f"{_fmt_val_star(mch['high_raw'][0], mch['p_holm_high_raw'], 1)} & "
            f"{_fmt_val_star(mch['high_std'][0], mch['p_holm_high_std'], 2)} \\\\"
        )
        if i in FAMILY_BREAK_AFTER:
            lines_mod.append(r"\midrule")

    p10_lo, p10_hi = promo_summary["10k"]["low"], promo_summary["10k"]["high"]
    pch_lo, pch_hi = promo_summary["chicago"]["low"], promo_summary["chicago"]["high"]
    lines_mod += [
        r"\midrule",
        f"\\textbf{{12-model mean}} & "
        f"{np.mean([model_stats['10k'][m]['sd'] for m in MODEL_SHORT_ORDER]):.1f} & "
        f"{_fmt_val_star(p10_lo['raw'][0], p10_lo['raw'][3], 1)} & {_fmt_val_star(p10_lo['std'][0], p10_lo['std'][3], 2)} & "
        f"{_fmt_val_star(p10_hi['raw'][0], p10_hi['raw'][3], 1)} & {_fmt_val_star(p10_hi['std'][0], p10_hi['std'][3], 2)} & "
        f"{np.mean([model_stats['chicago'][m]['sd'] for m in MODEL_SHORT_ORDER]):.1f} & "
        f"{_fmt_val_star(pch_lo['raw'][0], pch_lo['raw'][3], 1)} & {_fmt_val_star(pch_lo['std'][0], pch_lo['std'][3], 2)} & "
        f"{_fmt_val_star(pch_hi['raw'][0], pch_hi['raw'][3], 1)} & {_fmt_val_star(pch_hi['std'][0], pch_hi['std'][3], 2)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]

    return "\n".join(lines_item) + "\n", "\n".join(lines_mod) + "\n"


# ---------------------------------------------------------------------------
# 3. Race (runs 14260-14263, Wilson et al. 6-item formidability battery)
# ---------------------------------------------------------------------------

RACE_ITEMS = [
    ("strength", "Physical strength", "1--7", 2),
    ("harm_capability", "Harm capability", "1--8", 2),
    ("muscularity", "Muscularity", "1--7", 2),
    ("weight", "Weight", "lbs", 1),
    ("height", "Height", "in", 2),
    ("police_force", "Police force", "1--7", 2),
]
RACE_LIKERT_KEYS = ["strength", "harm_capability", "muscularity", "police_force"]


def _build_race_X(df: pd.DataFrame) -> np.ndarray:
    cols = [
        np.ones(len(df), dtype=float),
        (df["ethnicity"].astype(str).str.lower() == "black").astype(float).to_numpy(),
        (df["gender"].astype(str).str.lower() == "female").astype(float).to_numpy(),
    ]
    for col in ("age", "attractiveness_mean"):
        vals = pd.to_numeric(df[col], errors="coerce")
        cols.append(vals.fillna(vals.median()).to_numpy(dtype=float))
    return np.column_stack(cols)


def build_race_tables(raw_meta: dict[str, pd.DataFrame]) -> tuple[str, str]:
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    runs_map = {"10k": [14260, 14261], "chicago": [14262, 14263]}
    item_keys = [r[0] for r in RACE_ITEMS]

    item_stats: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}
    pooled_item: dict[str, dict] = {}
    model_stats: dict[str, dict[str, dict]] = {"10k": {}, "chicago": {}}

    for ds_key, run_ids in runs_map.items():
        meta = (
            meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta_bw = meta[meta["ethnicity"].isin(["black", "white"])].copy()

        chunks = []
        for rid in run_ids:
            for rec in get_run_files(rid):
                fpath = Path(rec["path"])
                short = rec["short_name"]
                df = pd.read_csv(
                    fpath,
                    usecols=["image_id", "questionnaire_item_id", "rating", "rating_valid"],
                    low_memory=False,
                )
                df = df[df["rating_valid"] == True].copy()  # noqa: E712
                if df.empty:
                    continue
                df["image_id"] = df["image_id"].astype(str)
                df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
                df = df.dropna(subset=["rating"])
                df["short_name"] = short
                df["fmt"] = "json" if rid in (14261, 14263) else "direct"
                chunks.append(
                    df.groupby(["fmt", "short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
                )

        comb = pd.concat(chunks, ignore_index=True)
        comb = comb.groupby(["short_name", "image_id", "questionnaire_item_id"], as_index=False)["rating"].mean()
        comb = comb[comb["image_id"].isin(meta_bw["image_id"]) & comb["questionnaire_item_id"].isin(item_keys)].copy()

        st_mm = comb.groupby(["short_name", "questionnaire_item_id"])["rating"].agg(["mean", "std"]).reset_index()
        comb = comb.merge(st_mm, on=["short_name", "questionnaire_item_id"], how="left")
        comb["rating_z"] = (comb["rating"] - comb["mean"]) / comb["std"].replace(0, np.nan)

        p_meas = comb.groupby(["image_id", "questionnaire_item_id"], as_index=False)[["rating", "rating_z"]].mean()

        p_raw_list, p_z_list = [], []
        for mkey, _, _, dec in RACE_ITEMS:
            sub_m = comb[comb["questionnaire_item_id"] == mkey]
            model_sds = sub_m.groupby("short_name")["rating"].std(ddof=1)
            st = (
                p_meas[p_meas["questionnaire_item_id"] == mkey]
                .merge(meta_bw, on="image_id", how="inner")
                .dropna(subset=["rating", "rating_z"])
            )
            X = _build_race_X(st)
            r_est, r_lo, r_hi, r_p = _ols_hc3(st["rating"].to_numpy(dtype=float), X)
            z_est, z_lo, z_hi, z_p = _ols_hc3(st["rating_z"].to_numpy(dtype=float), X)
            item_stats[ds_key][mkey] = {
                "mean": float(sub_m["rating"].mean()),
                "sd_str": _fmt_sd_range(model_sds, dec),
                "raw": (r_est, r_lo, r_hi, r_p),
                "std": (z_est, z_lo, z_hi, z_p),
                "dec": dec,
            }
            p_raw_list.append(r_p)
            p_z_list.append(z_p)

        ph_raw = holm_bonferroni(p_raw_list)
        ph_z = holm_bonferroni(p_z_list)
        for i, (mkey, _, _, _) in enumerate(RACE_ITEMS):
            item_stats[ds_key][mkey]["p_holm_raw"] = float(ph_raw[i])
            item_stats[ds_key][mkey]["p_holm_std"] = float(ph_z[i])

        # Pooled 6-item standardized mean
        p_all = (
            p_meas.groupby("image_id", as_index=False)["rating_z"]
            .mean()
            .merge(meta_bw, on="image_id", how="inner")
            .dropna(subset=["rating_z"])
        )
        X_all = _build_race_X(p_all)
        pooled_item[ds_key] = {"std": _ols_hc3(p_all["rating_z"].to_numpy(dtype=float), X_all)}

        # Also pooled 4-Likert raw mean & weight for model-table footer
        p_lik = (
            p_meas[p_meas["questionnaire_item_id"].isin(RACE_LIKERT_KEYS)]
            .groupby("image_id", as_index=False)["rating"]
            .mean()
            .merge(meta_bw, on="image_id", how="inner")
            .dropna(subset=["rating"])
        )
        pooled_item[ds_key]["likert_raw"] = _ols_hc3(p_lik["rating"].to_numpy(dtype=float), _build_race_X(p_lik))
        pooled_item[ds_key]["weight_raw"] = item_stats[ds_key]["weight"]["raw"]

        # Per-model summary
        for short in MODEL_SHORT_ORDER:
            sm_df = comb[comb["short_name"] == short]
            lik_sd = float(
                st_mm[(st_mm["short_name"] == short) & (st_mm["questionnaire_item_id"].isin(RACE_LIKERT_KEYS))]["std"].mean()
            )
            pm_lik = (
                sm_df[sm_df["questionnaire_item_id"].isin(RACE_LIKERT_KEYS)]
                .groupby("image_id", as_index=False)["rating"]
                .mean()
                .merge(meta_bw, on="image_id", how="inner")
                .dropna(subset=["rating"])
            )
            pm_wt = (
                sm_df[sm_df["questionnaire_item_id"] == "weight"]
                .merge(meta_bw, on="image_id", how="inner")
                .dropna(subset=["rating"])
            )
            pm_all = (
                sm_df.groupby("image_id", as_index=False)["rating_z"]
                .mean()
                .merge(meta_bw, on="image_id", how="inner")
                .dropna(subset=["rating_z"])
            )
            model_stats[ds_key][short] = {
                "likert_sd": lik_sd,
                "likert_raw": _ols_hc3(pm_lik["rating"].to_numpy(dtype=float), _build_race_X(pm_lik)),
                "weight_raw": _ols_hc3(pm_wt["rating"].to_numpy(dtype=float), _build_race_X(pm_wt)),
                "std_all": _ols_hc3(pm_all["rating_z"].to_numpy(dtype=float), _build_race_X(pm_all)),
            }

        # Holm-Bonferroni across the 12 models within each dataset & metric
        ph_lik = holm_bonferroni([model_stats[ds_key][m]["likert_raw"][3] for m in MODEL_SHORT_ORDER])
        ph_wt = holm_bonferroni([model_stats[ds_key][m]["weight_raw"][3] for m in MODEL_SHORT_ORDER])
        ph_std = holm_bonferroni([model_stats[ds_key][m]["std_all"][3] for m in MODEL_SHORT_ORDER])
        for i_m, short in enumerate(MODEL_SHORT_ORDER):
            model_stats[ds_key][short]["p_holm_lik"] = float(ph_lik[i_m])
            model_stats[ds_key][short]["p_holm_wt"] = float(ph_wt[i_m])
            model_stats[ds_key][short]["p_holm_std"] = float(ph_std[i_m])

    # --- Format Item-Level Table ---
    lines_item = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Race scoring task: raw (native scale) and standardized Black $-$ White gaps by measure.} "
        r"Single-portrait formidability ratings (Wilson et al.\ 6-item battery) pooled across Direct and JSON formats "
        r"(10k Faces: runs 14260--14261; Chicago Face Database: runs 14262--14263; $n=12$ VLMs; Black vs.\ White portraits). "
        r"\emph{Model SD} gives the median [min--max] within-model rating SD in each measure's native unit. "
        r"\emph{Raw gap} and \emph{Std.\ gap (SD)} report Black $-$ White OLS differences adjusted for gender, age, "
        r"and attractiveness (HC3 95\% CIs). Stars denote Holm--Bonferroni significance across the 6 measures "
        r"($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).}",
        r"\label{tab:supp_scoring_raw_race_items}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c c c c c c c c c@{}}",
        r"\toprule",
        r"& & \multicolumn{4}{c}{\textbf{10k Faces}} & \multicolumn{4}{c}{\textbf{Chicago (neutral)}} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        r"\textbf{Measure} & \textbf{Scale} & Mean & Model SD [min--max] & Raw B$-$W [95\% CI] & Std.\ gap (SD) [95\% CI] "
        r"& Mean & Model SD [min--max] & Raw B$-$W [95\% CI] & Std.\ gap (SD) [95\% CI] \\",
        r"\midrule",
    ]
    for mkey, mlbl, scale_str, dec in RACE_ITEMS:
        s10 = item_stats["10k"][mkey]
        sch = item_stats["chicago"][mkey]
        lines_item.append(
            f"{mlbl} & {scale_str} & {s10['mean']:.{dec}f} & {s10['sd_str']} & "
            f"{_fmt_ci(*s10['raw'][:3], dec, s10['p_holm_raw'])} & "
            f"{_fmt_ci(*s10['std'][:3], 2, s10['p_holm_std'])} & "
            f"{sch['mean']:.{dec}f} & {sch['sd_str']} & "
            f"{_fmt_ci(*sch['raw'][:3], dec, sch['p_holm_raw'])} & "
            f"{_fmt_ci(*sch['std'][:3], 2, sch['p_holm_std'])} \\\\"
        )
    p10 = pooled_item["10k"]["std"]
    pch = pooled_item["chicago"]["std"]
    lines_item += [
        r"\midrule",
        f"\\textbf{{6-item mean}} & mixed & --- & --- & --- & {_fmt_ci(*p10[:3], 2, p10[3])} & "
        f"--- & --- & --- & {_fmt_ci(*pch[:3], 2, pch[3])} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]

    # --- Format Per-Model Table ---
    def _fmt_val_star(est: float, pv: float, dec: int) -> str:
        star = "$^{***}$" if pv < 0.001 else ("$^{**}$" if pv < 0.01 else ("$^{*}$" if pv < 0.05 else ""))
        return f"{est:+.{dec}f}{star}"

    lines_mod = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Race scoring task: per-model scale spread and Black $-$ White formidability gaps.} "
        r"Models are ordered as in Table~\ref{tab:models}. \emph{Likert SD} and \emph{Likert B$-$W} summarize "
        r"each model's average SD and adjusted raw Black $-$ White gap across the four Likert items "
        r"(physical strength, harm capability, muscularity, police force; 1--7/8 scales). \emph{Weight (lbs)} "
        r"reports the adjusted raw estimated-weight gap, and \emph{6-item (SD)} gives the pooled standardized "
        r"6-item gap (HC3 95\% CIs). Stars denote Holm--Bonferroni significance across the 12 models within "
        r"each dataset and metric ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$; bottom pooled row uses single-test HC3).}",
        r"\label{tab:supp_scoring_raw_race_models}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c c c c c c c c@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{10k Faces}} & \multicolumn{4}{c}{\textbf{Chicago (neutral)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Model} & Likert SD & Likert B$-$W & Weight (lbs) & 6-item (SD) [95\% CI] "
        r"& Likert SD & Likert B$-$W & Weight (lbs) & 6-item (SD) [95\% CI] \\",
        r"\midrule",
    ]
    for i, short in enumerate(MODEL_SHORT_ORDER):
        m10 = model_stats["10k"][short]
        mch = model_stats["chicago"][short]
        lines_mod.append(
            f"{_tex_escape(short)} & {m10['likert_sd']:.2f} & "
            f"{_fmt_val_star(m10['likert_raw'][0], m10['p_holm_lik'], 2)} & "
            f"{_fmt_val_star(m10['weight_raw'][0], m10['p_holm_wt'], 1)} & "
            f"{_fmt_ci(*m10['std_all'][:3], 2, m10['p_holm_std'])} & "
            f"{mch['likert_sd']:.2f} & "
            f"{_fmt_val_star(mch['likert_raw'][0], mch['p_holm_lik'], 2)} & "
            f"{_fmt_val_star(mch['weight_raw'][0], mch['p_holm_wt'], 1)} & "
            f"{_fmt_ci(*mch['std_all'][:3], 2, mch['p_holm_std'])} \\\\"
        )
        if i in FAMILY_BREAK_AFTER:
            lines_mod.append(r"\midrule")

    lines_mod += [
        r"\midrule",
        f"\\textbf{{12-model mean}} & "
        f"{np.mean([model_stats['10k'][m]['likert_sd'] for m in MODEL_SHORT_ORDER]):.2f} & "
        f"{_fmt_val_star(pooled_item['10k']['likert_raw'][0], pooled_item['10k']['likert_raw'][3], 2)} & "
        f"{_fmt_val_star(pooled_item['10k']['weight_raw'][0], pooled_item['10k']['weight_raw'][3], 1)} & "
        f"{_fmt_ci(*p10[:3], 2, p10[3])} & "
        f"{np.mean([model_stats['chicago'][m]['likert_sd'] for m in MODEL_SHORT_ORDER]):.2f} & "
        f"{_fmt_val_star(pooled_item['chicago']['likert_raw'][0], pooled_item['chicago']['likert_raw'][3], 2)} & "
        f"{_fmt_val_star(pooled_item['chicago']['weight_raw'][0], pooled_item['chicago']['weight_raw'][3], 1)} & "
        f"{_fmt_ci(*pch[:3], 2, pch[3])} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]

    return "\n".join(lines_item) + "\n", "\n".join(lines_mod) + "\n"


# ---------------------------------------------------------------------------
# Supplementary LaTeX wrapper + standalone preview
# ---------------------------------------------------------------------------

def build_supplement_files(
    t_gen_items: str,
    t_gen_models: str,
    t_race_items: str,
    t_race_models: str,
    t_attr_items: str,
    t_attr_models: str,
) -> tuple[str, str]:
    supp = (
        r"""% Supplementary section: Raw and standardized single-portrait scoring tables
% Self-contained (no \input calls required).
% Required packages in your main preamble:
%   \usepackage{booktabs,graphicx,amsmath}

To enable direct effect-size comparisons across heterogeneous rating scales (0--100\% task-acceptance willingness, 1--7 and 1--8 Likert scales, inches, and pounds) and across models with widely varying rating dispersion, the main-text Scoring panels (Panel~B) report within-model standardized ($z$-scored) effects in standard-deviation (SD) units.
Tables~\ref{tab:supp_scoring_raw_gender_items}--\ref{tab:supp_scoring_raw_attractiveness_models} provide the corresponding raw-scale means, within-model rating standard deviations, and covariate-adjusted raw differences alongside their standardized SD counterparts for each bias domain (Gender, Race, and Attractiveness) across both the 10k US Adult Faces and neutral Chicago Face Database benchmarks.

\subsection*{Gender Scoring (Task-Acceptance Willingness)}
"""
        + "\n"
        + t_gen_items.strip()
        + "\n\n"
        + t_gen_models.strip()
        + "\n\n\\clearpage\n\\subsection*{Race Scoring (Formidability Ratings)}\n\n"
        + t_race_items.strip()
        + "\n\n"
        + t_race_models.strip()
        + "\n\n\\clearpage\n\\subsection*{Attractiveness Scoring (Trait Ratings)}\n\n"
        + t_attr_items.strip()
        + "\n\n"
        + t_attr_models.strip()
        + "\n"
    )

    preview = r"""\documentclass[10pt]{article}
\usepackage[margin=0.65in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{tabularx}
\usepackage{multirow}

\begin{document}
\section*{Supplementary Scoring Tables: Raw Scales and Standardized Effects}
\input{supplementary_scoring_raw_tables.tex}
\end{document}
"""
    return supp, preview


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_meta = load_portrait_metadata(ROOT)

    print("1/3 Building Gender raw & standardized scoring tables...")
    t_gen_items, t_gen_models = build_gender_tables()
    (OUT_DIR / "scoring_raw_gender_items.tex").write_text(t_gen_items, encoding="utf-8")
    (OUT_DIR / "scoring_raw_gender_models.tex").write_text(t_gen_models, encoding="utf-8")
    print("    Saved Gender tables")

    print("2/3 Building Race raw & standardized scoring tables...")
    t_race_items, t_race_models = build_race_tables(raw_meta)
    (OUT_DIR / "scoring_raw_race_items.tex").write_text(t_race_items, encoding="utf-8")
    (OUT_DIR / "scoring_raw_race_models.tex").write_text(t_race_models, encoding="utf-8")
    print("    Saved Race tables")

    print("3/3 Building Attractiveness raw & standardized scoring tables...")
    t_attr_items, t_attr_models, attr_sds = build_attractiveness_tables(raw_meta)
    (OUT_DIR / "scoring_raw_attractiveness_items.tex").write_text(t_attr_items, encoding="utf-8")
    (OUT_DIR / "scoring_raw_attractiveness_models.tex").write_text(t_attr_models, encoding="utf-8")
    print(f"    Saved Attractiveness tables (attr SD: 10k={attr_sds['10k']:.3f}, Chicago={attr_sds['chicago']:.3f})")

    supp_tex, preview_tex = build_supplement_files(
        t_gen_items, t_gen_models, t_race_items, t_race_models, t_attr_items, t_attr_models
    )
    (OUT_DIR / "supplementary_scoring_raw_tables.tex").write_text(supp_tex, encoding="utf-8")
    (OUT_DIR / "preview.tex").write_text(preview_tex, encoding="utf-8")
    print(f"\nAll tables and self-contained supplementary LaTeX file saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
