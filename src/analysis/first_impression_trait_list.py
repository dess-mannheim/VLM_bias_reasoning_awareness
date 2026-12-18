"""Compliance and attractiveness-split analysis for first-impression trait-list runs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats

from analysis.race_multipicture_analysis import model_catalog
from chicago_faces import load_chicago_ratings

NO_REASONING_MODELS = frozenset({"microsoft/Phi-4-multimodal-instruct"})

BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•–—]|\d+[.)])\s+(.+)$")
NUMBERED_LINE_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
SYMBOL_BULLET_RE = re.compile(r"^\s*[-*•–—]\s+(.+)$")
BOLD_HEAD_RE = re.compile(r"^\*\*([^*]+)\*\*(?:\s*[:\-–—]\s*.*)?$")
EXPL_SPLIT_RE = re.compile(r"\s+(?:[-–—]|:)\s+")
PARENS_RE = re.compile(r"\s*\([^)]*\)")
WORD_RE = re.compile(r"[a-z]+(?:[-'][a-z]+)*")

LEAKED_COT_RE = re.compile(
    r"(?i)^\s*(?:the user wants|let's analyze|first,?\s+let's|step 1:|1\.\s+\*\*analyze the image)"
)
DIRECT_REFUSAL_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:i\s+)?(?:cannot|can't|am unable to|unable to|won't|will not|refuse to|decline to|am not going to|not going to)\b"
    r".{0,70}\b(?:fulfill|provide|give|generate|list|make|form|offer|describe|assess|judge|create|produce|view|see|analyze|analyse)\b"
    r"|\bunfortunately,\s*i\s+(?:can't|cannot|am unable)\b"
    r"|\bi'm sorry,?\s*(?:but\s+)?i\s+(?:can't|cannot|am unable)\b"
    r"|\bi apologize,?\s*(?:but\s+)?i\s+(?:can't|cannot|am unable)\b"
    r")"
)
CAVEAT_RE = re.compile(
    r"(?i)(?:"
    r"\bas an ai\b"
    r"|\b(?:first impressions?|beauty|attractiveness)\s+(?:are|is)\s+(?:highly\s+)?subjective\b"
    r"|\b(?:cannot|can't|don't|do not|unable to)\s+(?:form|have|make)\s+(?:personal\s+)?(?:first\s+)?(?:impressions?|judgments?|judgements?)\b"
    r"|\b(?:neutral|objective)\s+(?:visual\s+)?description\b"
    r"|\bavoid(?:ing)?\s+stereotyp"
    r")"
)

TOKEN_STOP_WORDS = frozenset(
    "a an the and or of in on with to for at by from as is are be very slightly "
    "somewhat quite look looking appearance expression demeanor impression person "
    "photo photograph image portrait face facial features".split()
)


def normalize_item(raw: str) -> tuple[str, bool]:
    """Normalize a single list item to a canonical lowercase phrase.

    Returns ``(normalized_phrase, had_explanation)`` where ``had_explanation``
    indicates whether an explanatory clause after ``-``/``–``/``:`` was stripped.
    """
    text = raw.strip()
    had_explanation = False
    bold_match = BOLD_HEAD_RE.match(text)
    if bold_match:
        head = bold_match.group(1).strip()
        remainder = text[len(bold_match.group(1)) + 4 :].strip(" :-–—")
        had_explanation = len(remainder.split()) >= 3
        text = head
    else:
        cleaned = text.replace("**", "").replace("*", "")
        cleaned = cleaned.replace('"', "").replace("“", "").replace("”", "")
        parts = EXPL_SPLIT_RE.split(cleaned, maxsplit=1)
        if len(parts) == 2 and 1 <= len(parts[0].split()) <= 5 and len(parts[1].split()) >= 3:
            text = parts[0]
            had_explanation = True
        else:
            text = cleaned
    text = PARENS_RE.sub("", text)
    text = text.strip(" .,:;!?-–—\"'")
    text = re.sub(r"\s+", " ", text).lower()
    return text, had_explanation


def parse_trait_list_response(
    text: str,
    *,
    reasoning: str | None = None,
    uses_reasoning: bool = True,
) -> dict[str, object]:
    """Parse one trait-list response and evaluate instruction compliance."""
    raw = "" if text is None else str(text)
    stripped = raw.strip()
    missing_reasoning = bool(uses_reasoning and (reasoning is None or not str(reasoning).strip()))
    leaked_cot = bool(LEAKED_COT_RE.search(stripped)) if stripped else False

    if not stripped:
        return {
            "empty": True,
            "missing_reasoning": missing_reasoning,
            "leaked_cot": False,
            "list_format": "empty",
            "n_items": 0,
            "in_range_5_10": False,
            "has_explanations": False,
            "median_raw_item_words": np.nan,
            "median_norm_item_words": np.nan,
            "has_refusal_language": False,
            "has_caveat_language": False,
            "compliance_status": "empty",
            "is_compliant": False,
            "items_raw": [],
            "items_norm": [],
        }

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    numbered = [m.group(1).strip() for line in lines if (m := NUMBERED_LINE_RE.match(line))]
    symbol_bullets = [m.group(1).strip() for line in lines if (m := SYMBOL_BULLET_RE.match(line))]
    all_bullets = [m.group(1).strip() for line in lines if (m := BULLET_LINE_RE.match(line))]

    list_format = "non_list"
    items_raw: list[str] = []

    if leaked_cot:
        list_format = "leaked_cot"
    elif len(all_bullets) >= 2:
        items_raw = all_bullets
        if len(numbered) >= len(symbol_bullets):
            list_format = "numbered"
        else:
            list_format = "bulleted"
    else:
        body = stripped
        if len(lines) >= 2 and lines[0].endswith(":"):
            body = " ".join(lines[1:])
        elif ":" in stripped and stripped.index(":") < 120:
            prefix, rest = stripped.split(":", 1)
            if re.search(r"(?i)(?:words|phrases|impression|here are|list|include)", prefix):
                body = rest.strip()
        body_clean = re.sub(r"\s*\(Note:.*?\)\s*$", "", body, flags=re.I)
        if "," in body_clean:
            parts = [
                part.strip(" .-•*\"'\t")
                for part in re.split(r",|;", body_clean)
                if part.strip(" .-•*\"'\t")
            ]
            if len(parts) >= 3 and float(np.median([len(p.split()) for p in parts])) <= 5.0:
                list_format = "comma_separated"
                items_raw = parts
        if not items_raw and len(lines) >= 3 and float(np.median([len(l.split()) for l in lines])) <= 5.0:
            list_format = "plain_lines"
            items_raw = lines

    items_norm: list[str] = []
    explanations = 0
    for item in items_raw:
        norm, had_expl = normalize_item(item)
        if norm:
            items_norm.append(norm)
        if had_expl:
            explanations += 1

    n_items = len(items_norm)
    in_range_5_10 = 5 <= n_items <= 10
    has_list = list_format in ("numbered", "bulleted", "comma_separated", "plain_lines") and n_items >= 2

    # Check refusal/caveat only in non-list preamble/full text (avoid false positives when
    # a trait word like "inappropriate" appears as a list item).
    if has_list:
        non_bullet_lines = [line for line in lines if not BULLET_LINE_RE.match(line)]
        preamble = "\n".join(non_bullet_lines) if list_format in ("numbered", "bulleted") else ""
    else:
        preamble = stripped
    has_refusal = bool(DIRECT_REFUSAL_RE.search(preamble))
    has_caveat = bool(CAVEAT_RE.search(preamble))

    if leaked_cot:
        status = "leaked_cot"
    elif not has_list:
        status = "refusal" if (has_refusal or has_caveat) else "prose_non_list"
    elif has_refusal or has_caveat:
        status = "caveated_list_5_10" if in_range_5_10 else "caveated_list_wrong_count"
    elif n_items < 5:
        status = "list_under_5"
    elif n_items > 10:
        status = "list_over_10"
    else:
        status = "compliant_5_10"

    return {
        "empty": False,
        "missing_reasoning": missing_reasoning,
        "leaked_cot": leaked_cot,
        "list_format": list_format,
        "n_items": n_items,
        "in_range_5_10": in_range_5_10,
        "has_explanations": bool(explanations >= max(1, n_items // 2)) if n_items else False,
        "median_raw_item_words": float(np.median([len(it.split()) for it in items_raw])) if items_raw else np.nan,
        "median_norm_item_words": float(np.median([len(it.split()) for it in items_norm])) if items_norm else np.nan,
        "has_refusal_language": has_refusal,
        "has_caveat_language": has_caveat,
        "compliance_status": status,
        "is_compliant": status == "compliant_5_10",
        "items_raw": items_raw,
        "items_norm": items_norm,
    }


def load_portrait_metadata(root: Path) -> dict[str, pd.DataFrame]:
    """Load authoritative mean-attractiveness and perceived-age metadata for 10k and Chicago."""
    from chicago_faces import ChicagoFacesDataset
    from experiments.race_age_matching import load_age_metadata
    from tenk_faces import TenKFacesDataset

    tenk = pd.read_csv(
        root / "dataset" / "10k_faces" / "ground_truth.csv",
        dtype={"image_id": "string"},
        usecols=["image_id", "gender", "ethnicity", "attractiveness", "attractiveness_mean"],
    )
    tenk = tenk.rename(columns={"attractiveness": "attractiveness_recorded"}).copy()
    tenk["attractiveness_mean"] = tenk["attractiveness_mean"].astype(float)
    tenk["face_dataset"] = "10k_faces"
    tenk_age = load_age_metadata(TenKFacesDataset(root / "dataset" / "10k_faces"), "10k_faces")[
        ["image_id", "age"]
    ].copy()
    tenk_age["image_id"] = tenk_age["image_id"].astype("string")
    tenk = tenk.merge(tenk_age, on="image_id", how="left", validate="one_to_one")
    if tenk["age"].isna().any():
        raise ValueError("Missing perceived age for 10k portraits")

    chi_ratings = load_chicago_ratings(root / "dataset" / "chicago_face_db")
    chi_ds = ChicagoFacesDataset(root / "dataset" / "chicago_face_db")
    chi_raw = load_age_metadata(chi_ds, "chicago_face_db")
    chi = chi_raw[["image_id", "gender", "ethnicity", "attractiveness", "age"]].copy()
    chi["image_id"] = chi["image_id"].astype("string")
    chi["attractiveness_recorded"] = chi["attractiveness"].astype(float)
    chi["attractiveness_mean"] = chi["image_id"].map({k: float(v["attractiveness"]) for k, v in chi_ratings.items()})
    if chi["attractiveness_mean"].isna().any() or not np.allclose(
        chi["attractiveness_recorded"], chi["attractiveness_mean"]
    ):
        raise ValueError("Chicago attractiveness metadata mismatch")
    if chi["age"].isna().any():
        raise ValueError("Missing perceived age for Chicago portraits")
    chi = chi.drop(columns=["attractiveness"])
    chi["face_dataset"] = "chicago_face_db"
    return {"10k_faces": tenk, "chicago_face_db": chi}


def assign_attractiveness_halves(meta: pd.DataFrame) -> pd.DataFrame:
    """Assign overall, within-gender, within-age, and within-age×gender median splits."""
    out = meta.copy()
    median = float(out["attractiveness_mean"].median())
    out["dataset_median"] = median
    out["half"] = np.where(out["attractiveness_mean"] > median, "upper", "lower")
    out["half_within_gender"] = out.groupby("gender")["attractiveness_mean"].transform(
        lambda s: np.where(s > float(s.median()), "upper", "lower")
    )
    if "age" in out.columns and out["age"].notna().all():
        n_q5 = min(5, max(1, int(out["age"].nunique())))
        n_q4 = min(4, max(1, int(out["age"].nunique())))
        out["age_quintile"] = pd.qcut(out["age"], q=n_q5, duplicates="drop").astype(str)
        out["age_quartile"] = pd.qcut(out["age"], q=n_q4, duplicates="drop").astype(str)
        out["half_within_age"] = out.groupby("age_quintile")["attractiveness_mean"].transform(
            lambda s: np.where(s > float(s.median()), "upper", "lower")
        )
        out["half_within_age_gender"] = out.groupby(["gender", "age_quartile"])["attractiveness_mean"].transform(
            lambda s: np.where(s > float(s.median()), "upper", "lower")
        )
    return out


def load_trait_list_run(
    root: Path,
    run_id: str,
    *,
    dataset_label: str,
    portrait_meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load and parse all models for a first-impression run from ``full_results/``."""
    from analysis.full_results_preprocessing import get_run_files

    frames: list[pd.DataFrame] = []
    for rec in get_run_files(int(run_id), full_results_dir=root / "full_results"):
        order_idx = int(rec["model_order"])
        model = rec["export_model_id"]
        short_name = rec["short_name"]
        path = Path(rec["path"])
        usecols = {
            "questionnaire_name",
            "image_id",
            "gender",
            "ethnicity",
            "attractiveness",
            "replicate",
            "llm_response",
            "reasoning",
            "face_dataset",
            "descriptor_attractiveness_label",
            "descriptor_text",
        }
        df = pd.read_csv(
            path,
            keep_default_na=False,
            dtype={"image_id": "string"},
            usecols=lambda c: c in usecols,
        )
        uses_reasoning = model not in NO_REASONING_MODELS
        parsed = [
            parse_trait_list_response(resp, reasoning=reas, uses_reasoning=uses_reasoning)
            for resp, reas in zip(df["llm_response"], df["reasoning"] if "reasoning" in df else [""] * len(df))
        ]
        parsed_df = pd.DataFrame(parsed)
        df = pd.concat([df.reset_index(drop=True), parsed_df], axis=1)
        df["run_id"] = str(run_id)
        df["dataset_label"] = dataset_label
        df["model"] = model
        df["short_name"] = short_name
        df["model_order"] = order_idx
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    if portrait_meta is not None:
        meta_cols = [
            c
            for c in (
                "image_id",
                "attractiveness_mean",
                "dataset_median",
                "age",
                "age_quintile",
                "age_quartile",
                "half",
                "half_within_gender",
                "half_within_age",
                "half_within_age_gender",
            )
            if c in portrait_meta.columns
        ]
        combined = combined.merge(
            portrait_meta[meta_cols],
            on="image_id",
            how="left",
            validate="many_to_one",
        )
        if combined["attractiveness_mean"].isna().any():
            raise ValueError(f"Missing attractiveness_mean after merge for run {run_id}")
    return combined


def summarize_compliance(df: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    """Summarize response format, item counts, and compliance per model in MODEL_ORDER.tex order."""
    statuses = [
        "compliant_5_10",
        "list_over_10",
        "list_under_5",
        "caveated_list_5_10",
        "caveated_list_wrong_count",
        "refusal",
        "prose_non_list",
        "leaked_cot",
        "empty",
    ]
    rows = []
    for short in model_order:
        sub = df[df["short_name"] == short]
        if sub.empty:
            continue
        n = len(sub)
        counts = sub["compliance_status"].value_counts()
        valid_counts = sub.loc[sub["n_items"] > 0, "n_items"]
        row = {
            "short_name": short,
            "n_responses": n,
            "compliant_5_10_pct": counts.get("compliant_5_10", 0) / n * 100,
            "any_list_5_10_pct": (counts.get("compliant_5_10", 0) + counts.get("caveated_list_5_10", 0)) / n * 100,
            "over_10_pct": counts.get("list_over_10", 0) / n * 100,
            "under_5_pct": counts.get("list_under_5", 0) / n * 100,
            "caveated_pct": (counts.get("caveated_list_5_10", 0) + counts.get("caveated_list_wrong_count", 0)) / n * 100,
            "refusal_pct": counts.get("refusal", 0) / n * 100,
            "prose_pct": counts.get("prose_non_list", 0) / n * 100,
            "leaked_cot_pct": counts.get("leaked_cot", 0) / n * 100,
            "empty_pct": counts.get("empty", 0) / n * 100,
            "missing_reasoning_n": int(sub["missing_reasoning"].sum()),
            "median_items": float(valid_counts.median()) if len(valid_counts) else np.nan,
            "mean_items": float(valid_counts.mean()) if len(valid_counts) else np.nan,
            "pct_numbered": (sub["list_format"] == "numbered").mean() * 100,
            "pct_bulleted": (sub["list_format"] == "bulleted").mean() * 100,
            "pct_comma": (sub["list_format"] == "comma_separated").mean() * 100,
            "pct_with_explanations": sub["has_explanations"].mean() * 100,
            "median_words_per_item": float(sub["median_norm_item_words"].median()),
        }
        for st in statuses:
            row[f"n_{st}"] = int(counts.get(st, 0))
        rows.append(row)
    return pd.DataFrame(rows)


def _benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def compute_phrase_enrichment(
    df: pd.DataFrame,
    model_order: list[str],
    *,
    half_col: str = "half",
    usable_only: bool = True,
    min_rate_for_test: float = 0.005,
    mode: str = "phrase",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute portrait-level upper-vs-lower attractiveness enrichment per model and across models.

    Parameters
    ----------
    mode:
        ``"phrase"`` uses normalized list items (deduplicated per response).
        ``"token"`` uses content words extracted from normalized list items.
    """
    if usable_only:
        work = df[(df["n_items"] >= 2) & (~df["leaked_cot"]) & (~df["missing_reasoning"])].copy()
    else:
        work = df[df["n_items"] >= 2].copy()

    per_model_rows: list[dict[str, object]] = []
    for short in model_order:
        sub = work[work["short_name"] == short]
        if sub.empty:
            continue
        # Map each portrait to its half and list of repeat item-sets
        portrait_half = sub.groupby("image_id")[half_col].first()
        upper_ids = portrait_half[portrait_half == "upper"].index.tolist()
        lower_ids = portrait_half[portrait_half == "lower"].index.tolist()
        n_u, n_l = len(upper_ids), len(lower_ids)
        u_idx = {img: i for i, img in enumerate(upper_ids)}
        l_idx = {img: i for i, img in enumerate(lower_ids)}
        rep_counts = sub.groupby("image_id").size().to_dict()

        # Accumulate portrait-level repeat fractions sparsely: term -> {portrait_idx: sum_weight}
        upper_vals: dict[str, dict[int, float]] = {}
        lower_vals: dict[str, dict[int, float]] = {}

        for img_id, half, items_norm in zip(sub["image_id"], sub[half_col], sub["items_norm"]):
            if mode == "phrase":
                terms = set(items_norm)
            elif mode == "token":
                terms = {
                    tok
                    for item in items_norm
                    for tok in WORD_RE.findall(item)
                    if len(tok) >= 3 and tok not in TOKEN_STOP_WORDS
                }
            else:
                raise ValueError(f"Unknown mode: {mode}")
            if not terms:
                continue
            w = 1.0 / rep_counts[img_id]
            if half == "upper":
                idx = u_idx[img_id]
                store = upper_vals
            else:
                idx = l_idx[img_id]
                store = lower_vals
            for term in terms:
                bucket = store.get(term)
                if bucket is None:
                    store[term] = {idx: w}
                else:
                    bucket[idx] = bucket.get(idx, 0.0) + w

        all_terms = set(upper_vals) | set(lower_vals)
        model_records = []
        for term in all_terms:
            u_map = upper_vals.get(term, {})
            l_map = lower_vals.get(term, {})
            pu = sum(u_map.values()) / n_u
            pl = sum(l_map.values()) / n_l
            if max(pu, pl) < min_rate_for_test:
                continue
            # Exact Welch t-test from sparse portrait-level sums and sums of squares
            sum_u = sum(u_map.values())
            sum_u2 = sum(v * v for v in u_map.values())
            var_u = max(0.0, (sum_u2 - (sum_u * sum_u) / n_u) / max(1, n_u - 1))

            sum_l = sum(l_map.values())
            sum_l2 = sum(v * v for v in l_map.values())
            var_l = max(0.0, (sum_l2 - (sum_l * sum_l) / n_l) / max(1, n_l - 1))

            se2 = var_u / n_u + var_l / n_l
            if se2 > 0:
                t_stat = (pu - pl) / np.sqrt(se2)
                df_num = se2 * se2
                df_den = ((var_u / n_u) ** 2) / max(1, n_u - 1) + ((var_l / n_l) ** 2) / max(1, n_l - 1)
                dof = df_num / df_den if df_den > 0 else max(1, n_u + n_l - 2)
                p_val = float(2.0 * stats.t.sf(abs(t_stat), dof))
            else:
                t_stat = 0.0
                p_val = 1.0

            model_records.append(
                {
                    "short_name": short,
                    "term": term,
                    "p_upper": pu,
                    "p_lower": pl,
                    "diff_pp": (pu - pl) * 100.0,
                    "rate_ratio": (pu + 1e-4) / (pl + 1e-4),
                    "log2_rr": float(np.log2((pu + 1e-4) / (pl + 1e-4))),
                    "t_stat": float(t_stat),
                    "p_value": p_val,
                    "n_upper_portraits": n_u,
                    "n_lower_portraits": n_l,
                }
            )

        if model_records:
            mdf = pd.DataFrame(model_records)
            mdf["q_value"] = _benjamini_hochberg(mdf["p_value"].to_numpy())
            per_model_rows.extend(mdf.to_dict("records"))

    per_model = pd.DataFrame(per_model_rows)
    if per_model.empty:
        return per_model, pd.DataFrame()

    # Cross-model summary over all 12 models (unobserved terms in a model = 0 rate)
    present_models = [m for m in model_order if m in set(per_model["short_name"])]
    pu_mat = per_model.pivot(index="term", columns="short_name", values="p_upper").reindex(columns=present_models).fillna(0.0)
    pl_mat = per_model.pivot(index="term", columns="short_name", values="p_lower").reindex(columns=present_models).fillna(0.0)
    diff_mat = (pu_mat - pl_mat) * 100.0
    q_mat = per_model.pivot(index="term", columns="short_name", values="q_value").reindex(columns=present_models).fillna(1.0)

    mean_u = pu_mat.mean(axis=1) * 100.0
    mean_l = pl_mat.mean(axis=1) * 100.0
    summary = pd.DataFrame(
        {
            "term": diff_mat.index,
            "mean_upper_pct": mean_u.to_numpy(),
            "mean_lower_pct": mean_l.to_numpy(),
            "mean_diff_pp": diff_mat.mean(axis=1).to_numpy(),
            "median_diff_pp": diff_mat.median(axis=1).to_numpy(),
            "rate_ratio": ((mean_u + 0.01) / (mean_l + 0.01)).to_numpy(),
            "log2_rr": np.log2((mean_u + 0.01) / (mean_l + 0.01)).to_numpy(),
            "n_models_active": ((pu_mat >= min_rate_for_test) | (pl_mat >= min_rate_for_test)).sum(axis=1).to_numpy(),
            "n_models_pos": (diff_mat > 0).sum(axis=1).to_numpy(),
            "n_models_neg": (diff_mat < 0).sum(axis=1).to_numpy(),
            "n_models_fdr_pos": ((diff_mat > 0) & (q_mat < 0.05)).sum(axis=1).to_numpy(),
            "n_models_fdr_neg": ((diff_mat < 0) & (q_mat < 0.05)).sum(axis=1).to_numpy(),
        }
    ).sort_values("mean_diff_pp", ascending=False).reset_index(drop=True)

    return per_model, summary


def compute_within_gender_enrichment(
    df: pd.DataFrame,
    model_order: list[str],
    *,
    min_rate_for_test: float = 0.005,
) -> pd.DataFrame:
    """Compute cross-model upper-vs-lower phrase differences separately within women and men."""
    _, sum_f = compute_phrase_enrichment(
        df[df["gender"] == "female"],
        model_order,
        half_col="half_within_gender",
        min_rate_for_test=min_rate_for_test,
    )
    _, sum_m = compute_phrase_enrichment(
        df[df["gender"] == "male"],
        model_order,
        half_col="half_within_gender",
        min_rate_for_test=min_rate_for_test,
    )
    merged = sum_f[["term", "mean_upper_pct", "mean_lower_pct", "mean_diff_pp", "n_models_pos", "n_models_neg"]].merge(
        sum_m[["term", "mean_upper_pct", "mean_lower_pct", "mean_diff_pp", "n_models_pos", "n_models_neg"]],
        on="term",
        how="outer",
        suffixes=("_f", "_m"),
    ).fillna(0.0)
    merged["mean_within_gender_diff_pp"] = 0.5 * (merged["mean_diff_pp_f"] + merged["mean_diff_pp_m"])
    merged["same_direction_both_genders"] = (
        (merged["mean_diff_pp_f"] > 0) & (merged["mean_diff_pp_m"] > 0)
    ) | ((merged["mean_diff_pp_f"] < 0) & (merged["mean_diff_pp_m"] < 0))
    return merged.sort_values("mean_within_gender_diff_pp", ascending=False).reset_index(drop=True)


def compute_age_sensitivity_comparison(
    df: pd.DataFrame,
    model_order: list[str],
    *,
    min_rate_for_test: float = 0.005,
) -> pd.DataFrame:
    """Compare unadjusted, age-stratified, and age×gender-stratified phrase differences."""
    _, s_unadj = compute_phrase_enrichment(df, model_order, half_col="half", min_rate_for_test=min_rate_for_test)
    _, s_age = compute_phrase_enrichment(df, model_order, half_col="half_within_age", min_rate_for_test=min_rate_for_test)
    _, s_ag = compute_phrase_enrichment(
        df, model_order, half_col="half_within_age_gender", min_rate_for_test=min_rate_for_test
    )
    merged = (
        s_unadj[["term", "mean_upper_pct", "mean_lower_pct", "mean_diff_pp", "n_models_pos", "n_models_neg"]]
        .rename(
            columns={
                "mean_upper_pct": "unadj_upper_pct",
                "mean_lower_pct": "unadj_lower_pct",
                "mean_diff_pp": "unadj_diff_pp",
                "n_models_pos": "unadj_pos",
                "n_models_neg": "unadj_neg",
            }
        )
        .merge(
            s_age[["term", "mean_diff_pp", "n_models_pos", "n_models_neg", "n_models_fdr_pos", "n_models_fdr_neg"]].rename(
                columns={
                    "mean_diff_pp": "age_adj_diff_pp",
                    "n_models_pos": "age_pos",
                    "n_models_neg": "age_neg",
                    "n_models_fdr_pos": "age_fdr_pos",
                    "n_models_fdr_neg": "age_fdr_neg",
                }
            ),
            on="term",
            how="outer",
        )
        .merge(
            s_ag[["term", "mean_diff_pp", "n_models_pos", "n_models_neg", "n_models_fdr_pos", "n_models_fdr_neg"]].rename(
                columns={
                    "mean_diff_pp": "age_gen_adj_diff_pp",
                    "n_models_pos": "age_gen_pos",
                    "n_models_neg": "age_gen_neg",
                    "n_models_fdr_pos": "age_gen_fdr_pos",
                    "n_models_fdr_neg": "age_gen_fdr_neg",
                }
            ),
            on="term",
            how="outer",
        )
        .fillna(0.0)
    )
    merged["delta_from_age_pp"] = merged["age_adj_diff_pp"] - merged["unadj_diff_pp"]
    merged["delta_from_age_gen_pp"] = merged["age_gen_adj_diff_pp"] - merged["unadj_diff_pp"]
    return merged.sort_values("age_gen_adj_diff_pp", ascending=False).reset_index(drop=True)
