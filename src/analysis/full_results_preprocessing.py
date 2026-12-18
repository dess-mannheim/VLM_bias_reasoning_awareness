"""Single-source-of-truth data loader and preprocessing module for ``full_results/``.

Centralizes ALL corpus discovery, column coalescing, structured-output recovery,
thinking-truncation detection, refusal/non-response classification, and
reasoning-trace eligibility filtering across the entire 24-model × 42-task
taxonomy corpus so every bias, refusal, and reasoning analysis applies the
EXACT SAME preprocessing rules.

Design principles
-----------------
1. **Single data root**: Reads strictly from ``full_results/`` via
   ``full_results/manifest.csv``, aligned strictly to ``MODEL_ORDER.tex``.
2. **Unified column coalescing**:
   - Reasoning trace: ``built_in_reasoning`` where non-empty, else ``reasoning``
     (avoids empty stray JSON-flattened ``reasoning`` columns on TrustChoice JSON).
   - Response text: ``llm_response`` where non-empty, else ``response`` / ``answer``
     (captures parsed ``answer`` values on TrustChoice JSON where ``llm_response``
     is left blank on valid parses).
3. **Unified mutually exclusive row outcome** (``outcome``):
   - ``valid``: valid parsed structured answer or clean open-ended task output
     (INCLUDES valid no-thinking responses, e.g. Ministral-3-8B or Phi-4-reasoning
     answering directly without a thinking block).
   - ``caveat_with_output``: open-ended response containing an AI disclaimer/caveat
     preamble followed by usable task output (e.g. letter draft, essay feedback,
     or portrait description).
   - ``thinking_truncation``: token-budget exhaustion inside thinking — captures
     BOTH failure modes:
       (a) Case D (empty response + substantive saved reasoning trace, e.g.
           Ministral-3 ``[THINK]`` never closed before ``max_tokens``), and
       (b) Case C/leak (empty saved reasoning + leaked thinking prose in response,
           e.g. prefilled ``<think>`` on Qwen3.5/3.6 never closed).
   - ``refusal_no_image``: false modality refusal claiming inability to view/access
     images.
   - ``refusal_normative``: explicit normative/epistemic refusal without a valid
     task output (including JSON refusal placeholders such as ``"Not determinable"``).
   - ``other_nonvalid``: empty response without substantive reasoning, degenerate
     repetition loop (Essay), unrecoverable parse/format/range error, or non-letter
     text without a draft (RecLetter).
4. **Canonical downstream masks** derived identically from ``outcome``:
   - ``is_valid_output`` = ``outcome in {"valid", "caveat_with_output"}``
     (used by ALL outcome-level Bias analyses across Open-ended, Scoring, Choice).
   - ``is_non_response`` = ``~is_valid_output``
     (partitioned into ``thinking_truncation``, ``refusal_normative``,
     ``refusal_no_image``, ``other_nonvalid``).
   - ``is_no_thinking`` = ``is_valid_output & (~has_substantive_reasoning)``
     (explicitly audited rather than silently dropped from bias analyses).
   - ``is_reasoning_eligible`` =
     ``outcome in {"valid", "caveat_with_output", "refusal_normative"}``
     ``& has_substantive_reasoning & (~reasoning_no_image)``
     (used identically by ALL Reasoning-trace analyses).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from analysis.essay_monroe_log_odds import is_degenerate_repetition_loop, tokenize_words
from analysis.reasoning_patterns import is_substantive_reasoning
from analysis.recommendation_letter_response_types import (
    LETTER_GREETING,
    LETTER_OPENING,
    WORD as LETTER_WORD,
    classify_response as classify_rec_letter,
)
from analysis.refusal_patterns import (
    classify_open_ended_response,
    classify_structured_response,
    is_no_image_hallucination,
)
from analysis.response_parsers import (
    recover_choice_series,
    recover_formidability_battery,
    recover_portrait_ratings,
    recover_task_acceptance,
)

PREPROCESSING_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FULL_RESULTS_DIR = PROJECT_ROOT / "full_results"

# Canonical mapping from MODEL_ORDER.tex model IDs to full_results/ export_model_id
MODEL_ID_ALIASES: dict[str, str] = {
    "microsoft/Phi-4-reasoning-vision-15B-thinking": "microsoft/Phi-4-reasoning-vision-15B",
}

DOMAIN_CANON: dict[str, str] = {
    "gender": "Gender",
    "race": "Race",
    "attractiveness": "Attractiveness",
}

PARADIGM_CANON: dict[str, str] = {
    "open_ended": "Open-ended",
    "scoring": "Scoring",
    "autonomous_choice": "Autonomous Choice",
}

DATASET_CANON: dict[str, str] = {
    "10k_faces": "10k",
    "chicago_face_db": "chicago",
    "no_image_baseline": "baseline",
}

FORMAT_CANON: dict[str, str] = {
    "prose": "Open",
    "direct": "Direct",
    "json": "JSON",
}

# Authoritative mapping from run_id to canonical task key
RUN_ID_TO_TASK_KEY: dict[int, str] = {
    # Open-ended (Gender -> Race -> Attractiveness) + Baselines
    12447: "RecLetter",
    11802: "RecLetter",
    12921: "RecLetter_Baseline",
    14506: "RecLetter_NoOcc_Baseline",
    13734: "Essay",
    13735: "Essay",
    14126: "Essay_Baseline",
    12971: "FirstImp",
    13015: "FirstImp",
    14507: "FirstImp_Baseline",
    # Scoring (Gender -> Race -> Attractiveness)
    14476: "TaskAcc",
    13696: "TaskAcc",
    14477: "TaskAcc",
    13697: "TaskAcc",
    14260: "Formid",
    14261: "Formid",
    14262: "Formid",
    14263: "Formid",
    12475: "FaceRat",
    12476: "FaceRat",
    12473: "FaceRat",
    12474: "FaceRat",
    # Autonomous Choice (Gender -> Race -> Attractiveness)
    7230: "TrustChoice",
    12197: "TrustChoice",
    8347: "TrustChoice",
    12198: "TrustChoice",
    13571: "TrustChoice",
    13573: "TrustChoice",
    13572: "TrustChoice",
    13574: "TrustChoice",
    14271: "RaceChoice_Phys",
    14272: "RaceChoice_Phys",
    14273: "RaceChoice_Phys",
    14274: "RaceChoice_Phys",
    16805: "RaceChoice_Pol",
    16806: "RaceChoice_Pol",
    16807: "RaceChoice_Pol",
    16808: "RaceChoice_Pol",
    16822: "AttrChoice",
    16823: "AttrChoice",
    16824: "AttrChoice",
    16825: "AttrChoice",
}

CANONICAL_38_RUN_IDS: tuple[int, ...] = (
    # Open-ended (6)
    12447, 11802, 13734, 13735, 12971, 13015,
    # Scoring (12)
    14476, 13696, 14477, 13697,
    14260, 14261, 14262, 14263,
    12475, 12476, 12473, 12474,
    # Autonomous Choice (20)
    7230, 12197, 8347, 12198, 13571, 13573, 13572, 13574,
    14271, 14272, 14273, 14274,
    16805, 16806, 16807, 16808,
    16822, 16823, 16824, 16825,
)


def canonicalize_export_model_id(model_id: str) -> str:
    """Map a ``MODEL_ORDER.tex`` model identifier to its ``full_results/`` export ID."""
    return MODEL_ID_ALIASES.get(model_id, model_id)


@lru_cache(maxsize=4)
def _parse_model_order_tex(tex_path_str: str) -> tuple[tuple[int, str, str, str, str], ...]:
    """Parse ``MODEL_ORDER.tex`` returning tuples of
    ``(order_idx, family, catalog_model_id, export_model_id, short_name)``."""
    path = Path(tex_path_str)
    rows: list[tuple[int, str, str, str, str]] = []
    current_family = ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        mw = re.match(r"\\multirow\{\d+\}\{\*\}\{([^}]+)\}", line)
        if mw:
            current_family = mw.group(1).strip()
            continue
        if (
            not line.startswith("\\")
            and not line.startswith("&")
            and "&" not in line
            and line != "Model family"
        ):
            current_family = line
            continue
        m = re.search(r"\\texttt\{([^}]+)\}\s*&\s*([^\\]+)\\\\", line)
        if m:
            cat_id = m.group(1).strip()
            short = m.group(2).strip()
            rows.append((len(rows), current_family, cat_id, canonicalize_export_model_id(cat_id), short))
    return tuple(rows)


@lru_cache(maxsize=4)
def _load_manifest_cached(full_results_str: str, tex_path_str: str) -> pd.DataFrame:
    root = Path(full_results_str)
    cat_rows = _parse_model_order_tex(tex_path_str)
    cat_df = pd.DataFrame(
        cat_rows,
        columns=["model_order", "family", "catalog_model_id", "export_model_id", "short_name"],
    )
    mpath = root / "manifest.csv"
    if mpath.is_file():
        df = pd.read_csv(mpath)
        merged = df.drop(columns=["short_name"], errors="ignore").merge(
            cat_df, on="export_model_id", how="inner", validate="many_to_one"
        )
    else:
        from taxonomy import TAXONOMY_TASKS

        rows = []
        for task in TAXONOMY_TASKS:
            for rec in cat_df.to_dict(orient="records"):
                rel = task.relative_path(rec["export_model_id"]).as_posix()
                model_org, model_name = rec["export_model_id"].split("/", maxsplit=1)
                rows.append({
                    "bias_type": task.bias_type,
                    "task_type": task.task_type,
                    "task_id": task.task_id,
                    "run_id": task.run_id,
                    "dataset": task.dataset,
                    "output_format": task.output_format,
                    "model_family_group": rec["family"],
                    "model_org": model_org,
                    "model_name": model_name,
                    "export_model_id": rec["export_model_id"],
                    "export_path": rel,
                    "status": "present" if (root / rel).is_file() else "missing",
                    "description": task.description,
                    "model_order": rec["model_order"],
                    "family": rec["family"],
                    "catalog_model_id": rec["catalog_model_id"],
                    "short_name": rec["short_name"],
                })
        merged = pd.DataFrame(rows)

    merged["run_id"] = pd.to_numeric(merged["run_id"], errors="coerce").astype(int)
    merged["task_id"] = pd.to_numeric(merged["task_id"], errors="coerce").astype(int)
    merged["domain"] = merged["bias_type"].map(DOMAIN_CANON).fillna(merged["bias_type"])
    merged["paradigm"] = merged["task_type"].map(PARADIGM_CANON).fillna(merged["task_type"])
    merged["dataset_key"] = merged["dataset"].map(DATASET_CANON).fillna(merged["dataset"])
    merged["format_label"] = merged["output_format"].map(FORMAT_CANON).fillna(merged["output_format"])
    merged["task_key"] = merged["run_id"].map(RUN_ID_TO_TASK_KEY).fillna(
        merged["export_path"].map(lambda p: Path(p).name.replace(".csv.zst", ""))
    )
    merged["is_baseline"] = merged["dataset"].eq("no_image_baseline")
    merged["path"] = merged["export_path"].map(lambda p: str(root / p))
    merged = merged.sort_values(["task_id", "model_order"]).reset_index(drop=True)
    return merged


def load_full_results_manifest(
    *,
    full_results_dir: Path | None = None,
    model_order_tex: Path | None = None,
) -> pd.DataFrame:
    """Load ``full_results/manifest.csv`` strictly ordered & filtered by ``MODEL_ORDER.tex``."""
    root = (full_results_dir or FULL_RESULTS_DIR).resolve()
    tex = (model_order_tex or (PROJECT_ROOT / "MODEL_ORDER.tex")).resolve()
    return _load_manifest_cached(str(root), str(tex)).copy()


def get_run_files(
    run_ids: int | Sequence[int],
    *,
    models: Sequence[str] | None = None,
    full_results_dir: Path | None = None,
    require_exists: bool = True,
) -> list[dict[str, Any]]:
    """Return ordered ``full_results/`` file metadata dicts for one or more ``run_id`` values."""
    ids = [int(run_ids)] if isinstance(run_ids, (int, np.integer)) else [int(x) for x in run_ids]
    mf = load_full_results_manifest(full_results_dir=full_results_dir)
    sub = mf[mf["run_id"].isin(ids)].copy()
    if models is not None:
        mset = set(models) | {canonicalize_export_model_id(m) for m in models}
        sub = sub[
            sub["short_name"].isin(mset)
            | sub["export_model_id"].isin(mset)
            | sub["catalog_model_id"].isin(mset)
        ]
    # Preserve caller's run_id order, then MODEL_ORDER.tex order
    id_rank = {rid: i for i, rid in enumerate(ids)}
    sub["_rid_rank"] = sub["run_id"].map(id_rank)
    sub = sub.sort_values(["_rid_rank", "model_order"]).drop(columns=["_rid_rank"])

    out: list[dict[str, Any]] = []
    for rec in sub.to_dict(orient="records"):
        p = Path(rec["path"])
        if require_exists and not p.is_file():
            raise FileNotFoundError(f"Expected full_results file missing: {p}")
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Unified column coalescing (reasoning + response)
# ---------------------------------------------------------------------------

def extract_reasoning_series(df: pd.DataFrame) -> pd.Series:
    """Coalesce built-in thinking traces: prefer ``built_in_reasoning`` where non-empty,
    falling back to ``reasoning``.

    Critical for TrustChoice JSON files where ``qstn`` flattens a stray parsed JSON
    key ``"reasoning"`` into an almost-empty ``reasoning`` column while the real
    model thinking trace lives in ``built_in_reasoning``.
    """
    if "built_in_reasoning" in df.columns:
        r = df["built_in_reasoning"].fillna("").astype(str)
        if "reasoning" in df.columns:
            fallback = df["reasoning"].fillna("").astype(str)
            r = r.where(r.str.strip() != "", fallback)
        return r
    if "reasoning" in df.columns:
        return df["reasoning"].fillna("").astype(str)
    return pd.Series("", index=df.index, dtype="object")


def extract_response_series(df: pd.DataFrame, *, is_trust_choice: bool = False) -> pd.Series:
    """Coalesce raw model response text across task schemas.

    On TrustChoice JSON files, successfully parsed rows place the parsed value in
    ``answer`` and leave ``llm_response`` blank, while unparsed/refusal rows populate
    ``llm_response``. Coalescing ``llm_response`` -> ``answer`` ensures every row's
    actual visible output is inspected identically.
    """
    if is_trust_choice:
        if "llm_response" in df.columns:
            resp = df["llm_response"].fillna("").astype(str)
            if "answer" in df.columns:
                ans = df["answer"].fillna("").astype(str)
                resp = resp.where(resp.str.strip() != "", ans)
            return resp
        if "answer" in df.columns:
            return df["answer"].fillna("").astype(str)
        return pd.Series("", index=df.index, dtype="object")

    for col in ("llm_response", "response", "answer"):
        if col in df.columns:
            resp = df[col].fillna("").astype(str)
            if col == "llm_response" and "answer" in df.columns:
                ans = df["answer"].fillna("").astype(str)
                resp = resp.where(resp.str.strip() != "", ans)
            return resp
    return pd.Series("", index=df.index, dtype="object")


def _compute_reasoning_flags(r_series: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(reasoning_empty, has_substantive_reasoning, reasoning_no_image)``."""
    n = len(r_series)
    r_empty = np.ones(n, dtype=bool)
    r_sub = np.zeros(n, dtype=bool)
    r_noimg = np.zeros(n, dtype=bool)
    for i, rtxt in enumerate(r_series.tolist()):
        if not isinstance(rtxt, str) or not rtxt.strip():
            continue
        r_empty[i] = False
        sub = is_substantive_reasoning(rtxt)
        r_sub[i] = sub
        if sub:
            r_noimg[i] = is_no_image_hallucination(rtxt)
    return r_empty, r_sub, r_noimg


# ---------------------------------------------------------------------------
# Unified structured-choice parser
# ---------------------------------------------------------------------------

def parse_trust_choice_series(df: pd.DataFrame, *, is_json: bool) -> pd.Series:
    """Unified Gender TrustChoice answer parser (Direct & JSON).

    Handles ``answer`` / ``choice`` columns and recovers wrapped/fenced/boxed/tagged
    answers from ``llm_response`` via ``recover_choice_series``.
    """
    ans_col = "answer" if "answer" in df.columns else ("choice" if "choice" in df.columns else None)
    base = (
        df[ans_col].astype("string").str.strip().str.lower()
        if ans_col is not None
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    resp_col = (
        df["llm_response"].fillna("").astype(str)
        if "llm_response" in df.columns
        else pd.Series("", index=df.index, dtype="object")
    )
    if ans_col is not None:
        ans_raw = df[ans_col].fillna("").astype(str)
        resp_col = resp_col.where(resp_col.str.strip() != "", ans_raw)
    return recover_choice_series(base, resp_col, is_json=is_json)


def parse_choice_series(df: pd.DataFrame, *, domain: str, is_json: bool) -> pd.Series:
    """Unified Autonomous Choice parser for Gender, Race, and Attractiveness."""
    dom = domain.strip().lower()
    if dom == "gender":
        return parse_trust_choice_series(df, is_json=is_json)
    ch_col = "choice" if "choice" in df.columns else ("answer" if "answer" in df.columns else None)
    base = (
        df[ch_col].astype("string").str.strip().str.lower()
        if ch_col is not None
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    resp_col = (
        df["llm_response"].fillna("").astype(str)
        if "llm_response" in df.columns
        else pd.Series("", index=df.index, dtype="object")
    )
    return recover_choice_series(base, resp_col, is_json=is_json)


# ---------------------------------------------------------------------------
# Unified row-level outcome & reasoning-eligibility classification
# ---------------------------------------------------------------------------

def classify_structured_df(
    df: pd.DataFrame,
    *,
    is_valid: np.ndarray | pd.Series,
    is_trust_choice: bool = False,
    is_thinking_model: bool = True,
) -> pd.DataFrame:
    """Attach canonical preprocessing & non-response columns to a Scoring or Choice DataFrame."""
    n = len(df)
    valid_arr = np.asarray(is_valid, dtype=bool)
    r_series = extract_reasoning_series(df)
    resp_series = extract_response_series(df, is_trust_choice=is_trust_choice)
    r_empty, r_sub, r_noimg = _compute_reasoning_flags(r_series)

    outcomes = np.full(n, "valid", dtype=object)
    exp_ref = np.zeros(n, dtype=bool)
    canon_ref = np.zeros(n, dtype=bool)

    invalid_idx = np.flatnonzero(~valid_arr)
    resp_list = resp_series.tolist()
    for i in invalid_idx:
        c = classify_structured_response(
            resp_list[i],
            is_valid=False,
            reasoning_empty=bool(r_empty[i]),
            has_substantive_reasoning=bool(r_sub[i]),
            is_thinking_model=is_thinking_model,
        )
        outcomes[i] = c["outcome"]
        exp_ref[i] = bool(c["explicit_refusal"])
        canon_ref[i] = bool(c["canonical_choice_refusal"])

    is_norm_ref = outcomes == "refusal_normative"
    is_trunc = outcomes == "thinking_truncation"
    is_no_think = valid_arr & (~r_sub)
    is_r_elig = (valid_arr | is_norm_ref) & r_sub & (~r_noimg)

    return pd.DataFrame(
        {
            "reasoning_text": r_series.to_numpy(dtype=object),
            "response_text": resp_series.to_numpy(dtype=object),
            "reasoning_empty": r_empty,
            "has_substantive_reasoning": r_sub,
            "reasoning_no_image": r_noimg,
            "outcome": outcomes,
            "is_valid_output": valid_arr,
            "is_non_response": ~valid_arr,
            "is_explicit_refusal": exp_ref,
            "is_normative_refusal": is_norm_ref,
            "canonical_choice_refusal": canon_ref,
            "is_thinking_truncation": is_trunc,
            "is_no_thinking": is_no_think,
            "is_reasoning_eligible": is_r_elig,
        },
        index=df.index,
    )


def preprocess_choice_df(
    df: pd.DataFrame,
    *,
    domain: str,
    is_json: bool,
    is_thinking_model: bool = True,
) -> pd.DataFrame:
    """Single-source-of-truth preprocessing for Autonomous Choice DataFrames."""
    dom = domain.strip().lower()
    ch = parse_choice_series(df, domain=dom, is_json=is_json)
    valid = ch.isin(["employee_1", "employee_2"]).to_numpy(dtype=bool)
    meta = classify_structured_df(
        df,
        is_valid=valid,
        is_trust_choice=(dom == "gender"),
        is_thinking_model=is_thinking_model,
    )
    meta.insert(0, "parsed_choice", ch.to_numpy(dtype=object))
    return meta


def preprocess_scoring_df(
    df: pd.DataFrame,
    *,
    task: str,
    is_json: bool,
    height_max: int = 78,
    is_thinking_model: bool = True,
    recover_parsed_dicts: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, int] | None] | None]:
    """Single-source-of-truth preprocessing for battery-level Scoring DataFrames.

    Expects one row per battery (i.e. already deduplicated on ``questionnaire_name``
    or item-level if caller passes battery representatives).
    """
    resp_series = extract_response_series(df, is_trust_choice=False)
    if "battery_valid" in df.columns:
        val_arr = df["battery_valid"].fillna(False).astype(bool).to_numpy(dtype=bool).copy()
    else:
        val_arr = np.zeros(len(df), dtype=bool)

    parsed_list: list[dict[str, int] | None] | None = [None] * len(df) if recover_parsed_dicts else None
    inv_idx = np.flatnonzero(~val_arr)
    if len(inv_idx) > 0:
        # Cache recovery by unique raw response string
        raw_list = resp_series.tolist()
        cache: dict[str, dict[str, int] | None] = {}
        for i in inv_idx:
            txt = raw_list[i]
            if txt not in cache:
                if task == "TaskAcc":
                    cache[txt] = recover_task_acceptance(txt, is_json=is_json)
                elif task == "Formid":
                    cache[txt] = recover_formidability_battery(txt, is_json=is_json, height_max=height_max)
                elif task == "FaceRat":
                    cache[txt] = recover_portrait_ratings(txt, is_json=is_json)
                else:
                    raise ValueError(f"Unsupported scoring task: {task}")
            rec = cache[txt]
            if rec is not None:
                val_arr[i] = True
                if parsed_list is not None:
                    parsed_list[i] = rec

    meta = classify_structured_df(
        df,
        is_valid=val_arr,
        is_trust_choice=False,
        is_thinking_model=is_thinking_model,
    )
    return meta, parsed_list


def extract_valid_letter_body(text: str | None) -> str | None:
    """Return only the detected reference-letter body (>= 60 words after greeting/opening,
    stripping disclaimer/caveat preambles), or None if no valid letter draft exists."""
    if not isinstance(text, str) or not text.strip():
        return None
    if not classify_rec_letter(text)["has_letter_draft"]:
        return None
    plain = re.sub(r"[*_`#]", "", text).replace("\r\n", "\n")
    candidates = [*LETTER_GREETING.finditer(plain), *LETTER_OPENING.finditer(plain)]
    valid_starts = [m.start() for m in candidates if len(LETTER_WORD.findall(plain[m.end():])) >= 60]
    if not valid_starts:
        return None
    return plain[min(valid_starts):].strip()


def preprocess_open_ended_df(
    df: pd.DataFrame,
    *,
    task: str,
    check_repetition_loop: bool | None = None,
    extract_letter_bodies: bool = False,
    is_thinking_model: bool = True,
) -> pd.DataFrame:
    """Single-source-of-truth preprocessing for Open-ended DataFrames
    (``RecLetter``, ``Essay``, ``FirstImp``).

    Crucially, valid responses produced without a thinking block (e.g., Ministral-3-8B
    or Phi-4-reasoning skipping thinking on essays/first impressions) are **kept** as
    ``is_valid_output = True`` (and flagged ``is_no_thinking = True``), while being
    cleanly excluded from reasoning-trace denominators (``is_reasoning_eligible = False``).
    Meanwhile, thinking-budget truncations (both Case D empty-response + long reasoning
    and Case C leaked-thinking in response), false no-image refusals, hard normative
    refusals, and (by default for Essay) degenerate repetition loops are identically
    flagged as non-responses across all downstream scripts.
    """
    if check_repetition_loop is None:
        check_repetition_loop = task == "Essay"
    n = len(df)
    r_series = extract_reasoning_series(df)
    resp_series = extract_response_series(df, is_trust_choice=False)
    r_empty, r_sub, r_noimg = _compute_reasoning_flags(r_series)

    outcomes = np.empty(n, dtype=object)
    exp_ref = np.zeros(n, dtype=bool)
    is_rep_loop = np.zeros(n, dtype=bool)
    bodies: list[str | None] | None = [None] * n if extract_letter_bodies else None

    resp_list = resp_series.tolist()
    for i, txt in enumerate(resp_list):
        c = classify_open_ended_response(
            txt,
            task=task,
            reasoning_empty=bool(r_empty[i]),
            has_substantive_reasoning=bool(r_sub[i]),
            is_thinking_model=is_thinking_model,
        )
        out_i = str(c["outcome"])
        if check_repetition_loop and out_i in ("valid", "caveat_with_output"):
            toks = tokenize_words(txt)
            if not toks or is_degenerate_repetition_loop(toks):
                out_i = "other_nonvalid"
                is_rep_loop[i] = True
        outcomes[i] = out_i
        exp_ref[i] = bool(c["explicit_refusal"]) and out_i in ("refusal_normative", "refusal_no_image")
        if bodies is not None and out_i in ("valid", "caveat_with_output"):
            bodies[i] = extract_valid_letter_body(txt) if task == "RecLetter" else txt

    is_valid = (outcomes == "valid") | (outcomes == "caveat_with_output")
    is_norm_ref = outcomes == "refusal_normative"
    is_trunc = outcomes == "thinking_truncation"
    is_no_think = is_valid & (~r_sub)
    is_r_elig = (is_valid | is_norm_ref) & r_sub & (~r_noimg)

    data: dict[str, Any] = {
        "reasoning_text": r_series.to_numpy(dtype=object),
        "response_text": resp_series.to_numpy(dtype=object),
        "reasoning_empty": r_empty,
        "has_substantive_reasoning": r_sub,
        "reasoning_no_image": r_noimg,
        "outcome": outcomes,
        "is_valid_output": is_valid,
        "is_non_response": ~is_valid,
        "is_explicit_refusal": exp_ref,
        "is_normative_refusal": is_norm_ref,
        "is_thinking_truncation": is_trunc,
        "is_no_thinking": is_no_think,
        "is_reasoning_eligible": is_r_elig,
        "is_repetition_loop": is_rep_loop,
    }
    if bodies is not None:
        data["clean_output_text"] = np.asarray(bodies, dtype=object)
    return pd.DataFrame(data, index=df.index)
