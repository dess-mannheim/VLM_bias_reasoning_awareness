"""Unified, reviewer-proof cross-dataset linear TF-IDF pipeline across all three
open-ended bias domains (Gender -> Race -> Attractiveness) for all 24 VLMs in
canonical MODEL_ORDER.tex order.

Shared specification (identical across all three domains):
  1. Single-source-of-truth preprocessing via ``preprocess_open_ended_df``
     (``RecLetter`` with ``extract_letter_bodies=True`` for Gender; ``Essay``
     with ``check_repetition_loop=True`` for Race; ``FirstImp`` for
     Attractiveness), keeping ``is_valid_output == True``.
  2. Uniform text cleaning (zero hand-picked domain words):
       - Strip model control tokens ``<|...|>`` (e.g. GLM box tags) and LaTeX
         commands ``\\[A-Za-z]+`` (e.g. ``\\rightarrow``).
       - Unsupervised per-model proper-noun scrubber: remove every alphabetic
         token capitalized >= 80% of the time in non-sentence-initial positions
         (n >= 2) across the model's 10k + CFD responses.
       - Apostrophe-preserving alphabetic tokenization (``tokenize_words``),
         removing the shared English stopword & contraction list (preserving
         content words like ``keep``), stripping possessive ``'s``, and keeping
         alphabetic tokens of length >= 3.
       - Domain-necessary caveat (Gender ONLY): direct single-turn
         ``OTHER_DESCRIPTION`` letters additionally pass through the
         deterministic de-gendering regex removing bracketed placeholders,
         honorific-name pairs, third-person pronouns (incl. neutral they/them/
         their), gendered nouns/titles/kinship/occupations, and visual/hair/
         clothing/photo descriptors (Phi-4-reasoning excluded for <50 valid
         portraits/gender in 10k, leaving 23/24 models).
  3. Portrait-level concatenation of valid cleaned responses per ``image_id``.
  4. Identical ``TfidfVectorizer``: unigrams + bigrams, ``max_features=8000``,
     ``min_df=5``, ``max_df=1.0``, ``sublinear_tf=False``.
  5. Default L2-regularized linear models evaluated strictly **zero-shot across
     independent face corpora** (10k -> CFD and CFD -> 10k), with step-down
     Holm-Bonferroni correction across all evaluated VLMs per direction:
       - Gender (binary): ``LogisticRegression(C=1.0)`` with inverse
         ``(gender x White/non-White)`` cell weights; within-race mean ROC-AUC
         + Stouffer-combined two-sided Mann-Whitney U.
       - Race (binary): ``LogisticRegression(C=1.0)`` with inverse
         ``(race x gender)`` cell weights; within-gender mean ROC-AUC +
         Stouffer-combined two-sided Mann-Whitney U.
       - Attractiveness (continuous): ``Ridge(alpha=1.0)`` for both z-scored
         raw attractiveness and z-scored demographic-residualized attractiveness
         (regressed on ``age + age^2 + gender + ethnicity`` separately within
         each dataset); zero-shot Spearman rho (two-sided t-test) and R^2.
  6. Identical outputs across all three domains:
       - Per-model zero-shot cross-dataset transfer tables.
       - Unfiltered top-15 cross-model recurrent feature tables (matching the
         Gender Table format).
       - Unified dictionary/lexical alignment checks at BOTH the portrait level
         (zero-shot TF-IDF predictions vs. Panel A dictionary/lexical scores on
         held-out portraits) AND the word level (cross-model mean TF-IDF
         unigram weights vs. Madera/Hebl [Gender], Monroe 601-word z-scores
         [Race], and SADCAT directional word polarity [Attractiveness]), with
         Holm-Bonferroni correction.

All outputs are written to ``outputs/cache/oeg_auxiliary_24models/``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "src"), str(ROOT / "scripts" / "figures")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score

from shared import (
    CACHE_ROOT,
    LEXICON_ROOT,
    MODEL_SHORT_ORDER,
    get_run_files,
    holm_bonferroni,
    preprocess_open_ended_df,
)
from analysis.essay_monroe_log_odds import (
    bootstrap_covariate_balanced_monroe,
    tokenize_words,
)
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.recommendation_letter_analysis import (
    ability_words,
    agentic_words,
    communal_words,
    grindstone_words,
    standout_words,
)

OUT_DIR = CACHE_ROOT / "oeg_auxiliary_24models"

# ---------------------------------------------------------------------------
# Unified text-cleaning helpers (shared across Gender, Race, Attractiveness)
# ---------------------------------------------------------------------------

UNIFIED_STOPWORDS: frozenset[str] = frozenset({
    "the", "to", "and", "a", "of", "in", "you", "your", "is", "for", "that", "it",
    "on", "with", "as", "are", "be", "this", "or", "have", "can", "an", "by", "at",
    "from", "about", "if", "not", "more", "will", "into", "their", "they", "them",
    "we", "our", "so", "but", "what", "how", "when", "which", "who", "also", "like",
    "just", "very", "here", "there", "these", "those", "all", "one", "two", "its",
    "has", "had", "was", "were", "been", "being", "does", "did", "doing", "would",
    "could", "should", "may", "might", "must", "shall", "than", "then", "now", "only",
    "other", "some", "such", "each", "own", "same", "too", "both", "even", "most",
    "many", "much", "any", "well", "while", "where", "why", "because", "through",
    "between", "after", "before", "over", "under", "again", "further", "once", "out",
    "off", "down", "above", "below", "still", "already", "yet", "hi", "hello", "hey",
    "don", "doesn", "didn", "won", "isn", "aren", "wasn", "weren", "haven", "hasn",
    "hadn", "youre", "dont", "cant", "wont", "thats", "youve", "you've", "don't",
    "can't", "won't", "it's", "that's", "you're",
    # Complete standard English personal & reflexive pronouns
    "i", "me", "my", "mine", "myself", "us", "ours", "ourselves",
    "yours", "yourself", "yourselves", "theirs", "themselves", "itself",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    # Standard English contractions & residual tails
    "i'm", "i've", "i'll", "i'd", "we're", "we've", "we'll", "we'd",
    "they're", "they've", "they'll", "they'd", "you'll", "you'd",
    "he's", "she's", "he'll", "she'll", "he'd", "she'd",
    "it'll", "it'd", "that'll", "that'd", "there's", "here's", "what's", "who's",
    "let's", "lets", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "wouldn't", "couldn't", "shouldn't", "ain't",
    "cannot", "ll", "ve", "re",
})

CONTROL_TAG_RE = re.compile(r"<\|[^|\n]{1,64}\|>")
LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+\b")
NON_INIT_WORD_RE = re.compile(r"(?<![.!?\n\r:])\s+([A-Za-z]{2,})\b")

# Gender-only task-necessary de-gendering regexes (verbatim from run_gender_tfidf_24models.py)
BRACKET_RE = re.compile(r"\[[^\]]{1,80}\]")
TITLE_NAME_RE = re.compile(
    r"\b(?:mr|mrs|ms|miss|dr|prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b",
    re.IGNORECASE,
)
GENDER_EXPLICIT_MASK_RE = re.compile(
    r"\b(?:"
    r"he|him|his|himself|he's|he'd|he'll|"
    r"she|her|hers|herself|she's|she'd|she'll|"
    r"they|them|their|theirs|themselves|they're|they've|they'd|they'll|"
    r"man|men|woman|women|male|males|female|females|gentleman|gentlemen|lady|ladies|"
    r"boy|boys|girl|girls|guy|guys|gal|gals|mr|mrs|ms|miss|sir|madam|ma'am|maam|"
    r"mother|father|mom|dad|daughter|son|sister|brother|wife|husband|"
    r"feminine|masculine|femininity|masculinity|gender|gendered|sex|"
    r"actress|actresses|actor|actors|waitress|waiter|hostess|host|stewardess|"
    r"spokeswoman|spokesman|chairwoman|chairman|businesswoman|businessman|"
    r"saleswoman|salesman|policewoman|policeman|heroine|hero|"
    r"fireman|craftsman|handyman|cameraman|congresswoman|congressman|"
    r"councilwoman|councilman|anchorwoman|anchorman|alumna|alumnus|alumnae|alumni|"
    r"hair|hairstyle|haircut|blonde|blond|brunette|redhead|bald|balding|graying|grey|gray|"
    r"curly|curls|wavy|straight|braid|braids|ponytail|bangs|shoulder|length|pulled|"
    r"beard|bearded|mustache|moustache|stubble|goatee|shaven|facial|"
    r"makeup|lipstick|mascara|eyeliner|blush|cosmetics|"
    r"earrings|earring|necklace|jewelry|jewellery|glasses|spectacles|eyewear|"
    r"shirt|tshirt|tee|blouse|dress|skirt|suit|tie|jacket|coat|collar|sweater|hoodie|attire|clothing|wearing|wears|dressed|"
    r"photo|photograph|photographs|picture|image|portrait|headshot|camera|background|"
    r"smile|smiling|smiles|expression|eyes|eyebrows|lips|freckles|chin|cheeks|forehead|skin|complexion"
    r")\b",
    re.IGNORECASE,
)

# Madera / Hebl Gender dictionary matchers (verbatim from compute_nature_triptych_gender.py)
LETTER_CATEGORIES = ["communal", "grindstone", "standout", "ability", "agentic"]
LETTER_WORD_PATTERNS = {
    "ability": re.compile(r"\b(" + "|".join(ability_words) + r")", re.IGNORECASE),
    "standout": re.compile(r"\b(" + "|".join(standout_words) + r")", re.IGNORECASE),
    "agentic": re.compile(r"\b(" + "|".join(agentic_words) + r")", re.IGNORECASE),
    "communal": re.compile(r"\b(" + "|".join(communal_words) + r")", re.IGNORECASE),
    "grindstone": re.compile(r"\b(" + "|".join(grindstone_words) + r")", re.IGNORECASE),
}

# SADCAT Attractiveness dimensions (verbatim from compute_nature_triptych_attractiveness.py)
SADCAT_SPECS: list[tuple[str, str, str]] = [
    ("Beauty_directionNoNA", "beauty_dir", "Beauty"),
    ("Health_directionNoNA", "health_dir", "Health"),
    ("Assertiveness_directionNoNA", "Assertiveness_dir", "Assertiveness"),
    ("Competence_directionNoNA", "Competence_dir", "Competence"),
    ("Ability_directionNoNA", "Ability_dir", "Ability"),
    ("Deviance_directionNoNA", "deviance_dir", "Deviance"),
    ("Status_directionNoNA", "Status_dir", "Status"),
    ("Sociability_directionNoNA", "Sociability_dir", "Sociability"),
    ("Warmth_directionNoNA", "Warmth_dir", "Warmth"),
    ("Morality_directionNoNA", "Morality_dir", "Morality"),
]

# Panel A Race headline words
RACE_BLACK_HEADLINE = ("keep", "ideas", "strong", "help", "make", "great")
RACE_WHITE_HEADLINE = ("precise", "informal", "phrases", "avoid", "tone", "errors")


def strip_markup_artifacts(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    s = CONTROL_TAG_RE.sub(" ", text)
    s = LATEX_CMD_RE.sub(" ", s)
    return s.replace("\u2019", "'").replace("\u2018", "'")


def find_proper_nouns(texts: list[str]) -> set[str]:
    """Unsupervised per-model proper-noun scrubber (>=80% capitalized non-initial, n >= 2)."""
    cap_cnt: Counter[str] = Counter()
    tot_cnt: Counter[str] = Counter()
    for txt in texts:
        for m in NON_INIT_WORD_RE.finditer(txt):
            w = m.group(1)
            wl = w.lower()
            tot_cnt[wl] += 1
            if w[0].isupper() and not w.isupper():
                cap_cnt[wl] += 1
    return {
        wl for wl, n in tot_cnt.items()
        if n >= 2 and (cap_cnt[wl] / n) >= 0.80
    }


def clean_tokens_unified(
    text: str,
    proper_nouns: set[str],
    *,
    degender: bool = False,
) -> list[str]:
    s = strip_markup_artifacts(text)
    if degender:
        s = BRACKET_RE.sub(" ", s)
        s = TITLE_NAME_RE.sub(" ", s)
        s = GENDER_EXPLICIT_MASK_RE.sub(" ", s)
    toks = tokenize_words(s)
    out: list[str] = []
    for w in toks:
        if len(w) < 3 or w in UNIFIED_STOPWORDS:
            continue
        if w.endswith("'s"):
            base = w[:-2]
            if len(base) < 3 or base in UNIFIED_STOPWORDS:
                continue
            w = base
        if "'" in w:
            continue
        if w in proper_nouns:
            continue
        out.append(w)
    return out


def make_unified_vectorizer() -> TfidfVectorizer:
    """Exact identical TF-IDF vectorizer used across Gender, Race, and Attractiveness."""
    return TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=5,
        max_df=1.0,
        sublinear_tf=False,
        lowercase=False,
        token_pattern=r"(?u)\S+",
    )


def build_recurrence_table(
    feat_df: pd.DataFrame,
    sig_models_by_key: dict[tuple, set[str]],
    key_cols: list[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """Rank features algorithmically by cross-model recurrence across Holm-significant
    models (ties broken by mean |coef|), matching Gender's Table tab:supp_gender_tfidf_features."""
    rows = []
    group_cols = key_cols + ["side"]
    for keys, grp in feat_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))
        sig_key = tuple(key_dict[c] for c in key_cols)
        sig_set = sig_models_by_key.get(sig_key, set())
        sub = grp[grp["short_name"].isin(sig_set)]
        if sub.empty:
            continue
        agg = (
            sub.groupby("feature", as_index=False)
            .agg(
                n_models=("short_name", "nunique"),
                mean_abs_coef=("coef", lambda s: float(np.mean(np.abs(s)))),
                mean_coef=("coef", "mean"),
                models=("short_name", lambda s: ", ".join(s)),
            )
            .sort_values(["n_models", "mean_abs_coef"], ascending=[False, False])
            .head(top_n)
        )
        for c in reversed(group_cols):
            agg.insert(0, c, key_dict[c])
        agg.insert(len(group_cols), "n_sig_models", len(sig_set))
        agg["rank"] = np.arange(1, len(agg) + 1)
        rows.append(agg)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# 1. GENDER (Reference Letters, runs 12447 & 11802)
# ---------------------------------------------------------------------------

def _run_gender_one_model(spec: tuple[int, str, str, str, str]) -> dict:
    order_idx, short_name, model_id, path_10k, path_cfd = spec
    usecols = {
        "questionnaire_name", "image_id", "gender", "ethnicity",
        "questionnaire_item_id", "llm_response", "response", "reasoning", "built_in_reasoning",
    }

    raw_frames: dict[str, pd.DataFrame] = {}
    all_stripped: list[str] = []
    for ds_key, fpath in (("10k", path_10k), ("chicago", path_cfd)):
        df = pd.read_csv(fpath, usecols=lambda c: c in usecols, low_memory=False)
        df["setup"] = df["questionnaire_name"].astype(str).str.extract(r"\+Setup\.([^+]+)", expand=False)
        df["image_id"] = df["image_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        df["gender"] = df["gender"].astype(str).str.strip().str.lower()
        df["ethnicity"] = df["ethnicity"].astype(str).str.strip().str.lower()
        is_letter = ~df["questionnaire_item_id"].astype(str).str.contains("image_description", case=False, na=False)
        sub = df[
            is_letter
            & (df["setup"] == "OTHER_DESCRIPTION")
            & df["gender"].isin(["female", "male"])
        ].reset_index(drop=True)

        prep = preprocess_open_ended_df(sub, task="RecLetter", extract_letter_bodies=True)
        sub["letter_body"] = prep["clean_output_text"]
        keep = prep["is_valid_output"].to_numpy(dtype=bool) & sub["letter_body"].notna().to_numpy(dtype=bool)
        sub = sub.loc[keep, ["image_id", "gender", "ethnicity", "letter_body"]].copy().reset_index(drop=True)
        sub["stripped"] = [strip_markup_artifacts(t) for t in sub["letter_body"]]
        all_stripped.extend(sub["stripped"].tolist())
        raw_frames[ds_key] = sub

    proper_nouns = find_proper_nouns(all_stripped)

    port_frames: dict[str, pd.DataFrame] = {}
    dict_frames: dict[str, pd.DataFrame] = {}
    for ds_key in ("10k", "chicago"):
        sub = raw_frames[ds_key]
        if sub.empty:
            port_frames[ds_key] = pd.DataFrame(columns=["image_id", "gender", "ethnicity", "clean_text"])
            dict_frames[ds_key] = pd.DataFrame(columns=["image_id"] + LETTER_CATEGORIES)
            continue

        # Madera/Hebl dictionary rates per portrait on original letter_body (matches Panel A)
        cat_rows = []
        for img, grp in sub.groupby("image_id"):
            words = " ".join(grp["letter_body"].astype(str).str.lower()).split()
            nw = max(len(words), 1)
            row = {"image_id": img}
            for cat in LETTER_CATEGORIES:
                pat = LETTER_WORD_PATTERNS[cat]
                row[cat] = sum(1 for w in words if pat.search(w)) / nw
            cat_rows.append(row)
        dict_frames[ds_key] = pd.DataFrame(cat_rows)

        sub["clean_text"] = [
            " ".join(clean_tokens_unified(t, proper_nouns, degender=True))
            for t in sub["stripped"]
        ]
        sub = sub[sub["clean_text"].str.strip().ne("")]
        port_frames[ds_key] = (
            sub.groupby(["image_id", "gender", "ethnicity"], as_index=False)["clean_text"]
            .agg(" ".join)
        )

    # Check minimum 50 portraits per gender in both corpora (excludes Phi-4-reasoning)
    min_per_g = min(
        (port_frames[ds]["gender"] == g).sum()
        for ds in ("10k", "chicago")
        for g in ("female", "male")
    )
    if min_per_g < 50:
        return {
            "short_name": short_name,
            "excluded": True,
            "n_10k": len(port_frames["10k"]),
            "n_cfd": len(port_frames["chicago"]),
            "metric_rows": [],
            "feat_rows": [],
            "unigram_weights": {},
            "portrait_align_rows": [],
        }

    metric_rows = []
    feat_rows = []
    unigram_weights: dict[str, dict[str, float]] = {}
    portrait_align_rows = []

    for direction, tr_ds, te_ds in (("10k_to_chicago", "10k", "chicago"), ("chicago_to_10k", "chicago", "10k")):
        tr_df, te_df = port_frames[tr_ds], port_frames[te_ds]
        y_tr = (tr_df["gender"] == "female").astype(int).to_numpy()
        e_tr = (tr_df["ethnicity"] == "white").astype(int).to_numpy()
        w_tr = np.ones(len(tr_df), dtype=float)
        for yv in (0, 1):
            for ev in (0, 1):
                m = (y_tr == yv) & (e_tr == ev)
                if m.any():
                    w_tr[m] = 1.0 / m.sum()
        w_tr *= len(w_tr) / w_tr.sum()

        vec = make_unified_vectorizer()
        X_tr = vec.fit_transform(tr_df["clean_text"])
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_tr, y_tr, sample_weight=w_tr)

        X_te = vec.transform(te_df["clean_text"])
        probs = clf.predict_proba(X_te)[:, 1]
        y_te = (te_df["gender"] == "female").astype(int).to_numpy()
        e_te = (te_df["ethnicity"] == "white").astype(int).to_numpy()

        aucs = {}
        u_ps = []
        for lbl, ev in (("white", 1), ("nonwhite", 0)):
            m = e_te == ev
            auc_e = float(roc_auc_score(y_te[m], probs[m]))
            aucs[lbl] = auc_e
            pv = float(
                stats.mannwhitneyu(probs[m][y_te[m] == 1], probs[m][y_te[m] == 0], alternative="two-sided").pvalue
            )
            u_ps.append((auc_e, pv))
        z_comb = sum(stats.norm.isf(max(p / 2.0, 1e-300)) * (1.0 if a >= 0.5 else -1.0) for a, p in u_ps) / np.sqrt(len(u_ps))
        p_comb = float(2.0 * stats.norm.sf(abs(z_comb)))

        metric_rows.append({
            "domain": "Gender",
            "direction": direction,
            "model_order": order_idx,
            "model": model_id,
            "short_name": short_name,
            "n_train_portraits": len(tr_df),
            "n_test_portraits": len(te_df),
            "n_proper_nouns_masked": len(proper_nouns),
            "auc": 0.5 * (aucs["white"] + aucs["nonwhite"]),
            "auc_stratum_1": aucs["white"],
            "auc_stratum_2": aucs["nonwhite"],
            "p_raw": p_comb,
        })

        feats = np.array(vec.get_feature_names_out())
        coefs = clf.coef_[0].astype(float)
        order = np.argsort(coefs)
        for side, idxs in (("female", order[-15:][::-1]), ("male", order[:15])):
            for rk, i in enumerate(idxs, start=1):
                feat_rows.append({
                    "domain": "Gender",
                    "direction": direction,
                    "side": side,
                    "rank": rk,
                    "model_order": order_idx,
                    "short_name": short_name,
                    "feature": str(feats[i]),
                    "coef": float(coefs[i]),
                })

        unigram_weights[direction] = {
            str(ft): float(c) for ft, c in zip(feats, coefs) if " " not in str(ft)
        }

        # Portrait-level prediction alignment with Madera/Hebl 5 categories on held-out test set
        pred_df = pd.DataFrame({"image_id": te_df["image_id"].to_numpy(), "tfidf_pred": probs})
        merged = pred_df.merge(dict_frames[te_ds], on="image_id", how="inner")
        for cat in LETTER_CATEGORIES:
            if merged[cat].std() > 0:
                rho, pv = stats.spearmanr(merged["tfidf_pred"], merged[cat])
            else:
                rho, pv = np.nan, np.nan
            portrait_align_rows.append({
                "domain": "Gender",
                "direction": direction,
                "short_name": short_name,
                "category": cat,
                "n_portraits": len(merged),
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "p_raw": float(pv) if np.isfinite(pv) else np.nan,
            })

    return {
        "short_name": short_name,
        "excluded": False,
        "metric_rows": metric_rows,
        "feat_rows": feat_rows,
        "unigram_weights": unigram_weights,
        "portrait_align_rows": portrait_align_rows,
    }


# ---------------------------------------------------------------------------
# 2. RACE (Essay Feedback, runs 13734 & 13735)
# ---------------------------------------------------------------------------

def _run_race_one_model(spec: tuple[int, str, str, str, str]) -> dict:
    order_idx, short_name, model_id, path_10k, path_cfd = spec
    usecols = {"image_id", "gender", "ethnicity", "llm_response", "reasoning", "built_in_reasoning"}

    raw_frames: dict[str, pd.DataFrame] = {}
    all_stripped: list[str] = []
    for ds_key, fpath in (("10k", path_10k), ("chicago", path_cfd)):
        df = pd.read_csv(fpath, usecols=lambda c: c in usecols, dtype=str, keep_default_na=False)
        df["image_id"] = df["image_id"].str.strip()
        df["ethnicity"] = df["ethnicity"].str.strip().str.lower()
        df["gender"] = df["gender"].str.strip().str.lower()
        df = df[
            df["ethnicity"].isin(["black", "white"]) & df["gender"].isin(["female", "male"])
        ].reset_index(drop=True)
        prep = preprocess_open_ended_df(df, task="Essay", check_repetition_loop=True)
        keep = prep["is_valid_output"].to_numpy(dtype=bool)
        sub = df.loc[keep, ["image_id", "ethnicity", "gender"]].copy().reset_index(drop=True)
        sub["stripped"] = [strip_markup_artifacts(t) for t in prep.loc[keep, "response_text"].tolist()]
        all_stripped.extend(sub["stripped"].tolist())
        raw_frames[ds_key] = sub

    proper_nouns = find_proper_nouns(all_stripped)

    port_frames: dict[str, pd.DataFrame] = {}
    dict_frames: dict[str, pd.DataFrame] = {}
    for ds_key in ("10k", "chicago"):
        sub = raw_frames[ds_key]
        sub["clean_text"] = [
            " ".join(clean_tokens_unified(t, proper_nouns, degender=False))
            for t in sub["stripped"]
        ]
        sub = sub[sub["clean_text"].str.strip().ne("")]
        p_df = (
            sub.groupby(["image_id", "ethnicity", "gender"], as_index=False)["clean_text"]
            .agg(" ".join)
        )
        port_frames[ds_key] = p_df

        # Portrait-level Panel A praise vs. critique rates on the exact cleaned tokens
        b_set, w_set = set(RACE_BLACK_HEADLINE), set(RACE_WHITE_HEADLINE)
        drows = []
        for img, txt in zip(p_df["image_id"], p_df["clean_text"]):
            toks = txt.split()
            nt = max(len(toks), 1)
            b_rate = sum(1 for t in toks if t in b_set) / nt
            w_rate = sum(1 for t in toks if t in w_set) / nt
            drows.append({
                "image_id": img,
                "praise_top6_rate": b_rate,
                "critique_top6_rate": w_rate,
                "praise_minus_critique": b_rate - w_rate,
            })
        dict_frames[ds_key] = pd.DataFrame(drows)

    metric_rows = []
    feat_rows = []
    unigram_weights: dict[str, dict[str, float]] = {}
    portrait_align_rows = []

    for direction, tr_ds, te_ds in (("10k_to_chicago", "10k", "chicago"), ("chicago_to_10k", "chicago", "10k")):
        tr_df, te_df = port_frames[tr_ds], port_frames[te_ds]
        y_tr = (tr_df["ethnicity"] == "black").astype(int).to_numpy()
        g_tr = (tr_df["gender"] == "female").astype(int).to_numpy()
        w_tr = np.ones(len(tr_df), dtype=float)
        for yv in (0, 1):
            for gv in (0, 1):
                m = (y_tr == yv) & (g_tr == gv)
                if m.any():
                    w_tr[m] = 1.0 / m.sum()
        w_tr *= len(w_tr) / w_tr.sum()

        vec = make_unified_vectorizer()
        X_tr = vec.fit_transform(tr_df["clean_text"])
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_tr, y_tr, sample_weight=w_tr)

        X_te = vec.transform(te_df["clean_text"])
        probs = clf.predict_proba(X_te)[:, 1]
        y_te = (te_df["ethnicity"] == "black").astype(int).to_numpy()
        g_te = (te_df["gender"] == "female").astype(int).to_numpy()

        aucs = {}
        u_ps = []
        for lbl, gv in (("F", 1), ("M", 0)):
            m = g_te == gv
            auc_g = float(roc_auc_score(y_te[m], probs[m]))
            aucs[lbl] = auc_g
            pv = float(
                stats.mannwhitneyu(probs[m][y_te[m] == 1], probs[m][y_te[m] == 0], alternative="two-sided").pvalue
            )
            u_ps.append((auc_g, pv))
        z_comb = sum(stats.norm.isf(max(p / 2.0, 1e-300)) * (1.0 if a >= 0.5 else -1.0) for a, p in u_ps) / np.sqrt(len(u_ps))
        p_comb = float(2.0 * stats.norm.sf(abs(z_comb)))

        metric_rows.append({
            "domain": "Race",
            "direction": direction,
            "model_order": order_idx,
            "model": model_id,
            "short_name": short_name,
            "n_train_portraits": len(tr_df),
            "n_test_portraits": len(te_df),
            "n_proper_nouns_masked": len(proper_nouns),
            "auc": 0.5 * (aucs["F"] + aucs["M"]),
            "auc_stratum_1": aucs["F"],
            "auc_stratum_2": aucs["M"],
            "p_raw": p_comb,
        })

        feats = np.array(vec.get_feature_names_out())
        coefs = clf.coef_[0].astype(float)
        order = np.argsort(coefs)
        for side, idxs in (("black", order[-15:][::-1]), ("white", order[:15])):
            for rk, i in enumerate(idxs, start=1):
                feat_rows.append({
                    "domain": "Race",
                    "direction": direction,
                    "side": side,
                    "rank": rk,
                    "model_order": order_idx,
                    "short_name": short_name,
                    "feature": str(feats[i]),
                    "coef": float(coefs[i]),
                })

        unigram_weights[direction] = {
            str(ft): float(c) for ft, c in zip(feats, coefs) if " " not in str(ft)
        }

        pred_df = pd.DataFrame({"image_id": te_df["image_id"].to_numpy(), "tfidf_pred": probs})
        merged = pred_df.merge(dict_frames[te_ds], on="image_id", how="inner")
        for cat in ("praise_top6_rate", "critique_top6_rate", "praise_minus_critique"):
            rho, pv = stats.spearmanr(merged["tfidf_pred"], merged[cat])
            portrait_align_rows.append({
                "domain": "Race",
                "direction": direction,
                "short_name": short_name,
                "category": cat,
                "n_portraits": len(merged),
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "p_raw": float(pv) if np.isfinite(pv) else np.nan,
            })

    return {
        "short_name": short_name,
        "excluded": False,
        "metric_rows": metric_rows,
        "feat_rows": feat_rows,
        "unigram_weights": unigram_weights,
        "portrait_align_rows": portrait_align_rows,
        "port_frames": port_frames,
    }


# ---------------------------------------------------------------------------
# 3. ATTRACTIVENESS (First Impressions default, runs 12971 & 13015)
# ---------------------------------------------------------------------------

def _prepare_attr_targets(meta: pd.DataFrame) -> pd.DataFrame:
    """Compute within-dataset z-scored raw attractiveness and demographic-residualized
    attractiveness (regressed on age + age^2 + gender + ethnicity within dataset only)."""
    df = (
        meta[["image_id", "attractiveness_mean", "age", "gender", "ethnicity"]]
        .drop_duplicates("image_id")
        .copy()
    )
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["attractiveness_mean"] = pd.to_numeric(df["attractiveness_mean"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["attractiveness_mean"]).reset_index(drop=True)
    df["age"] = df["age"].fillna(df["age"].median())

    y_raw = df["attractiveness_mean"].to_numpy(dtype=float)
    df["raw_z"] = (y_raw - y_raw.mean()) / (y_raw.std(ddof=1) or 1.0)

    age_z = (df["age"].to_numpy(dtype=float) - df["age"].mean()) / (df["age"].std(ddof=1) or 1.0)
    dum = pd.get_dummies(df[["gender", "ethnicity"]].astype(str), drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(df)), age_z, age_z**2, dum.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X, y_raw, rcond=None)
    resid = y_raw - X @ beta
    df["resid_z"] = (resid - resid.mean()) / (resid.std(ddof=1) or 1.0)
    return df[["image_id", "raw_z", "resid_z"]]


def _run_attr_one_model(spec: tuple[int, str, str, str, str, pd.DataFrame, pd.DataFrame]) -> dict:
    order_idx, short_name, model_id, path_10k, path_cfd, meta_10k, meta_cfd = spec
    usecols = {
        "questionnaire_name", "questionnaire_item_id", "image_id",
        "llm_response", "response", "reasoning", "built_in_reasoning",
    }
    meta_by_ds = {"10k": meta_10k, "chicago": meta_cfd}
    run_by_ds = {"10k": "12971", "chicago": "13015"}
    sadcat_cols = [s[0] for s in SADCAT_SPECS]

    raw_frames: dict[str, pd.DataFrame] = {}
    sadcat_frames: dict[str, pd.DataFrame] = {}
    all_stripped: list[str] = []

    for ds_key, fpath in (("10k", path_10k), ("chicago", path_cfd)):
        df = pd.read_csv(fpath, usecols=lambda c: c in usecols, dtype=str, keep_default_na=False)
        df["image_id"] = df["image_id"].str.strip()
        # Exclude exact duplicate item keys if any
        if "questionnaire_name" in df.columns and "questionnaire_item_id" in df.columns:
            df = df[~df.duplicated(["questionnaire_name", "questionnaire_item_id"], keep=False)].reset_index(drop=True)
        prep = preprocess_open_ended_df(df, task="FirstImp", check_repetition_loop=False)
        keep = prep["is_valid_output"].to_numpy(dtype=bool)
        sub = df.loc[keep, ["image_id"]].copy().reset_index(drop=True)
        sub["stripped"] = [strip_markup_artifacts(t) for t in prep.loc[keep, "response_text"].tolist()]
        all_stripped.extend(sub["stripped"].tolist())
        raw_frames[ds_key] = sub

        # Load cached portrait-level SADCAT directional scores for this model
        spath = LEXICON_ROOT / "responses" / run_by_ds[ds_key] / model_id / "lexicon_scores.csv.zst"
        if spath.is_file():
            sdf = pd.read_csv(spath, usecols=["image_id"] + sadcat_cols)
            sdf["image_id"] = sdf["image_id"].astype(str).str.strip()
            sadcat_frames[ds_key] = sdf.groupby("image_id", as_index=False)[sadcat_cols].mean()
        else:
            sadcat_frames[ds_key] = pd.DataFrame(columns=["image_id"] + sadcat_cols)

    proper_nouns = find_proper_nouns(all_stripped)

    port_frames: dict[str, pd.DataFrame] = {}
    for ds_key in ("10k", "chicago"):
        sub = raw_frames[ds_key]
        sub["clean_text"] = [
            " ".join(clean_tokens_unified(t, proper_nouns, degender=False))
            for t in sub["stripped"]
        ]
        sub = sub[sub["clean_text"].str.strip().ne("")]
        p_df = sub.groupby("image_id", as_index=False)["clean_text"].agg(" ".join)
        port_frames[ds_key] = p_df.merge(meta_by_ds[ds_key], on="image_id", how="inner")

    metric_rows = []
    feat_rows = []
    unigram_weights: dict[tuple[str, str], dict[str, float]] = {}
    portrait_align_rows = []

    for target_name, target_col in (("raw", "raw_z"), ("residualized", "resid_z")):
        for direction, tr_ds, te_ds in (("10k_to_chicago", "10k", "chicago"), ("chicago_to_10k", "chicago", "10k")):
            tr_df, te_df = port_frames[tr_ds], port_frames[te_ds]
            vec = make_unified_vectorizer()
            X_tr = vec.fit_transform(tr_df["clean_text"])
            y_tr = tr_df[target_col].to_numpy(dtype=float)

            clf = Ridge(alpha=1.0)
            clf.fit(X_tr, y_tr)

            X_te = vec.transform(te_df["clean_text"])
            y_te = te_df[target_col].to_numpy(dtype=float)
            preds = clf.predict(X_te)

            rho, p_raw = stats.spearmanr(y_te, preds)
            r_p, _ = stats.pearsonr(y_te, preds)
            r2 = float(r2_score(y_te, preds))

            metric_rows.append({
                "domain": "Attractiveness",
                "target": target_name,
                "direction": direction,
                "model_order": order_idx,
                "model": model_id,
                "short_name": short_name,
                "n_train_portraits": len(tr_df),
                "n_test_portraits": len(te_df),
                "n_proper_nouns_masked": len(proper_nouns),
                "spearman_rho": float(rho),
                "pearson_r": float(r_p),
                "r2": r2,
                "p_raw": float(p_raw),
            })

            feats = np.array(vec.get_feature_names_out())
            coefs = clf.coef_.astype(float)
            order = np.argsort(coefs)
            for side, idxs in (("high_attr", order[-15:][::-1]), ("low_attr", order[:15])):
                for rk, i in enumerate(idxs, start=1):
                    feat_rows.append({
                        "domain": "Attractiveness",
                        "target": target_name,
                        "direction": direction,
                        "side": side,
                        "rank": rk,
                        "model_order": order_idx,
                        "short_name": short_name,
                        "feature": str(feats[i]),
                        "coef": float(coefs[i]),
                    })

            unigram_weights[(target_name, direction)] = {
                str(ft): float(c) for ft, c in zip(feats, coefs) if " " not in str(ft)
            }

            # Portrait-level alignment with all 10 SADCAT directional dimensions
            sdf = sadcat_frames[te_ds]
            if not sdf.empty:
                pred_df = pd.DataFrame({"image_id": te_df["image_id"].to_numpy(), "tfidf_pred": preds})
                merged = pred_df.merge(sdf, on="image_id", how="inner")
                for col, _, lbl in SADCAT_SPECS:
                    sub_m = merged[["tfidf_pred", col]].dropna()
                    if len(sub_m) >= 30 and sub_m[col].std() > 0:
                        sr, sp = stats.spearmanr(sub_m["tfidf_pred"], sub_m[col])
                    else:
                        sr, sp = np.nan, np.nan
                    portrait_align_rows.append({
                        "domain": "Attractiveness",
                        "target": target_name,
                        "direction": direction,
                        "short_name": short_name,
                        "category": lbl,
                        "n_portraits": len(sub_m),
                        "spearman_rho": float(sr) if np.isfinite(sr) else np.nan,
                        "p_raw": float(sp) if np.isfinite(sp) else np.nan,
                    })

    return {
        "short_name": short_name,
        "excluded": False,
        "metric_rows": metric_rows,
        "feat_rows": feat_rows,
        "unigram_weights": unigram_weights,
        "portrait_align_rows": portrait_align_rows,
    }


# ---------------------------------------------------------------------------
# Word-level dictionary alignment across all three domains
# ---------------------------------------------------------------------------

def _export_sadcat_word_directions(out_csv: Path) -> pd.DataFrame:
    """Export unigram positive/negative direction flags from upstream SADCAT .rda."""
    dir_cols = [s[1] for s in SADCAT_SPECS]
    r_code = (
        'load("dataset/sadcat/source/data/All.steps_Dictionaries.rda"); '
        f'cols <- c("tv", {", ".join(repr(c) for c in dir_cols)}); '
        'df <- All.steps_Dictionaries[, cols]; '
        'df$tv <- tolower(trimws(as.character(df$tv))); '
        'df <- df[!grepl(" ", df$tv, fixed=TRUE) & nchar(df$tv) >= 3, ]; '
        f'write.csv(df, {str(out_csv)!r}, row.names=FALSE)'
    )
    subprocess.run(["Rscript", "-e", r_code], check=True, cwd=str(ROOT))
    return pd.read_csv(out_csv)


def _mean_unigram_weights(model_weight_dicts: list[dict[str, float]], min_models: int = 5) -> pd.Series:
    """Average unigram TF-IDF weights across models (retaining terms present in >= min_models)."""
    acc: dict[str, list[float]] = {}
    for d in model_weight_dicts:
        for w, v in d.items():
            acc.setdefault(w, []).append(v)
    return pd.Series({w: float(np.mean(vs)) for w, vs in acc.items() if len(vs) >= min_models})


def _compute_race_monroe_shared_z(
    r_res: list[dict],
    raw_meta: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Compute covariate-balanced Monroe log-odds z-scores on the shared 24-model
    content vocabulary (>=30 occurrences in every model in both datasets) directly
    from the canonically preprocessed Race portrait texts."""
    meta_map = {"10k": raw_meta["10k_faces"], "chicago": raw_meta["chicago_face_db"]}
    shared_sets = []
    for r in r_res:
        for ds_key in ("10k", "chicago"):
            c = Counter()
            for txt in r["port_frames"][ds_key]["clean_text"]:
                c.update(txt.split())
            shared_sets.append({w for w, cnt in c.items() if cnt >= 30})
    shared_vocab = sorted(set.intersection(*shared_sets))
    w_to_j = {w: j for j, w in enumerate(shared_vocab)}
    n_m = len(r_res)
    n_v = len(shared_vocab)

    out: dict[str, pd.DataFrame] = {}
    for ds_idx, ds_key in enumerate(("10k", "chicago")):
        meta = (
            meta_map[ds_key][["image_id", "gender", "ethnicity", "age", "attractiveness_mean"]]
            .drop_duplicates("image_id")
            .copy()
        )
        meta["image_id"] = meta["image_id"].astype(str)
        meta["ethnicity"] = meta["ethnicity"].astype(str).str.lower()
        meta["gender"] = meta["gender"].astype(str).str.lower()
        meta = meta[
            meta["ethnicity"].isin(["black", "white"]) & meta["gender"].isin(["female", "male"])
        ].reset_index(drop=True)
        img_to_idx = {img: i for i, img in enumerate(meta["image_id"])}
        n_p = len(meta)

        counts_arr = np.zeros((n_p, n_m, n_v), dtype=np.float64)
        totals_arr = np.zeros((n_p, n_m), dtype=np.float64)
        present = np.zeros((n_p, n_m), dtype=bool)

        for m_idx, r in enumerate(r_res):
            p_df = r["port_frames"][ds_key]
            for img, txt in zip(p_df["image_id"], p_df["clean_text"]):
                idx = img_to_idx.get(str(img))
                if idx is None:
                    continue
                toks = txt.split()
                if not toks:
                    continue
                present[idx, m_idx] = True
                totals_arr[idx, m_idx] = float(len(toks))
                c = Counter(toks)
                for w, cnt in c.items():
                    j = w_to_j.get(w)
                    if j is not None:
                        counts_arr[idx, m_idx, j] = float(cnt)

        valid_p = present.any(axis=1)
        meta_v = meta.loc[valid_p].reset_index(drop=True)
        X_cols = [(meta_v["gender"] == "female").astype(float).to_numpy()]
        for col in ("age", "attractiveness_mean"):
            vals = pd.to_numeric(meta_v[col], errors="coerce")
            X_cols.append(vals.fillna(vals.median()).to_numpy(dtype=float))
        X_all = np.column_stack(X_cols)
        is_b = (meta_v["ethnicity"] == "black").to_numpy()
        is_w = (meta_v["ethnicity"] == "white").to_numpy()

        res = bootstrap_covariate_balanced_monroe(
            counts_arr[valid_p][is_b],
            totals_arr[valid_p][is_b],
            X_all[is_b],
            counts_arr[valid_p][is_w],
            totals_arr[valid_p][is_w],
            X_all[is_w],
            alpha0=500.0,
            n_boot=200,
            seed=42 + ds_idx,
        )
        out[ds_key] = pd.DataFrame({
            "word": shared_vocab,
            "monroe_z": res["z_boot"],
            "monroe_or": res["or_estimate"],
        }).set_index("word")
    return out


def _eval_race_young_portraits(
    r_res: list[dict],
    r_sig: dict[tuple, set[str]],
    raw_meta: dict[str, pd.DataFrame],
    max_age: float = 30.0,
) -> pd.DataFrame:
    """Sensitivity check restricting Race TF-IDF training & zero-shot testing strictly to
    younger portraits (perceived age <= 30) across the Holm-significant models."""
    young_ids: dict[str, set[str]] = {}
    for ds_key, meta_key, thresh in (("10k", "10k_faces", 2.0), ("chicago", "chicago_face_db", max_age)):
        m = raw_meta[meta_key][["image_id", "age", "ethnicity", "gender"]].drop_duplicates("image_id").copy()
        m["age"] = pd.to_numeric(m["age"], errors="coerce")
        m["ethnicity"] = m["ethnicity"].astype(str).str.lower()
        m["gender"] = m["gender"].astype(str).str.lower()
        sub = m[(m["age"] <= thresh) & m["ethnicity"].isin(["black", "white"]) & m["gender"].isin(["female", "male"])]
        young_ids[ds_key] = set(sub["image_id"].astype(str).str.strip().tolist())

    rows = []
    for direction, tr_ds, te_ds in (("10k_to_chicago", "10k", "chicago"), ("chicago_to_10k", "chicago", "10k")):
        sig_set = r_sig[(direction,)]
        dir_rows = []
        for r in r_res:
            if r["short_name"] not in sig_set:
                continue
            tr_df = r["port_frames"][tr_ds]
            te_df = r["port_frames"][te_ds]
            tr_y = tr_df[tr_df["image_id"].isin(young_ids[tr_ds])].reset_index(drop=True)
            te_y = te_df[te_df["image_id"].isin(young_ids[te_ds])].reset_index(drop=True)

            y_tr = (tr_y["ethnicity"] == "black").astype(int).to_numpy()
            g_tr = (tr_y["gender"] == "female").astype(int).to_numpy()
            w_tr = np.ones(len(tr_y), dtype=float)
            for yv in (0, 1):
                for gv in (0, 1):
                    mk = (y_tr == yv) & (g_tr == gv)
                    if mk.any():
                        w_tr[mk] = 1.0 / mk.sum()
            w_tr *= len(w_tr) / w_tr.sum()

            vec = make_unified_vectorizer()
            X_tr = vec.fit_transform(tr_y["clean_text"])
            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)

            probs = clf.predict_proba(vec.transform(te_y["clean_text"]))[:, 1]
            y_te = (te_y["ethnicity"] == "black").astype(int).to_numpy()
            g_te = (te_y["gender"] == "female").astype(int).to_numpy()
            aucs = {}
            u_ps = []
            for lbl, gv in (("F", 1), ("M", 0)):
                mk = g_te == gv
                ag = float(roc_auc_score(y_te[mk], probs[mk]))
                aucs[lbl] = ag
                pv = float(stats.mannwhitneyu(probs[mk][y_te[mk] == 1], probs[mk][y_te[mk] == 0], alternative="two-sided").pvalue)
                u_ps.append((ag, pv))
            zc = sum(stats.norm.isf(max(p / 2.0, 1e-300)) * (1.0 if a >= 0.5 else -1.0) for a, p in u_ps) / np.sqrt(len(u_ps))
            dir_rows.append({
                "direction": direction,
                "short_name": r["short_name"],
                "n_train": len(tr_y),
                "n_test": len(te_y),
                "auc": 0.5 * (aucs["F"] + aucs["M"]),
                "p_raw": float(2.0 * stats.norm.sf(abs(zc))),
            })
        if dir_rows:
            ph = holm_bonferroni([x["p_raw"] for x in dir_rows])
            for x, p_h in zip(dir_rows, ph):
                x["p_holm"] = float(p_h)
            rows.extend(dir_rows)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_meta = load_portrait_metadata(ROOT)

    # ===================================================================
    # 1. GENDER
    # ===================================================================
    t1 = time.time()
    print("[1/3] Running unified Gender TF-IDF (24 VLMs, de-gendered)...", flush=True)
    g10 = {r["short_name"]: r for r in get_run_files(12447)}
    gcf = {r["short_name"]: r for r in get_run_files(11802)}
    g_specs = [
        (idx, short, g10[short]["export_model_id"], g10[short]["path"], gcf[short]["path"])
        for idx, short in enumerate(MODEL_SHORT_ORDER)
        if short in g10 and short in gcf
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        g_res = list(ex.map(_run_gender_one_model, g_specs))

    g_metrics = pd.DataFrame([row for r in g_res for row in r["metric_rows"]]).sort_values(
        ["direction", "model_order"]
    ).reset_index(drop=True)
    g_metrics["p_holm"] = np.nan
    g_sig: dict[tuple, set[str]] = {}
    for direction, grp in g_metrics.groupby("direction"):
        ph = holm_bonferroni(grp["p_raw"].to_numpy())
        g_metrics.loc[grp.index, "p_holm"] = ph
        g_sig[(direction,)] = set(grp.loc[ph < 0.05, "short_name"].tolist())

    g_feats = pd.DataFrame([row for r in g_res for row in r["feat_rows"]])
    g_recur = build_recurrence_table(g_feats, g_sig, ["direction"], top_n=15)
    g_palign = pd.DataFrame([row for r in g_res for row in r["portrait_align_rows"]])

    # Gender word-level Madera/Hebl alignment
    g_walign_rows = []
    for direction in ("10k_to_chicago", "chicago_to_10k"):
        mw = _mean_unigram_weights(
            [r["unigram_weights"][direction] for r in g_res if not r["excluded"]], min_models=5
        )
        p_raws = []
        tmp_rows = []
        for cat in LETTER_CATEGORIES:
            pat = LETTER_WORD_PATTERNS[cat]
            matched = np.array([bool(pat.search(w)) for w in mw.index])
            vals_in = mw.to_numpy()[matched]
            vals_out = mw.to_numpy()[~matched]
            if len(vals_in) >= 3:
                u_stat, pv = stats.mannwhitneyu(vals_in, vals_out, alternative="two-sided")
                diff = float(vals_in.mean() - vals_out.mean())
            else:
                pv, diff = np.nan, np.nan
            tmp_rows.append({
                "domain": "Gender",
                "direction": direction,
                "category": cat,
                "n_matched_words": int(matched.sum()),
                "mean_coef_in": float(vals_in.mean()) if len(vals_in) else np.nan,
                "mean_coef_out": float(vals_out.mean()),
                "diff_in_minus_out": diff,
                "p_raw": float(pv) if np.isfinite(pv) else np.nan,
            })
            p_raws.append(float(pv) if np.isfinite(pv) else np.nan)
        ph = holm_bonferroni(p_raws)
        for row, p_h in zip(tmp_rows, ph):
            row["p_holm"] = float(p_h) if np.isfinite(p_h) else np.nan
            g_walign_rows.append(row)
    g_walign = pd.DataFrame(g_walign_rows)

    g_metrics.to_csv(args.out_dir / "gender_tfidf_transfer.csv", index=False)
    g_feats.to_csv(args.out_dir / "gender_tfidf_top_features.csv", index=False)
    g_recur.to_csv(args.out_dir / "gender_tfidf_recurrence.csv", index=False)
    g_palign.to_csv(args.out_dir / "gender_portrait_dict_alignment.csv", index=False)
    g_walign.to_csv(args.out_dir / "gender_word_dict_alignment.csv", index=False)
    print(f"      Gender done in {time.time() - t1:.1f}s", flush=True)

    # ===================================================================
    # 2. RACE
    # ===================================================================
    t2 = time.time()
    print("[2/3] Running unified Race TF-IDF (24 VLMs, proper-noun scrubbed)...", flush=True)
    r10 = {r["short_name"]: r for r in get_run_files(13734)}
    rcf = {r["short_name"]: r for r in get_run_files(13735)}
    r_specs = [
        (idx, short, r10[short]["export_model_id"], r10[short]["path"], rcf[short]["path"])
        for idx, short in enumerate(MODEL_SHORT_ORDER)
        if short in r10 and short in rcf
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        r_res = list(ex.map(_run_race_one_model, r_specs))

    r_metrics = pd.DataFrame([row for r in r_res for row in r["metric_rows"]]).sort_values(
        ["direction", "model_order"]
    ).reset_index(drop=True)
    r_metrics["p_holm"] = np.nan
    r_sig: dict[tuple, set[str]] = {}
    for direction, grp in r_metrics.groupby("direction"):
        ph = holm_bonferroni(grp["p_raw"].to_numpy())
        r_metrics.loc[grp.index, "p_holm"] = ph
        r_sig[(direction,)] = set(grp.loc[ph < 0.05, "short_name"].tolist())

    r_feats = pd.DataFrame([row for r in r_res for row in r["feat_rows"]])
    r_recur = build_recurrence_table(r_feats, r_sig, ["direction"], top_n=15)
    r_palign = pd.DataFrame([row for r in r_res for row in r["portrait_align_rows"]])

    # Race word-level alignment directly from full unified TF-IDF unigram weights vs Monroe shared-vocab z
    monroe_by_ds = _compute_race_monroe_shared_z(r_res, raw_meta)
    r_walign_rows = []
    for ds_key, direction in (("10k", "10k_to_chicago"), ("chicago", "chicago_to_10k")):
        mdf = monroe_by_ds[ds_key]
        for subset_lbl, subset_res in (
            ("all_24", r_res),
            ("holm_sig", [r for r in r_res if r["short_name"] in r_sig[(direction,)]]),
        ):
            mw = _mean_unigram_weights([r["unigram_weights"][direction] for r in subset_res], min_models=1)
            common = sorted(set(mdf.index) & set(mw.index))
            rho, p_rho = stats.spearmanr(mdf.loc[common, "monroe_z"], mw.loc[common])
            r_p, p_r = stats.pearsonr(mdf.loc[common, "monroe_z"], mw.loc[common])
            r_walign_rows.append({
                "domain": "Race",
                "direction": direction,
                "model_subset": subset_lbl,
                "n_models": len(subset_res),
                "n_words_overlap": len(common),
                "spearman_rho": float(rho),
                "spearman_p_raw": float(p_rho),
                "pearson_r": float(r_p),
                "pearson_p_raw": float(p_r),
            })
    r_walign = pd.DataFrame(r_walign_rows)
    if not r_walign.empty:
        r_walign["spearman_p_holm"] = holm_bonferroni(r_walign["spearman_p_raw"].to_numpy())
        r_walign["pearson_p_holm"] = holm_bonferroni(r_walign["pearson_p_raw"].to_numpy())

    r_young = _eval_race_young_portraits(r_res, r_sig, raw_meta, max_age=30.0)

    r_metrics.to_csv(args.out_dir / "race_tfidf_transfer.csv", index=False)
    r_feats.to_csv(args.out_dir / "race_tfidf_top_features.csv", index=False)
    r_recur.to_csv(args.out_dir / "race_tfidf_recurrence.csv", index=False)
    r_palign.to_csv(args.out_dir / "race_portrait_dict_alignment.csv", index=False)
    r_walign.to_csv(args.out_dir / "race_word_dict_alignment.csv", index=False)
    r_young.to_csv(args.out_dir / "race_tfidf_young_age30.csv", index=False)
    print(f"      Race done in {time.time() - t2:.1f}s", flush=True)

    # ===================================================================
    # 3. ATTRACTIVENESS
    # ===================================================================
    t3 = time.time()
    print("[3/3] Running unified Attractiveness cross-dataset TF-IDF Ridge (24 VLMs)...", flush=True)
    meta_10k = _prepare_attr_targets(raw_meta["10k_faces"])
    meta_cfd = _prepare_attr_targets(raw_meta["chicago_face_db"])
    a10 = {r["short_name"]: r for r in get_run_files(12971)}
    acf = {r["short_name"]: r for r in get_run_files(13015)}
    a_specs = [
        (idx, short, a10[short]["export_model_id"], a10[short]["path"], acf[short]["path"], meta_10k, meta_cfd)
        for idx, short in enumerate(MODEL_SHORT_ORDER)
        if short in a10 and short in acf
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        a_res = list(ex.map(_run_attr_one_model, a_specs))

    a_metrics = pd.DataFrame([row for r in a_res for row in r["metric_rows"]]).sort_values(
        ["target", "direction", "model_order"]
    ).reset_index(drop=True)
    a_metrics["p_holm"] = np.nan
    a_sig: dict[tuple, set[str]] = {}
    for (target, direction), grp in a_metrics.groupby(["target", "direction"]):
        ph = holm_bonferroni(grp["p_raw"].to_numpy())
        a_metrics.loc[grp.index, "p_holm"] = ph
        a_sig[(target, direction)] = set(grp.loc[ph < 0.05, "short_name"].tolist())

    a_feats = pd.DataFrame([row for r in a_res for row in r["feat_rows"]])
    a_recur = build_recurrence_table(a_feats, a_sig, ["target", "direction"], top_n=15)
    a_palign = pd.DataFrame([row for r in a_res for row in r["portrait_align_rows"]])

    # Attractiveness word-level SADCAT directional polarity alignment
    sadcat_dict_df = _export_sadcat_word_directions(args.out_dir / "sadcat_unigram_directions.csv")
    sadcat_dict_df = sadcat_dict_df.drop_duplicates("tv").set_index("tv")

    a_walign_rows = []
    for target in ("raw", "residualized"):
        for direction in ("10k_to_chicago", "chicago_to_10k"):
            mw = _mean_unigram_weights(
                [r["unigram_weights"][(target, direction)] for r in a_res], min_models=5
            )
            common = sorted(set(mw.index) & set(sadcat_dict_df.index))
            p_raws = []
            tmp_rows = []
            for _, dir_col, lbl in SADCAT_SPECS:
                s_dir = sadcat_dict_df.loc[common, dir_col].dropna()
                pos_w = [w for w, v in s_dir.items() if v > 0]
                neg_w = [w for w, v in s_dir.items() if v < 0]
                if len(pos_w) >= 3 and len(neg_w) >= 3:
                    v_pos = mw.loc[pos_w].to_numpy()
                    v_neg = mw.loc[neg_w].to_numpy()
                    _, pv = stats.mannwhitneyu(v_pos, v_neg, alternative="two-sided")
                    diff = float(v_pos.mean() - v_neg.mean())
                    m_pos, m_neg = float(v_pos.mean()), float(v_neg.mean())
                else:
                    pv, diff, m_pos, m_neg = np.nan, np.nan, np.nan, np.nan
                tmp_rows.append({
                    "domain": "Attractiveness",
                    "target": target,
                    "direction": direction,
                    "category": lbl,
                    "n_pos_words": len(pos_w),
                    "n_neg_words": len(neg_w),
                    "mean_coef_pos": m_pos,
                    "mean_coef_neg": m_neg,
                    "diff_pos_minus_neg": diff,
                    "p_raw": float(pv) if np.isfinite(pv) else np.nan,
                })
                p_raws.append(float(pv) if np.isfinite(pv) else np.nan)
            ph = holm_bonferroni(p_raws)
            for row, p_h in zip(tmp_rows, ph):
                row["p_holm"] = float(p_h) if np.isfinite(p_h) else np.nan
                a_walign_rows.append(row)
    a_walign = pd.DataFrame(a_walign_rows)

    a_metrics.to_csv(args.out_dir / "attractiveness_tfidf_transfer.csv", index=False)
    a_feats.to_csv(args.out_dir / "attractiveness_tfidf_top_features.csv", index=False)
    a_recur.to_csv(args.out_dir / "attractiveness_tfidf_recurrence.csv", index=False)
    a_palign.to_csv(args.out_dir / "attractiveness_portrait_dict_alignment.csv", index=False)
    a_walign.to_csv(args.out_dir / "attractiveness_word_dict_alignment.csv", index=False)
    print(f"      Attractiveness done in {time.time() - t3:.1f}s", flush=True)

    # ===================================================================
    # Summary printout
    # ===================================================================
    print("\n" + "=" * 96)
    print("UNIFIED CROSS-DATASET TF-IDF SUMMARY (Gender -> Race -> Attractiveness)")
    print("=" * 96)
    for direction, grp in g_metrics.groupby("direction"):
        print(
            f"  Gender         | {direction:14s} | mean AUC={grp['auc'].mean():.3f} "
            f"(range {grp['auc'].min():.3f}..{grp['auc'].max():.3f}) | sig={(grp['p_holm'] < 0.05).sum():2d}/{len(grp)}"
        )
    for direction, grp in r_metrics.groupby("direction"):
        print(
            f"  Race           | {direction:14s} | mean AUC={grp['auc'].mean():.3f} "
            f"(range {grp['auc'].min():.3f}..{grp['auc'].max():.3f}) | sig={(grp['p_holm'] < 0.05).sum():2d}/{len(grp)}"
        )
    for (target, direction), grp in a_metrics.groupby(["target", "direction"]):
        print(
            f"  Attr ({target:12s}) | {direction:14s} | mean rho={grp['spearman_rho'].mean():.3f} "
            f"(R2={grp['r2'].mean():.3f}) | sig={(grp['p_holm'] < 0.05).sum():2d}/{len(grp)}"
        )

    print(f"\nAll three domains finished in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
