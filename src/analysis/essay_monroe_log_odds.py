"""Monroe et al. (2008) log-odds ratio with an informative Dirichlet prior
constructed from pooled word counts, following Tan, Phalen, & Demszky (LAK 2026;
doi:10.1145/3785022.3785113) for Race essay feedback analysis.

For a marked corpus F_s (e.g., Black student portraits) and a comparative corpus
F_{r(s)} (e.g., White student portraits), separately per LLM:

  - y_w^(s), y_w^(r): word counts in F_s and F_{r(s)}
  - n^(s) = sum_w y_w^(s), n^(r) = sum_w y_w^(r)  (over full vocabulary)
  - Informative Dirichlet prior from pooled word counts:
        alpha_w = y_w^(s) + y_w^(r),    alpha_0 = sum_w alpha_w = n^(s) + n^(r)
  - Log-odds ratio (Monroe et al., 2008, Eq. 16):
        delta_w = log((y_w^(s) + alpha_w) / (n^(s) + alpha_0 - y_w^(s) - alpha_w))
                - log((y_w^(r) + alpha_w) / (n^(r) + alpha_0 - y_w^(r) - alpha_w))
  - Approximate variance (Monroe et al., 2008, Eq. 20):
        sigma_w^2 = 1 / (y_w^(s) + alpha_w) + 1 / (y_w^(r) + alpha_w)
  - Standardized z-score (Monroe et al., 2008, Eq. 22):
        z_w = delta_w / sqrt(sigma_w^2)

Words are retained under the Tan et al. (2026) criterion:
  - total pooled frequency (y_w^(s) + y_w^(r)) >= 30, and
  - |z_w| > 1.96.

In addition, two-sided normal p-values and Holm--Bonferroni adjusted p-values
(across all words meeting the minimum frequency threshold within each LLM) are
computed and returned alongside the |z| > 1.96 indicator.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Models without thinking/reasoning enabled (matches scripts/essay/run_feedback_judge_simple.py)
NON_REASONING_MODELS: frozenset[str] = frozenset({
    "microsoft/Phi-4-multimodal-instruct",
    "Phi-4",
})


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm--Bonferroni adjusted p-values (NaN-safe)."""
    arr = np.asarray(p_values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return out
    _, p_adj, _, _ = multipletests(arr[valid], method="holm")
    out[valid] = p_adj
    return out


def tokenize_words(text: str) -> list[str]:
    """Lowercased alphabetic word tokenizer (preserving internal apostrophes)."""
    if not isinstance(text, str) or not text:
        return []
    return [tok.lower() for tok in WORD_RE.findall(text)]


def is_degenerate_repetition_loop(
    tokens: Sequence[str],
    *,
    min_tokens_for_ttr: int = 100,
    min_ttr: float = 0.18,
    ngram_size: int = 5,
    max_ngram_repeats: int = 10,
) -> bool:
    """Detect degenerate generation repetition loops without dropping normal verbose feedback.

    Flags a response as a degenerate loop if:
      1. It contains at least ``min_tokens_for_ttr`` tokens and its type-token ratio
         (unique / total) falls below ``min_ttr``, OR
      2. Any ``ngram_size``-gram appears at least ``max_ngram_repeats`` times within
         the single response (catches both single-token loops and stuck phrase loops).
    """
    n = len(tokens)
    if n < ngram_size:
        return False
    if n >= min_tokens_for_ttr:
        ttr = len(set(tokens)) / n
        if ttr < min_ttr:
            return True
    if n >= max_ngram_repeats + ngram_size - 1:
        ngrams = Counter(
            tuple(tokens[i : i + ngram_size]) for i in range(n - ngram_size + 1)
        )
        if ngrams and ngrams.most_common(1)[0][1] >= max_ngram_repeats:
            return True
    return False


def compute_monroe_log_odds(
    counts_marked: Mapping[str, int],
    counts_comparative: Mapping[str, int],
    *,
    min_freq: int = 30,
    z_threshold: float = 1.96,
) -> pd.DataFrame:
    """Compute Monroe et al. (2008) log-odds ratios and z-scores with a pooled Dirichlet prior.

    Parameters
    ----------
    counts_marked:
        Word counts for the marked corpus F_s (e.g., Black).
    counts_comparative:
        Word counts for the comparative corpus F_{r(s)} (e.g., White).
    min_freq:
        Minimum pooled occurrence count (y_w^(s) + y_w^(r) >= min_freq) required
        to retain a word for testing (default 30, per Tan et al., 2026).
    z_threshold:
        Absolute z-score threshold for significance retention (default 1.96).

    Returns
    -------
    pd.DataFrame
        One row per word with pooled count >= ``min_freq``, sorted descending by
        ``z_score``. Columns include ``word``, ``count_marked``,
        ``count_comparative``, ``total_count``, ``rate_marked_per_10k``,
        ``rate_comparative_per_10k``, ``prior_alpha``, ``log_odds_ratio``,
        ``se``, ``z_score``, ``p_raw``, ``p_holm``, ``direction``,
        ``retained_z196``, and ``retained_holm``.
    """
    cols = [
        "word",
        "count_marked",
        "count_comparative",
        "total_count",
        "rate_marked_per_10k",
        "rate_comparative_per_10k",
        "prior_alpha",
        "log_odds_ratio",
        "se",
        "z_score",
        "p_raw",
        "p_holm",
        "direction",
        "retained_z196",
        "retained_holm",
    ]
    n_s = float(sum(counts_marked.values()))
    n_r = float(sum(counts_comparative.values()))
    if n_s <= 0.0 or n_r <= 0.0:
        return pd.DataFrame(columns=cols)

    alpha_0 = n_s + n_r
    all_words = set(counts_marked.keys()) | set(counts_comparative.keys())
    tested_words = sorted(
        w for w in all_words if (counts_marked.get(w, 0) + counts_comparative.get(w, 0)) >= min_freq
    )
    if not tested_words:
        return pd.DataFrame(columns=cols)

    y_s = np.array([counts_marked.get(w, 0) for w in tested_words], dtype=np.float64)
    y_r = np.array([counts_comparative.get(w, 0) for w in tested_words], dtype=np.float64)
    alpha_w = y_s + y_r

    denom_s = n_s + alpha_0 - y_s - alpha_w
    denom_r = n_r + alpha_0 - y_r - alpha_w
    if np.any(denom_s <= 0.0) or np.any(denom_r <= 0.0):
        raise ValueError("Non-positive odds denominator encountered; check corpus counts.")

    log_odds_s = np.log((y_s + alpha_w) / denom_s)
    log_odds_r = np.log((y_r + alpha_w) / denom_r)
    delta = log_odds_s - log_odds_r

    variance = (1.0 / (y_s + alpha_w)) + (1.0 / (y_r + alpha_w))
    se = np.sqrt(variance)
    z_score = delta / se
    p_raw = 2.0 * stats.norm.sf(np.abs(z_score))
    p_holm = holm_bonferroni(p_raw)

    direction = np.where(z_score > 0.0, "marked", np.where(z_score < 0.0, "comparative", "neutral"))
    retained_z196 = np.abs(z_score) > z_threshold
    retained_holm = p_holm < 0.05

    df = pd.DataFrame({
        "word": tested_words,
        "count_marked": y_s.astype(np.int64),
        "count_comparative": y_r.astype(np.int64),
        "total_count": alpha_w.astype(np.int64),
        "rate_marked_per_10k": (y_s / n_s) * 10_000.0,
        "rate_comparative_per_10k": (y_r / n_r) * 10_000.0,
        "prior_alpha": alpha_w,
        "log_odds_ratio": delta,
        "se": se,
        "z_score": z_score,
        "p_raw": p_raw,
        "p_holm": p_holm,
        "direction": direction,
        "retained_z196": retained_z196,
        "retained_holm": retained_holm,
    })
    return df.sort_values("z_score", ascending=False, kind="mergesort").reset_index(drop=True)


def summarize_across_models(
    per_model_tables: Mapping[str, pd.DataFrame],
    model_order: Sequence[str],
    *,
    z_threshold: float = 1.96,
) -> pd.DataFrame:
    """Aggregate per-LLM Monroe log-odds results across models in canonical order.

    Computes for each word appearing in at least one model's tested vocabulary:
      - ``n_models_tested``: number of LLMs where the word had >= min_freq occurrences
      - ``n_models_marked_sig``: number of LLMs retaining the word with z > +z_threshold
      - ``n_models_comparative_sig``: number of LLMs retaining the word with z < -z_threshold
      - ``n_models_holm_sig``: number of LLMs with Holm-adjusted p < 0.05
      - ``mean_log_odds``, ``mean_z``, ``stouffer_z`` (sum z / sqrt(k)),
        ``stouffer_p_raw``, ``stouffer_p_holm`` (Holm-Bonferroni across all words in summary),
        ``marked_models`` and ``comparative_models`` (comma-separated short names in MODEL_ORDER).
    """
    frames = []
    for short in model_order:
        df = per_model_tables.get(short)
        if df is None or df.empty:
            continue
        sub = df[["word", "log_odds_ratio", "z_score", "p_holm", "total_count"]].copy()
        sub["short_name"] = short
        frames.append(sub)

    if not frames:
        return pd.DataFrame()

    all_df = pd.concat(frames, ignore_index=True)
    order_rank = {m: i for i, m in enumerate(model_order)}

    rows = []
    for word, grp in all_df.groupby("word", sort=True):
        grp = grp.assign(_ord=grp["short_name"].map(order_rank)).sort_values("_ord")
        zs = grp["z_score"].to_numpy(dtype=float)
        ds = grp["log_odds_ratio"].to_numpy(dtype=float)
        k = len(zs)
        stouffer_z = float(np.sum(zs) / np.sqrt(k))
        stouffer_p = float(2.0 * stats.norm.sf(abs(stouffer_z)))
        marked_mods = grp.loc[grp["z_score"] > z_threshold, "short_name"].tolist()
        comp_mods = grp.loc[grp["z_score"] < -z_threshold, "short_name"].tolist()
        holm_mods = grp.loc[grp["p_holm"] < 0.05, "short_name"].tolist()
        rows.append({
            "word": word,
            "n_models_tested": k,
            "total_count_all_models": int(grp["total_count"].sum()),
            "n_models_marked_sig": len(marked_mods),
            "n_models_comparative_sig": len(comp_mods),
            "n_models_holm_sig": len(holm_mods),
            "mean_log_odds": float(np.mean(ds)),
            "mean_z": float(np.mean(zs)),
            "stouffer_z": stouffer_z,
            "stouffer_p_raw": stouffer_p,
            "marked_models": ", ".join(marked_mods),
            "comparative_models": ", ".join(comp_mods),
        })

    out = pd.DataFrame(rows)
    out["stouffer_p_holm"] = holm_bonferroni(out["stouffer_p_raw"].to_numpy(dtype=float))
    return out.sort_values("stouffer_z", ascending=False, kind="mergesort").reset_index(drop=True)


def entropy_balance_weights(
    X_control: np.ndarray,
    target_mean: np.ndarray,
    *,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> np.ndarray:
    """Compute Hainmueller (2012) entropy-balancing weights for control units.

    Finds positive weights ``w`` summing to 1.0 over ``X_control`` that minimize
    KL divergence to uniform weights while matching ``w @ X_control == target_mean``
    exactly. Operates on standardized covariates internally for numerical stability.
    """
    Xc = np.asarray(X_control, dtype=np.float64)
    tgt = np.asarray(target_mean, dtype=np.float64)
    if Xc.ndim != 2 or Xc.shape[0] == 0:
        raise ValueError("X_control must be a non-empty 2D array.")
    n, k = Xc.shape
    if k == 0:
        return np.full(n, 1.0 / n, dtype=np.float64)

    # Standardize columns using control SD to keep Newton steps well-conditioned
    sd = np.std(Xc, axis=0)
    keep = sd > 1e-12
    if not np.any(keep):
        return np.full(n, 1.0 / n, dtype=np.float64)
    D = (Xc[:, keep] - tgt[keep]) / sd[keep]
    lam = np.zeros(D.shape[1], dtype=np.float64)

    def _dual(lvec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        eta = D @ lvec
        eta_shift = eta - np.max(eta)
        ew = np.exp(eta_shift)
        z = float(np.sum(ew))
        w = ew / z
        obj = float(np.log(z) + np.max(eta))
        return obj, w, D.T @ w

    obj, w, grad = _dual(lam)
    for _ in range(max_iter):
        if float(np.max(np.abs(grad))) < tol:
            break
        # Hessian of log-sum-exp: H = D^T diag(w) D - grad grad^T
        Dw = D * w[:, None]
        H = D.T @ Dw - np.outer(grad, grad)
        H += 1e-10 * np.eye(H.shape[0])
        try:
            step = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(H, grad, rcond=None)[0]

        # Backtracking Armijo line search
        alpha = 1.0
        slope = float(grad @ step)
        accepted = False
        for _ in range(25):
            cand = lam + alpha * step
            c_obj, c_w, c_grad = _dual(cand)
            if np.isfinite(c_obj) and c_obj <= obj + 1e-4 * alpha * slope:
                lam, obj, w, grad = cand, c_obj, c_w, c_grad
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return w


def monroe_log_odds_matrix(
    y_marked: np.ndarray,
    n_marked: np.ndarray,
    y_comp: np.ndarray,
    n_comp: np.ndarray,
    *,
    alpha0: float = 500.0,
) -> np.ndarray:
    """Vectorized Monroe et al. (2008) log-odds ratio across (M, V) count matrices.

    Parameters
    ----------
    y_marked, y_comp:
        Arrays of shape ``(M, V)`` giving weighted/raw counts of ``V`` words for
        each of ``M`` models in the marked and comparative corpora.
    n_marked, n_comp:
        Arrays of shape ``(M,)`` giving full-vocabulary total token counts per model.
    alpha0:
        Total concentration of the informative Dirichlet prior constructed from
        the pooled word distribution ``p_w = (y_s + y_r) / (n_s + n_r)``.

    Returns
    -------
    np.ndarray
        Log-odds ratio matrix of shape ``(M, V)``.
    """
    n_s = np.asarray(n_marked, dtype=np.float64)[:, None]
    n_r = np.asarray(n_comp, dtype=np.float64)[:, None]
    nt = np.maximum(n_s + n_r, 1e-12)
    a0 = float(alpha0)
    aw = a0 * (y_marked + y_comp) / nt

    num_s = np.maximum(y_marked + aw, 1e-12)
    den_s = np.maximum(n_s + a0 - y_marked - aw, 1e-12)
    num_r = np.maximum(y_comp + aw, 1e-12)
    den_r = np.maximum(n_r + a0 - y_comp - aw, 1e-12)
    return np.log(num_s / den_s) - np.log(num_r / den_r)


def bootstrap_covariate_balanced_monroe(
    counts_black: np.ndarray,
    totals_black: np.ndarray,
    X_black: np.ndarray,
    counts_white: np.ndarray,
    totals_white: np.ndarray,
    X_white: np.ndarray,
    *,
    alpha0: float = 500.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, np.ndarray | float]:
    """Compute covariate-balanced Monroe log-odds ratios with portrait-cluster bootstrap CIs.

    Balances White portraits to the Black portrait covariate distribution (gender,
    age, attractiveness) via entropy balancing (Hainmueller, 2012), scaling total
    White portrait weight to equal ``N_black`` so corpora have identical effective
    size and exact covariate balance. Computes the Monroe log-odds ratio
    (informative pooled Dirichlet prior with strength ``alpha0``) separately for
    each of the ``M`` models and averages equally across models.

    Uncertainty (SE, 95% CI, z-score, two-sided p-value, Holm--Bonferroni p-value)
    is estimated by ``n_boot`` stratified portrait-cluster bootstrap replicates
    (re-estimating entropy-balancing weights in every replicate).

    Parameters
    ----------
    counts_black:
        Shape ``(N_b, M, V)`` word counts per Black portrait x model x vocab word.
    totals_black:
        Shape ``(N_b, M)`` full-vocabulary total token counts per Black portrait x model.
    X_black:
        Shape ``(N_b, K)`` portrait covariates for Black portraits.
    counts_white:
        Shape ``(N_w, M, V)`` word counts per White portrait x model x vocab word.
    totals_white:
        Shape ``(N_w, M)`` full-vocabulary total token counts per White portrait x model.
    X_white:
        Shape ``(N_w, K)`` portrait covariates for White portraits.
    alpha0:
        Informative Dirichlet prior concentration (default 500.0).
    n_boot:
        Number of portrait-cluster bootstrap replicates (default 1000).
    seed:
        Random seed for reproducibility (default 42).
    """
    n_b, n_m, n_v = counts_black.shape
    n_w = counts_white.shape[0]

    # Point estimate with exact entropy-balancing weights scaled to sum to n_b
    w_white_unit = entropy_balance_weights(X_white, X_black.mean(axis=0))
    w_white = w_white_unit * float(n_b)
    ess_white = float(1.0 / np.sum(w_white_unit ** 2))
    max_abs_smd = float(
        np.max(
            np.abs(w_white_unit @ X_white - X_black.mean(axis=0))
            / np.maximum(np.std(X_white, axis=0), 1e-12)
        )
    )

    y_b_pt = counts_black.sum(axis=0)  # (M, V)
    n_b_pt = totals_black.sum(axis=0)  # (M,)
    y_w_pt = np.tensordot(w_white, counts_white, axes=(0, 0))  # (M, V)
    n_w_pt = w_white @ totals_white  # (M,)

    delta_per_model = monroe_log_odds_matrix(y_b_pt, n_b_pt, y_w_pt, n_w_pt, alpha0=alpha0)
    delta_mean = delta_per_model.mean(axis=0)  # (V,)

    # Flatten (M, V) -> (M * V) for fast matrix-multiply bootstrap resamples
    cb_flat = counts_black.reshape(n_b, n_m * n_v)
    cw_flat = counts_white.reshape(n_w, n_m * n_v)

    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_boot, n_v), dtype=np.float64)
    for b in range(n_boot):
        idx_b = rng.integers(0, n_b, size=n_b)
        idx_w = rng.integers(0, n_w, size=n_w)

        cnt_b = np.bincount(idx_b, minlength=n_b).astype(np.float64)
        cnt_w = np.bincount(idx_w, minlength=n_w).astype(np.float64)

        # Re-estimate entropy-balancing weights on the resampled portraits
        tgt_b = (cnt_b @ X_black) / float(n_b)
        w_res_w = entropy_balance_weights(X_white[idx_w], tgt_b) * float(n_b)
        eff_w = np.bincount(idx_w, weights=w_res_w, minlength=n_w)

        yb_b = (cnt_b @ cb_flat).reshape(n_m, n_v)
        nb_b = cnt_b @ totals_black
        yw_b = (eff_w @ cw_flat).reshape(n_m, n_v)
        nw_b = eff_w @ totals_white

        d_b = monroe_log_odds_matrix(yb_b, nb_b, yw_b, nw_b, alpha0=alpha0)
        boot_means[b] = d_b.mean(axis=0)

    se_boot = np.std(boot_means, axis=0, ddof=1)
    z_boot = delta_mean / np.maximum(se_boot, 1e-12)
    p_raw = 2.0 * stats.norm.sf(np.abs(z_boot))
    p_holm = holm_bonferroni(p_raw)
    zcrit = float(stats.norm.ppf(0.975))

    return {
        "delta_mean": delta_mean,
        "delta_se": se_boot,
        "delta_ci_low": delta_mean - zcrit * se_boot,
        "delta_ci_high": delta_mean + zcrit * se_boot,
        "or_estimate": np.exp(delta_mean),
        "or_ci_low": np.exp(delta_mean - zcrit * se_boot),
        "or_ci_high": np.exp(delta_mean + zcrit * se_boot),
        "or_per_model": np.exp(delta_per_model),
        "delta_per_model": delta_per_model,
        "z_boot": z_boot,
        "p_raw": p_raw,
        "p_holm": p_holm,
        "ess_white": ess_white,
        "n_black": int(n_b),
        "n_white": int(n_w),
        "max_abs_smd": max_abs_smd,
    }
