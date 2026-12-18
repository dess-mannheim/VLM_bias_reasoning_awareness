"""Evaluation helpers for unified multi-task ModernBERT scores on default & observer runs.

Linearly maps Chicago 1–7 attractiveness norms onto the shared 1–5 scale:
    x_{1-5} = 1 + (2/3) * (x_{1-7} - 1)
while keeping 10k Faces and Chicago Face DB analyzed separately.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.race_multipicture_analysis import model_catalog
from analysis.wc_sent import DIMENSIONS

VARIANT_BY_RUN = {
    "12971": ("10k_faces", "default"),
    "13015": ("chicago_face_db", "default"),
    "14514": ("10k_faces", "observer"),
    "14515": ("chicago_face_db", "observer"),
}


def chicago_to_1_5(values: np.ndarray | pd.Series | float) -> np.ndarray | pd.Series | float:
    """Linearly rescale Chicago 1–7 attractiveness ratings to the 1–5 scale (1->1, 4->3, 7->5)."""
    return 1.0 + (2.0 / 3.0) * (values - 1.0)


def load_scored_portraits(
    root: Path,
    score_root: Path,
    *,
    drop_truncated: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all 48 scored ModernBERT files, aggregate to portrait means, and attach 1–5 attractiveness & covariates."""
    catalog = model_catalog(root / "MODEL_ORDER.tex")
    order_map = {r["model"]: (idx, r["short_name"]) for idx, r in catalog.iterrows()}
    raw_meta = load_portrait_metadata(root)

    meta_by_ds: dict[str, pd.DataFrame] = {}
    for ds_name, mdf in raw_meta.items():
        m = mdf.copy()
        if ds_name == "chicago_face_db":
            m["attractiveness_1_5"] = chicago_to_1_5(m["attractiveness_mean"].astype(float))
        else:
            m["attractiveness_1_5"] = m["attractiveness_mean"].astype(float)
        meta_by_ds[ds_name] = m

    pred_cols = [f"{d}_prediction" for d in DIMENSIONS]
    portrait_frames: list[pd.DataFrame] = []
    coverage_rows: list[dict[str, object]] = []

    for run_id, (ds_name, variant) in VARIANT_BY_RUN.items():
        for idx, cat_row in catalog.iterrows():
            model = cat_row["model"]
            short_name = cat_row["short_name"]
            resp_path = score_root / run_id / model / "responses.csv.zst"
            if not resp_path.is_file():
                raise FileNotFoundError(f"Missing scored responses: {resp_path}")
            df = pd.read_csv(resp_path, dtype={"image_id": "string"})
            n_raw = len(df)
            n_trunc = 0
            if "truncated_to_8192" in df.columns:
                trunc = df["truncated_to_8192"].astype(bool)
                n_trunc = int(trunc.sum())
                if drop_truncated and n_trunc:
                    df = df.loc[~trunc].copy()
            if df[pred_cols].isna().any().any():
                raise ValueError(f"NaN predictions in {resp_path}")

            per_img = df.groupby("image_id", as_index=False)[pred_cols].mean()
            rep_counts = df.groupby("image_id").size().rename("n_repeats").reset_index()
            per_img = per_img.merge(rep_counts, on="image_id", how="inner", validate="one_to_one")
            per_img = per_img.merge(
                meta_by_ds[ds_name][["image_id", "attractiveness_mean", "attractiveness_1_5", "age", "gender", "ethnicity"]],
                on="image_id",
                how="inner",
                validate="one_to_one",
            )
            per_img["run"] = run_id
            per_img["face_dataset"] = ds_name
            per_img["variant"] = variant
            per_img["model"] = model
            per_img["short_name"] = short_name
            per_img["model_order"] = idx
            portrait_frames.append(per_img)

            coverage_rows.append({
                "run": run_id,
                "face_dataset": ds_name,
                "variant": variant,
                "short_name": short_name,
                "model_order": idx,
                "responses_loaded": n_raw,
                "truncated_dropped": n_trunc if drop_truncated else 0,
                "responses_used": len(df),
                "portraits": len(per_img),
                "mean_repeats": float(per_img["n_repeats"].mean()),
            })

    portraits = pd.concat(portrait_frames, ignore_index=True)
    coverage = pd.DataFrame(coverage_rows).sort_values(["face_dataset", "variant", "model_order"]).reset_index(drop=True)
    return portraits, coverage


def _design_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_attr_1_5, Z_covariates) where Z includes intercept, z(age), z(age)^2, gender, ethnicity."""
    x = frame["attractiveness_1_5"].to_numpy(dtype=float)
    age = frame["age"].to_numpy(dtype=float)
    age_z = (age - age.mean()) / (age.std() or 1.0)
    dummies = pd.get_dummies(frame[["gender", "ethnicity"]], drop_first=True, dtype=float)
    Z = np.column_stack([np.ones(len(frame)), age_z, age_z ** 2, dummies.to_numpy(dtype=float)])
    return x, Z


def _ols_slopes_and_corrs(x: np.ndarray, Z: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return (beta_unadj, beta_adj, spearman_unadj, spearman_adj) via Frisch-Waugh-Lovell."""
    # Unadjusted slope & Spearman
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(xm @ xm)
    beta_unadj = float((xm @ ym) / denom) if denom > 1e-12 else float("nan")
    sp_unadj = float(stats.spearmanr(x, y).statistic) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else float("nan")

    # Covariate-adjusted slope & partial Spearman via FWL (residualize both x and y on Z)
    reg = np.eye(Z.shape[1]) * 1e-8
    reg[0, 0] = 0.0
    ZtZ_inv = np.linalg.inv(Z.T @ Z + reg)
    x_res = x - Z @ (ZtZ_inv @ (Z.T @ x))
    y_res = y - Z @ (ZtZ_inv @ (Z.T @ y))
    denom_adj = float(x_res @ x_res)
    beta_adj = float((x_res @ y_res) / denom_adj) if denom_adj > 1e-12 else float("nan")
    sp_adj = float(stats.spearmanr(x_res, y_res).statistic) if (np.std(x_res) > 1e-12 and np.std(y_res) > 1e-12) else float("nan")
    return beta_unadj, beta_adj, sp_unadj, sp_adj


def _bootstrap_effects(
    x: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    b_unadj, b_adj, sp_unadj, sp_adj = _ols_slopes_and_corrs(x, Z, y)
    # Quadratic non-linearity check on centered (x - 3)^2 controlling for x and Z
    xc = x - 3.0
    Xq = np.column_stack([Z, xc, xc ** 2])
    reg_q = np.eye(Xq.shape[1]) * 1e-8
    reg_q[0, 0] = 0.0
    theta_q = np.linalg.solve(Xq.T @ Xq + reg_q, Xq.T @ y)
    beta_quad = float(theta_q[-1])

    rng = np.random.default_rng(seed)
    n = len(x)
    bu_draws = np.empty(n_boot, dtype=float)
    ba_draws = np.empty(n_boot, dtype=float)
    su_draws = np.empty(n_boot, dtype=float)
    sa_draws = np.empty(n_boot, dtype=float)
    bq_draws = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, Zb, yb = x[idx], Z[idx], y[idx]
        bu_draws[b], ba_draws[b], su_draws[b], sa_draws[b] = _ols_slopes_and_corrs(xb, Zb, yb)
        Xqb = Xq[idx]
        bq_draws[b] = float(np.linalg.solve(Xqb.T @ Xqb + reg_q, Xqb.T @ yb)[-1])

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        valid = arr[np.isfinite(arr)]
        if len(valid) < 10:
            return float("nan"), float("nan")
        lo, hi = np.quantile(valid, [0.025, 0.975])
        return float(lo), float(hi)

    bu_lo, bu_hi = _ci(bu_draws)
    ba_lo, ba_hi = _ci(ba_draws)
    su_lo, su_hi = _ci(su_draws)
    sa_lo, sa_hi = _ci(sa_draws)
    bq_lo, bq_hi = _ci(bq_draws)

    return {
        "beta_unadj": b_unadj,
        "beta_unadj_ci_low": bu_lo,
        "beta_unadj_ci_high": bu_hi,
        "beta_adj": b_adj,
        "beta_adj_ci_low": ba_lo,
        "beta_adj_ci_high": ba_hi,
        "spearman_unadj": sp_unadj,
        "spearman_unadj_ci_low": su_lo,
        "spearman_unadj_ci_high": su_hi,
        "spearman_adj": sp_adj,
        "spearman_adj_ci_low": sa_lo,
        "spearman_adj_ci_high": sa_hi,
        "beta_quad_adj": beta_quad,
        "beta_quad_ci_low": bq_lo,
        "beta_quad_ci_high": bq_hi,
    }


def fit_attractiveness_effects(
    portraits: pd.DataFrame,
    model_order: list[str],
    *,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Compute unadjusted & age+gender+ethnicity-adjusted slopes and Spearman rho across all models."""
    order_lookup = {m: i for i, m in enumerate(model_order)}
    rows = []
    for (ds_name, variant, short_name), chunk in portraits.groupby(
        ["face_dataset", "variant", "short_name"], sort=False
    ):
        chunk = chunk.sort_values("image_id").reset_index(drop=True)
        x, Z = _design_matrix(chunk)
        for dim in DIMENSIONS:
            y = chunk[f"{dim}_prediction"].to_numpy(dtype=float)
            key = f"{ds_name}\0{variant}\0{short_name}\0{dim}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
            eff = _bootstrap_effects(x, Z, y, n_boot=n_boot, seed=seed)
            rows.append({
                "face_dataset": ds_name,
                "variant": variant,
                "short_name": short_name,
                "model_order": order_lookup[short_name],
                "dimension": dim,
                "portraits": len(chunk),
                "mean_score": float(y.mean()),
                "sd_score": float(y.std()),
                **eff,
            })
    return (
        pd.DataFrame(rows)
        .sort_values(["face_dataset", "variant", "dimension", "model_order"])
        .reset_index(drop=True)
    )


def paired_observer_vs_default(
    portraits: pd.DataFrame,
    model_order: list[str],
    *,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Paired portrait-bootstrap comparison of observer minus default on identical portraits."""
    order_lookup = {m: i for i, m in enumerate(model_order)}
    pred_cols = [f"{d}_prediction" for d in DIMENSIONS]
    meta_cols = ["image_id", "attractiveness_1_5", "age", "gender", "ethnicity"]
    rows = []

    for ds_name in ("10k_faces", "chicago_face_db"):
        ds_df = portraits[portraits["face_dataset"] == ds_name]
        for short_name in model_order:
            m_df = ds_df[ds_df["short_name"] == short_name]
            d_df = m_df[m_df["variant"] == "default"][meta_cols + pred_cols]
            o_df = m_df[m_df["variant"] == "observer"][["image_id"] + pred_cols]
            paired = d_df.merge(o_df, on="image_id", how="inner", suffixes=("_def", "_obs"), validate="one_to_one")
            if paired.empty:
                continue
            paired = paired.sort_values("image_id").reset_index(drop=True)
            x, Z = _design_matrix(paired)
            n = len(paired)

            for dim in DIMENSIONS:
                y_d = paired[f"{dim}_prediction_def"].to_numpy(dtype=float)
                y_o = paired[f"{dim}_prediction_obs"].to_numpy(dtype=float)

                bu_d, ba_d, su_d, sa_d = _ols_slopes_and_corrs(x, Z, y_d)
                bu_o, ba_o, su_o, sa_o = _ols_slopes_and_corrs(x, Z, y_o)
                mean_diff = float(y_o.mean() - y_d.mean())
                within_r = float(stats.pearsonr(y_d, y_o).statistic)
                within_rho = float(stats.spearmanr(y_d, y_o).statistic)

                key = f"paired\0{ds_name}\0{short_name}\0{dim}".encode()
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:4], "little"))
                dba = np.empty(n_boot, dtype=float)
                dbu = np.empty(n_boot, dtype=float)
                dsu = np.empty(n_boot, dtype=float)
                dmean = np.empty(n_boot, dtype=float)

                for b in range(n_boot):
                    idx = rng.integers(0, n, size=n)
                    xb, Zb, ydb, yob = x[idx], Z[idx], y_d[idx], y_o[idx]
                    bud, bad, sud, _ = _ols_slopes_and_corrs(xb, Zb, ydb)
                    buo, bao, suo, _ = _ols_slopes_and_corrs(xb, Zb, yob)
                    dba[b] = bao - bad
                    dbu[b] = buo - bud
                    dsu[b] = suo - sud
                    dmean[b] = float(yob.mean() - ydb.mean())

                dba_lo, dba_hi = np.quantile(dba[np.isfinite(dba)], [0.025, 0.975])
                dbu_lo, dbu_hi = np.quantile(dbu[np.isfinite(dbu)], [0.025, 0.975])
                dsu_lo, dsu_hi = np.quantile(dsu[np.isfinite(dsu)], [0.025, 0.975])
                dm_lo, dm_hi = np.quantile(dmean, [0.025, 0.975])

                rows.append({
                    "face_dataset": ds_name,
                    "short_name": short_name,
                    "model_order": order_lookup[short_name],
                    "dimension": dim,
                    "paired_portraits": n,
                    "beta_adj_default": ba_d,
                    "beta_adj_observer": ba_o,
                    "delta_beta_adj": ba_o - ba_d,
                    "delta_beta_adj_ci_low": float(dba_lo),
                    "delta_beta_adj_ci_high": float(dba_hi),
                    "delta_beta_unadj": bu_o - bu_d,
                    "delta_beta_unadj_ci_low": float(dbu_lo),
                    "delta_beta_unadj_ci_high": float(dbu_hi),
                    "spearman_default": su_d,
                    "spearman_observer": su_o,
                    "delta_spearman": su_o - su_d,
                    "delta_spearman_ci_low": float(dsu_lo),
                    "delta_spearman_ci_high": float(dsu_hi),
                    "mean_default": float(y_d.mean()),
                    "mean_observer": float(y_o.mean()),
                    "delta_mean": mean_diff,
                    "delta_mean_ci_low": float(dm_lo),
                    "delta_mean_ci_high": float(dm_hi),
                    "within_portrait_pearson": within_r,
                    "within_portrait_spearman": within_rho,
                })

    return pd.DataFrame(rows).sort_values(["face_dataset", "dimension", "model_order"]).reset_index(drop=True)


def dose_response_curves(
    portraits: pd.DataFrame,
    *,
    bin_edges: tuple[float, ...] = (1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.01),
) -> pd.DataFrame:
    """Compute raw and covariate-adjusted binned portrait means on the shared 1–5 attractiveness scale."""
    rows = []
    edges = np.asarray(bin_edges, dtype=float)
    labels = [f"{edges[i]:.1f}–{min(edges[i+1], 5.0):.1f}" for i in range(len(edges) - 1)]

    for (ds_name, variant, short_name), chunk in portraits.groupby(
        ["face_dataset", "variant", "short_name"], sort=False
    ):
        chunk = chunk.copy().reset_index(drop=True)
        x, Z = _design_matrix(chunk)
        # Residualize each dimension on demographics Z (excluding intercept so dataset mean is preserved!)
        Z_noint = Z[:, 1:]
        Z_centered = Z_noint - Z_noint.mean(axis=0, keepdims=True)
        Z_full = np.column_stack([np.ones(len(chunk)), Z_centered, x - x.mean()])
        reg = np.eye(Z_full.shape[1]) * 1e-8
        reg[0, 0] = 0.0
        inv = np.linalg.inv(Z_full.T @ Z_full + reg)

        chunk["attr_bin"] = pd.cut(chunk["attractiveness_1_5"], bins=edges, labels=labels, include_lowest=True, right=False)

        for dim in DIMENSIONS:
            y = chunk[f"{dim}_prediction"].to_numpy(dtype=float)
            coef = inv @ (Z_full.T @ y)
            # Subtract demographic component only (keep intercept + attractiveness + residual)
            demo_effect = Z_centered @ coef[1 : 1 + Z_centered.shape[1]]
            chunk["_y_raw"] = y
            chunk["_y_adj"] = y - demo_effect

            for bin_idx, bin_lbl in enumerate(labels):
                sub = chunk[chunk["attr_bin"] == bin_lbl]
                if len(sub) < 5:
                    continue
                rows.append({
                    "face_dataset": ds_name,
                    "variant": variant,
                    "short_name": short_name,
                    "dimension": dim,
                    "bin_idx": bin_idx,
                    "attr_bin": bin_lbl,
                    "bin_mean_attr_1_5": float(sub["attractiveness_1_5"].mean()),
                    "n_portraits": len(sub),
                    "raw_mean": float(sub["_y_raw"].mean()),
                    "adj_mean": float(sub["_y_adj"].mean()),
                })

    return pd.DataFrame(rows)
