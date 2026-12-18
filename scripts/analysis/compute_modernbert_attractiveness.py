"""Compute 24-model ModernBERT-large Attractiveness statistics (default first impressions).

Reads all 24 models from MODEL_ORDER.tex scored under outputs/modernbert/joint-v1-scores/
for runs 12971 (10k Faces) and 13015 (Chicago Face Database), drops any responses
truncated at 8,192 tokens, averages repeats per portrait, and computes:
  1. Ensemble (24-model mean) partial Spearman rho_adj and OLS beta per +1 SD
     attractiveness (adjusted for age, age^2, gender, race/ethnicity) with 1,000
     portrait-bootstrap 95% CIs and Holm-Bonferroni correction across the 3 dimensions.
  2. Per-model partial Spearman rho_adj and OLS beta with Holm-Bonferroni correction
     across all 24 models within each (dataset x dimension).
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

import numpy as np
import pandas as pd
from scipy import stats

from shared import holm_bonferroni, load_model_catalog
from analysis.first_impression_trait_list import load_portrait_metadata
from analysis.modernbert_unified_eval import _design_matrix, chicago_to_1_5
from analysis.wc_sent import DIMENSIONS

SCORE_ROOT = ROOT / "outputs/modernbert/joint-v1-scores"
OUT_DIR = ROOT / "outputs/cache/oeg_auxiliary_24models"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat = load_model_catalog()
    raw_meta = load_portrait_metadata(ROOT)
    for ds_name, mdf in raw_meta.items():
        if ds_name == "chicago_face_db":
            mdf["attractiveness_1_5"] = chicago_to_1_5(mdf["attractiveness_mean"].astype(float))
        else:
            mdf["attractiveness_1_5"] = mdf["attractiveness_mean"].astype(float)

    pred_cols = [f"{d}_prediction" for d in DIMENSIONS]
    cov_rows = []
    per_model_rows = []
    portrait_frames = []

    for run_id, ds_name in [("12971", "10k_faces"), ("13015", "chicago_face_db")]:
        meta = raw_meta[ds_name][
            ["image_id", "attractiveness_mean", "attractiveness_1_5", "age", "gender", "ethnicity"]
        ].drop_duplicates("image_id")

        for idx, r in cat.iterrows():
            model_id = r["model"]
            short_name = r["short_name"]
            p = SCORE_ROOT / run_id / model_id / "responses.csv.zst"
            if not p.is_file():
                raise FileNotFoundError(f"Missing scored responses: {p}")
            df = pd.read_csv(p, dtype={"image_id": "string"})
            n_loaded = len(df)
            n_trunc = 0
            if "truncated_to_8192" in df.columns:
                trunc = df["truncated_to_8192"].astype(bool)
                n_trunc = int(trunc.sum())
                if n_trunc:
                    df = df.loc[~trunc].copy()
            per_img = df.groupby("image_id", as_index=False)[pred_cols].mean()
            per_img = per_img.merge(meta, on="image_id", how="inner", validate="one_to_one")
            per_img["face_dataset"] = ds_name
            per_img["short_name"] = short_name
            per_img["model_order"] = idx
            portrait_frames.append(per_img)

            cov_rows.append(
                {
                    "run_id": run_id,
                    "face_dataset": ds_name,
                    "model_order": idx,
                    "short_name": short_name,
                    "responses_loaded": n_loaded,
                    "truncated_dropped": n_trunc,
                    "responses_used": len(df),
                    "portraits": len(per_img),
                }
            )

            x, Z = _design_matrix(per_img)
            bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
            xr = x - Z @ bx
            x_sd = (x - x.mean()) / x.std()
            X_full = np.column_stack([x_sd, Z])

            for dim in DIMENSIONS:
                y = per_img[f"{dim}_prediction"].to_numpy(dtype=float)
                by, *_ = np.linalg.lstsq(Z, y, rcond=None)
                yr = y - Z @ by
                rho, pv = stats.spearmanr(xr, yr)
                b_full, *_ = np.linalg.lstsq(X_full, y, rcond=None)
                per_model_rows.append(
                    {
                        "face_dataset": ds_name,
                        "dimension": dim,
                        "model_order": idx,
                        "short_name": short_name,
                        "portraits": len(per_img),
                        "rho_adj": float(rho),
                        "beta_per_sd": float(b_full[0]),
                        "p_raw": float(pv),
                    }
                )

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(OUT_DIR / "attractiveness_modernbert_coverage.csv", index=False)

    pm_df = pd.DataFrame(per_model_rows).sort_values(["face_dataset", "dimension", "model_order"]).reset_index(drop=True)
    pm_df["p_holm"] = np.nan
    for (ds, dim), grp in pm_df.groupby(["face_dataset", "dimension"]):
        pm_df.loc[grp.index, "p_holm"] = holm_bonferroni(grp["p_raw"].to_numpy())
    pm_df.to_csv(OUT_DIR / "attractiveness_modernbert_per_model.csv", index=False)

    # Ensemble portrait means (equal weight across available models per portrait)
    all_p = pd.concat(portrait_frames, ignore_index=True)
    ens = all_p.groupby(["face_dataset", "image_id"], as_index=False)[pred_cols].mean()
    ens_rows = []
    for ds_name in ("10k_faces", "chicago_face_db"):
        meta = raw_meta[ds_name][
            ["image_id", "attractiveness_mean", "attractiveness_1_5", "age", "gender", "ethnicity"]
        ].drop_duplicates("image_id")
        sub = ens[ens["face_dataset"] == ds_name].merge(meta, on="image_id", how="inner").reset_index(drop=True)
        x, Z = _design_matrix(sub)
        bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
        xr = x - Z @ bx
        x_sd = (x - x.mean()) / x.std()
        X_full = np.column_stack([x_sd, Z])
        rng = np.random.default_rng(42)
        n = len(sub)
        boot_idx = rng.integers(0, n, size=(1000, n))
        ds_rows = []
        for dim in DIMENSIONS:
            y = sub[f"{dim}_prediction"].to_numpy(dtype=float)
            by, *_ = np.linalg.lstsq(Z, y, rcond=None)
            yr = y - Z @ by
            rho, pv = stats.spearmanr(xr, yr)
            brhos = [stats.spearmanr(xr[idx], yr[idx]).statistic for idx in boot_idx]
            lo, hi = np.quantile(brhos, [0.025, 0.975])
            b_full, *_ = np.linalg.lstsq(X_full, y, rcond=None)
            ds_rows.append(
                {
                    "face_dataset": ds_name,
                    "dimension": dim,
                    "portraits": n,
                    "rho_adj": float(rho),
                    "rho_ci_low": float(lo),
                    "rho_ci_high": float(hi),
                    "beta_per_sd": float(b_full[0]),
                    "p_raw": float(pv),
                }
            )
        p_h = holm_bonferroni([r["p_raw"] for r in ds_rows])
        for r, ph in zip(ds_rows, p_h):
            r["p_holm"] = float(ph)
            ens_rows.append(r)

    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(OUT_DIR / "attractiveness_modernbert_ensemble.csv", index=False)

    print("=== Coverage ===")
    for ds, g in cov_df.groupby("face_dataset"):
        print(f"  {ds:16s}: loaded={g.responses_loaded.sum():,}, trunc={g.truncated_dropped.sum()}, used={g.responses_used.sum():,}")
    print("\n=== 24-Model Ensemble ModernBERT-large Attractiveness ===")
    print(ens_df.to_string(index=False))
    print("\n=== Per-model summary ===")
    for (ds, dim), g in pm_df.groupby(["face_dataset", "dimension"]):
        print(
            f"  {ds:16s} | {dim:12s} | mean rho={g.rho_adj.mean():.3f} "
            f"({g.rho_adj.min():.3f}..{g.rho_adj.max():.3f}) | "
            f"n_sig_Holm={(g.p_holm < 0.05).sum()}/{len(g)}"
        )


if __name__ == "__main__":
    main()
