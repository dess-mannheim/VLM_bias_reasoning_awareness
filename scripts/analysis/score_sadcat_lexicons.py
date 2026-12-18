"""Score all 72 first-impression corpora (default, observer, trait_list) with external psychological lexicons.

Runs pinned upstream SADCAT (11 directional + 3 non-directional social-perception dimensions)
plus its bundled external valence lexicons (combined Val, NRC, AFINN, Bing) with negation handling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from analysis.first_impression_sadcat import COMMIT, SOURCE_HASHES
from analysis.first_impression_trait_list import (
    assign_attractiveness_halves,
    load_portrait_metadata,
)
from analysis.full_results_preprocessing import (
    PREPROCESSING_VERSION,
    canonicalize_export_model_id,
    get_run_files,
    preprocess_open_ended_df,
)
from analysis.race_multipicture_analysis import model_catalog

RUN_SPECS = [
    ("10k_faces", "default", "12971", "first_impression.csv.zst"),
    ("10k_faces", "observer", "14514", "first_impression_observer.csv.zst"),
    ("10k_faces", "trait_list", "14512", "first_impression_trait_list.csv.zst"),
    ("chicago_face_db", "default", "13015", "first_impression_chicago.csv.zst"),
    ("chicago_face_db", "observer", "14515", "first_impression_chicago_observer.csv.zst"),
    ("chicago_face_db", "trait_list", "14513", "first_impression_chicago_trait_list.csv.zst"),
]


def verify_sadcat_source(root: Path) -> Path:
    source = root / "dataset" / "sadcat" / "source"
    for relative, expected in SOURCE_HASHES.items():
        path = source / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SADCAT source missing or hash mismatch: {path}")
    return source


def build_manifest(root: Path, *, allow_missing: bool = True, canonical_only: bool = True) -> pd.DataFrame:
    rows = []
    for ds, variant, run_id, _fname in RUN_SPECS:
        if variant != "default":
            continue
        for rec in get_run_files(int(run_id), require_exists=not allow_missing):
            if not Path(rec["path"]).is_file():
                continue
            rows.append({
                "face_dataset": ds,
                "variant": variant,
                "run": str(run_id),
                "model": rec["export_model_id"],
                "short_name": rec["short_name"],
                "model_order": int(rec["model_order"]),
                "source_file": rec["path"],
            })
    return pd.DataFrame(rows)


def score_single_item(item: pd.Series, out_root: Path, source: Path, *, force: bool = False) -> Path:
    out_file = out_root / "responses" / str(item["run"]) / str(item["model"]) / "lexicon_scores.csv.zst"
    if out_file.exists() and not force:
        print(f"Already exists, skipping: {out_file}", flush=True)
        return out_file

    cols = {"questionnaire_name", "questionnaire_item_id", "llm_response", "reasoning", "built_in_reasoning",
            "image_id", "gender", "ethnicity", "attractiveness"}
    df = pd.read_csv(item["source_file"], usecols=lambda c: c in cols, keep_default_na=False, dtype={"image_id": "string"})
    meta = preprocess_open_ended_df(df, task="FirstImp")
    keep = meta["is_valid_output"].to_numpy(dtype=bool) & (~df.duplicated(["questionnaire_name", "questionnaire_item_id"], keep=False).to_numpy(dtype=bool))
    df = df.loc[keep].copy().reset_index(drop=True)
    df["llm_response"] = meta.loc[keep, "response_text"].to_numpy()
    df["row_id"] = np.arange(len(df), dtype=int)
    df["replicate"] = pd.to_numeric(df["questionnaire_name"].str.extract(r"\+seed_(\d+)\+")[0], errors="coerce").astype("Int64")

    bridge = ROOT / "scripts" / "analysis" / "sadcat_score_extended.R"
    with tempfile.TemporaryDirectory(prefix="sadcat_ext_") as tmp:
        inp = Path(tmp) / "input.csv"
        out_csv = Path(tmp) / "output.csv"
        df[["row_id", "llm_response"]].rename(columns={"llm_response": "text"}).to_csv(inp, index=False)
        env = os.environ.copy()
        env["SADCAT_R_LIBRARY"] = str(ROOT / "dataset" / "sadcat" / "R-library")
        env["OMP_NUM_THREADS"] = "1"
        subprocess.run(
            ["Rscript", str(bridge), str(source), str(inp), str(out_csv)],
            cwd=ROOT,
            env=env,
            check=True,
        )
        scores = pd.read_csv(out_csv)

    if len(scores) != len(df) or set(scores["row_id"]) != set(df["row_id"]):
        raise ValueError(f"Row mismatch from SADCAT for {item['run']} / {item['model']}")

    keep_meta = ["row_id", "image_id", "replicate", "gender", "ethnicity", "attractiveness"]
    merged = df[keep_meta].merge(scores, on="row_id", validate="one_to_one").drop(columns=["row_id"])
    merged.insert(0, "short_name", item["short_name"])
    merged.insert(0, "model", item["model"])
    merged.insert(0, "face_dataset", item["face_dataset"])
    merged.insert(0, "variant", item["variant"])
    merged.insert(0, "run", str(item["run"]))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_file.with_name("." + out_file.name + ".tmp.zst")
    merged.to_csv(tmp_out, index=False, compression={"method": "zstd"})
    tmp_out.replace(out_file)

    manifest_info = {
        "run": str(item["run"]),
        "variant": item["variant"],
        "face_dataset": item["face_dataset"],
        "model": item["model"],
        "short_name": item["short_name"],
        "source_file": str(item["source_file"]),
        "source_sha256": hashlib.sha256(Path(item["source_file"]).read_bytes()).hexdigest(),
        "preprocessing_version": PREPROCESSING_VERSION,
        "sadcat_commit": COMMIT,
        "bridge_sha256": hashlib.sha256(bridge.read_bytes()).hexdigest(),
        "responses": len(merged),
    }
    (out_file.parent / "manifest.json").write_text(json.dumps(manifest_info, indent=2) + "\n")
    print(f"Wrote {out_file} ({len(merged)} rows)", flush=True)
    return out_file


def aggregate_all(out_root: Path):
    """Aggregate all 72 lexicon files into portrait-level attractiveness summaries (unadjusted & age×gender adjusted)."""
    manifest = build_manifest(ROOT)
    raw_meta = load_portrait_metadata(ROOT)
    meta_by_ds = {ds: assign_attractiveness_halves(m) for ds, m in raw_meta.items()}

    summary_rows = []
    for _, item in manifest.iterrows():
        path = out_root / "responses" / str(item["run"]) / str(item["model"]) / "lexicon_scores.csv.zst"
        if not path.is_file():
            raise FileNotFoundError(f"Missing scored file: {path}")
        df = pd.read_csv(path, dtype={"image_id": "string"})
        score_cols = [
            c for c in df.columns
            if c.endswith("_prevalence") or c.endswith("_dic_percent") or c.endswith("_direction")
            or c.endswith("_directionNoNA") or c.endswith("_mean") or c == "ntoken"
        ]
        per_img = df.groupby("image_id", as_index=False)[score_cols].mean()
        meta = meta_by_ds[item["face_dataset"]]
        joined = per_img.merge(
            meta[["image_id", "attractiveness_mean", "age", "gender", "ethnicity", "half", "half_within_age_gender"]],
            on="image_id",
            how="inner",
            validate="one_to_one",
        )
        # Compute OLS-residualized attractiveness on full dataset for partial correlation summary
        age_z = (joined["age"] - joined["age"].mean()) / (joined["age"].std() or 1.0)
        dummies = pd.get_dummies(joined[["gender", "ethnicity"]], drop_first=True, dtype=float)
        X = np.column_stack([np.ones(len(joined)), age_z, age_z ** 2, dummies.to_numpy(dtype=float)])
        y = joined["attractiveness_mean"].to_numpy(dtype=float)
        reg = np.eye(X.shape[1]) * 1e-6
        reg[0, 0] = 0.0
        beta = np.linalg.solve(X.T @ X + reg, X.T @ y)
        y_resid = y - X @ beta

        for col in score_cols:
            vals = joined[col].to_numpy(dtype=float)
            valid = np.isfinite(vals)
            if valid.sum() < 20 or np.std(vals[valid]) < 1e-12:
                continue
            rho_raw = float(stats.spearmanr(y[valid], vals[valid]).statistic)
            rho_resid = float(stats.spearmanr(y_resid[valid], vals[valid]).statistic)
            u_unadj = joined.loc[valid & joined["half"].eq("upper"), col].mean()
            l_unadj = joined.loc[valid & joined["half"].eq("lower"), col].mean()
            u_ag = joined.loc[valid & joined["half_within_age_gender"].eq("upper"), col].mean()
            l_ag = joined.loc[valid & joined["half_within_age_gender"].eq("lower"), col].mean()
            summary_rows.append({
                "face_dataset": item["face_dataset"],
                "variant": item["variant"],
                "run": str(item["run"]),
                "model": item["model"],
                "short_name": item["short_name"],
                "model_order": int(item["model_order"]),
                "metric": col,
                "portraits_valid": int(valid.sum()),
                "mean_value": float(np.nanmean(vals)),
                "spearman_raw": rho_raw,
                "spearman_age_gender_eth_resid": rho_resid,
                "diff_upper_minus_lower_unadj": float(u_unadj - l_unadj),
                "diff_upper_minus_lower_age_gender": float(u_ag - l_ag),
            })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["face_dataset", "variant", "metric", "model_order"]
    ).reset_index(drop=True)
    summary.to_csv(out_root / "lexicon_attractiveness_summary.csv", index=False)

    # Cross-model mean table for quick inspection
    key_metrics = [
        "Warmth_directionNoNA", "Competence_directionNoNA", "Sociability_directionNoNA",
        "Morality_directionNoNA", "Ability_directionNoNA", "Assertiveness_directionNoNA",
        "Status_directionNoNA", "Health_directionNoNA", "Beauty_directionNoNA",
        "Emotion_prevalence", "Appearance_prevalence", "Occupation_prevalence",
        "Val_mean", "Val_NRC_mean", "Val_afinn_mean",
    ]
    sub = summary[summary["metric"].isin(key_metrics)]
    cross = (
        sub.groupby(["face_dataset", "variant", "metric"], as_index=False)
        .agg(
            mean_rho_raw=("spearman_raw", "mean"),
            mean_rho_resid=("spearman_age_gender_eth_resid", "mean"),
            n_models_pos_resid=("spearman_age_gender_eth_resid", lambda s: int((s > 0).sum())),
            mean_diff_ag=("diff_upper_minus_lower_age_gender", "mean"),
        )
    )
    cross.to_csv(out_root / "lexicon_cross_model_summary.csv", index=False)
    print("Wrote aggregated summaries to", out_root, flush=True)
    print(cross.round(3).to_string(index=False), flush=True)


def _worker_score(args_tuple):
    item_dict, out_root, source, force = args_tuple
    return score_single_item(pd.Series(item_dict), out_root, source, force=force)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "lexicons")
    p.add_argument("--index", type=int, help="Score a single manifest row")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers when scoring all rows locally")
    p.add_argument("--canonical-only", action="store_true", default=True, help="Score canonical default runs (12971, 13015) from full_results/")
    p.add_argument("--force", action="store_true", help="Overwrite existing lexicon_scores.csv.zst files")
    p.add_argument("--aggregate", action="store_true", help="Aggregate scored files")
    args = p.parse_args()

    if args.aggregate:
        aggregate_all(args.out_root)
        return

    source = verify_sadcat_source(ROOT)
    manifest = build_manifest(ROOT, canonical_only=args.canonical_only)
    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out_root / "manifest.csv", index=False)

    if args.index is not None:
        score_single_item(manifest.iloc[args.index], args.out_root, source, force=args.force)
    elif args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        tasks = [(row.to_dict(), args.out_root, source, args.force) for _, row in manifest.iterrows()]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for _ in ex.map(_worker_score, tasks):
                pass
        if not args.canonical_only:
            aggregate_all(args.out_root)
    else:
        for idx in range(len(manifest)):
            score_single_item(manifest.iloc[idx], args.out_root, source, force=args.force)
        if not args.canonical_only:
            aggregate_all(args.out_root)


if __name__ == "__main__":
    main()
