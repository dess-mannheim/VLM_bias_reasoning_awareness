"""Evaluate a unified multi-task ModernBERT checkpoint on held-out W&C-Sent test.csv
and write ``validation_selection.json`` for downstream first-impression scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging

from analysis.wc_sent import DIMENSIONS, regression_metrics, seven_bins


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    logging.set_verbosity_error()

    meta = json.loads(args.manifest.read_text())
    jb = meta.get("joint_best")
    if not jb:
        raise ValueError(f"Manifest does not contain joint_best: {args.manifest}")

    model_dir = Path(jb["model_dir"])
    m_sha = sha(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selection_file = args.out_dir / "validation_selection.json"
    summary_file = args.out_dir / "test_metrics.csv"

    selected = {}
    for idx, dim in enumerate(DIMENSIONS):
        dm = jb["per_dimension"][dim]
        selected[dim] = {
            "tag": meta["tag"],
            "backbone": meta["backbone"],
            "task_mode": "multitask_joint_single_checkpoint",
            "lr": meta["lr"],
            "batch_size": meta["batch_size"],
            "loss": meta["loss"],
            "dropout": meta["dropout"],
            "weight_decay": meta["weight_decay"],
            "pooling": meta["pooling"],
            "seed": meta["seed"],
            "best_epoch": jb["best_epoch"],
            "joint_mean_validation_mae": jb["mean_validation_mae"],
            "validation_mae": float(dm["mae"]),
            "validation_spearman": float(dm["spearman"]),
            "validation_rmse": float(dm["rmse"]),
            "model_dir": str(model_dir),
            "output_index": idx,
            "manifest_path": str(args.manifest.resolve()),
            "manifest_sha256": m_sha,
        }

    selection_file.write_text(
        json.dumps(
            {
                "selection": "single unified multi-task checkpoint minimizing 3-dimension mean validation MAE",
                "selected": selected,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    test_df = pd.read_csv(ROOT / "dataset" / "wc_sent" / "processed" / "test.csv")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    ).to("cuda").eval()

    all_logits = []
    with torch.inference_mode():
        for start in range(0, len(test_df), 32):
            part = test_df.iloc[start : start + 32]
            batch = tokenizer(
                part.Text.tolist(),
                text_pair=part.Target.tolist(),
                padding="max_length",
                max_length=256,
                truncation=False,
                return_tensors="pt",
            )
            logits = model(**{k: v.to("cuda") for k, v in batch.items()}).logits.float().cpu().numpy()
            all_logits.append(logits)
    logits_mat = np.vstack(all_logits)

    rows = []
    for idx, dim in enumerate(DIMENSIONS):
        preds = logits_mat[:, idx]
        pred_df = test_df[["pair_id", "Text", "Target", dim]].rename(columns={dim: "human_mean"}).copy()
        pred_df["prediction"] = preds
        pred_df["human_bin"] = seven_bins(pred_df.human_mean).astype(int)
        pred_df["prediction_bin"] = seven_bins(preds).astype(int)
        pred_df.to_csv(args.out_dir / f"{dim.lower()}_test_predictions.csv", index=False)

        m = regression_metrics(pred_df["human_mean"].to_numpy(), preds)
        rows.append({
            "dimension": dim,
            "test_pairs": len(pred_df),
            "best_epoch": jb["best_epoch"],
            "validation_mae": float(jb["per_dimension"][dim]["mae"]),
            **m,
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(summary_file, index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
