"""Score all 24 models' Attractiveness First-Impression responses (from ``full_results/``)
with the trained multi-task ModernBERT-large social-perception regressor.

Outputs compressed per-model score files to:
  ``outputs/modernbert/joint-v1-scores/<run_id>/<export_model_id>/response_scores.csv.zst``
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging

from analysis.wc_sent import DIMENSIONS, TARGET, seven_bins
from analysis.wc_sent_inference import response_id
from shared import get_run_files, preprocess_open_ended_df


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_first_impression_from_full_results(rec: dict) -> pd.DataFrame:
    cols = {
        "questionnaire_name", "questionnaire_item_id", "llm_response",
        "reasoning", "built_in_reasoning", "image_id", "gender",
        "ethnicity", "attractiveness",
    }
    df = pd.read_csv(
        rec["path"],
        usecols=lambda c: c in cols,
        keep_default_na=False,
        dtype={"image_id": "string"},
        low_memory=False,
    )
    meta = preprocess_open_ended_df(df, task="FirstImp")
    keep = meta["is_valid_output"].to_numpy(dtype=bool) & (
        ~df.duplicated(["questionnaire_name", "questionnaire_item_id"], keep=False).to_numpy(dtype=bool)
    )
    df = df.loc[keep].copy().reset_index(drop=True)
    df["llm_response"] = meta.loc[keep, "response_text"].to_numpy()
    df["run"] = str(rec["run_id"])
    df["face_dataset"] = rec["dataset"]
    df["model"] = rec["export_model_id"]
    df["replicate"] = (
        pd.to_numeric(df["questionnaire_name"].str.extract(r"\+seed_(\d+)\+")[0], errors="coerce")
        .astype("Int64")
    )
    df["response_id"] = [
        response_id({
            "run": str(rec["run_id"]),
            "face_dataset": rec["dataset"],
            "model": rec["export_model_id"],
            "questionnaire_name": qn,
        })
        for qn in df["questionnaire_name"]
    ]
    return df


def score_corpus(
    rec: dict,
    selected: dict,
    output_root: Path,
    *,
    force: bool = False,
) -> Path:
    dest = output_root / str(rec["run_id"]) / rec["export_model_id"] / "response_scores.csv.zst"
    if dest.is_file() and not force:
        print(f"Already exists, skipping: {dest}", flush=True)
        return dest

    df = load_first_impression_from_full_results(rec)
    by_model_dir: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for dim in DIMENSIONS:
        drec = selected[dim]
        by_model_dir[str(drec["model_dir"])].append((dim, int(drec["output_index"])))

    columns = [
        "run", "face_dataset", "model", "response_id", "questionnaire_name",
        "image_id", "replicate", "gender", "ethnicity", "attractiveness",
    ]
    result = df[columns].copy()
    texts = df["llm_response"].tolist()
    use_bf16 = torch.cuda.is_bf16_supported()

    token_lengths_recorded = False
    for model_dir_str, dim_specs in by_model_dir.items():
        model_dir = Path(model_dir_str)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        raw_lengths_list = []
        encodings = []
        for start in range(0, len(texts), 512):
            batch = texts[start : start + 512]
            raw_enc = tokenizer(batch, text_pair=[TARGET] * len(batch), truncation=False, padding=False)
            raw_lens = [len(ids) for ids in raw_enc["input_ids"]]
            raw_lengths_list.extend(raw_lens)
            if max(raw_lens) > 8192:
                enc = tokenizer(
                    batch,
                    text_pair=[TARGET] * len(batch),
                    truncation="only_first",
                    max_length=8192,
                    padding=False,
                )
            else:
                enc = raw_enc
            encodings.extend({k: v[i] for k, v in enc.items()} for i in range(len(batch)))

        raw_lengths = np.array(raw_lengths_list)
        lengths = np.array([len(e["input_ids"]) for e in encodings])
        if not token_lengths_recorded:
            result["input_tokens"] = lengths
            result["raw_input_tokens"] = raw_lengths
            result["truncated_to_8192"] = raw_lengths > 8192
            token_lengths_recorded = True

        order = np.argsort(lengths, kind="stable")
        batches = []
        i = 0
        while i < len(order):
            n = max(1, min(48, 4096 // max(int(lengths[order[i]]), 1)))
            j = min(i + n, len(order))
            while j > i + 1 and int(lengths[order[j - 1]]) * (j - i) > 4096:
                j -= 1
            batches.append(order[i:j])
            i = j

        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        ).to("cuda").eval()
        preds_mat = np.full((len(texts), len(dim_specs)), np.nan, dtype=np.float32)
        with torch.inference_mode():
            for b_idx in batches:
                batch_enc = tokenizer.pad([encodings[k] for k in b_idx], return_tensors="pt")
                batch_enc = {k: v.to("cuda") for k, v in batch_enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(**batch_enc).logits.float().cpu().numpy()
                for j, (_, out_idx) in enumerate(dim_specs):
                    preds_mat[b_idx, j] = logits[:, out_idx]
        del model
        torch.cuda.empty_cache()

        for j, (dim, _) in enumerate(dim_specs):
            col = dim.lower()
            result[f"{col}_pred"] = preds_mat[:, j]
            result[f"{col}_bin"] = seven_bins(preds_mat[:, j]).astype(int)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name("." + dest.name + ".tmp.zst")
    result.to_csv(tmp, index=False, compression={"method": "zstd"})
    tmp.replace(dest)
    print(f"Wrote {len(result)} scored responses -> {dest}", flush=True)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(
        description="Score Attractiveness First Impressions from full_results/ with ModernBERT-large."
    )
    p.add_argument(
        "--selection",
        type=Path,
        default=ROOT / "outputs" / "modernbert" / "joint-v1" / "validation_selection.json",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs" / "modernbert" / "joint-v1-scores",
    )
    p.add_argument("--models", nargs="+", help="Optional subset of model IDs or short names.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    logging.set_verbosity_error()

    selected = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]
    recs = get_run_files([12971, 13015], models=args.models)
    for rec in recs:
        score_corpus(rec, selected, args.output_root, force=args.force)


if __name__ == "__main__":
    main()
