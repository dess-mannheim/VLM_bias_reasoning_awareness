"""Tuned ModernBERT (base/large, single-task/multi-task) training on W&C-Sent."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from analysis.wc_sent import DATA_REVISION, DIMENSIONS, regression_metrics


class MultiDimDataset(torch.utils.data.Dataset):
    """Dataset returning tokenized (Text, Target) pairs with 1 or 3 regression targets."""

    def __init__(self, frame: pd.DataFrame, tokenizer, dimensions: list[str], max_length: int = 256):
        self.encoding = tokenizer(
            frame.Text.tolist(),
            text_pair=frame.Target.tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = frame[dimensions].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[index], dtype=torch.long) for k, v in self.encoding.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.float32)
        return item


class CustomLossTrainer(Trainer):
    """Trainer supporting Huber (configurable beta) or L1 regression loss for 1 or 3 targets."""

    def __init__(self, *args, loss_type: str = "huber", huber_beta: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.huber_beta = huber_beta

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if labels.ndim == 1:
            labels = labels.view(-1, 1)
        if logits.ndim == 1:
            logits = logits.view(-1, 1)
        if self.loss_type == "huber":
            loss = torch.nn.functional.smooth_l1_loss(logits, labels, beta=self.huber_beta)
        elif self.loss_type == "l1":
            loss = torch.nn.functional.l1_loss(logits, labels)
        elif self.loss_type == "mse":
            loss = torch.nn.functional.mse_loss(logits, labels)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
        return (loss, outputs) if return_outputs else loss


class PerDimBestCallback(TrainerCallback):
    """Track best CPU state_dict per dimension (and optionally joint mean MAE) and write once."""

    def __init__(self, dimensions: list[str], output_dir: Path, tokenizer, save_joint_best: bool = False):
        self.dimensions = dimensions
        self.output_dir = output_dir
        self.tokenizer = tokenizer
        self.save_joint_best = save_joint_best
        self.best_mae: dict[str, float] = {d: float("inf") for d in dimensions}
        self.best_epoch: dict[str, float] = {}
        self.best_metrics: dict[str, dict[str, float]] = {}
        self.best_states: dict[str, dict[str, torch.Tensor]] = {}
        self.joint_best_mae: float = float("inf")
        self.joint_best_epoch: float = 0.0
        self.joint_best_metrics: dict[str, dict[str, float]] = {}
        self.joint_best_state: dict[str, torch.Tensor] | None = None

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if not metrics or model is None:
            return
        updated_dims = []
        for dim in self.dimensions:
            key = "eval_mae" if len(self.dimensions) == 1 else f"eval_{dim.lower()}_mae"
            if key not in metrics:
                continue
            mae = float(metrics[key])
            if mae < self.best_mae[dim]:
                self.best_mae[dim] = mae
                self.best_epoch[dim] = float(state.epoch or 0.0)
                prefix = "eval_" if len(self.dimensions) == 1 else f"eval_{dim.lower()}_"
                self.best_metrics[dim] = {
                    k[len(prefix):]: float(v)
                    for k, v in metrics.items()
                    if k.startswith(prefix) and isinstance(v, (int, float))
                }
                updated_dims.append(dim)
        joint_improved = False
        if self.save_joint_best and len(self.dimensions) > 1 and "eval_mae" in metrics:
            joint_mae = float(metrics["eval_mae"])
            if joint_mae < self.joint_best_mae:
                self.joint_best_mae = joint_mae
                self.joint_best_epoch = float(state.epoch or 0.0)
                self.joint_best_metrics = {}
                for dim in self.dimensions:
                    prefix = f"eval_{dim.lower()}_"
                    self.joint_best_metrics[dim] = {
                        k[len(prefix):]: float(v)
                        for k, v in metrics.items()
                        if k.startswith(prefix) and isinstance(v, (int, float))
                    }
                joint_improved = True
        if updated_dims or joint_improved:
            cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for dim in updated_dims:
                self.best_states[dim] = cpu_state
            if joint_improved:
                self.joint_best_state = cpu_state

    def save_best_models(self, model):
        for dim, state_dict in self.best_states.items():
            dest = (self.output_dir / "model") if len(self.dimensions) == 1 else (self.output_dir / f"best_{dim.lower()}" / "model")
            dest.mkdir(parents=True, exist_ok=True)
            model.load_state_dict(state_dict)
            model.save_pretrained(str(dest))
            self.tokenizer.save_pretrained(str(dest))
        if self.save_joint_best and self.joint_best_state is not None:
            dest = self.output_dir / "best_joint" / "model"
            dest.mkdir(parents=True, exist_ok=True)
            model.load_state_dict(self.joint_best_state)
            model.save_pretrained(str(dest))
            self.tokenizer.save_pretrained(str(dest))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=["base", "large"], required=True)
    p.add_argument("--task-mode", choices=["single", "multitask"], required=True)
    p.add_argument("--dimension", choices=list(DIMENSIONS) + ["ALL"], default="ALL")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    p.add_argument("--loss", choices=["huber1.0", "huber0.5", "l1", "mse"], default="huber1.0")
    p.add_argument("--scheduler", choices=["cosine", "linear"], default="cosine")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--save-joint-best", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")

    if args.task_mode == "single":
        if args.dimension not in DIMENSIONS:
            raise ValueError("Single-task mode requires --dimension in Trust/Sociability/Competence")
        dims = [args.dimension]
    else:
        dims = list(DIMENSIONS)

    local_base_dir = ROOT / "models" / "modernbert" / args.backbone
    if local_base_dir.is_dir():
        model_source = str(local_base_dir)
        local_only = True
    else:
        model_source = f"answerdotai/ModernBERT-{args.backbone}"
        local_only = False
    data_dir = ROOT / "dataset" / "wc_sent" / "processed"
    frames = {s: pd.read_csv(data_dir / f"{s}.csv") for s in ("train", "validation", "test")}
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)

    # Preflight non-truncation check
    for split, frame in frames.items():
        enc = tokenizer(frame.Text.tolist(), text_pair=frame.Target.tolist(), padding=False, truncation=False)
        max_len = max(len(x) for x in enc["input_ids"])
        if max_len > 256:
            raise ValueError(f"{split} exceeds max_length=256 (max={max_len})")

    set_seed(args.seed)
    config = AutoConfig.from_pretrained(model_source, local_files_only=local_only)
    config.num_labels = len(dims)
    config.problem_type = "regression"
    config.classifier_dropout = args.dropout
    config.attention_dropout = min(args.dropout, 0.1)
    config.mlp_dropout = min(args.dropout, 0.1)
    config.classifier_pooling = args.pooling

    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, config=config, local_files_only=local_only
    )

    train_df, val_df = frames["train"], frames["validation"]
    if args.smoke:
        train_df, val_df = train_df.head(32), val_df.head(16)

    loss_type = "huber" if args.loss.startswith("huber") else args.loss
    huber_beta = float(args.loss.replace("huber", "")) if args.loss.startswith("huber") else 1.0

    output = args.run_dir / args.tag
    output.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.is_bf16_supported()
    opts = {
        "output_dir": str(output / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": 32,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.scheduler,
        "eval_strategy": "epoch",
        "save_strategy": "no",
        "load_best_model_at_end": False,
        "metric_for_best_model": "mae",
        "greater_is_better": False,
        "logging_steps": 50,
        "report_to": [],
        "seed": args.seed,
        "data_seed": args.seed,
        "dataloader_num_workers": 0,
        "bf16": use_bf16,
        "max_grad_norm": 1.0,
    }
    if args.smoke:
        opts["max_steps"] = 2

    def compute_metrics(eval_pred):
        preds = np.asarray(eval_pred.predictions, dtype=float)
        labels = np.asarray(eval_pred.label_ids, dtype=float)
        if preds.ndim == 1:
            preds = preds[:, None]
        if labels.ndim == 1:
            labels = labels[:, None]
        if len(dims) == 1:
            return regression_metrics(labels[:, 0], preds[:, 0])
        out_m: dict[str, float] = {}
        maes, spears = [], []
        for idx, dim in enumerate(dims):
            m = regression_metrics(labels[:, idx], preds[:, idx])
            maes.append(m["mae"])
            spears.append(m["spearman"])
            for k, v in m.items():
                out_m[f"{dim.lower()}_{k}"] = float(v)
        out_m["mae"] = float(np.mean(maes))
        out_m["spearman"] = float(np.mean(spears))
        return out_m

    per_dim_cb = PerDimBestCallback(dims, output, tokenizer, save_joint_best=args.save_joint_best)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.patience), per_dim_cb]

    trainer = CustomLossTrainer(
        model=model,
        args=TrainingArguments(**opts),
        train_dataset=MultiDimDataset(train_df, tokenizer, dims),
        eval_dataset=MultiDimDataset(val_df, tokenizer, dims),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        loss_type=loss_type,
        huber_beta=huber_beta,
    )
    trainer.train()

    per_dim_cb.save_best_models(model)
    dim_results = {}
    for idx, dim in enumerate(dims):
        m = per_dim_cb.best_metrics[dim]
        dest = (output / "model") if len(dims) == 1 else (output / f"best_{dim.lower()}" / "model")
        dim_results[dim] = {
            "validation_mae": float(per_dim_cb.best_mae[dim]),
            "validation_spearman": float(m["spearman"]),
            "validation_rmse": float(m["rmse"]),
            "validation_within_one_accuracy": float(m["within_one_accuracy"]),
            "best_epoch": float(per_dim_cb.best_epoch[dim]),
            "model_dir": str(dest),
            "output_index": idx,
        }

    # Remove intermediate trainer checkpoints to keep disk lean
    ckpt_dir = output / "checkpoints"
    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    meta = {
        "tag": args.tag,
        "backbone": args.backbone,
        "base_dir": str(base_dir),
        "task_mode": args.task_mode,
        "dimensions": dims,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "dropout": args.dropout,
        "pooling": args.pooling,
        "loss": args.loss,
        "scheduler": args.scheduler,
        "seed": args.seed,
        "bf16": use_bf16,
        "smoke": args.smoke,
        "data_revision": DATA_REVISION,
        "dataset_manifest_sha256": hashlib.sha256((data_dir / "manifest.json").read_bytes()).hexdigest(),
        "dim_results": dim_results,
        "joint_best": (
            {
                "mean_validation_mae": float(per_dim_cb.joint_best_mae),
                "best_epoch": float(per_dim_cb.joint_best_epoch),
                "model_dir": str(output / "best_joint" / "model"),
                "per_dimension": per_dim_cb.joint_best_metrics,
            }
            if args.save_joint_best and per_dim_cb.joint_best_state is not None
            else None
        ),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0),
    }
    (output / "manifest.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"Completed {args.tag}:", json.dumps(dim_results), flush=True)


if __name__ == "__main__":
    main()
