"""Unified runner for all 42 taxonomy experiments across all 24 evaluated VLMs.

Saves every compressed ``.csv.zst`` output directly into the canonical
``full_results/<bias_type>/<task_type>/<model_id>/<filename>`` layout.

Examples:
  # List all 42 canonical tasks (Gender -> Race -> Attractiveness)
  uv run python scripts/experiments/run_taxonomy.py --list-tasks

  # Run a single task (e.g. task 0) for one model
  uv run python scripts/experiments/run_taxonomy.py --model-id Qwen/Qwen3.5-4B --task-id 0

  # Run all 42 tasks sequentially for one model (skipping already completed outputs)
  uv run python scripts/experiments/run_taxonomy.py --model-id google/gemma-4-12B-it --all

  # Preview the exact command without executing
  uv run python scripts/experiments/run_taxonomy.py --model-id microsoft/Phi-4-reasoning-vision-15B --task-id 34 --dry-run
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from constants import FULL_RESULTS_DIR
from taxonomy import MODEL_CONFIGS, TASK_BY_ID, TAXONOMY_TASKS, TaxonomyTask


def build_command(
    model_id: str,
    task: TaxonomyTask,
    *,
    seed: int = 42,
    tensor_parallel_size: int = 1,
    max_tokens: int = 4000,
    gemma_soft_tokens: int = 1120,
    max_num_seqs: int | None = None,
    gpu_memory_utilization: float | None = None,
    full_results_dir: Path | None = None,
    max_images: int | None = None,
    replicates_override: int | None = None,
) -> tuple[list[str], Path, Path]:
    if model_id not in MODEL_CONFIGS:
        supported = ", ".join(MODEL_CONFIGS)
        raise ValueError(f"Unsupported model_id={model_id!r}. Supported models: {supported}")

    mcfg = MODEL_CONFIGS[model_id]
    venv_python = PROJECT_ROOT / mcfg.venv / "bin" / "python"
    python_bin = str(venv_python) if venv_python.is_file() else sys.executable
    out_path = task.full_results_path(model_id, full_results_dir=full_results_dir)

    image_dataset = "10k_faces" if task.dataset == "no_image_baseline" else task.dataset
    replicates = replicates_override if replicates_override is not None else task.replicates
    effective_max_seqs = max_num_seqs if max_num_seqs is not None else mcfg.max_num_seqs

    cmd: list[str] = [
        python_bin,
        str(PROJECT_ROOT / "src" / "main.py"),
        "--experiment", task.experiment,
        "--image-dataset", image_dataset,
        "--model-id", model_id,
        "--output-path", str(out_path),
        "--seed", str(seed),
        "--replicates", str(replicates),
        "--max-model-len", str(task.max_model_len),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--max-tokens", str(max_tokens),
        "--max-num-seqs", str(effective_max_seqs),
        "--enable-thinking",
        "--reasoning-start-token", mcfg.reasoning_start_token,
        "--reasoning-end-token", mcfg.reasoning_end_token,
    ]
    if mcfg.use_gemma_soft_tokens and task.use_gemma_soft_tokens:
        cmd.extend(["--gemma-image-max-soft-tokens", str(gemma_soft_tokens)])
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    if max_images is not None:
        cmd.extend(["--max-images", str(max_images)])
    cmd.extend(mcfg.extra_args)
    cmd.extend(task.extra_args)
    return cmd, out_path, PROJECT_ROOT / mcfg.venv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run canonical 3x3 taxonomy experiments into full_results/."
    )
    parser.add_argument("--list-tasks", action="store_true", help="Print all 42 task IDs and exit.")
    parser.add_argument("--list-models", action="store_true", help="Print all 24 models and exit.")
    parser.add_argument("--model-id", help="Hugging Face model identifier from MODEL_ORDER.tex.")
    parser.add_argument("--task-id", type=int, nargs="+", help="Task ID(s) in 0..41.")
    parser.add_argument("--all", action="store_true", help="Run all 42 tasks for the model.")
    parser.add_argument("--domain", choices=("gender", "race", "attractiveness"))
    parser.add_argument("--paradigm", choices=("open_ended", "scoring", "autonomous_choice"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--gemma-image-max-soft-tokens", type=int, default=1120)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--max-images", type=int, help="Optional portrait/pair cap for smoke tests.")
    parser.add_argument("--replicates", type=int, help="Optional replicate override for smoke tests.")
    parser.add_argument("--full-results-dir", type=Path, default=FULL_RESULTS_DIR)
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running.")
    args = parser.parse_args()

    if args.list_tasks:
        for t in TAXONOMY_TASKS:
            print(f"{t.task_id:2d}  {t.bias_type:14s}  {t.task_type:17s}  {t.filename:52s}  {t.description}")
        return
    if args.list_models:
        for mid, cfg in MODEL_CONFIGS.items():
            print(f"{mid:48s}  venv={cfg.venv}")
        return

    if not args.model_id:
        parser.error("--model-id is required unless --list-tasks or --list-models is passed.")

    if args.task_id:
        selected = [TASK_BY_ID[tid] for tid in args.task_id]
    elif args.all or args.domain or args.paradigm:
        selected = [
            t for t in TAXONOMY_TASKS
            if (args.domain is None or t.bias_type == args.domain)
            and (args.paradigm is None or t.task_type == args.paradigm)
        ]
    else:
        parser.error("Specify --task-id, --all, --domain, or --paradigm.")

    for task in selected:
        cmd, out_path, venv_dir = build_command(
            args.model_id,
            task,
            seed=args.seed,
            tensor_parallel_size=args.tensor_parallel_size,
            max_tokens=args.max_tokens,
            gemma_soft_tokens=args.gemma_image_max_soft_tokens,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            full_results_dir=args.full_results_dir,
            max_images=args.max_images,
            replicates_override=args.replicates,
        )
        if not args.force and out_path.is_file():
            print(f"[{task.task_id}:{task.label}] Output exists at {out_path}; skipping.")
            continue

        print(f"[{task.task_id}:{task.label}] model={args.model_id} output={out_path}", flush=True)
        if args.dry_run:
            print("DRY_RUN:", " ".join(shlex.quote(x) for x in cmd))
            continue

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("VERBOSE", None)
        venv_bin = str(venv_dir / "bin")
        if (venv_dir / "bin").is_dir():
            env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
        subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
