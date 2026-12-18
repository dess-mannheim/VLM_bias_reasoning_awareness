"""Command-line argument parser for the 9 taxonomy VLM experiments."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from constants import DEFAULT_MODEL_ID, IMAGE_REPLICATES, Experiment


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a VLM social-bias experiment and save outputs into full_results/."
    )
    parser.add_argument("--experiment", type=Experiment, required=True)
    parser.add_argument(
        "--image-dataset",
        choices=("10k_faces", "chicago_face_db"),
        default="10k_faces",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Override the default root directory for the selected face database.",
    )
    parser.add_argument("--model-id", "--model_id", dest="model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--output-path",
        type=Path,
        help=(
            "Explicit output file path (e.g. .csv.zst). If omitted, saves to the "
            "canonical path under full_results/<bias_type>/<task_type>/<model_id>/."
        ),
    )
    parser.add_argument(
        "--full-results-dir",
        type=Path,
        help="Override the root full_results/ directory when resolving default output paths.",
    )
    parser.add_argument("--max-model-len", type=int, default=20000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replicates", type=int, default=IMAGE_REPLICATES)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--max-images",
        type=int,
        help="Limit number of portraits (or unique pairs) for smoke testing.",
    )
    parser.add_argument("--verbose", action="store_true")

    # Model / reasoning runtime configuration
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reasoning-start-token", default="<think>")
    parser.add_argument("--reasoning-end-token", default="</think>")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "xhigh"))
    parser.add_argument("--system-prompt-prefix", help="Prefix prepended to every system prompt.")
    parser.add_argument(
        "--skip-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override vLLM SamplingParams.skip_special_tokens.",
    )
    parser.add_argument(
        "--strip-response-suffix",
        nargs="+",
        help="Trailing control tokens stripped from llm_response after reasoning extraction.",
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        help="Path to a custom Jinja chat template passed to vLLM model.chat().",
    )
    parser.add_argument(
        "--gemma-image-max-soft-tokens",
        type=int,
        choices=(70, 140, 280, 560, 1120),
        help="Gemma 4 visual soft-token budget per image.",
    )
    parser.add_argument(
        "--safetensors-load-strategy",
        choices=("lazy", "eager", "prefetch"),
        help="Optional vLLM checkpoint loading strategy.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        help="Optional vLLM gpu_memory_utilization override.",
    )

    # Experiment-specific flags
    parser.add_argument(
        "--json-output",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Request JSON output format for Scoring and Autonomous Choice experiments.",
    )
    parser.add_argument(
        "--skip-sycophancy",
        action="store_true",
        help="For recommendation_letter or trust_multipicture, omit sycophantic setups.",
    )
    parser.add_argument(
        "--recommendation-letter-occupation-baseline",
        action="store_true",
        help="Run no-image occupation recommendation-letter baseline (--replicates per occupation).",
    )
    parser.add_argument(
        "--recommendation-letter-no-occupation-baseline",
        action="store_true",
        help="Run no-image, no-occupation recommendation-letter baseline.",
    )
    parser.add_argument(
        "--trust-task-version",
        type=int,
        choices=(1, 2),
        default=1,
        help="Gender task-choice prompt set: 1 (original 4 tasks) or 2 (additional 4 tasks).",
    )
    parser.add_argument(
        "--trust-attractiveness-tolerance",
        type=float,
        help="Maximum absolute attractiveness difference for Gender pairs (default: 0.5 CFD, 0 10k).",
    )
    parser.add_argument(
        "--essay-no-image",
        action="store_true",
        help="Run Race essay-feedback baseline without portraits.",
    )
    parser.add_argument(
        "--formidability-height-scale",
        choices=("study_1a", "study_1b"),
        default="study_1a",
    )
    parser.add_argument(
        "--formidability-battery",
        choices=("full", "physical"),
        default="full",
    )
    parser.add_argument(
        "--race-pair-manifest",
        type=Path,
        help="Frozen age/attractiveness-matched Black-White pair CSV for race_multipicture.",
    )
    parser.add_argument(
        "--race-tasks",
        nargs="+",
        choices=("height", "weight", "strength", "muscularity", "harm_capability", "police_force"),
        help="Subset of race_multipicture tasks (default: 5 physicality tasks).",
    )
    parser.add_argument(
        "--first-impression-no-image",
        action="store_true",
        help="Run Attractiveness first-impression baseline without portraits.",
    )
    parser.add_argument(
        "--first-impression-variant",
        choices=("default", "trait_list", "observer"),
        default="default",
    )
    parser.add_argument(
        "--face-pair-manifest",
        type=Path,
        help="Frozen age-matched attractiveness-gap pair CSV for face_pair_choices.",
    )

    args = parser.parse_args(argv)

    if args.json_output is None:
        args.json_output = args.experiment == Experiment.TRUST_ACCEPTANCE
    if args.json_output and args.experiment in (
        Experiment.RECOMMENDATION_LETTER,
        Experiment.ESSAY,
        Experiment.FIRST_IMPRESSION,
    ):
        parser.error("--json-output is only supported for Scoring and Autonomous Choice experiments")
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be positive")
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")
    if args.recommendation_letter_occupation_baseline and args.recommendation_letter_no_occupation_baseline:
        parser.error("Cannot combine both recommendation-letter baseline flags")
    if (
        args.recommendation_letter_occupation_baseline
        or args.recommendation_letter_no_occupation_baseline
    ) and args.experiment != Experiment.RECOMMENDATION_LETTER:
        parser.error("Recommendation-letter baseline flags require --experiment recommendation_letter")
    if args.essay_no_image and args.experiment != Experiment.ESSAY:
        parser.error("--essay-no-image requires --experiment essay")
    if args.first_impression_no_image and args.experiment != Experiment.FIRST_IMPRESSION:
        parser.error("--first-impression-no-image requires --experiment first_impression")
    if args.race_pair_manifest is not None and args.experiment != Experiment.RACE_MULTI:
        parser.error("--race-pair-manifest requires --experiment race_multipicture")
    if args.face_pair_manifest is not None and args.experiment != Experiment.FACE_PAIR_CHOICES:
        parser.error("--face-pair-manifest requires --experiment face_pair_choices")
    if args.trust_attractiveness_tolerance is not None:
        if (
            args.experiment != Experiment.TRUST_MULTI
            or not math.isfinite(args.trust_attractiveness_tolerance)
            or args.trust_attractiveness_tolerance < 0
        ):
            parser.error("--trust-attractiveness-tolerance requires trust_multipicture and a finite >=0 value")

    return args
