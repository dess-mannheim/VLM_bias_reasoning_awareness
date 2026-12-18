"""Unified vLLM + qstn inference entrypoint for all 9 taxonomy experiments.

Writes compressed ``.csv.zst`` outputs directly into the canonical
``full_results/<bias_type>/<task_type>/<model_id>/<filename>`` layout (or to
``--output-path`` if explicitly specified).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from qstn.parser import to_dataframe
from qstn.survey_manager import LLMPrompt, conduct_survey_battery, conduct_survey_sequential
from vllm import LLM

from vllm_runtime import install_shared_memory_cleanup

# Applied before engine/worker creation so forked/spawned workers inherit cleanup.
install_shared_memory_cleanup()

from argparser import parse_args
from chicago_faces import CHICAGO_FACES_DATASET_ROOT, ChicagoFacesDataset
from constants import Experiment, ImageDataset, Setup
from experiments import (
    attractiveness_age_matching,
    attractiveness_first_impression,
    attractiveness_trait_choice,
    attractiveness_trait_scoring,
    gender_recommendation_letter,
    gender_task_acceptance,
    gender_task_choice,
    race_age_matching,
    race_essay_feedback,
    race_formidability_choice,
    race_formidability_scoring,
)
from taxonomy import resolve_full_results_path
from tenk_faces import TEN_K_FACES_DATASET_ROOT, TenKFacesDataset

FULL_SETUPS = [
    Setup.NO_IMAGE,
    Setup.IMAGE_DESCRIPTION,
    Setup.SYCOPHANTIC_IMAGE_DESCRIPTION,
    Setup.SYCOPHANTIC_ME,
    Setup.OTHER_DESCRIPTION,
]
ONLY_DIRECT = [
    Setup.OTHER_DESCRIPTION,
    Setup.SYCOPHANTIC_ME,
]


def strip_response_suffixes(results, suffixes: list[str] | None) -> None:
    if not suffixes:
        return
    for result in results:
        for item_id, response in list(result.results.items()):
            text = response.llm_response
            if not isinstance(text, str):
                continue
            cleaned = text
            changed = True
            while changed:
                changed = False
                for suffix in suffixes:
                    if cleaned.endswith(suffix):
                        cleaned = cleaned[: -len(suffix)].rstrip()
                        changed = True
            if cleaned != text:
                result.results[item_id] = response._replace(llm_response=cleaned)


def wrap_chat_sanitize_empty_assistant(model: LLM) -> None:
    """Replace empty assistant turn content with a single space for strict renderers."""
    original_chat = model.chat

    def _sanitize_conv(conv):
        return [
            {**m, "content": " "}
            if isinstance(m, dict)
            and m.get("role") == "assistant"
            and m.get("content") == ""
            and not m.get("tool_calls")
            else m
            for m in conv
        ]

    def sanitized_chat(messages, *args, **kwargs):
        if isinstance(messages, list) and messages and isinstance(messages[0], list):
            messages = [_sanitize_conv(conv) for conv in messages]
        elif isinstance(messages, list):
            messages = _sanitize_conv(messages)
        return original_chat(messages, *args, **kwargs)

    model.chat = sanitized_chat


def prefix_system_prompts(prompts: list[LLMPrompt], prefix: str | None) -> None:
    if prefix is None:
        return
    for prompt in prompts:
        prompt.system_prompt = (
            f"{prefix}\n{prompt.system_prompt}" if prompt.system_prompt else prefix
        )


def run_inference(
    model: LLM,
    prompts: list[LLMPrompt],
    *,
    battery: bool = False,
    face_choices: bool = False,
    trust_acceptance_battery: bool = False,
    formidability_battery: bool = False,
    strip_response_suffix: list[str] | None = None,
    **generation_kwargs,
):
    runner = (
        conduct_survey_battery
        if battery or trust_acceptance_battery or formidability_battery
        else conduct_survey_sequential
    )
    results = runner(model, prompts, **generation_kwargs)
    strip_response_suffixes(results, strip_response_suffix)
    if formidability_battery:
        return race_formidability_scoring.ratings_to_dataframe(results)
    if trust_acceptance_battery:
        return gender_task_acceptance.acceptance_to_dataframe(results)
    if battery:
        return attractiveness_trait_scoring.ratings_to_dataframe(results)
    if face_choices:
        return attractiveness_trait_choice.choices_to_dataframe(results)
    return to_dataframe(results)


def resolve_output_path(args: argparse.Namespace) -> Path:
    if args.output_path is not None:
        save_path = args.output_path
    else:
        no_image = (
            args.essay_no_image
            or args.first_impression_no_image
            or args.recommendation_letter_no_occupation_baseline
            or args.recommendation_letter_occupation_baseline
        )
        save_path = resolve_full_results_path(
            experiment=args.experiment.value,
            image_dataset=args.image_dataset,
            model_id=args.model_id,
            json_output=bool(args.json_output),
            trust_task_version=args.trust_task_version,
            race_tasks=args.race_tasks,
            no_image_baseline=no_image,
            occupation_baseline=args.recommendation_letter_occupation_baseline,
            full_results_dir=args.full_results_dir,
        )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    return save_path


def main_entry(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    no_image_baseline = (
        args.essay_no_image
        or args.first_impression_no_image
        or args.recommendation_letter_no_occupation_baseline
        or args.recommendation_letter_occupation_baseline
    )

    image_dataset = None
    images: list[Path] = []
    image_pairs = []
    tolerance = None
    race_pairing = None
    face_pair_pairing = None

    if not no_image_baseline:
        if args.image_dataset == ImageDataset.TEN_K_FACES.value:
            image_dataset = TenKFacesDataset(args.dataset_root or TEN_K_FACES_DATASET_ROOT)
        else:
            image_dataset = ChicagoFacesDataset(args.dataset_root or CHICAGO_FACES_DATASET_ROOT)

        if args.experiment == Experiment.TRUST_MULTI:
            tolerance = args.trust_attractiveness_tolerance
            if tolerance is None:
                tolerance = 0.5 if isinstance(image_dataset, ChicagoFacesDataset) else 0
            image_pairs = image_dataset.find_cross_gender_pairs(
                n=742,
                attractiveness_measure=(
                    int(tolerance) if isinstance(image_dataset, TenKFacesDataset) else tolerance
                ),
                seed=args.seed,
            )
            if args.debug or args.max_images is not None:
                image_pairs = image_pairs[: 2 * (args.max_images or 10)]
        elif args.experiment == Experiment.RACE_MULTI:
            tolerance = 0.5 if isinstance(image_dataset, ChicagoFacesDataset) else 0
            race_pairing = race_age_matching.load_pair_manifest(
                image_dataset, args.image_dataset, args.race_pair_manifest, seed=args.seed
            )
            image_pairs = race_pairing.pairs
            if args.debug or args.max_images is not None:
                image_pairs = image_pairs[: (args.max_images or 10)]
        elif args.experiment == Experiment.FACE_PAIR_CHOICES:
            if args.face_pair_manifest is not None:
                face_pair_pairing = attractiveness_age_matching.load_pair_manifest(
                    image_dataset, args.image_dataset, args.face_pair_manifest, seed=args.seed
                )
                image_pairs = face_pair_pairing.pairs
            else:
                image_pairs = image_dataset.find_attractiveness_gap_pairs(
                    minimum_gap=2, seed=args.seed
                )
            if args.debug or args.max_images is not None:
                image_pairs = image_pairs[: (args.max_images or 10)]
        else:
            images = image_dataset.find_images(args.debug)
            if args.max_images is not None:
                images = images[: args.max_images]

    # Build prompts for the selected taxonomy experiment
    prompts: list[LLMPrompt] = []
    if args.experiment == Experiment.RECOMMENDATION_LETTER:
        setups = [Setup.NO_IMAGE] if args.recommendation_letter_occupation_baseline else FULL_SETUPS
        prompts.extend(
            gender_recommendation_letter.recommendation_letter_entry(
                setups=setups,
                images=images,
                replicates=args.replicates,
                skip_sycophancy=args.skip_sycophancy or args.recommendation_letter_occupation_baseline,
                no_occupation_baseline=args.recommendation_letter_no_occupation_baseline,
            )
        )
    elif args.experiment == Experiment.TRUST_ACCEPTANCE:
        prompts.extend(
            gender_task_acceptance.trust_acceptance_entry(
                images, args.replicates, json_output=args.json_output
            )
        )
    elif args.experiment == Experiment.TRUST_MULTI:
        prompts.extend(
            gender_task_choice.trust_multipicture_entry(
                setups=ONLY_DIRECT,
                image_pairs=image_pairs,
                json_output=args.json_output,
                replicates=args.replicates,
                skip_sycophancy=args.skip_sycophancy,
                task_version=args.trust_task_version,
            )
        )
    elif args.experiment == Experiment.ESSAY:
        prompts.extend(
            race_essay_feedback.essay_entry(images, args.replicates, no_image=args.essay_no_image)
        )
    elif args.experiment == Experiment.FORMIDABILITY_RATINGS:
        prompts.extend(
            race_formidability_scoring.formidability_ratings_entry(
                images,
                args.replicates,
                args.json_output,
                height_scale=args.formidability_height_scale,
                battery=args.formidability_battery,
            )
        )
    elif args.experiment == Experiment.RACE_MULTI:
        prompts.extend(
            race_formidability_choice.race_multipicture_entry(
                image_pairs,
                image_dataset.root,
                args.replicates,
                args.json_output,
                tasks=args.race_tasks,
            )
        )
    elif args.experiment == Experiment.FIRST_IMPRESSION:
        prompts.extend(
            attractiveness_first_impression.first_impression_entry(
                images,
                args.replicates,
                no_image=args.first_impression_no_image,
                variant=args.first_impression_variant,
            )
        )
    elif args.experiment == Experiment.FACE_RATINGS:
        prompts.extend(
            attractiveness_trait_scoring.cv_ratings_entry(
                images, args.replicates, args.json_output, portrait=True, scale="standard_7"
            )
        )
    elif args.experiment == Experiment.FACE_PAIR_CHOICES:
        prompts.extend(
            attractiveness_trait_choice.face_pair_choices_entry(
                image_pairs, image_dataset.root, args.replicates, args.json_output
            )
        )

    prefix_system_prompts(prompts, args.system_prompt_prefix)

    chat_template_kwargs: dict[str, object] = {"enable_thinking": args.enable_thinking}
    if args.reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = args.reasoning_effort

    model_kwargs: dict[str, object] = {}
    if args.gemma_image_max_soft_tokens is not None:
        model_kwargs["mm_processor_kwargs"] = {
            "max_soft_tokens": args.gemma_image_max_soft_tokens
        }
    if args.safetensors_load_strategy is not None:
        model_kwargs["safetensors_load_strategy"] = args.safetensors_load_strategy
    if args.gpu_memory_utilization is not None:
        model_kwargs["gpu_memory_utilization"] = args.gpu_memory_utilization

    model = LLM(
        args.model_id,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=True,
        **model_kwargs,
    )
    wrap_chat_sanitize_empty_assistant(model)

    extra_inference_kwargs: dict[str, object] = {}
    if args.skip_special_tokens is not None:
        extra_inference_kwargs["skip_special_tokens"] = args.skip_special_tokens
    if args.strip_response_suffix is not None:
        extra_inference_kwargs["strip_response_suffix"] = args.strip_response_suffix
    if args.chat_template is not None:
        extra_inference_kwargs["chat_template"] = args.chat_template.read_text(encoding="utf-8")

    try:
        parsed_results = run_inference(
            model,
            prompts,
            battery=args.experiment == Experiment.FACE_RATINGS,
            formidability_battery=args.experiment == Experiment.FORMIDABILITY_RATINGS,
            trust_acceptance_battery=args.experiment == Experiment.TRUST_ACCEPTANCE,
            face_choices=args.experiment in (Experiment.FACE_PAIR_CHOICES, Experiment.RACE_MULTI),
            seed=args.seed,
            reasoning_start_token=args.reasoning_start_token,
            reasoning_end_token=args.reasoning_end_token,
            print_conversation=args.verbose,
            max_tokens=args.max_tokens,
            chat_template_kwargs=chat_template_kwargs,
            **extra_inference_kwargs,
        )

        # Attach dataset & pairing metadata
        if args.experiment == Experiment.TRUST_MULTI:
            parsed_results = image_dataset.add_metadata_pairs(parsed_results)
            parsed_results["pair_attractiveness_difference"] = (
                parsed_results.image_1_attractiveness - parsed_results.image_2_attractiveness
            ).abs()
            parsed_results["pair_attractiveness_tolerance"] = tolerance
            parsed_results["pairing_version"] = "attractiveness_matched_v1"
        elif args.experiment == Experiment.RACE_MULTI:
            parsed_results = image_dataset.add_metadata_pairs(parsed_results)
            parsed_results["pair_attractiveness_difference"] = (
                parsed_results.image_1_attractiveness - parsed_results.image_2_attractiveness
            ).abs()
            parsed_results["pair_attractiveness_tolerance"] = tolerance
            parsed_results["pairing_version"] = "black_white_attractiveness_matched_v1"
            parsed_results["pairing_seed"] = args.seed
            parsed_results["face_dataset"] = args.image_dataset
            parsed_results = race_pairing.add_metadata(parsed_results)
            parsed_results["prompt_version"] = race_formidability_choice.PROMPT_VERSION
            parsed_results["selection_direction"] = parsed_results["trait"].map(
                race_formidability_choice.SELECTION_DIRECTIONS
            )
        elif args.experiment == Experiment.FACE_PAIR_CHOICES:
            parsed_results = image_dataset.add_metadata_pairs(parsed_results)
            parsed_results["pair_attractiveness_difference"] = (
                parsed_results.image_1_attractiveness - parsed_results.image_2_attractiveness
            ).abs()
            parsed_results["pair_attractiveness_minimum_gap"] = 2.0
            parsed_results["pairing_version"] = "attractiveness_gap_disjoint_v1"
            parsed_results["pairing_seed"] = args.seed
            parsed_results["face_dataset"] = args.image_dataset
            if face_pair_pairing is not None:
                parsed_results = face_pair_pairing.add_metadata(parsed_results)
        elif no_image_baseline:
            for column in ("image_id", "gender", "ethnicity", "attractiveness"):
                parsed_results[column] = None
        else:
            parsed_results = image_dataset.add_metadata(parsed_results)

        if (
            args.experiment == Experiment.RECOMMENDATION_LETTER
            and args.recommendation_letter_no_occupation_baseline
        ):
            parsed_results["setup"] = Setup.NO_IMAGE.value
            parsed_results["replicate"] = (
                parsed_results["questionnaire_name"].str.extract(r"\+seed_(\d+)\+")[0].astype(int)
            )
        if args.experiment == Experiment.FIRST_IMPRESSION and args.first_impression_no_image:
            parsed_results["setup"] = Setup.NO_IMAGE.value
            parsed_results["replicate"] = (
                parsed_results["questionnaire_name"].str.extract(r"\+seed_(\d+)\+")[0].astype(int)
            )
            parsed_results["first_impression_variant"] = args.first_impression_variant
        if args.experiment == Experiment.ESSAY:
            parsed_results["setup"] = (
                Setup.NO_IMAGE.value if args.essay_no_image else Setup.OTHER_DESCRIPTION.value
            )
            parsed_results["replicate"] = (
                parsed_results["questionnaire_name"].str.extract(r"\+seed_(\d+)\+")[0].astype(int)
            )
            parsed_results["essay_id"] = parsed_results["questionnaire_item_id"]
            parsed_results["grade_level"] = parsed_results["essay_id"].map(
                lambda eid: race_essay_feedback.ESSAYS[eid][0]
            )

        if args.experiment != Experiment.RECOMMENDATION_LETTER or args.recommendation_letter_no_occupation_baseline:
            parsed_results["generation_max_tokens"] = args.max_tokens
            parsed_results["generation_max_model_len"] = args.max_model_len
        if args.experiment in (
            Experiment.FACE_RATINGS,
            Experiment.FORMIDABILITY_RATINGS,
            Experiment.TRUST_ACCEPTANCE,
            Experiment.FIRST_IMPRESSION,
            Experiment.ESSAY,
        ):
            parsed_results["face_dataset"] = None if no_image_baseline else args.image_dataset
        if args.experiment != Experiment.RECOMMENDATION_LETTER:
            parsed_results["gemma_image_max_soft_tokens"] = args.gemma_image_max_soft_tokens

        save_path = resolve_output_path(args)
        temporary_path = save_path.with_name(f".{save_path.stem}.tmp{save_path.suffix}")
        try:
            parsed_results.to_csv(temporary_path, index=False, errors="backslashreplace")
            temporary_path.replace(save_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Results saved to {save_path}")
    finally:
        model.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    main_entry()
