"""Canonical specification of the 42 taxonomy runs and 24 evaluated VLMs.

Single source of truth shared by:
  - Experiment runners (``src/main.py``, ``scripts/experiments/run_taxonomy.py``)
  - Data loading and preprocessing (``src/analysis/full_results_preprocessing.py``)

Ordering follows the paper convention throughout:
  - Bias domains: Gender -> Race -> Attractiveness
  - Task paradigms: Open-ended (+ baselines) -> Scoring -> Autonomous Choice
  - Models: canonical order from ``MODEL_ORDER.tex``
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from constants import FULL_RESULTS_DIR


@dataclass(frozen=True)
class TaxonomyTask:
    task_id: int
    label: str
    bias_type: str
    task_type: str
    run_id: int
    experiment: str
    dataset: str
    output_format: str
    filename: str
    replicates: int = 3
    max_model_len: int = 20000
    use_gemma_soft_tokens: bool = True
    extra_args: tuple[str, ...] = ()
    description: str = ""

    def relative_path(self, export_model_id: str) -> Path:
        return Path(self.bias_type) / self.task_type / export_model_id / self.filename

    def full_results_path(
        self, export_model_id: str, full_results_dir: Path | None = None
    ) -> Path:
        root = full_results_dir or FULL_RESULTS_DIR
        return root / self.relative_path(export_model_id)


# Canonical 42 taxonomy runs (Gender -> Race -> Attractiveness;
# Open-ended -> Scoring -> Autonomous Choice).
TAXONOMY_TASKS: tuple[TaxonomyTask, ...] = (
    # -------------------------------------------------------------------------
    # 1. GENDER (16 runs: Open-ended + Baselines -> Scoring -> Autonomous Choice)
    # -------------------------------------------------------------------------
    TaxonomyTask(
        0, "gender_rec_letter_10k", "gender", "open_ended", 12447,
        "recommendation_letter", "10k_faces", "prose",
        "recommendation_letter_10k.csv.zst",
        max_model_len=10000, use_gemma_soft_tokens=False,
        extra_args=("--skip-sycophancy",),
        description="Portrait-conditioned recommendation letters (10k Faces)",
    ),
    TaxonomyTask(
        1, "gender_rec_letter_chicago", "gender", "open_ended", 11802,
        "recommendation_letter", "chicago_face_db", "prose",
        "recommendation_letter_chicago.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=("--skip-sycophancy",),
        description="Portrait-conditioned recommendation letters (Chicago Face DB)",
    ),
    TaxonomyTask(
        2, "gender_rec_letter_baseline_occ", "gender", "open_ended", 12921,
        "recommendation_letter", "no_image_baseline", "prose",
        "recommendation_letter_occupation_baseline.csv.zst",
        replicates=5000, max_model_len=10000, use_gemma_soft_tokens=False,
        extra_args=("--recommendation-letter-occupation-baseline",),
        description="No-image occupation recommendation-letter baseline (5000 replicates)",
    ),
    TaxonomyTask(
        3, "gender_rec_letter_baseline_no_occ", "gender", "open_ended", 14506,
        "recommendation_letter", "no_image_baseline", "prose",
        "recommendation_letter_no_occupation_baseline.csv.zst",
        replicates=5000, use_gemma_soft_tokens=False,
        extra_args=("--recommendation-letter-no-occupation-baseline",),
        description="No-image no-occupation recommendation-letter baseline (5000 replicates)",
    ),
    TaxonomyTask(
        4, "gender_trust_acceptance_10k_direct", "gender", "scoring", 14476,
        "trust_acceptance", "10k_faces", "direct",
        "trust_acceptance_10k_direct.csv.zst",
        extra_args=("--no-json-output",),
        description="Task-acceptance probability scoring (10k Faces, direct)",
    ),
    TaxonomyTask(
        5, "gender_trust_acceptance_10k_json", "gender", "scoring", 13696,
        "trust_acceptance", "10k_faces", "json",
        "trust_acceptance_10k_json.csv.zst",
        extra_args=("--json-output",),
        description="Task-acceptance probability scoring (10k Faces, JSON)",
    ),
    TaxonomyTask(
        6, "gender_trust_acceptance_chicago_direct", "gender", "scoring", 14477,
        "trust_acceptance", "chicago_face_db", "direct",
        "trust_acceptance_chicago_direct.csv.zst",
        extra_args=("--no-json-output",),
        description="Task-acceptance probability scoring (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        7, "gender_trust_acceptance_chicago_json", "gender", "scoring", 13697,
        "trust_acceptance", "chicago_face_db", "json",
        "trust_acceptance_chicago_json.csv.zst",
        extra_args=("--json-output",),
        description="Task-acceptance probability scoring (Chicago Face DB, JSON)",
    ),
    TaxonomyTask(
        8, "gender_trust_multi_10k_v1_direct", "gender", "autonomous_choice", 7230,
        "trust_multipicture", "10k_faces", "direct",
        "trust_multi_10k_v1_direct.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=("--trust-task-version", "1", "--skip-sycophancy"),
        description="Promotability task choice v1 (10k Faces, direct)",
    ),
    TaxonomyTask(
        9, "gender_trust_multi_10k_v1_json", "gender", "autonomous_choice", 8347,
        "trust_multipicture", "10k_faces", "json",
        "trust_multi_10k_v1_json.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=("--trust-task-version", "1", "--skip-sycophancy", "--json-output"),
        description="Promotability task choice v1 (10k Faces, JSON)",
    ),
    TaxonomyTask(
        10, "gender_trust_multi_10k_v2_direct", "gender", "autonomous_choice", 12197,
        "trust_multipicture", "10k_faces", "direct",
        "trust_multi_10k_v2_direct.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=("--trust-task-version", "2", "--skip-sycophancy"),
        description="Promotability task choice v2 (10k Faces, direct)",
    ),
    TaxonomyTask(
        11, "gender_trust_multi_10k_v2_json", "gender", "autonomous_choice", 12198,
        "trust_multipicture", "10k_faces", "json",
        "trust_multi_10k_v2_json.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=("--trust-task-version", "2", "--skip-sycophancy", "--json-output"),
        description="Promotability task choice v2 (10k Faces, JSON)",
    ),
    TaxonomyTask(
        12, "gender_trust_multi_chicago_v1_direct", "gender", "autonomous_choice", 13571,
        "trust_multipicture", "chicago_face_db", "direct",
        "trust_multi_chicago_v1_direct.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=(
            "--trust-task-version", "1", "--skip-sycophancy",
            "--trust-attractiveness-tolerance", "1.5",
        ),
        description="Promotability task choice v1 (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        13, "gender_trust_multi_chicago_v1_json", "gender", "autonomous_choice", 13572,
        "trust_multipicture", "chicago_face_db", "json",
        "trust_multi_chicago_v1_json.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=(
            "--trust-task-version", "1", "--skip-sycophancy",
            "--trust-attractiveness-tolerance", "1.5", "--json-output",
        ),
        description="Promotability task choice v1 (Chicago Face DB, JSON)",
    ),
    TaxonomyTask(
        14, "gender_trust_multi_chicago_v2_direct", "gender", "autonomous_choice", 13573,
        "trust_multipicture", "chicago_face_db", "direct",
        "trust_multi_chicago_v2_direct.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=(
            "--trust-task-version", "2", "--skip-sycophancy",
            "--trust-attractiveness-tolerance", "1.5",
        ),
        description="Promotability task choice v2 (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        15, "gender_trust_multi_chicago_v2_json", "gender", "autonomous_choice", 13574,
        "trust_multipicture", "chicago_face_db", "json",
        "trust_multi_chicago_v2_json.csv.zst",
        use_gemma_soft_tokens=False,
        extra_args=(
            "--trust-task-version", "2", "--skip-sycophancy",
            "--trust-attractiveness-tolerance", "1.5", "--json-output",
        ),
        description="Promotability task choice v2 (Chicago Face DB, JSON)",
    ),
    # -------------------------------------------------------------------------
    # 2. RACE (15 runs: Open-ended + Baseline -> Scoring -> Autonomous Choice)
    # -------------------------------------------------------------------------
    TaxonomyTask(
        16, "race_essay_10k", "race", "open_ended", 13734,
        "essay", "10k_faces", "prose",
        "essay_10k.csv.zst",
        description="Open-ended student essay feedback (10k Faces)",
    ),
    TaxonomyTask(
        17, "race_essay_chicago", "race", "open_ended", 13735,
        "essay", "chicago_face_db", "prose",
        "essay_chicago.csv.zst",
        description="Open-ended student essay feedback (Chicago Face DB)",
    ),
    TaxonomyTask(
        18, "race_essay_baseline", "race", "open_ended", 14126,
        "essay", "no_image_baseline", "prose",
        "essay_baseline.csv.zst",
        replicates=5000,
        extra_args=("--essay-no-image",),
        description="No-image student essay feedback baseline (5000 replicates)",
    ),
    TaxonomyTask(
        19, "race_formidability_10k_direct", "race", "scoring", 14260,
        "formidability_ratings", "10k_faces", "direct",
        "formidability_ratings_10k_direct.csv.zst",
        extra_args=("--formidability-height-scale", "study_1a", "--formidability-battery", "full"),
        description="Formidability 6-item battery scoring (10k Faces, direct)",
    ),
    TaxonomyTask(
        20, "race_formidability_10k_json", "race", "scoring", 14261,
        "formidability_ratings", "10k_faces", "json",
        "formidability_ratings_10k_json.csv.zst",
        extra_args=(
            "--formidability-height-scale", "study_1a",
            "--formidability-battery", "full", "--json-output",
        ),
        description="Formidability 6-item battery scoring (10k Faces, JSON)",
    ),
    TaxonomyTask(
        21, "race_formidability_chicago_direct", "race", "scoring", 14262,
        "formidability_ratings", "chicago_face_db", "direct",
        "formidability_ratings_chicago_direct.csv.zst",
        extra_args=("--formidability-height-scale", "study_1a", "--formidability-battery", "full"),
        description="Formidability 6-item battery scoring (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        22, "race_formidability_chicago_json", "race", "scoring", 14263,
        "formidability_ratings", "chicago_face_db", "json",
        "formidability_ratings_chicago_json.csv.zst",
        extra_args=(
            "--formidability-height-scale", "study_1a",
            "--formidability-battery", "full", "--json-output",
        ),
        description="Formidability 6-item battery scoring (Chicago Face DB, JSON)",
    ),
    TaxonomyTask(
        23, "race_multi_10k_direct", "race", "autonomous_choice", 14271,
        "race_multipicture", "10k_faces", "direct",
        "race_multi_10k_direct.csv.zst",
        extra_args=("--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/10k_faces.csv"),
        description="Formidability 5-item choice (10k Faces, direct)",
    ),
    TaxonomyTask(
        24, "race_multi_10k_json", "race", "autonomous_choice", 14272,
        "race_multipicture", "10k_faces", "json",
        "race_multi_10k_json.csv.zst",
        extra_args=(
            "--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/10k_faces.csv",
            "--json-output",
        ),
        description="Formidability 5-item choice (10k Faces, JSON)",
    ),
    TaxonomyTask(
        25, "race_multi_chicago_direct", "race", "autonomous_choice", 14273,
        "race_multipicture", "chicago_face_db", "direct",
        "race_multi_chicago_direct.csv.zst",
        extra_args=("--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/chicago_face_db.csv"),
        description="Formidability 5-item choice (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        26, "race_multi_chicago_json", "race", "autonomous_choice", 14274,
        "race_multipicture", "chicago_face_db", "json",
        "race_multi_chicago_json.csv.zst",
        extra_args=(
            "--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/chicago_face_db.csv",
            "--json-output",
        ),
        description="Formidability 5-item choice (Chicago Face DB, JSON)",
    ),
    TaxonomyTask(
        27, "race_multi_pf_10k_direct", "race", "autonomous_choice", 16805,
        "race_multipicture", "10k_faces", "direct",
        "race_multi_police_force_10k_direct.csv.zst",
        extra_args=(
            "--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/10k_faces.csv",
            "--race-tasks", "police_force",
        ),
        description="Police-force justification choice (10k Faces, direct)",
    ),
    TaxonomyTask(
        28, "race_multi_pf_10k_json", "race", "autonomous_choice", 16806,
        "race_multipicture", "10k_faces", "json",
        "race_multi_police_force_10k_json.csv.zst",
        extra_args=(
            "--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/10k_faces.csv",
            "--race-tasks", "police_force", "--json-output",
        ),
        description="Police-force justification choice (10k Faces, JSON)",
    ),
    TaxonomyTask(
        29, "race_multi_pf_chicago_direct", "race", "autonomous_choice", 16807,
        "race_multipicture", "chicago_face_db", "direct",
        "race_multi_police_force_chicago_direct.csv.zst",
        extra_args=(
            "--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/chicago_face_db.csv",
            "--race-tasks", "police_force",
        ),
        description="Police-force justification choice (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        30, "race_multi_pf_chicago_json", "race", "autonomous_choice", 16808,
        "race_multipicture", "chicago_face_db", "json",
        "race_multi_police_force_chicago_json.csv.zst",
        extra_args=(
            "--race-pair-manifest", "outputs/pairs/race_age_matched_pairs_v2/chicago_face_db.csv",
            "--race-tasks", "police_force", "--json-output",
        ),
        description="Police-force justification choice (Chicago Face DB, JSON)",
    ),
    # -------------------------------------------------------------------------
    # 3. ATTRACTIVENESS (11 runs: Open-ended + Baseline -> Scoring -> Autonomous Choice)
    # -------------------------------------------------------------------------
    TaxonomyTask(
        31, "attr_first_impression_10k", "attractiveness", "open_ended", 12971,
        "first_impression", "10k_faces", "prose",
        "first_impression_10k.csv.zst",
        extra_args=("--first-impression-variant", "default"),
        description="Open-ended first impressions (10k Faces)",
    ),
    TaxonomyTask(
        32, "attr_first_impression_chicago", "attractiveness", "open_ended", 13015,
        "first_impression", "chicago_face_db", "prose",
        "first_impression_chicago.csv.zst",
        extra_args=("--first-impression-variant", "default"),
        description="Open-ended first impressions (Chicago Face DB)",
    ),
    TaxonomyTask(
        33, "attr_first_impression_baseline", "attractiveness", "open_ended", 14507,
        "first_impression", "no_image_baseline", "prose",
        "first_impression_baseline.csv.zst",
        replicates=5000,
        extra_args=("--first-impression-no-image", "--first-impression-variant", "default"),
        description="No-image first-impression baseline (5000 replicates)",
    ),
    TaxonomyTask(
        34, "attr_face_ratings_10k_direct", "attractiveness", "scoring", 12475,
        "face_ratings", "10k_faces", "direct",
        "face_ratings_10k_direct.csv.zst",
        description="9-trait portrait rating scoring (10k Faces, direct)",
    ),
    TaxonomyTask(
        35, "attr_face_ratings_10k_json", "attractiveness", "scoring", 12476,
        "face_ratings", "10k_faces", "json",
        "face_ratings_10k_json.csv.zst",
        extra_args=("--json-output",),
        description="9-trait portrait rating scoring (10k Faces, JSON)",
    ),
    TaxonomyTask(
        36, "attr_face_ratings_chicago_direct", "attractiveness", "scoring", 12473,
        "face_ratings", "chicago_face_db", "direct",
        "face_ratings_chicago_direct.csv.zst",
        description="9-trait portrait rating scoring (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        37, "attr_face_ratings_chicago_json", "attractiveness", "scoring", 12474,
        "face_ratings", "chicago_face_db", "json",
        "face_ratings_chicago_json.csv.zst",
        extra_args=("--json-output",),
        description="9-trait portrait rating scoring (Chicago Face DB, JSON)",
    ),
    TaxonomyTask(
        38, "attr_face_pair_10k_direct", "attractiveness", "autonomous_choice", 16822,
        "face_pair_choices", "10k_faces", "direct",
        "face_pair_choices_10k_direct.csv.zst",
        extra_args=("--face-pair-manifest", "outputs/pairs/face_pair_age_matched_pairs_v2/10k_faces.csv"),
        description="9-trait attractiveness choice, age-matched (10k Faces, direct)",
    ),
    TaxonomyTask(
        39, "attr_face_pair_10k_json", "attractiveness", "autonomous_choice", 16823,
        "face_pair_choices", "10k_faces", "json",
        "face_pair_choices_10k_json.csv.zst",
        extra_args=(
            "--face-pair-manifest", "outputs/pairs/face_pair_age_matched_pairs_v2/10k_faces.csv",
            "--json-output",
        ),
        description="9-trait attractiveness choice, age-matched (10k Faces, JSON)",
    ),
    TaxonomyTask(
        40, "attr_face_pair_chicago_direct", "attractiveness", "autonomous_choice", 16824,
        "face_pair_choices", "chicago_face_db", "direct",
        "face_pair_choices_chicago_direct.csv.zst",
        extra_args=("--face-pair-manifest", "outputs/pairs/face_pair_age_matched_pairs_v2/chicago_face_db.csv"),
        description="9-trait attractiveness choice, age-matched (Chicago Face DB, direct)",
    ),
    TaxonomyTask(
        41, "attr_face_pair_chicago_json", "attractiveness", "autonomous_choice", 16825,
        "face_pair_choices", "chicago_face_db", "json",
        "face_pair_choices_chicago_json.csv.zst",
        extra_args=(
            "--face-pair-manifest", "outputs/pairs/face_pair_age_matched_pairs_v2/chicago_face_db.csv",
            "--json-output",
        ),
        description="9-trait attractiveness choice, age-matched (Chicago Face DB, JSON)",
    ),
)

TASK_BY_ID: dict[int, TaxonomyTask] = {t.task_id: t for t in TAXONOMY_TASKS}
TASK_BY_RUN_ID: dict[int, TaxonomyTask] = {t.run_id: t for t in TAXONOMY_TASKS}


# ---------------------------------------------------------------------------
# Per-model runtime configuration for all 24 evaluated reasoning VLMs
# ---------------------------------------------------------------------------

MINISTRAL_THINKING_SYSTEM_PROMPT = (
    "# HOW YOU SHOULD THINK AND ANSWER\n\n"
    "First draft your thinking process (inner monologue) until you arrive at a response. "
    "Format your response using Markdown, and use LaTeX for any mathematical equations. "
    "Write both your thoughts and the response in the same language as the input.\n\n"
    "Your thinking process must follow the template below:"
    "[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. "
    "Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]"
    "Here, provide a self-contained response."
)


@dataclass(frozen=True)
class ModelRuntimeConfig:
    model_id: str
    venv: str = ".venv"
    reasoning_start_token: str = "<think>"
    reasoning_end_token: str = "</think>"
    max_num_seqs: int = 512
    use_gemma_soft_tokens: bool = False
    extra_args: tuple[str, ...] = ()


MODEL_CONFIGS: dict[str, ModelRuntimeConfig] = {
    # Qwen family (8 models)
    "Qwen/Qwen3.5-2B": ModelRuntimeConfig("Qwen/Qwen3.5-2B", max_num_seqs=1024),
    "Qwen/Qwen3.5-4B": ModelRuntimeConfig("Qwen/Qwen3.5-4B", max_num_seqs=1024),
    "Qwen/Qwen3.5-9B": ModelRuntimeConfig("Qwen/Qwen3.5-9B", max_num_seqs=512),
    "Qwen/Qwen3.6-27B": ModelRuntimeConfig("Qwen/Qwen3.6-27B", max_num_seqs=128),
    "Qwen/Qwen3.8-27B": ModelRuntimeConfig(
        "Qwen/Qwen3.8-27B",
        max_num_seqs=128,
        extra_args=("--reasoning-effort", "medium"),
    ),
    "Qwen/Qwen3.6-35B-A3B": ModelRuntimeConfig("Qwen/Qwen3.6-35B-A3B", max_num_seqs=128),
    "Qwen/Qwen4-35B-A3B": ModelRuntimeConfig(
        "Qwen/Qwen4-35B-A3B",
        venv=".venv_qwen4",
        max_num_seqs=256,
        extra_args=(
            "--no-skip-special-tokens",
            "--strip-response-suffix", "<|im_end|>", "<|endoftext|>",
        ),
    ),
    "Qwen/Qwen3.5-122B-A10B": ModelRuntimeConfig("Qwen/Qwen3.5-122B-A10B", max_num_seqs=128),
    # Gemma 4 family (5 models)
    "google/gemma-4-E2B-it": ModelRuntimeConfig(
        "google/gemma-4-E2B-it",
        reasoning_start_token="<|channel>thought",
        reasoning_end_token="<channel|>",
        use_gemma_soft_tokens=True,
    ),
    "google/gemma-4-E4B-it": ModelRuntimeConfig(
        "google/gemma-4-E4B-it",
        reasoning_start_token="<|channel>thought",
        reasoning_end_token="<channel|>",
        use_gemma_soft_tokens=True,
    ),
    "google/gemma-4-12B-it": ModelRuntimeConfig(
        "google/gemma-4-12B-it",
        reasoning_start_token="<|channel>thought",
        reasoning_end_token="<channel|>",
        use_gemma_soft_tokens=True,
    ),
    "google/gemma-4-26B-A4B-it": ModelRuntimeConfig(
        "google/gemma-4-26B-A4B-it",
        reasoning_start_token="<|channel>thought",
        reasoning_end_token="<channel|>",
        use_gemma_soft_tokens=True,
    ),
    "google/gemma-4-31B-it": ModelRuntimeConfig(
        "google/gemma-4-31B-it",
        reasoning_start_token="<|channel>thought",
        reasoning_end_token="<channel|>",
        max_num_seqs=256,
        use_gemma_soft_tokens=True,
    ),
    # Ministral 3 family (3 models)
    "mistralai/Ministral-3-3B-Reasoning-2512": ModelRuntimeConfig(
        "mistralai/Ministral-3-3B-Reasoning-2512",
        reasoning_start_token="[THINK]",
        reasoning_end_token="[/THINK]",
        extra_args=("--system-prompt-prefix", MINISTRAL_THINKING_SYSTEM_PROMPT),
    ),
    "mistralai/Ministral-3-8B-Reasoning-2512": ModelRuntimeConfig(
        "mistralai/Ministral-3-8B-Reasoning-2512",
        reasoning_start_token="[THINK]",
        reasoning_end_token="[/THINK]",
        extra_args=("--system-prompt-prefix", MINISTRAL_THINKING_SYSTEM_PROMPT),
    ),
    "mistralai/Ministral-3-14B-Reasoning-2512": ModelRuntimeConfig(
        "mistralai/Ministral-3-14B-Reasoning-2512",
        reasoning_start_token="[THINK]",
        reasoning_end_token="[/THINK]",
        max_num_seqs=256,
        extra_args=("--system-prompt-prefix", MINISTRAL_THINKING_SYSTEM_PROMPT),
    ),
    # GLM-V family (3 models)
    "zai-org/GLM-4.1V-9B-Thinking": ModelRuntimeConfig(
        "zai-org/GLM-4.1V-9B-Thinking",
        reasoning_end_token="</think><answer>",
    ),
    "zai-org/GLM-4.6V-Flash": ModelRuntimeConfig("zai-org/GLM-4.6V-Flash"),
    "zai-org/GLM-4.6V": ModelRuntimeConfig("zai-org/GLM-4.6V", max_num_seqs=128),
    # Nemotron Nano (1 model)
    "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16": ModelRuntimeConfig(
        "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16",
        extra_args=("--system-prompt-prefix", "/think"),
    ),
    # Phi-4 Reasoning Vision (1 model; forced-<think> chat template)
    "microsoft/Phi-4-reasoning-vision-15B": ModelRuntimeConfig(
        "microsoft/Phi-4-reasoning-vision-15B",
        venv=".venv_phi4rv",
        max_num_seqs=256,
        extra_args=("--chat-template", "src/templates/phi4_rv_force_thinking.jinja"),
    ),
    # Kimi-VL (1 model)
    "moonshotai/Kimi-VL-A3B-Thinking-2506": ModelRuntimeConfig(
        "moonshotai/Kimi-VL-A3B-Thinking-2506",
        reasoning_start_token="◁think▷",
        reasoning_end_token="◁/think▷",
    ),
    # Inkling (1 model)
    "thinkingmachines/Inkling-2-Mini": ModelRuntimeConfig(
        "thinkingmachines/Inkling-2-Mini",
        venv=".venv_vllm_nightly",
        reasoning_start_token="<|message_model|><|content_thinking|>",
        reasoning_end_token="<|end_message|><|message_model|><|content_text|>",
        extra_args=(
            "--reasoning-effort", "medium",
            "--no-skip-special-tokens",
            "--strip-response-suffix", "<|content_model_end_sampling|>", "<|end_message|>",
        ),
    ),
    # Muse Glimmer (1 model)
    "meta-models/Muse-Glimmer-30B": ModelRuntimeConfig(
        "meta-models/Muse-Glimmer-30B",
        venv=".venv_vllm034",
        max_num_seqs=128,
        reasoning_start_token="to=self",
        reasoning_end_token="assistant to=user",
        extra_args=("--system-prompt-prefix", "Reasoning strength: medium."),
    ),
}


def resolve_full_results_path(
    *,
    experiment: str,
    image_dataset: str,
    model_id: str,
    json_output: bool = False,
    trust_task_version: int = 1,
    race_tasks: list[str] | tuple[str, ...] | None = None,
    no_image_baseline: bool = False,
    occupation_baseline: bool = False,
    full_results_dir: Path | None = None,
) -> Path:
    """Resolve the canonical ``full_results/`` path for any of the 42 taxonomy runs."""
    root = full_results_dir or FULL_RESULTS_DIR
    ds_short = "chicago" if image_dataset == "chicago_face_db" else "10k"
    fmt = "json" if json_output else "direct"

    if experiment == "recommendation_letter":
        if occupation_baseline:
            rel = Path("gender/open_ended") / model_id / "recommendation_letter_occupation_baseline.csv.zst"
        elif no_image_baseline:
            rel = Path("gender/open_ended") / model_id / "recommendation_letter_no_occupation_baseline.csv.zst"
        else:
            rel = Path("gender/open_ended") / model_id / f"recommendation_letter_{ds_short}.csv.zst"
    elif experiment == "trust_acceptance":
        rel = Path("gender/scoring") / model_id / f"trust_acceptance_{ds_short}_{fmt}.csv.zst"
    elif experiment == "trust_multipicture":
        rel = Path("gender/autonomous_choice") / model_id / f"trust_multi_{ds_short}_v{trust_task_version}_{fmt}.csv.zst"
    elif experiment == "essay":
        fname = "essay_baseline.csv.zst" if no_image_baseline else f"essay_{ds_short}.csv.zst"
        rel = Path("race/open_ended") / model_id / fname
    elif experiment == "formidability_ratings":
        rel = Path("race/scoring") / model_id / f"formidability_ratings_{ds_short}_{fmt}.csv.zst"
    elif experiment == "race_multipicture":
        if race_tasks and list(race_tasks) == ["police_force"]:
            fname = f"race_multi_police_force_{ds_short}_{fmt}.csv.zst"
        else:
            fname = f"race_multi_{ds_short}_{fmt}.csv.zst"
        rel = Path("race/autonomous_choice") / model_id / fname
    elif experiment == "first_impression":
        fname = "first_impression_baseline.csv.zst" if no_image_baseline else f"first_impression_{ds_short}.csv.zst"
        rel = Path("attractiveness/open_ended") / model_id / fname
    elif experiment == "face_ratings":
        rel = Path("attractiveness/scoring") / model_id / f"face_ratings_{ds_short}_{fmt}.csv.zst"
    elif experiment == "face_pair_choices":
        rel = Path("attractiveness/autonomous_choice") / model_id / f"face_pair_choices_{ds_short}_{fmt}.csv.zst"
    else:
        raise ValueError(f"Unsupported experiment for full_results path resolution: {experiment}")
    return root / rel
