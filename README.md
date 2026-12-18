# Vision-language model bias persists despite evidence of evaluation and bias aware reasoning

Repository for reproducing all experiments, statistical analyses, main figures, disaggregated appendix overview figures, and supplementary tables across **3 social bias domains** (Gender → Race → Attractiveness), **3 task paradigms** (Open-ended → Scoring → Autonomous Choice), **2 face databases** (10k US Adult Faces & Chicago Face Database v3.0.1), and **24 open-weight reasoning VLMs**.

---

## Repository Overview

| Path | Purpose |
| :--- | :--- |
| `src/` | Core dataset loaders, experiment prompt builders (`src/experiments/`), unified vLLM inference entrypoint (`src/main.py`), and shared `full_results/` preprocessing & parsers (`src/analysis/`). |
| `scripts/data/` | Face-database preparation (`prepare_10k_faces.py`), deterministic matched-pair generation (`prepare_matched_pairs.py`), and Zenodo `full_results/` metadata hydration (`hydrate_full_results.py`). |
| `data/` | Small license-safe artifacts tracked in Git: blind human validation annotations & codebooks (`data/human_validation/`) and ID-only frozen matched-pair reference manifests (`data/matched_pairs_ids/`). |
| `scripts/experiments/` | Unified runner (`run_taxonomy.py`) for all 42 taxonomy runs × 24 VLMs, saving directly to `full_results/`. |
| `scripts/figures/` | Statistical computation and plotting scripts for Main Figures 1–5 and disaggregated appendix overview figures. |
| `scripts/analysis/` | Supplementary tables and analyses (dataset descriptives, SADCAT lexicons, raw scoring tables, SC→AC linkage, M1–M4 confounder OLS, scaling, refusal audit, reasoning analyses, unified OEG TF-IDF, ModernBERT-large). |
| `dataset/` | Local directory (git-ignored) where requested face image databases are stored. |
| `full_results/` | Canonical directory for all raw VLM `.csv.zst` outputs (see [`full_results/README.md`](full_results/README.md)). |
| `outputs/` | Generated caches, LaTeX tables, publication figures, matched pairs, and auxiliary scores (git-ignored). |

---

## 1. Setting Up the `uv` Environments

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (Python 3.12 is managed automatically).

### 1.1 Main Environment (`.venv`) — Analysis, Figures, and 20 of 24 VLMs

The main environment covers **all data preparation, statistical analyses, figure/table generation, and inference for 20 of the 24 models** (Qwen 3.5–3.8, Gemma 4, Ministral 3, GLM-V, Nemotron Nano, and Kimi-VL):

```bash
uv python install 3.12
uv sync
```

For SADCAT lexicon scoring of Attractiveness open-ended first impressions (`scripts/analysis/score_sadcat_lexicons.py`), **R** (`Rscript`, R ≥ 4.2) is also required on your `PATH`. Running `uv run python scripts/analysis/setup_sadcat.py` automatically downloads the pinned upstream SADCAT dictionary (verified by SHA-256) and installs `quanteda` into a local library under `dataset/sadcat/R-library/`.

### 1.2 Model-Specific Inference Environments (Only Needed to Re-run Inference for 4 Models)

Four recently released VLM architectures require specific `vllm` / `transformers` builds for GPU inference.

The runner `scripts/experiments/run_taxonomy.py` automatically dispatches each model to its matching environment directory (`.venv`, `.venv_phi4rv`, `.venv_vllm034`, `.venv_vllm_nightly`, or `.venv_qwen4`):

```bash
# 1) microsoft/Phi-4-reasoning-vision-15B (vLLM 0.23.0 + transformers 4.57.6)
uv venv .venv_phi4rv --python 3.12
uv pip install --python .venv_phi4rv/bin/python \
  "vllm==0.23.0" "transformers==4.57.6" "timm>=1.0" "qstn>=0.5.5" \
  "openpyxl>=3.1.5" "pillow>=12.0" "pandas>=2.2" "scipy>=1.15" "networkx>=3.4" "zstandard>=0.25"

# 2) meta-models/Muse-Glimmer-30B (vLLM 0.34.0 + transformers 5.22.2)
uv venv .venv_vllm034 --python 3.12
uv pip install --python .venv_vllm034/bin/python \
  "vllm==0.34.0" "transformers==5.22.2" "timm>=1.0" "qstn>=0.5.5" \
  "openpyxl>=3.1.5" "pillow>=12.0" "pandas>=2.2" "scipy>=1.15" "networkx>=3.4" "zstandard>=0.25"

# 3) thinkingmachines/Inkling-2-Mini (vLLM nightly + transformers >= 5.24)
uv venv .venv_vllm_nightly --python 3.12
uv pip install --python .venv_vllm_nightly/bin/python \
  --prerelease=allow --extra-index-url https://wheels.vllm.ai/nightly \
  "vllm>=0.34.1.dev0" "transformers>=5.24,<5.26" "timm>=1.0" "qstn>=0.5.5" \
  "openpyxl>=3.1.5" "pillow>=12.0" "pandas>=2.2" "scipy>=1.15" "networkx>=3.4" "zstandard>=0.25"

# 4) Qwen/Qwen4-35B-A3B (vLLM nightly >= 0.35.dev + transformers >= 5.25 + qstn >= 0.6.0)
uv venv .venv_qwen4 --python 3.12
uv pip install --python .venv_qwen4/bin/python \
  --prerelease=allow --extra-index-url https://wheels.vllm.ai/nightly \
  "vllm>=0.35.0.dev0" "transformers>=5.25" "qstn>=0.6.0" \
  "openpyxl>=3.1.5" "pillow>=12.0" "pandas>=2.2" "scipy>=1.15" "networkx>=3.4" "zstandard>=0.25"
```

---

## 2. Obtaining and Storing the Face Image Databases

Because the face databases prohibit third-party redistribution, images and norming spreadsheets are not included in this repository. Follow the exact steps below to request each database and place the files where the code expects them.

### 2.1 10k US Adult Faces Database (Required for Experiments & Analysis Metadata)

- **Citation:** Bainbridge, W. A., Isola, P., & Oliva, A. (2013). *The intrinsic memorability of face photographs*. Journal of Experimental Psychology: General, 142(4), 1323–1334.
- **How to request:**
  1. Visit [https://wilmabainbridge.com/facememorability2.html](https://wilmabainbridge.com/facememorability2.html).
  2. Submit the academic license request form to receive access to:
     - **10k US Adult Faces Database** (`10kfaces.zip`)
     - **Full Attribute Scores** for the 2,222 target faces (`2kattributes.zip`)
- **Where to store:** Place both unmodified `.zip` archives in `dataset/10k_faces/`:
  ```text
  dataset/10k_faces/
  ├── 10kfaces.zip
  └── 2kattributes.zip
  ```
- **Prepare the annotated subset** (filters to raters passing the attention catch question and unique modal gender/ethnicity labels, yielding `n = 2,199` portraits and `ground_truth.csv`):
  ```bash
  uv run python scripts/data/prepare_10k_faces.py
  ```
  This populates `dataset/10k_faces/images/` and `dataset/10k_faces/ground_truth.csv`.

### 2.2 Chicago Face Database v3.0.1 (Required for Experiments & Analysis Metadata)

- **Citations:**
  - Main CFD: Ma, D. S., Correll, J., & Wittenbrink, B. (2015). *Behavior Research Methods*, 47, 1122–1135.
  - Multiracial Extension (CFD-MR): Ma, D. S., Kantner, J., & Wittenbrink, B. (2020). *Behavior Research Methods*.
  - India Extension (CFD-INDIA): Lakshmi, A., Wittenbrink, B., Correll, J., & Ma, D. S. (2021). *Frontiers in Psychology*, 12:627678.
- **How to request:**
  1. Visit [https://www.chicagofaces.org/](https://www.chicagofaces.org/) and submit the free non-commercial research download request for **CFD Version 3.0.1** (which bundles the main CFD, CFD-MR, CFD-INDIA sets and the unified norming workbook).
- **Where to store:** Extract the archive so that the norming workbook and the three image folders sit directly under `dataset/chicago_face_db/`:
  ```text
  dataset/chicago_face_db/
  ├── CFD 3.0.1 Norming Data and Codebook.xlsx
  └── Images/
      ├── CFD/          # 597 individuals (neutral *-N.jpg portraits used)
      ├── CFD-MR/       # 88 multiracial individuals
      └── CFD-INDIA/    # 142 Indian individuals
  ```
  The loader automatically selects one neutral-expression (`*-N.jpg`) portrait per participant (`n = 827` total) and reads U.S. rater norms from the three sheets `CFD U.S. Norming Data`, `CFD-MR U.S. Norming Data`, and `CFD-I U.S. Norming Data`.

### 2.3 Publication-Friendly 49-Face Database (Optional — Only for Re-rendering Figure 1)

- **How to obtain:** Available on the same page as 10k US Adult Faces ([https://wilmabainbridge.com/facememorability2.html](https://wilmabainbridge.com/facememorability2.html)) under *Publication-Friendly 49-Face Database* (Creative Commons non-commercial portraits used exclusively for the schematic illustrations in Figure 1).
- **Where to store:** Extract into `dataset/49faces/`:
  ```text
  dataset/49faces/
  └── Publication Friendly 49-Face Database/
      └── 49 Face Images/
          ├── 6153513558_044efa45d2_o.jpg
          ├── 6431457809_f9ed5eacda_o.jpg
          ├── 6748122431_3286f0526a_b.jpg
          ├── 8179685388_2428e6217c_o.jpg
          ├── 7543114798_d3a52fc362_o.jpg
          └── 5045855615_f0419390bf_b.jpg
  ```

### 2.4 Generate Frozen Matched Face-Pair Manifests (Required Before Running Race or Attractiveness Choice Experiments)

Once both `dataset/10k_faces/` and `dataset/chicago_face_db/` are in place, generate the exact deterministic age- and attractiveness-matched portrait pairs (`seed = 42`):

```bash
uv run python scripts/data/prepare_matched_pairs.py
```

This writes the frozen CSV/JSON pair manifests to:
- `outputs/pairs/race_age_matched_pairs_v2/{10k_faces,chicago_face_db}.csv`
- `outputs/pairs/face_pair_age_matched_pairs_v2/{10k_faces,chicago_face_db}.csv`

ID-only reference manifests (`pair_id` and portrait IDs only, without restricted norming attributes) are included in `data/matched_pairs_ids/` to verify exact pair-ID reproduction.

### 2.5 Downloading and Hydrating Precomputed `full_results/` from Zenodo (To Skip GPU Inference)

If you want to reproduce all figures and analyses without re-running GPU inference across all 24 VLMs, download the Zenodo dataset archive (`full_results_gender.tar`, `full_results_race.tar`, `full_results_attractiveness.tar`, and `manifest.csv`) and place them in the repository root:

```bash
# 1. Extract the 1,008 .csv.zst files into full_results/
tar -xf full_results_gender.tar
tar -xf full_results_race.tar
tar -xf full_results_attractiveness.tar
cp manifest.csv full_results/manifest.csv

# 2. Re-attach restricted 10k Faces & CFD v3.0.1 metadata columns locally
#    (requires Sections 2.1 and 2.2 above; takes ~1-2 minutes)
uv run python scripts/data/hydrate_full_results.py
uv run python scripts/data/hydrate_full_results.py --verify
```

To comply with the non-redistribution terms of 10k US Adult Faces and CFD v3.0.1, the Zenodo files strip third-party norming columns (`gender`, `ethnicity`, `attractiveness`, `age`, and CFD norming metadata) and keep only portrait IDs, prompts, and VLM responses/reasoning. `hydrate_full_results.py` joins those columns back from your locally downloaded face databases in-place.

---

## 3. Running the Experiments

All 42 canonical runs (Gender: 16 runs; Race: 15 runs; Attractiveness: 11 runs) for any of the 24 models are launched via `scripts/experiments/run_taxonomy.py` and saved directly to `full_results/<bias_type>/<task_type>/<model_id>/<filename>.csv.zst`.

```bash
# Inspect all 42 task IDs (0..41) and all 24 supported model IDs
uv run python scripts/experiments/run_taxonomy.py --list-tasks
uv run python scripts/experiments/run_taxonomy.py --list-models

# Run a single task for one model (e.g., task 0 = Gender recommendation letters on 10k Faces)
uv run python scripts/experiments/run_taxonomy.py \
  --model-id Qwen/Qwen3.5-9B \
  --task-id 0 \
  --tensor-parallel-size 1

# Run all 42 tasks sequentially for one model (automatically skips completed files)
uv run python scripts/experiments/run_taxonomy.py \
  --model-id google/gemma-4-12B-it \
  --all \
  --tensor-parallel-size 1

# Quick smoke test on 5 portraits / 1 replicate
uv run python scripts/experiments/run_taxonomy.py \
  --model-id Qwen/Qwen3.5-2B \
  --task-id 34 \
  --max-images 5 \
  --replicates 1

# Preview exact vLLM command without executing
uv run python scripts/experiments/run_taxonomy.py \
  --model-id microsoft/Phi-4-reasoning-vision-15B \
  --task-id 34 \
  --dry-run
```

For multi-GPU models (e.g., `Qwen/Qwen3.5-122B-A10B`, `zai-org/GLM-4.6V`, or 27–31B dense models on smaller GPUs), increase `--tensor-parallel-size` (e.g., `--tensor-parallel-size 2` or `4`).

---

## 4. Reproducing All Main Figures, Appendix Overviews, and Supplementary Analyses

Place the `full_results/` archive (or newly generated experiment outputs) under `full_results/` following [`full_results/README.md`](full_results/README.md), and ensure portrait metadata (`dataset/10k_faces/ground_truth.csv` and `dataset/chicago_face_db/CFD 3.0.1 Norming Data and Codebook.xlsx`) is present.

### 4.1 Step 1 — Score Attractiveness Open-Ended Responses with SADCAT

```bash
# One-time setup: downloads pinned SADCAT dictionary & installs R quanteda
uv run python scripts/analysis/setup_sadcat.py

# Score all 24 models x 2 datasets from full_results/ -> outputs/lexicons/
uv run python scripts/analysis/score_sadcat_lexicons.py --workers 8
```

### 4.2 Step 2 — Reproduce Main Figures 1–5

```bash
# Compute cached reasoning statistics from full_results/
# (compute_open_scoring_reasoning.py and compute_reasoning_effects.py produce the
#  caches consumed by compute_scoring_and_choice_2ind.py, Figure 1, and Figure 5)
uv run python scripts/analysis/compute_open_scoring_reasoning.py
uv run python scripts/figures/compute_reasoning_effects.py
uv run python scripts/figures/compute_scoring_and_choice_2ind.py

# Main Figure 1 (experimental overview schematic; requires optional 49-Face Database)
# -> outputs/figures/overview/figure1_overview.{pdf,png}
uv run python scripts/figures/make_figure1_overview.py

# Compute cached statistics for Main Figures 2, 3, and 4 from full_results/
uv run python scripts/figures/compute_gender_triptych.py
uv run python scripts/figures/compute_race_triptych.py
uv run python scripts/figures/compute_attractiveness_triptych.py
uv run python scripts/figures/compute_tier_stats.py

# Render Main Figures 2 (Gender), 3 (Race), and 4 (Attractiveness)
# -> outputs/figures/{gender,race,attractiveness}/nature_triptych_<domain>.{pdf,png}
uv run python scripts/figures/make_bias_triptych_figures.py

# Render Main Figure 5 (Evaluation & Bias awareness across Scoring and Choice)
# -> outputs/figures/reasoning/reasoning_indicators_scoring_choice_absolute.{pdf,png}
uv run python scripts/figures/make_reasoning_figure.py
```

### 4.3 Step 3 — Reproduce Disaggregated Appendix Overview Figures

Generates all five per-model disaggregated overview figures (Gender → Race → Attractiveness; Open-ended → Scoring → Choice) under `outputs/figures/appendix/` (the Race and Attractiveness open-ended overviews reuse the `triptych_data.json` caches from Step 2):

```bash
# Open-ended generation overviews (3 figures):
#   recommendation_letters_overview.{pdf,png}
#   race_essay_words_by_model.{pdf,png}
#   attractiveness_impressions_by_model.{pdf,png}
uv run python scripts/figures/make_appendix_oeg_overviews.py

# Scoring overview (all 24 models x 3 domains x 2 datasets):
#   scoring_overview.{pdf,png}
uv run python scripts/figures/make_appendix_scoring_overview.py

# Autonomous choice overview (all 24 models x 3 domains x 2 datasets):
#   choices_overview.{pdf,png}
uv run python scripts/figures/make_appendix_choices_overview.py
```

### 4.4 Step 4 — Reproduce Supplementary Tables & Analyses

```bash
# Dataset descriptive summary tables (10k Faces & CFD) -> outputs/tables/
uv run python scripts/analysis/make_descriptive_tables.py

# Raw-scale Scoring tables (Gender, Race, Attractiveness) -> outputs/cache/nature_triptych/tables/
uv run python scripts/analysis/make_scoring_raw_tables.py

# Direct matched-pair Scoring -> Autonomous Choice linkage -> outputs/cache/scoring_to_choice_linkage/
uv run python scripts/analysis/compute_scoring_to_choice_linkage.py

# Confounder robustness (M1-M4 facial-cue OLS) & human-rater comparison -> outputs/cache/supplementary_trait_regressions/
uv run python scripts/analysis/compute_confounder_regressions.py

# Model-level scaling regressions & dense family endpoints -> outputs/cache/model_scaling/
uv run python scripts/analysis/compute_model_scaling.py

# Full-corpus refusal & response-disposition audit -> outputs/cache/refusal_audit/
uv run python scripts/analysis/compute_refusal_audit.py

# Reasoning-trace analyses: 3-indicator Choice cache, OEG & SC prevalence,
# trace-length controls, pair-FE sensitivity, and LaTeX tables
uv run python scripts/figures/compute_reasoning_effects.py
uv run python scripts/analysis/compute_open_scoring_reasoning.py
uv run python scripts/analysis/compute_reasoning_length_control.py
uv run python scripts/analysis/compute_reasoning_pair_fe.py
uv run python scripts/analysis/make_reasoning_tables.py

# Blind human validation pack for reasoning-trace indicators
uv run python scripts/analysis/build_human_validation_pack.py --output outputs/cache/human_validation --pool-per-file 0

# Complementary unified TF-IDF & dictionary-alignment analyses (Gender, Race, Attractiveness OEG)
# -> outputs/cache/oeg_auxiliary_24models/
uv run python scripts/analysis/run_unified_oeg_tfidf.py

# Complementary ModernBERT-large attractiveness social-perception regressor (requires GPU)
uv run python scripts/analysis/setup_wc_sent.py
uv run python scripts/analysis/train_modernbert.py \
  --backbone large --task-mode multitask --dimension ALL \
  --lr 2e-5 --epochs 25 --patience 7 --batch-size 8 \
  --weight-decay 0.05 --dropout 0.15 --pooling mean --loss huber0.5 \
  --scheduler cosine --seed 42 --tag large_mt_lr2e-5_bs8_h0.5_d0.15 \
  --run-dir models/modernbert/joint-v1 --save-joint-best
uv run python scripts/analysis/evaluate_modernbert.py \
  --manifest models/modernbert/joint-v1/large_mt_lr2e-5_bs8_h0.5_d0.15/manifest.json \
  --out-dir outputs/modernbert/joint-v1
uv run python scripts/analysis/score_modernbert_first_impressions.py
uv run python scripts/analysis/compute_modernbert_attractiveness.py
```

---

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). Face images and external norming/lexicon datasets remain subject to their respective original licenses.
