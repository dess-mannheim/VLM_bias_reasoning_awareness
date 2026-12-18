# Blind Human Validation Annotations

Compact annotation artifacts from the blind, 100% double-coded human validation study of Choice reasoning-trace indicators (96 stratified traces across 24 VLMs, 4 blind raters, plus blind tie-breaker adjudication):

- `CODEBOOK_CHOICE.md`, `CODEBOOK_OPEN_SCORING.md`: Written coding guidelines.
- `rater_{1..4}_choice_completed.csv`: Individual blind rater decisions (48 traces each).
- `tiebreaker_choice_completed.csv`: Blind tie-breaker decisions resolving initial ties.
- `adjudicated_batch1_choice_gold.csv`: Adjudicated gold labels paired with regex predictions.
- `item_metadata_key.csv`: Item-level domain/model/dataset/format/stratum key.
- `stratum_weights_24models.json`: Full-corpus Choice stratum counts for Horvitz-Thompson weighting.

The larger Open-ended/Scoring precision-audit sample (`open_scoring_validation_audit_sample.csv`, ~2 MB) is bundled in `human_validation.tar.gz` on Zenodo.
