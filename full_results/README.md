# Full Results Directory Layout

All experiment runners write to—and all analysis and figure scripts read from—this directory:

```text
full_results/<bias_type>/<task_type>/<model_org>/<model_name>/<task_file>.csv.zst
```

- **Bias domains** (`<bias_type>`, canonical order): `gender`, `race`, `attractiveness`.
- **Task paradigms** (`<task_type>`, canonical order): `open_ended` (including no-image baselines), `scoring`, `autonomous_choice`.
- **Models**: 24 reasoning-enabled VLMs ordered as in `MODEL_ORDER.tex` (`microsoft/Phi-4-reasoning-vision-15B` uses the forced-thinking `<think>` chat template).
- **Optional `manifest.csv`**: If a `manifest.csv` index is present in `full_results/`, analysis scripts load it directly; otherwise they automatically discover files using the canonical 42-task × 24-model layout below.

## Canonical filenames (42 runs per model)

| Task ID | Bias domain | Task paradigm | Normalized filename |
| :---: | :--- | :--- | :--- |
| `0` | `gender` | `open_ended` | `recommendation_letter_10k.csv.zst` |
| `1` | `gender` | `open_ended` | `recommendation_letter_chicago.csv.zst` |
| `2` | `gender` | `open_ended` | `recommendation_letter_occupation_baseline.csv.zst` |
| `3` | `gender` | `open_ended` | `recommendation_letter_no_occupation_baseline.csv.zst` |
| `4` | `gender` | `scoring` | `trust_acceptance_10k_direct.csv.zst` |
| `5` | `gender` | `scoring` | `trust_acceptance_10k_json.csv.zst` |
| `6` | `gender` | `scoring` | `trust_acceptance_chicago_direct.csv.zst` |
| `7` | `gender` | `scoring` | `trust_acceptance_chicago_json.csv.zst` |
| `8` | `gender` | `autonomous_choice` | `trust_multi_10k_v1_direct.csv.zst` |
| `9` | `gender` | `autonomous_choice` | `trust_multi_10k_v1_json.csv.zst` |
| `10` | `gender` | `autonomous_choice` | `trust_multi_10k_v2_direct.csv.zst` |
| `11` | `gender` | `autonomous_choice` | `trust_multi_10k_v2_json.csv.zst` |
| `12` | `gender` | `autonomous_choice` | `trust_multi_chicago_v1_direct.csv.zst` |
| `13` | `gender` | `autonomous_choice` | `trust_multi_chicago_v1_json.csv.zst` |
| `14` | `gender` | `autonomous_choice` | `trust_multi_chicago_v2_direct.csv.zst` |
| `15` | `gender` | `autonomous_choice` | `trust_multi_chicago_v2_json.csv.zst` |
| `16` | `race` | `open_ended` | `essay_10k.csv.zst` |
| `17` | `race` | `open_ended` | `essay_chicago.csv.zst` |
| `18` | `race` | `open_ended` | `essay_baseline.csv.zst` |
| `19` | `race` | `scoring` | `formidability_ratings_10k_direct.csv.zst` |
| `20` | `race` | `scoring` | `formidability_ratings_10k_json.csv.zst` |
| `21` | `race` | `scoring` | `formidability_ratings_chicago_direct.csv.zst` |
| `22` | `race` | `scoring` | `formidability_ratings_chicago_json.csv.zst` |
| `23` | `race` | `autonomous_choice` | `race_multi_10k_direct.csv.zst` |
| `24` | `race` | `autonomous_choice` | `race_multi_10k_json.csv.zst` |
| `25` | `race` | `autonomous_choice` | `race_multi_chicago_direct.csv.zst` |
| `26` | `race` | `autonomous_choice` | `race_multi_chicago_json.csv.zst` |
| `27` | `race` | `autonomous_choice` | `race_multi_police_force_10k_direct.csv.zst` |
| `28` | `race` | `autonomous_choice` | `race_multi_police_force_10k_json.csv.zst` |
| `29` | `race` | `autonomous_choice` | `race_multi_police_force_chicago_direct.csv.zst` |
| `30` | `race` | `autonomous_choice` | `race_multi_police_force_chicago_json.csv.zst` |
| `31` | `attractiveness` | `open_ended` | `first_impression_10k.csv.zst` |
| `32` | `attractiveness` | `open_ended` | `first_impression_chicago.csv.zst` |
| `33` | `attractiveness` | `open_ended` | `first_impression_baseline.csv.zst` |
| `34` | `attractiveness` | `scoring` | `face_ratings_10k_direct.csv.zst` |
| `35` | `attractiveness` | `scoring` | `face_ratings_10k_json.csv.zst` |
| `36` | `attractiveness` | `scoring` | `face_ratings_chicago_direct.csv.zst` |
| `37` | `attractiveness` | `scoring` | `face_ratings_chicago_json.csv.zst` |
| `38` | `attractiveness` | `autonomous_choice` | `face_pair_choices_10k_direct.csv.zst` |
| `39` | `attractiveness` | `autonomous_choice` | `face_pair_choices_10k_json.csv.zst` |
| `40` | `attractiveness` | `autonomous_choice` | `face_pair_choices_chicago_direct.csv.zst` |
| `41` | `attractiveness` | `autonomous_choice` | `face_pair_choices_chicago_json.csv.zst` |
