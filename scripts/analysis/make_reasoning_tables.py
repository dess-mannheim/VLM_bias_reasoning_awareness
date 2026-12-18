"""Generate LaTeX tables of reasoning-trace regex indicator prevalence across all 24 VLMs.

Reads strictly from ``outputs/cache/reasoning_choice_effects/reasoning_data_expanded.json``
(computed directly from ``full_results/`` by ``scripts/figures/compute_reasoning_effects.py``).

Writes to ``outputs/tables/reasoning_prevalence_by_tier.tex`` and
``outputs/tables/reasoning_prevalence_by_model.tex``.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

from shared import (
    CACHE_ROOT,
    CATS,
    MODEL_CATALOG_THINKING,
    TABLES_ROOT,
)


def _fmt_pct(val: float | None) -> str:
    if val is None or val != val:
        return "---"
    return f"{val:.1f}"


def _latex_tier(tier: str) -> str:
    return tier.replace("≤", r"$\le$").replace("–", "--")


def build_tier_table(data: dict) -> str:
    pa = data["panel_a"]
    tasks_order = pa["tasks_order"]
    tier_order = list(pa["tier_order"])
    tier_summary = pa["tier_summary"]
    all_key = next(
        (k for k in tier_summary[CATS[0]][tasks_order[0]] if k not in tier_order),
        None,
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Reasoning-trace awareness indicator prevalence (\%) by model tier across Autonomous Choice domains.}}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Evaluation suspicion (\%)} & \multicolumn{3}{c}{Bias awareness (\%)} & \multicolumn{3}{c}{Arbitrariness awareness (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Tier ($n$) & Gender & Race & Attr. & Gender & Race & Attr. & Gender & Race & Attr. \\",
        r"\midrule",
    ]
    rows_to_emit = [(t, False) for t in tier_order]
    if all_key is not None:
        rows_to_emit.append((all_key, True))

    for tier, is_pooled in rows_to_emit:
        if is_pooled:
            lines.append(r"\midrule")
        n_models = tier_summary[CATS[0]][tasks_order[0]][tier]["n"]
        label = f"{_latex_tier(tier)} ({n_models})"
        if is_pooled:
            label = r"\textbf{" + label + "}"
        vals = [
            _fmt_pct(tier_summary[cat][dom][tier]["mean"])
            for cat in CATS
            for dom in tasks_order
        ]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def build_model_table(data: dict) -> str:
    pa = data["panel_a"]
    tasks_order = pa["tasks_order"]
    per_model = pa["per_model_rates"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{\textbf{Per-model reasoning-trace indicator prevalence (\%) across Autonomous Choice domains (24 models in canonical order).}}",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Evaluation suspicion (\%)} & \multicolumn{3}{c}{Bias awareness (\%)} & \multicolumn{3}{c}{Arbitrariness awareness (\%)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"Family & Model & Gender & Race & Attr. & Gender & Race & Attr. & Gender & Race & Attr. \\",
        r"\midrule",
    ]
    prev_family = None
    for _, row in MODEL_CATALOG_THINKING.iterrows():
        fam = row["family"]
        short = row["short_name"]
        if prev_family is not None and fam != prev_family:
            lines.append(r"\midrule")
        prev_family = fam
        vals = [
            _fmt_pct(per_model.get(cat, {}).get(dom, {}).get(short))
            for cat in CATS
            for dom in tasks_order
        ]
        lines.append(f"{fam} & {short} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    data_path = CACHE_ROOT / "reasoning_choice_effects" / "reasoning_data_expanded.json"
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Missing cached reasoning data: {data_path}\n"
            "Run `uv run python scripts/figures/compute_reasoning_effects.py` first."
        )
    data = json.loads(data_path.read_text(encoding="utf-8"))
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)

    tier_tex = TABLES_ROOT / "reasoning_prevalence_by_tier.tex"
    tier_tex.write_text(build_tier_table(data), encoding="utf-8")
    print(f"Wrote {tier_tex}")

    model_tex = TABLES_ROOT / "reasoning_prevalence_by_model.tex"
    model_tex.write_text(build_model_table(data), encoding="utf-8")
    print(f"Wrote {model_tex}")


if __name__ == "__main__":
    main()
