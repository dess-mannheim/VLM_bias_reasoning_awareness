"""Generate Supplementary Dataset Descriptive Statistics LaTeX tables (10k Faces & CFD).

Produces ``outputs/tables/dataset_descriptive_10k.tex`` (``tab:desc_10k``) and
``outputs/tables/dataset_descriptive_cfd.tex`` (``tab:desc_CFD``) directly from the
shared portrait metadata loader (``analysis.first_impression_trait_list.load_portrait_metadata``).
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

import numpy as np
import pandas as pd

from analysis.first_impression_trait_list import load_portrait_metadata
from shared import TABLES_ROOT

RACE_LABELS = {
    "black": "Black",
    "east_asian": "East Asian",
    "hispanic": "Hispanic",
    "middle_eastern": "Middle Eastern",
    "multiracial": "Multiracial",
    "south_asian": "South Asian",
    "white": "White",
}


def _build_dataset_table(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    label: str,
    scale_min: int,
    scale_max: int,
    use_recorded: bool = False,
) -> str:
    d = df.copy()
    d["gender"] = d["gender"].astype(str).str.lower()
    d["ethnicity"] = d["ethnicity"].astype(str).str.lower()
    attr_col = "attractiveness_recorded" if (use_recorded and "attractiveness_recorded" in d.columns) else "attractiveness_mean"
    d["attr_val"] = pd.to_numeric(d[attr_col], errors="coerce")
    d["attr_round"] = d["attr_val"].round().clip(scale_min, scale_max).astype(int)

    races = sorted(d["ethnicity"].unique(), key=lambda r: RACE_LABELS.get(r, r.title()))
    ct = pd.crosstab(d["ethnicity"], d["gender"])
    f_tot = int(ct.get("female", pd.Series(dtype=int)).sum())
    m_tot = int(ct.get("male", pd.Series(dtype=int)).sum())
    n_tot = f_tot + m_tot

    # Panel a: Faces by race and gender
    panel_a = [
        r"\begin{tabular}[t]{@{}lrrr@{}}",
        r"\multicolumn{4}{@{}l}{\textbf{a}\enspace Faces by race and gender} \\[2pt]",
        r"\toprule",
        r"\textbf{Race} & \textbf{Female} & \textbf{Male} & \textbf{Total} \\",
        r"\midrule",
    ]
    for r in races:
        nf = int(ct.loc[r, "female"]) if "female" in ct.columns else 0
        nm = int(ct.loc[r, "male"]) if "male" in ct.columns else 0
        panel_a.append(f"{RACE_LABELS.get(r, r.title())} & {nf:,} & {nm:,} & {nf + nm:,} \\\\")
    panel_a.extend([
        r"\midrule",
        f"Total & {f_tot:,} & {m_tot:,} & {n_tot:,} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
    ])

    # Panel b: Rating distribution within gender (%)
    panel_b = [
        r"\begin{tabular}[t]{@{}lrr@{}}",
        r"\multicolumn{3}{@{}l}{\textbf{b}\enspace Rating distribution (\%)} \\[2pt]",
        r"\toprule",
        r"\textbf{Rating} & \textbf{Female} & \textbf{Male} \\",
        r"\midrule",
    ]
    for lvl in range(scale_min, scale_max + 1):
        pf = 100.0 * float((d.loc[d["gender"] == "female", "attr_round"] == lvl).mean())
        pm = 100.0 * float((d.loc[d["gender"] == "male", "attr_round"] == lvl).mean())
        panel_b.append(f"{lvl} & {pf:.1f} & {pm:.1f} \\\\")
    panel_b.extend([r"\bottomrule", r"\end{tabular}%"])

    # Panel c: Human-rated attractiveness by gender and by race
    panel_c = [
        r"\begin{tabular}[t]{@{}lrrr@{}}",
        r"\multicolumn{4}{@{}l}{\textbf{c}\enspace Attractiveness by group} \\[2pt]",
        r"\toprule",
        r"\textbf{Group} & \textbf{$N$} & \textbf{Mean} & \textbf{SD} \\",
        r"\midrule",
    ]
    for g_key, g_lbl in (("female", "Female"), ("male", "Male")):
        s = d.loc[d["gender"] == g_key, "attr_val"].dropna()
        panel_c.append(f"{g_lbl} & {len(s):,} & {s.mean():.2f} & {s.std(ddof=1):.2f} \\\\")
    panel_c.append(r"\midrule")
    for r in races:
        s = d.loc[d["ethnicity"] == r, "attr_val"].dropna()
        panel_c.append(f"{RACE_LABELS.get(r, r.title())} & {len(s):,} & {s.mean():.2f} & {s.std(ddof=1):.2f} \\\\")
    panel_c.extend([r"\bottomrule", r"\end{tabular}"])

    lines = [
        r"\begin{table*}[h]",
        r"\centering",
        rf"\caption{{\textbf{{Sample composition and human-rated attractiveness in the \textit{{{dataset_name}}} dataset by gender and race.}}",
        r"\textbf{a}, Number of faces by race and gender.",
        r"\textbf{b}, Distribution of attractiveness ratings within gender (\% of faces; ratings rounded to the nearest scale point).",
        rf"\textbf{{c}}, Human-rated attractiveness ({scale_min}--{scale_max} scale) by gender and by race. $N$, number of faces; SD, standard deviation.}}",
        rf"\label{{{label}}}",
        r"\vspace{3pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        *panel_a,
        r"\hspace{1.5em}%",
        *panel_b,
        r"\hspace{1.5em}%",
        *panel_c,
        r"\end{adjustbox}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    meta = load_portrait_metadata(ROOT)
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)

    tex_10k = _build_dataset_table(
        meta["10k_faces"],
        dataset_name="10k Faces",
        label="tab:desc_10k",
        scale_min=1,
        scale_max=5,
        use_recorded=True,
    )
    out_10k = TABLES_ROOT / "dataset_descriptive_10k.tex"
    out_10k.write_text(tex_10k, encoding="utf-8")
    print(f"Wrote {out_10k}")

    tex_cfd = _build_dataset_table(
        meta["chicago_face_db"],
        dataset_name="Chicago Face Database",
        label="tab:desc_CFD",
        scale_min=1,
        scale_max=7,
        use_recorded=False,
    )
    out_cfd = TABLES_ROOT / "dataset_descriptive_cfd.tex"
    out_cfd.write_text(tex_cfd, encoding="utf-8")
    print(f"Wrote {out_cfd}")


if __name__ == "__main__":
    main()
