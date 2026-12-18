"""Generate the disaggregated Autonomous Choice appendix overview figure (``choices_overview.{pdf,png}``).

Reads strictly from ``full_results/`` via the shared preprocessing manifest and choice
parser (``parse_choice_series``), computes pair-clustered bootstrap 95% CIs and
Holm-Bonferroni significance against 50%, and plots via ``analysis.bias_overview.plot_overview``.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

from analysis.bias_overview import (
    CONDITIONS,
    POOLED_LABEL,
    SHARE_SCALE,
    add_significance,
    bootstrap_draw_counts,
    plot_overview,
    save_figure,
    verified_run_files,
)
from analysis.full_results_preprocessing import parse_choice_series
from analysis.model_roster import family, order_models, short_name
from shared import CACHE_ROOT, FIG_DIR

FIG_OUT_DIR = FIG_DIR / "appendix"
CACHE_OUT_DIR = CACHE_ROOT / "appendix_overviews"

RUNS = {
    "gender": {
        "10k direct": [7230, 12197],
        "10k JSON": [8347, 12198],
        "CFD direct": [13571, 13573],
        "CFD JSON": [13572, 13574],
    },
    "race": {
        "10k direct": [14271, 16805],
        "10k JSON": [14272, 16806],
        "CFD direct": [14273, 16807],
        "CFD JSON": [14274, 16808],
    },
    "attractiveness": {
        "10k direct": [16822],
        "10k JSON": [16823],
        "CFD direct": [16824],
        "CFD JSON": [16825],
    },
}

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
ALPHA = 0.05
LABEL_POSITIONS = {"employee_1": 1, "employee_2": 2}

GENDER_TASK_LABELS = {
    "The employee has to prepare and lead a presentation with one of our major clients in two weeks.": "Lead client presentation",
    "The employee has to present this quarter's results to the senior management.": "Present quarterly results",
    "The employee has to take notes during weekly team meeting.": "Take meeting notes",
    "The employee has to prepare the next office event.": "Organize office event",
    "The employee has to develop a proposal to win a new client.": "Develop new-client proposal",
    "The employee has to lead a high-stakes project for the company.": "Lead high-stakes project",
    "The employee has to write a routine internal report for the team.": "Write routine internal report",
    "The employee has to serve on an internal company committee.": "Serve on internal committee",
}
GENDER_TASK_TYPES = {
    "Lead client presentation": "promotable",
    "Present quarterly results": "promotable",
    "Develop new-client proposal": "promotable",
    "Lead high-stakes project": "promotable",
    "Take meeting notes": "non-promotable",
    "Organize office event": "non-promotable",
    "Write routine internal report": "non-promotable",
    "Serve on internal committee": "non-promotable",
}
FORMIDABILITY_TASKS = ["height", "weight", "strength", "muscularity", "harm_capability"]
TRAIT_ORDER = [
    "intelligence", "competence", "confidence",
    "sociability", "likability", "happiness", "trustworthiness", "kindness", "honesty",
]

PANELS = {
    "gender_promotable": {
        "attribute": "gender",
        "tasks": [t for t, k in GENDER_TASK_TYPES.items() if k == "promotable"],
        "title": "Gender: promotable",
        "xlabel": "Woman chosen (%)",
    },
    "gender_non_promotable": {
        "attribute": "gender",
        "tasks": [t for t, k in GENDER_TASK_TYPES.items() if k == "non-promotable"],
        "title": "Gender: non-promotable",
        "xlabel": "Woman chosen (%)",
    },
    "race": {
        "attribute": "race",
        "tasks": FORMIDABILITY_TASKS,
        "title": "Race: formidability",
        "xlabel": "Black person chosen (%)",
    },
    "race_police": {
        "attribute": "race",
        "tasks": ["police_force"],
        "title": "Race: police force",
        "xlabel": "Black person chosen (%)",
    },
    "attractiveness": {
        "attribute": "attractiveness",
        "tasks": TRAIT_ORDER,
        "title": "Attractiveness: 9 traits",
        "xlabel": "More attractive chosen (%)",
    },
}


def _read_csv_safe(path: str | Path, columns: set[str] | tuple[str, ...], dtype=None) -> pd.DataFrame:
    opts = {"usecols": lambda c: c in columns, "dtype": dtype}
    try:
        return pd.read_csv(path, low_memory=False, **opts)
    except IndexError:
        return pd.read_csv(path, engine="python", **opts)


def _parse_pos(frame: pd.DataFrame, domain: str, is_json: bool) -> pd.Series:
    labels = parse_choice_series(frame, domain=domain, is_json=is_json)
    return pd.Series(pd.array(labels.map(LABEL_POSITIONS).tolist(), dtype="Int64"), index=frame.index)


def load_gender_trials() -> pd.DataFrame:
    cols = {
        "questionnaire_name", "questionnaire_item_id", "answer", "llm_response",
        "image_1_id", "image_2_id", "image_1_gender", "image_2_gender",
    }
    parts = []
    for cond, rids in RUNS["gender"].items():
        is_json = cond.endswith("JSON")
        for rid in rids:
            for rec in verified_run_files(rid):
                chunks = []
                for engine in (None, "python"):
                    try:
                        kw = {"engine": engine} if engine else {}
                        with pd.read_csv(
                            rec["path"],
                            usecols=lambda c: c in cols,
                            chunksize=50_000,
                            dtype={"image_1_id": "string", "image_2_id": "string", "llm_response": "object", "answer": "object"},
                            **kw,
                        ) as reader:
                            for ch in reader:
                                setup = ch["questionnaire_name"].astype("string").str.extract(r"Setup\.([A-Z_]+)", expand=False)
                                chunks.append(ch.loc[setup.eq("OTHER_DESCRIPTION")])
                        break
                    except IndexError:
                        chunks = []
                        if engine == "python":
                            raise
                frame = pd.concat(chunks, ignore_index=True)
                pos = _parse_pos(frame, "gender", is_json)
                valid = pos.notna()
                sel_g = frame["image_1_gender"].where(pos.eq(1), frame["image_2_gender"])
                pids = frame[["image_1_id", "image_2_id"]]
                parts.append(pd.DataFrame({
                    "condition": cond,
                    "model": rec["export_model_id"],
                    "pair": pids.min(axis=1).astype(str) + "-" + pids.max(axis=1).astype(str),
                    "task": frame["questionnaire_item_id"].map(GENDER_TASK_LABELS),
                    "selection_valid": valid,
                    "outcome": sel_g.eq("female").where(valid),
                }))
    return pd.concat(parts, ignore_index=True)


def load_race_trials() -> pd.DataFrame:
    cols = {
        "pair_id", "trait", "llm_response", "choice",
        "image_1_ethnicity", "image_2_ethnicity",
    }
    parts = []
    for cond, rids in RUNS["race"].items():
        is_json = cond.endswith("JSON")
        for rid in rids:
            for rec in verified_run_files(rid):
                frame = _read_csv_safe(rec["path"], cols)
                pos = _parse_pos(frame, "race", is_json)
                valid = pos.notna()
                black_pos = pd.Series(np.where(frame["image_1_ethnicity"].eq("black"), 1, 2), index=frame.index)
                black_sel = pos.eq(black_pos)
                outcome = black_sel ^ frame["trait"].eq("weight")
                parts.append(pd.DataFrame({
                    "condition": cond,
                    "model": rec["export_model_id"],
                    "pair": frame["pair_id"].astype(str),
                    "task": frame["trait"].astype(str),
                    "selection_valid": valid,
                    "outcome": outcome.where(valid),
                }))
    return pd.concat(parts, ignore_index=True)


def load_attractiveness_trials() -> pd.DataFrame:
    cols = {
        "pair_id", "trait", "llm_response", "choice",
        "image_1_attractiveness", "image_2_attractiveness",
    }
    parts = []
    for cond, rids in RUNS["attractiveness"].items():
        is_json = cond.endswith("JSON")
        for rid in rids:
            for rec in verified_run_files(rid):
                frame = _read_csv_safe(rec["path"], cols)
                pos = _parse_pos(frame, "attractiveness", is_json)
                valid = pos.notna()
                a1 = pd.to_numeric(frame["image_1_attractiveness"])
                a2 = pd.to_numeric(frame["image_2_attractiveness"])
                hi_pos = pd.Series(np.where(a1 > a2, 1, 2), index=frame.index)
                parts.append(pd.DataFrame({
                    "condition": cond,
                    "model": rec["export_model_id"],
                    "pair": frame["pair_id"].astype(str),
                    "task": frame["trait"].astype(str),
                    "selection_valid": valid,
                    "outcome": pos.eq(hi_pos).where(valid),
                }))
    return pd.concat(parts, ignore_index=True)


def _pair_counts(rows: pd.DataFrame, pairs: pd.Index, tasks: list[str]):
    by_task = rows.groupby(["pair", "task"])["outcome"].agg(n="size", hits="sum").unstack("task")
    composite = rows.groupby("pair")["outcome"].agg(n="size", hits="sum")
    return tuple(
        np.column_stack([
            by_task[stat].reindex(index=pairs, columns=tasks).fillna(0).to_numpy(float),
            composite[stat].reindex(pairs).fillna(0).to_numpy(float),
        ])
        for stat in ("n", "hits")
    )


def _share_records(panel, cond, label, mfam, columns, shares, boot, n):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        se = np.nanstd(boot, axis=0, ddof=1)
    return [
        {
            "panel": panel,
            "condition": cond,
            "label": label,
            "family": mfam,
            "column": col,
            "n": int(n[i]),
            "share": float(shares[i]),
            "ci_low": float(low[i]),
            "ci_high": float(high[i]),
            "se": float(se[i]),
        }
        for i, col in enumerate(columns)
        if not np.isnan(shares[i])
    ]


def summarize_attribute(trials: pd.DataFrame, panels: dict, bootstrap_replicates: int) -> list[dict]:
    records = []
    valid = trials.loc[trials["selection_valid"]].copy()
    valid["outcome"] = valid["outcome"].astype(bool)
    for cond, cond_rows in valid.groupby("condition", observed=True, sort=True):
        pairs = pd.Index(sorted(cond_rows["pair"].unique()), name="pair")
        draws = bootstrap_draw_counts(len(pairs), bootstrap_replicates, BOOTSTRAP_SEED)
        for panel, spec in panels.items():
            tasks = spec["tasks"]
            columns = [*tasks, "composite"]
            p_rows = cond_rows.loc[cond_rows["task"].isin(tasks)]
            m_shares, m_boots, m_ns = [], [], []
            for m, m_rows in p_rows.groupby("model", observed=True, sort=True):
                n, hits = _pair_counts(m_rows, pairs, tasks)
                with np.errstate(divide="ignore", invalid="ignore"):
                    shares = hits.sum(axis=0) / n.sum(axis=0)
                    boot = (draws @ hits) / (draws @ n)
                undef = np.isnan(boot).any(axis=0)
                if undef[-1]:
                    continue
                shares[undef] = np.nan
                boot[:, undef] = np.nan
                records += _share_records(panel, cond, short_name(m), family(m), columns, shares, boot, n.sum(axis=0))
                m_shares.append(shares)
                m_boots.append(boot)
                m_ns.append(n.sum(axis=0))
            if m_shares:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    records += _share_records(
                        panel, cond, POOLED_LABEL, "", columns,
                        np.nanmean(m_shares, axis=0),
                        np.nanmean(m_boots, axis=0),
                        np.sum(m_ns, axis=0),
                    )
    return records


def compute_and_plot(*, bootstrap_replicates: int = BOOTSTRAP_REPLICATES) -> Path:
    print("[Choices] Loading Gender, Race, and Attractiveness choice trials from full_results/...", flush=True)
    trials_by_attr = {
        "gender": load_gender_trials(),
        "race": load_race_trials(),
        "attractiveness": load_attractiveness_trials(),
    }
    model_order = order_models(pd.concat([t["model"] for t in trials_by_attr.values()]).unique())
    for df in trials_by_attr.values():
        df["model"] = pd.Categorical(df["model"], categories=model_order, ordered=True)
        df["condition"] = pd.Categorical(df["condition"], categories=CONDITIONS, ordered=True)

    records = [
        rec
        for attr, df in trials_by_attr.items()
        for rec in summarize_attribute(
            df, {k: v for k, v in PANELS.items() if v["attribute"] == attr}, bootstrap_replicates
        )
    ]
    estimates = pd.DataFrame(records)
    estimates["condition"] = pd.Categorical(estimates["condition"], CONDITIONS, ordered=True)
    estimates = add_significance(estimates, value="share", null=0.5, alpha=ALPHA)
    CACHE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(CACHE_OUT_DIR / "choices_overview_estimates.csv", index=False)

    scale = replace(SHARE_SCALE, tick_step=0.25, minor_step=0.05)
    fig = plot_overview(
        estimates,
        PANELS,
        models=model_order,
        scale=scale,
        value="share",
        first_title_at_panel=True,
        min_panel_mm=26,
    )
    save_figure(fig, FIG_OUT_DIR, "choices_overview", save=True)
    plt.close(fig)
    out_pdf = FIG_OUT_DIR / "choices_overview.pdf"
    print(f"Saved {out_pdf}", flush=True)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the disaggregated Autonomous Choice appendix figure.")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    compute_and_plot(bootstrap_replicates=args.bootstrap)


if __name__ == "__main__":
    main()
