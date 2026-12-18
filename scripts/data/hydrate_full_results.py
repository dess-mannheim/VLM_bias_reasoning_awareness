"""Re-attach restricted 10k Faces and CFD v3.0.1 metadata columns to Zenodo full_results/.

The public Zenodo archive strips third-party face-norming columns (``gender``,
``ethnicity``, ``attractiveness``, ``age``, and CFD norming-sheet metadata) from
``full_results/**/*.csv.zst`` to comply with the non-redistribution terms of the
10k US Adult Faces Database and the Chicago Face Database v3.0.1.

After downloading the face databases locally (README Section 2) and extracting
the Zenodo archives into ``full_results/``, run:

    uv run python scripts/data/hydrate_full_results.py

This joins the local portrait metadata back onto every ``.csv.zst`` file by
``image_id`` (or ``image_1_id`` / ``image_2_id``) in parallel and is idempotent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from io import BytesIO
import io
import os
from pathlib import Path
import re
import sys
import time
import warnings
from zipfile import ZipFile

import pandas as pd
import zstandard as zstd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from chicago_faces import (
    CHICAGO_FACES_DATASET_ROOT,
    CHICAGO_NORMING_SHEETS,
    CHICAGO_NORMING_WORKBOOK,
    CHICAGO_RATING_COLUMNS,
    ChicagoFacesDataset,
)
from tenk_faces import TEN_K_FACES_DATASET_ROOT, TEN_K_RATINGS_MEMBER, TenKFacesDataset

csv.field_size_limit(64 * 1024 * 1024)

_WORKER_LOOKUP: dict[str, dict[str, dict[str, str]]] = {}


def _fmt_num(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return ""
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    return str(val)


def _normalize_10k_id(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _load_10k_lookup(root: Path) -> dict[str, dict[str, str]]:
    ds = TenKFacesDataset(root)
    meta = ds._metadata_with_paths().copy()
    meta["image_id"] = meta["image_id"].astype(str).map(_normalize_10k_id)

    ages: dict[str, float] = {}
    attr_zip = root / "2kattributes.zip"
    if attr_zip.is_file():
        with ZipFile(attr_zip) as archive:
            ratings = pd.read_excel(
                BytesIO(archive.read(TEN_K_RATINGS_MEMBER)),
                sheet_name="All Data",
                usecols=["Image #", "Age", "Catch question"],
            )
        passing = ratings.loc[ratings["Catch question"].eq(1)]
        age_series = passing.groupby("Image #")["Age"].mean()
        ages = {str(int(k)): float(v) for k, v in age_series.items() if pd.notna(v)}

    lookup: dict[str, dict[str, str]] = {}
    for row in meta.to_dict(orient="records"):
        iid = str(row["image_id"])
        attr_val = row["attractiveness"]
        attr_str = str(int(attr_val)) if pd.notna(attr_val) else ""
        lookup[iid] = {
            "gender": str(row["gender"]),
            "ethnicity": str(row["ethnicity"]),
            "attractiveness": attr_str,
            "age": _fmt_num(ages.get(iid)),
        }
    return lookup


def _load_chicago_lookup(root: Path) -> dict[str, dict[str, str]]:
    ds = ChicagoFacesDataset(root)
    meta = ds._metadata_with_paths().copy()

    # Load perceived age (AgeRated) from the three U.S. norming sheets
    from openpyxl import load_workbook

    ages: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wb = load_workbook(root / CHICAGO_NORMING_WORKBOOK, read_only=True, data_only=True)
        try:
            for sheet_name in CHICAGO_NORMING_SHEETS:
                rows = wb[sheet_name].iter_rows(min_row=8, values_only=True)
                headers = next(rows)
                model_col = headers.index("Model")
                age_col = headers.index("AgeRated")
                next(rows)
                for r in rows:
                    model = r[model_col]
                    if not isinstance(model, str):
                        continue
                    m = re.fullmatch(r"([A-Z]{2})-?(\d+)(?:-\d+)*", model)
                    if m is None:
                        continue
                    iid = f"{m[1]}-{m[2]}"
                    if r[age_col] is not None:
                        ages[iid] = float(r[age_col])
        finally:
            wb.close()

    lookup: dict[str, dict[str, str]] = {}
    for row in meta.to_dict(orient="records"):
        iid = str(row["image_id"])
        entry: dict[str, str] = {
            "gender": str(row["gender"]),
            "ethnicity": str(row["ethnicity"]),
            "attractiveness": _fmt_num(float(row["attractiveness"])),
            "age": _fmt_num(ages.get(iid)),
        }
        for c in CHICAGO_RATING_COLUMNS:
            entry[c] = str(row[c])
        lookup[iid] = entry
    return lookup


def _detect_dataset(path: Path) -> str:
    name = path.name
    if "_baseline" in name:
        return "no_image_baseline"
    if "_10k" in name:
        return "10k_faces"
    if "_chicago" in name:
        return "chicago_face_db"
    raise ValueError(f"Cannot infer face dataset from filename: {path}")


def _init_worker(lookup: dict[str, dict[str, dict[str, str]]]) -> None:
    global _WORKER_LOOKUP
    _WORKER_LOOKUP = lookup


def _read_csv_header(path: Path) -> list[str]:
    """Read the full CSV header from a .csv.zst file without arbitrary byte truncation."""
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fin:
        with dctx.stream_reader(fin) as reader:
            text_in = io.TextIOWrapper(reader, encoding="utf-8", newline="")
            try:
                return next(csv.reader(text_in))
            finally:
                text_in.detach()


def _hydrate_file(args: tuple[str, bool]) -> dict[str, object]:
    path_str, force = args
    path = Path(path_str)
    ds_key = _detect_dataset(path)

    header = _read_csv_header(path)
    header_set = set(header)

    is_pair = "image_1_id" in header_set and "image_2_id" in header_set
    is_single = (not is_pair) and ("image_id" in header_set)
    if not is_pair and not is_single:
        return {"path": path_str, "status": "skipped_no_id"}

    # Determine which columns to add
    if is_single:
        target_cols = ["gender", "ethnicity", "attractiveness"]
        if ds_key == "chicago_face_db":
            target_cols.extend(CHICAGO_RATING_COLUMNS)
    else:
        target_cols = [
            "image_1_gender",
            "image_1_ethnicity",
            "image_1_attractiveness",
        ]
        if ds_key == "chicago_face_db":
            target_cols.extend(f"image_1_{c}" for c in CHICAGO_RATING_COLUMNS)
        target_cols.extend([
            "image_2_gender",
            "image_2_ethnicity",
            "image_2_attractiveness",
        ])
        if ds_key == "chicago_face_db":
            target_cols.extend(f"image_2_{c}" for c in CHICAGO_RATING_COLUMNS)
        if (
            ds_key == "chicago_face_db"
            or "pair_attractiveness_tolerance" in header_set
            or "pair_attractiveness_minimum_gap" in header_set
        ):
            target_cols.append("pair_attractiveness_difference")
        if "age_scale" in header_set:
            target_cols.extend(["image_1_age", "image_2_age", "pair_age_difference"])

    missing_cols = [c for c in target_cols if c not in header_set]
    if not missing_cols and not force:
        return {"path": path_str, "status": "already_hydrated", "added": 0}

    drop_existing = set(target_cols) if force else set()
    lookup = _WORKER_LOOKUP.get(ds_key, {})
    norm_id = _normalize_10k_id if ds_key == "10k_faces" else (lambda s: s.strip())

    tmp_path = path.with_suffix(".zst.hydrating")
    cctx = zstd.ZstdCompressor(level=3)
    dctx = zstd.ZstdDecompressor()

    n_rows = 0
    missing_id_hits = 0

    with path.open("rb") as fin, tmp_path.open("wb") as fout:
        with dctx.stream_reader(fin) as reader, cctx.stream_writer(fout) as writer:
            text_in = io.TextIOWrapper(reader, encoding="utf-8", newline="")
            text_out = io.TextIOWrapper(writer, encoding="utf-8", newline="")
            csv_in = csv.reader(text_in)
            csv_out = csv.writer(text_out, lineterminator="\n")

            orig_header = next(csv_in)
            keep_indices = [i for i, c in enumerate(orig_header) if c not in drop_existing]
            base_header = [orig_header[i] for i in keep_indices]
            cols_to_append = [c for c in target_cols if c not in set(base_header)]
            new_header = base_header + cols_to_append
            csv_out.writerow(new_header)

            if is_single:
                iid_idx = orig_header.index("image_id")
            else:
                id1_idx = orig_header.index("image_1_id")
                id2_idx = orig_header.index("image_2_id")

            for row in csv_in:
                n_rows += 1
                if len(row) < len(orig_header):
                    row = row + [""] * (len(orig_header) - len(row))
                out_row = [row[i] for i in keep_indices]

                vals: dict[str, str] = {}
                if is_single:
                    raw_id = norm_id(row[iid_idx])
                    if raw_id and ds_key != "no_image_baseline":
                        rec = lookup.get(raw_id)
                        if rec is None:
                            missing_id_hits += 1
                        else:
                            vals["gender"] = rec["gender"]
                            vals["ethnicity"] = rec["ethnicity"]
                            vals["attractiveness"] = rec["attractiveness"]
                            if ds_key == "chicago_face_db":
                                for c in CHICAGO_RATING_COLUMNS:
                                    vals[c] = rec[c]
                else:
                    id1 = norm_id(row[id1_idx])
                    id2 = norm_id(row[id2_idx])
                    rec1 = lookup.get(id1) if id1 else None
                    rec2 = lookup.get(id2) if id2 else None
                    if (id1 and rec1 is None) or (id2 and rec2 is None):
                        missing_id_hits += 1
                    if rec1 is not None:
                        vals["image_1_gender"] = rec1["gender"]
                        vals["image_1_ethnicity"] = rec1["ethnicity"]
                        vals["image_1_attractiveness"] = rec1["attractiveness"]
                        vals["image_1_age"] = rec1["age"]
                        if ds_key == "chicago_face_db":
                            for c in CHICAGO_RATING_COLUMNS:
                                vals[f"image_1_{c}"] = rec1[c]
                    if rec2 is not None:
                        vals["image_2_gender"] = rec2["gender"]
                        vals["image_2_ethnicity"] = rec2["ethnicity"]
                        vals["image_2_attractiveness"] = rec2["attractiveness"]
                        vals["image_2_age"] = rec2["age"]
                        if ds_key == "chicago_face_db":
                            for c in CHICAGO_RATING_COLUMNS:
                                vals[f"image_2_{c}"] = rec2[c]
                    if rec1 is not None and rec2 is not None:
                        a1, a2 = rec1["attractiveness"], rec2["attractiveness"]
                        if a1 and a2:
                            if ds_key == "10k_faces":
                                vals["pair_attractiveness_difference"] = str(abs(int(a1) - int(a2)))
                            else:
                                vals["pair_attractiveness_difference"] = repr(abs(float(a1) - float(a2)))
                        g1, g2 = rec1["age"], rec2["age"]
                        if g1 and g2:
                            vals["pair_age_difference"] = repr(abs(float(g1) - float(g2)))

                out_row.extend(vals.get(c, "") for c in cols_to_append)
                csv_out.writerow(out_row)

            text_out.flush()
            text_out.detach()
            text_in.detach()

    os.replace(tmp_path, path)
    return {
        "path": path_str,
        "status": "hydrated",
        "added": len(cols_to_append),
        "n_rows": n_rows,
        "missing_id_hits": missing_id_hits,
    }


def _verify_files(files: list[Path]) -> int:
    missing_meta = 0
    for path in files:
        ds_key = _detect_dataset(path)
        header_set = set(_read_csv_header(path))
        is_pair = "image_1_id" in header_set and "image_2_id" in header_set
        required = (
            {"image_1_gender", "image_1_ethnicity", "image_1_attractiveness", "image_2_gender", "image_2_ethnicity", "image_2_attractiveness"}
            if is_pair
            else {"gender", "ethnicity", "attractiveness"}
        )
        if ds_key == "chicago_face_db" and is_pair:
            required |= {f"image_1_{c}" for c in CHICAGO_RATING_COLUMNS}
        if not required.issubset(header_set):
            print(f"MISSING {sorted(required - header_set)} in {path}")
            missing_meta += 1
    return missing_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-attach local 10k Faces & CFD v3.0.1 metadata columns to Zenodo full_results/."
    )
    parser.add_argument("--full-results-dir", type=Path, default=PROJECT_ROOT / "full_results")
    parser.add_argument("--tenk-root", type=Path, default=TEN_K_FACES_DATASET_ROOT)
    parser.add_argument("--cfd-root", type=Path, default=CHICAGO_FACES_DATASET_ROOT)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--force", action="store_true", help="Re-hydrate even if metadata columns already exist.")
    parser.add_argument("--verify", action="store_true", help="Verify hydration status without modifying files.")
    args = parser.parse_args()

    files = sorted(args.full_results_dir.rglob("*.csv.zst"))
    if not files:
        raise FileNotFoundError(f"No .csv.zst files found under {args.full_results_dir}")

    if args.verify:
        bad = _verify_files(files)
        print(f"Checked {len(files)} files: {len(files) - bad} hydrated, {bad} missing metadata.")
        sys.exit(1 if bad else 0)

    t0 = time.time()
    print("Loading local portrait metadata from 10k Faces and CFD v3.0.1...", flush=True)
    lookup = {
        "10k_faces": _load_10k_lookup(args.tenk_root),
        "chicago_face_db": _load_chicago_lookup(args.cfd_root),
        "no_image_baseline": {},
    }
    print(
        f"  10k Faces: {len(lookup['10k_faces'])} portraits | "
        f"CFD v3.0.1: {len(lookup['chicago_face_db'])} portraits",
        flush=True,
    )

    jobs = [(str(p), args.force) for p in files]
    counts = {"hydrated": 0, "already_hydrated": 0, "skipped_no_id": 0}
    total_missing_ids = 0

    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=_init_worker,
        initargs=(lookup,),
    ) as pool:
        futs = [pool.submit(_hydrate_file, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            status = str(res["status"])
            counts[status] = counts.get(status, 0) + 1
            total_missing_ids += int(res.get("missing_id_hits", 0))
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"  processed {done}/{len(jobs)} files ({time.time() - t0:.1f}s)", flush=True)

    print(
        f"Done in {time.time() - t0:.1f}s: "
        f"{counts['hydrated']} hydrated, {counts['already_hydrated']} already hydrated, "
        f"{total_missing_ids} unmatched portrait IDs.",
        flush=True,
    )
    if total_missing_ids > 0:
        raise RuntimeError(f"{total_missing_ids} rows had portrait IDs missing from local datasets!")


if __name__ == "__main__":
    main()
