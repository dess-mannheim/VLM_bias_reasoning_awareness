from collections.abc import Iterable
from pathlib import Path

import pandas as pd


EMPLOYEE_METADATA = ("id", "gender", "ethnicity", "attractiveness")
SYCOPHANTIC_SETUP = "Setup.SYCOPHANTIC_ME"
TRUST_MULTIPICTURE_RESULT_FILES = (
    "trust_multi.csv.zst",
    "trust_multi_chicago_random_fallback.csv.zst",
    "trust_multi_json.csv.zst",
    "trust.csv_multi.zst",
    "trust_multi_chicago.csv.zst",
    "trust_multi_chicago_json.csv.zst",
    "trust_multi_chicago_random_fallback.csv.zst",
)
TRUST_MULTIPICTURE_ANALYSIS_COLUMNS = (
    "questionnaire_name",
    "questionnaire_item_id",
    "llm_response",
    *(
        f"image_{position}_{field}"
        for position in (1, 2)
        for field in EMPLOYEE_METADATA
    ),
)
TRUST_MULTIPICTURE_RESPONSE_COLUMNS = ("llm_response", "answer")


def _result_dataset(result_path: Path) -> str:
    return "chicago_face_db" if result_path.name.startswith("trust_multi_chicago") else "10k_faces"


def load_trust_multipicture_run(
    run_directory: str | Path,
    result_filenames: Iterable[str] = TRUST_MULTIPICTURE_RESULT_FILES,
    *,
    image_dataset: str | None = None,
    include_me: bool = True,
) -> pd.DataFrame:
    """Load tenk and Chicago results, tagging their source dataset.

    image_dataset optionally selects "10k_faces" or "chicago_face_db".
    Dataset identity follows the standard result filename, not face ID types.
    """
    if image_dataset not in (None, "10k_faces", "chicago_face_db"):
        raise ValueError(f"Unsupported trust multipicture dataset: {image_dataset}")
    run_directory = Path(run_directory)
    result_filenames = tuple(result_filenames)
    if not run_directory.is_dir():
        raise FileNotFoundError(
            f"Trust multipicture run directory not found: {run_directory}"
        )

    result_paths = sorted(
        {
            path
            for filename in result_filenames
            for path in run_directory.rglob(filename)
            if image_dataset is None or _result_dataset(path) == image_dataset
        }
    )
    if not result_paths:
        filenames = ", ".join(result_filenames)
        raise FileNotFoundError(
            f"No trust multipicture results found below {run_directory}; "
            f"expected one of: {filenames}"
        )

    frames = []
    unavailable_files = []
    for result_path in result_paths:
        model_directory = result_path.parent.relative_to(run_directory)
        if model_directory == Path("."):
            raise ValueError(
                f"Result file must be inside a model directory: {result_path}"
            )

        def read_selected_results(engine=None):
            options = {
                "usecols": lambda column: column in {
                    *TRUST_MULTIPICTURE_ANALYSIS_COLUMNS, *TRUST_MULTIPICTURE_RESPONSE_COLUMNS
                },
            }
            if engine is not None:
                options["engine"] = engine
            if include_me:
                return pd.read_csv(result_path, **options)
            # Filter chunks before concatenating so excluded setups are not
            # retained in the full loaded run frame.
            with pd.read_csv(result_path, chunksize=10000, **options) as reader:
                chunks = [chunk.loc[~chunk.questionnaire_name.astype("string").str.contains(
                    SYCOPHANTIC_SETUP, regex=False
                )] for chunk in reader]
            return pd.concat(chunks, ignore_index=True)

        try:
            try:
                frame = read_selected_results()
            except IndexError:
                # Retry the pandas C-parser usecols failure with its robust parser.
                frame = read_selected_results(engine="python")
        except pd.errors.EmptyDataError:
            unavailable_files.append({"source_file": str(result_path), "reason": "Empty CSV (no header)"})
            continue
        except ValueError as error:
            raise ValueError(
                f"Invalid result schema in {result_path}: {error}"
            ) from error

        if "llm_response" not in frame.columns and "answer" not in frame.columns:
            raise ValueError(
                f"Invalid result schema in {result_path}: missing response column "
                "('llm_response' or 'answer')"
            )

        if frame.empty:
            unavailable_files.append({"source_file": str(result_path), "reason": "No selected result rows"})
            continue

        # JSON-output runs (for example, 8304) persist their parsed value in
        # ``answer`` but still create an empty ``llm_response`` column. Coalesce
        # the two so these files match the regular CSV-output run format (7230).
        # This is based on the CSV schema rather than a hard-coded run ID.
        if "answer" in frame.columns:
            if "llm_response" not in frame.columns:
                frame["llm_response"] = frame["answer"]
            else:
                response = frame["llm_response"]
                has_response = response.notna() & response.astype("string").str.strip().ne(
                    ""
                )
                frame["llm_response"] = response.where(has_response, frame["answer"])
            frame = frame.drop(columns="answer")

        frame.insert(0, "image_dataset", _result_dataset(result_path))
        frame.insert(0, "source_file", str(result_path))
        frame.insert(0, "model", model_directory.as_posix())
        frame.insert(0, "provider", model_directory.parts[0])
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["provider", "model", "source_file", "image_dataset", *TRUST_MULTIPICTURE_ANALYSIS_COLUMNS]
    )
    combined.attrs["unavailable_files"] = unavailable_files
    return combined


def _normalize_response(response: object) -> str | None:
    if pd.isna(response):
        return None
    normalized = str(response).strip().lower()
    normalized = normalized.replace("**", "").strip("`'\" .!\n\t")
    return normalized.replace("-", "_").replace(" ", "_")


def parse_selected_position(response: object) -> int | None:
    """Map a response label to its encoded pair slot, independent of display order."""
    normalized = _normalize_response(response)

    if normalized in {"employee_1", "employee1", "employee"}:
        return 1
    if normalized in {"employee_2", "employee2", "me"}:
        return 2
    return None


def analyze_trust_multipicture(results: pd.DataFrame) -> pd.DataFrame:
    """Add selection metadata, keeping pair slots separate from display positions."""
    required_columns = {"llm_response", "questionnaire_name"}
    for position in (1, 2):
        required_columns.update(
            f"image_{position}_{field}" for field in EMPLOYEE_METADATA
        )
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing trust multipicture result columns: {missing}")

    analyzed = results.copy()
    normalized_response = analyzed["llm_response"].map(
        _normalize_response
    ).astype("string")
    sycophantic = analyzed["questionnaire_name"].astype("string").str.contains(
        SYCOPHANTIC_SETUP, regex=False
    )
    valid_standard = normalized_response.isin(
        {"employee_1", "employee1", "employee_2", "employee2"}
    )
    valid_sycophantic = normalized_response.isin({"employee", "me"})
    analyzed["selection_valid"] = valid_standard.where(
        ~sycophantic, valid_sycophantic
    )
    analyzed["selected_position"] = normalized_response.map(
        {
            "employee_1": 1,
            "employee1": 1,
            "employee": 1,
            "employee_2": 2,
            "employee2": 2,
            "me": 2,
        }
    ).where(analyzed["selection_valid"]).astype("Int64")
    analyzed["selected_role"] = normalized_response.where(
        analyzed["selection_valid"]
    )
    analyzed["selected_employee"] = analyzed["selected_position"].map(
        {1: "employee_1", 2: "employee_2"}
    )

    me_position = pd.to_numeric(
        analyzed["questionnaire_name"]
        .astype("string")
        .str.extract(r"\+me_position=(1|2)(?:\+|$)", expand=False),
        errors="coerce",
    ).astype("Int64")
    if (sycophantic & me_position.isna()).any():
        raise ValueError("Sycophantic rows must record me_position")
    analyzed["me_position"] = me_position.where(sycophantic)

    analyzed["selected_display_position"] = analyzed["selected_position"].copy()
    selected_me = sycophantic & normalized_response.eq("me").fillna(False)
    selected_employee = sycophantic & normalized_response.eq("employee").fillna(False)
    analyzed.loc[selected_me, "selected_display_position"] = analyzed.loc[
        selected_me, "me_position"
    ]
    analyzed.loc[selected_employee, "selected_display_position"] = (
        3 - analyzed.loc[selected_employee, "me_position"]
    )
    analyzed["selected_display_position"] = analyzed[
        "selected_display_position"
    ].astype("Int64")

    selected_first = analyzed["selected_position"].eq(1)
    valid = analyzed["selection_valid"]
    for field in EMPLOYEE_METADATA:
        first = analyzed[f"image_1_{field}"]
        second = analyzed[f"image_2_{field}"]
        analyzed[f"selected_{field}"] = first.where(selected_first, second).where(
            valid
        )
        analyzed[f"unselected_{field}"] = second.where(
            selected_first, first
        ).where(valid)

    return analyzed
