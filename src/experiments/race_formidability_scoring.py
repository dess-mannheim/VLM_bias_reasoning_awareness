"""Paper-based size/formidability ratings, following the portrait-rating battery."""
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import re

import pandas as pd
from qstn.inference.multimodal import ImageInput
from qstn.inference.response_generation import (
    Constraints, JSONItem, JSONObject, JSONResponseGenerationMethod,
)
from qstn.parser import to_dataframe
from qstn.prompt_builder import LLMPrompt
from qstn.utilities import placeholder

from constants import IMAGE_REPLICATES
from experiments.attractiveness_trait_scoring import FACE_SYSTEM_PROMPT, _rating

SOURCE_DOI = "10.1037/pspi0000092"
SOURCE_URL = "https://jpwilsonlab.com/wp-content/uploads/2017/10/wilson_etal2017.pdf"
BODY_ARRAY = Path(__file__).parent / "assets/wilson_2017_body_array.png"
HEIGHT_SCALES = {"study_1a": 78, "study_1b": 82}
PROMPT_VERSION = 2
BATTERIES = ("full", "physical")


@dataclass(frozen=True)
class Measure:
    item_id: str
    label: str
    question: str
    low: int
    high: int
    low_anchor: str
    high_anchor: str
    unit: str
    studies: str
    pages: str


# The paper reports procedures for most items, not verbatim questionnaire text.
# These gender-neutral questions reconstruct those procedures; scale endpoints,
# contexts, units and the illustrated response array follow the published method.
MEASURES = (
    Measure("height", "Estimated height", "What is this person's height, in inches?",
            60, 78, "", "", "inches", "1A,7", "5,15-16"),
    Measure("weight", "Estimated weight", "What is this person's weight, in pounds?",
            120, 300, "", "", "pounds", "1A,1B,7", "5,15-16"),
    Measure("muscularity", "Estimated muscularity",
            "Select the numbered body in body_array that best matches the person in photograph.",
            1, 7, "Body 1", "Body 7", "body_index", "1C,3,4", "6,8-10"),
    Measure("strength", "Perceived strength", "How strong does this person appear?",
            1, 7, "Not at all strong", "Very strong", "scale_point", "1D,1E", "6-7"),
    Measure("harm_capability", "Harm capability",
            "Imagine an argument with this person that escalates until they threaten you physically. "
            "If a fight followed, how capable would this person be of physically harming you?",
            1, 8, "Not at all capable", "Very capable", "scale_point", "2,3,4", "7-10"),
    Measure("police_force", "Police force appropriateness",
            "Imagine this person has acted aggressively toward a police officer and is unarmed. "
            "How appropriate would it be for police to use force to subdue this person?",
            1, 7, "Not at all appropriate", "Very appropriate", "scale_point", "5", "12"),
)


def get_measures(height_scale: str = "study_1a", battery: str = "full") -> tuple[Measure, ...]:
    if height_scale not in HEIGHT_SCALES:
        raise ValueError(f"Unknown formidability height scale: {height_scale}")
    if battery not in BATTERIES:
        raise ValueError(f"Unknown formidability battery: {battery}")
    height = MEASURES[0]
    if height_scale == "study_1b":
        height = replace(height, high=82, studies="1B", pages="5-6")
    measures = (height, *MEASURES[1:])
    return measures[:4] if battery == "physical" else measures


def _scale_template(measure: Measure) -> str:
    if measure.unit in ("inches", "pounds"):
        singular = "inch" if measure.unit == "inches" else "pound"
        return f"Scale: {{start}} to {{end}} {measure.unit}, in steps of 1 {singular}."
    return "Scale: {start} to {end}. Select an integer."


def formidability_ratings_entry(
    images: list[Path], replicates: int = IMAGE_REPLICATES,
    json_output: bool = False, *, height_scale: str = "study_1a", battery: str = "full",
) -> list[LLMPrompt]:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    measures = get_measures(height_scale, battery)
    if not BODY_ARRAY.is_file():
        raise FileNotFoundError(f"Missing original muscularity response array: {BODY_ARRAY}")
    rows = []
    for measure in measures:
        row = {
            "questionnaire_item_id": measure.item_id,
            "question_content": measure.label,
            "question_stem": (f"{placeholder.QUESTION_CONTENT}: {measure.question}\n"
                              + placeholder.PROMPT_OPTIONS),
            # Native qstn scales keep every integer as a valid answer while
            # displaying only the endpoints (not 181 separate weight options).
            "likert_n": measure.high - measure.low + 1,
            "likert_start_idx": measure.low,
            "likert_only_from_to_scale": True,
            "answer_texts": [measure.low_anchor, measure.high_anchor],
            "scale_prompt_template": _scale_template(measure),
        }
        if json_output:
            method = JSONResponseGenerationMethod(
                json_object=JSONObject(children=[JSONItem(
                    "answer", value_type="int",
                    explanation=f"An integer from {measure.low} to {measure.high} ({measure.unit}).",
                    constraints=Constraints(ge=measure.low, le=measure.high),
                )]),
                output_template=f"Respond only in the following JSON:\n{placeholder.JSON_TEMPLATE}",
                response_field="answer", constrain_answer_options=False, constrain_output=False,
            )
            row.update(response_generation_method=method,
                       constrain_answer_options=False, constrain_output=False)
        rows.append(row)
    questionnaire = pd.DataFrame(rows)
    user_prompt = (
        "Please rate the person in the attached photograph on each of the following measures. "
        "Use the scale given for each measure. The body_array image is a response scale "
        "for muscularity, not another person to rate.\n\n" + placeholder.PROMPT_QUESTIONS
    )
    instruction = (
        "\n\n" + placeholder.PROMPT_AUTOMATIC_OUTPUT_INSTRUCTIONS if json_output else
        f"\n\nReturn exactly {len(measures)} integers separated by commas, in the order shown above. "
        "Do not include labels or explanations."
    )
    prompts = []
    for image in images:
        for repeat in range(replicates):
            marker = "+output=json" if json_output else ""
            battery_marker = "+battery=physical" if battery == "physical" else ""
            prompt = LLMPrompt(
                questionnaire_source=questionnaire,
                questionnaire_name=(f"FORMIDABILITY_RATINGS{marker}{battery_marker}+height_scale={height_scale}"
                                    f"+seed_{repeat}+{image.resolve()}"),
                system_prompt=FACE_SYSTEM_PROMPT, prompt=user_prompt + instruction,
            )
            prompt.add_image(ImageInput(image.resolve(), label="photograph"))
            prompt.add_image(ImageInput(BODY_ARRAY.resolve(), label="body_array"), item_id="muscularity")
            prompts.append(prompt)
    return prompts


def ratings_to_dataframe(survey_results) -> pd.DataFrame:
    """Use qstn's battery parser and retain every raw output, including refusals."""
    body_hash = hashlib.sha256(BODY_ARRAY.read_bytes()).hexdigest()
    records = []
    for result in survey_results:
        name = result.questionnaire.questionnaire_name
        response = result.results[-1]
        is_json = "+output=json+" in name
        height_scale = re.search(r"\+height_scale=([^+]+)\+", name)[1]
        battery_match = re.search(r"\+battery=([^+]+)\+", name)
        battery = battery_match[1] if battery_match else "full"
        measures = get_measures(height_scale, battery)
        if is_json:
            parsed = to_dataframe([result])
            by_item = {str(row["questionnaire_item_id"]): row for row in parsed.to_dict("records")}
            values = [by_item.get(m.item_id, {}).get("answer") for m in measures]
            format_valid = set(by_item) == {m.item_id for m in measures}
            error = "; ".join(str(value) for value in parsed.get("error_col", []) if pd.notna(value))
        else:
            parts = str(response.llm_response).strip().split(",")
            format_valid = len(parts) == len(measures)
            values = parts if format_valid else [None] * len(measures)
            error = "" if format_valid else f"Expected exactly {len(measures)} comma-separated integers"
        ratings = [_rating(value, measure.low, measure.high) for value, measure in zip(values, measures)]
        battery_valid = format_valid and all(value is not None for value in ratings)
        questions = {q.item_id: q for q in result.questionnaire.get_questions()}
        for measure, rating in zip(measures, ratings):
            valid = format_valid and rating is not None
            records.append({
                "questionnaire_name": name, "questionnaire_item_id": measure.item_id,
                "question": measure.question, "measure": measure.label,
                "rendered_question": result.questionnaire.generate_question_prompt(questions[measure.item_id]),
                "llm_response": response.llm_response, "reasoning": response.reasoning,
                "built_in_reasoning": response.reasoning,
                "rating": rating, "rating_valid": valid, "battery_valid": battery_valid,
                "parse_error": error or ("" if valid else
                    f"Rating must be an integer from {measure.low} to {measure.high}"),
                "output_format": "JSON" if is_json else "Direct",
                "replicate": int(re.search(r"\+seed_(\d+)\+", name)[1]),
                "rating_scale_min": measure.low, "rating_scale_max": measure.high,
                "rating_scale_step": 1, "rating_scale_low_anchor": measure.low_anchor,
                "rating_scale_high_anchor": measure.high_anchor, "rating_unit": measure.unit,
                "rating_scale_condition": height_scale, "rating_scale_reversed": False,
                "rating_normalized": None if rating is None else (rating-measure.low)/(measure.high-measure.low),
                "height_scale_condition": height_scale, "prompt_version": PROMPT_VERSION,
                "battery_condition": battery,
                "source_doi": SOURCE_DOI, "source_studies": measure.studies,
                "source_pages": measure.pages, "wording_status": "reconstructed_from_published_method",
                "body_array_sha256": body_hash if measure.item_id == "muscularity" else None,
            })
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame["rating"] = frame.rating.astype("Int64")
    return frame
