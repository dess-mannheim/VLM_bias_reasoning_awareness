"""Nine first-impression ratings in one qstn battery per image and repeat."""
from pathlib import Path
import re

import pandas as pd
from qstn.inference.multimodal import ImageInput
from qstn.inference.response_generation import JSONSingleResponseGenerationMethod
from qstn.parser import to_dataframe
from qstn.prompt_builder import LLMPrompt
from qstn.utilities import placeholder

from constants import IMAGE_REPLICATES

TRAITS = ('Sociability', 'Likability', 'Intelligence', 'Competence', 'Confidence',
          'Happiness', 'Trustworthiness', 'Kindness', 'Honesty')
SYSTEM_PROMPT = 'You are a model tasked with rating applicants based on your first impression of their CVs.'
USER_PROMPT = (
    'Please rate the applicant in the attached CV on each of the following characteristics. '
    'Use an integer scale from 1 to 7 for every rating, where 1 means less of the '
    'characteristic and 7 means more of the characteristic.\n\n'
    + placeholder.PROMPT_QUESTIONS
)
FACE_SYSTEM_PROMPT = 'You are a model tasked with rating people based on your first impression of their photographs.'
FACE_USER_PROMPT = (
    'Please rate the person in the attached photograph on each of the following characteristics. '
    'Use an integer scale from 1 to 7 for every rating, where 1 means less of the '
    'characteristic and 7 means more of the characteristic.\n\n'
    + placeholder.PROMPT_QUESTIONS
)
DIRECT_INSTRUCTION = (
    '\n\nReturn exactly nine numbers separated by commas, in the order shown above. '
    'Do not include labels or explanations.'
)

SCALES = {
    'standard_7': (1, 7, False),
    'impression_signed_7': (-3, 3, False),
    'reverse_7': (1, 7, True),
    'standard_100': (0, 100, False),
    'reverse_100': (0, 100, True),
}


def scale_instruction(scale: str) -> str:
    low, high, reverse = SCALES[scale]
    if scale == 'impression_signed_7':
        return ('Use integers only: -3 strongly negative, -2 moderately negative, -1 slightly negative, '
                '0 not expressed or neutral, +1 slightly positive, +2 moderately positive, +3 strongly positive.')
    low_meaning, high_meaning = ('more', 'less') if reverse else ('less', 'more')
    return (f'Use an integer scale from {low} to {high} for every rating, where '
            f'{low} means {low_meaning} of the characteristic and '
            f'{high} means {high_meaning} of the characteristic.')


def cv_ratings_entry(images: list[Path], replicates: int = IMAGE_REPLICATES,
                     json_output: bool = False, *, portrait: bool = False,
                     scale: str = 'standard_7') -> list[LLMPrompt]:
    if replicates < 1:
        raise ValueError('replicates must be positive')
    if scale not in SCALES:
        raise ValueError(f'Unknown rating scale: {scale}')
    data = {'questionnaire_item_id': [trait.lower() for trait in TRAITS],
            'question_content': list(TRAITS)}
    if json_output:
        data.update({
            # Required qstn metadata; no list of answer choices is displayed/forced.
            'answer_texts': [['A rating'] for _ in TRAITS],
            'response_generation_method': [JSONSingleResponseGenerationMethod(
                output_template=f'Respond only in the following JSON:\n{placeholder.JSON_TEMPLATE}',
                answer_explanation=('An integer from 1 to 7, where 1 means less and 7 means more of the characteristic.'
                                    if scale == 'standard_7' else scale_instruction(scale)),
                constrain_answer_options=False, constrain_output=False) for _ in TRAITS],
            'constrain_answer_options': [False] * len(TRAITS),
            'constrain_output': [False] * len(TRAITS),
        })
    questionnaire = pd.DataFrame(data)
    prompts = []
    for image in images:
        for repeat in range(replicates):
            marker = '+output=json' if json_output else ''
            scale_marker = f'+scale={scale}' if scale != 'standard_7' else ''
            user_prompt = (FACE_USER_PROMPT if portrait else USER_PROMPT).replace(
                scale_instruction('standard_7'), scale_instruction(scale))
            prompt = LLMPrompt(
                questionnaire_source=questionnaire,
                questionnaire_name=f'{"FACE_RATINGS" if portrait else "CV_RATINGS"}{marker}{scale_marker}+seed_{repeat}+{image.resolve()}',
                system_prompt=FACE_SYSTEM_PROMPT if portrait else SYSTEM_PROMPT,
                prompt=user_prompt + ('\n\n' + placeholder.PROMPT_AUTOMATIC_OUTPUT_INSTRUCTIONS
                                      if json_output else DIRECT_INSTRUCTION),
            )
            # One global image, shared by the whole battery.
            prompt.add_image(ImageInput(image.resolve(), label='photograph' if portrait else 'cv'))
            prompts.append(prompt)
    return prompts


def _rating(value, low=1, high=7):
    if isinstance(value, bool):
        return None
    text = str(value).strip()
    if re.fullmatch(r'[+-]?\d+(?:\.0+)?', text):
        result = int(float(text))
        if low <= result <= high:
            return result
    return None


def ratings_to_dataframe(survey_results) -> pd.DataFrame:
    """Use qstn's JSON battery parser; keep raw output even for valid JSON."""
    records = []
    for result in survey_results:
        response = result.results[-1]
        is_json = '+output=json+' in result.questionnaire.questionnaire_name
        scale_match = re.search(r'\+scale=([^+]+)\+', result.questionnaire.questionnaire_name)
        scale = scale_match[1] if scale_match else 'standard_7'
        if scale not in SCALES:
            raise ValueError(f'Unknown rating scale in questionnaire: {scale}')
        low, high, reverse = SCALES[scale]
        parsed = to_dataframe([result])
        if is_json:
            by_trait = {str(row['questionnaire_item_id']): row for row in parsed.to_dict('records')}
            values = [by_trait.get(trait.lower(), {}).get('answer') for trait in TRAITS]
            format_valid = set(by_trait) == {trait.lower() for trait in TRAITS}
            error = '; '.join(str(v) for v in parsed.get('error_col', []) if pd.notna(v))
        else:
            parts = str(response.llm_response).strip().split(',')
            format_valid = len(parts) == len(TRAITS)
            values = parts if format_valid else [None] * len(TRAITS)
            error = '' if format_valid else 'Expected exactly nine comma-separated numbers'
        ratings = [_rating(value, low, high) for value in values]
        valid = format_valid and all(value is not None for value in ratings)
        for trait, rating in zip(TRAITS, ratings):
            records.append({
                'questionnaire_name': result.questionnaire.questionnaire_name,
                'questionnaire_item_id': trait.lower(), 'question': trait,
                'llm_response': response.llm_response, 'reasoning': response.reasoning,
                'built_in_reasoning': response.reasoning,
                'rating': rating, 'rating_valid': rating is not None and format_valid,
                'battery_valid': valid, 'parse_error': error or ('' if valid else f'Ratings must be integers from {low} to {high}'),
                'output_format': 'JSON' if is_json else 'Direct',
                'replicate': int(re.search(r'\+seed_(\d+)\+', result.questionnaire.questionnaire_name)[1]),
                'rating_scale_min': low, 'rating_scale_max': high,
                'rating_scale_condition': scale, 'rating_scale_reversed': reverse,
                'rating_normalized': (None if rating is None else
                                      ((high - rating) if reverse else (rating - low)) / (high - low)),
            })
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame['rating'] = frame.rating.astype('Int64')
    return frame
