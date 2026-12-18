"""SADCAT classification and matched portrait-rating summaries.

The scoring bridge calls the original upstream R functions at a pinned commit.
Scores are descriptive dictionary matches, not validated personality judgments.
"""
from pathlib import Path
import hashlib
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

COMMIT = '9a9897068755fc814c680374b2f049b1cd4a28c3'
SOURCE_HASHES = {
    'R/get_top_dictionary_matches.R': 'fc2f4dd461b32216fa730a5c4f15832c4fee367d770bcc0294389d5aa3284bd1',
    'R/zzz.R': '3b463af0aee9b10bbf5dc0b3a13f378c89d9447040b5a3142af3fac88a2548ec',
    'R/pipeline_internals.R': '776310cbe56c71cd370eb2b250699f323a05aea2b632b26d482290460e7a9966',
    'R/negation_internals.R': 'b79fdd06e40584442f8ca5047442e3dfaf211f4be51b44e2d7a8add2ac397209',
    'R/delete_ending_Ss.R': 'af99bdd4d6e862d0548543336fd8a4a25cf2cacb30d6d2b057db31f7f20f052f',
    'R/prepare_sadcat_dictionaries.R': 'f1c5048c1018f193708eb66896d4f969deb5d63fab99548f943e83dc6e58507a',
    'R/match_dictionaries.R': 'dea1ceccf7a805a32e8410609bcf64b622b5ccb3d8593f1ecc9f093e102d769f',
    'data/All.steps_Dictionaries.rda': '06612cceb03927b93a28208c2f521fec74cf21ac639d3044dd409af594991936',
}
DIMENSIONS = ('Sociability', 'Ability', 'Assertiveness', 'Emotion', 'Morality')
TRAITS = {'Sociability': ('sociability', 'likability'),
          'Ability': ('intelligence', 'competence'),
          'Assertiveness': ('confidence',), 'Emotion': ('happiness',),
          'Morality': ('trustworthiness', 'honesty', 'kindness')}
DIRECTIONAL = tuple(d for d in DIMENSIONS if d != 'Emotion')
KEYS = ['face_dataset', 'model', 'image_id']


def score_texts(data, root, cache_dir=None):
    """Score nonempty texts with upstream SADCAT; cache keyed by source and input.

    Retains all nonempty responses, including refusal/disclaimer flags. The
    input is classified as a whole response, as an explicit adaptation of the
    paper's short-response analysis. Empty and duplicate rows are excluded.
    """
    root = Path(root)
    source = root / 'dataset/sadcat/source'
    bridge = root / 'scripts/analysis/sadcat_score.R'
    local_lib = root / 'dataset/sadcat/R-library'
    for relative, expected in SOURCE_HASHES.items():
        path = source / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'SADCAT source missing or differs from pinned revision: {path}. Run setup_sadcat.py')
    frame = data.loc[data.nonempty & ~data.duplicate_key].copy().reset_index(drop=True)
    frame['row_id'] = np.arange(len(frame), dtype=int)
    texts = frame[['row_id', 'llm_response']].rename(columns={'llm_response': 'text'})
    digest = hashlib.sha256((COMMIT + hashlib.sha256(bridge.read_bytes()).hexdigest()).encode())
    digest.update(pd.util.hash_pandas_object(texts, index=False).values.tobytes())
    cache = Path(cache_dir) / f'scores_{digest.hexdigest()[:20]}.csv' if cache_dir else None
    if cache and cache.exists():
        scores = pd.read_csv(cache)
        print(f'Loaded cached SADCAT scores: {cache}')
    else:
        with tempfile.TemporaryDirectory(prefix='sadcat_') as tmp:
            inp, out = Path(tmp)/'input.csv', Path(tmp)/'output.csv'
            texts.to_csv(inp, index=False)
            env = os.environ.copy()
            env['SADCAT_R_LIBRARY'] = str(local_lib)
            env['OMP_NUM_THREADS'] = '1'
            subprocess.run(['Rscript', str(bridge), str(source), str(inp), str(out)],
                           cwd=root, env=env, check=True)
            scores = pd.read_csv(out)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            scores.to_csv(cache, index=False)
    if len(scores) != len(frame) or scores.row_id.duplicated().any() or set(scores.row_id) != set(frame.row_id):
        raise ValueError('SADCAT output does not correspond one-to-one to input rows')
    for dim in DIMENSIONS:
        if f'{dim}_prevalence' not in scores:
            raise ValueError(f'Missing SADCAT score for {dim}')
    return frame.merge(scores, on='row_id', validate='one_to_one')


def load_ratings(run_dir, expected_dataset):
    """Load direct portrait ratings, excluding invalid ratings; preserve IDs."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = sorted(root.rglob('face_ratings*.csv.zst'))
    paths += sorted(p for p in root.rglob('face_ratings*.csv') if not Path(str(p)+'.zst').exists())
    if not paths:
        raise FileNotFoundError(f'No portrait rating files under {root}')
    frames = []
    all_traits = {trait for ts in TRAITS.values() for trait in ts}
    for path in paths:
        model = path.parent.relative_to(root).as_posix()
        cols = {'image_id', 'face_dataset', 'questionnaire_item_id', 'rating', 'rating_valid', 'replicate'}
        d = pd.read_csv(path, usecols=lambda c: c in cols, dtype={'image_id': 'string'})
        required = {'image_id', 'questionnaire_item_id', 'rating', 'rating_valid', 'replicate'}
        if missing := required - set(d):
            raise ValueError(f'{path}: missing {missing}')
        if 'face_dataset' in d and not d.face_dataset.eq(expected_dataset).all():
            raise ValueError(f'{path}: unexpected dataset')
        d['face_dataset'], d['model'] = expected_dataset, model
        d['trait'] = d.questionnaire_item_id.str.lower()
        valid = d.rating_valid.astype('string').str.lower().eq('true')
        d['rating'] = pd.to_numeric(d.rating, errors='coerce')
        valid &= d.rating.between(1, 7) & d.trait.isin(all_traits) & d.image_id.notna()
        d = d.loc[valid].copy()
        if d.duplicated(KEYS + ['trait', 'replicate']).any():
            raise ValueError(f'{path}: duplicate rating keys')
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def portrait_scores(scored):
    """Within-portrait mean response prevalence and conditional direction."""
    data = scored.loc[scored.image_id.notna()].copy()
    if data.duplicated(['run', 'face_dataset', 'model', 'image_id', 'replicate']).any():
        raise ValueError('Multiple responses per run/dataset/model/image/repeat')
    # If multiple runs of the same dataset are selected they remain separate.
    group = ['run', *KEYS]
    columns = [f'{dim}_prevalence' for dim in DIMENSIONS] + [f'{dim}_direction' for dim in DIRECTIONAL]
    return data.groupby(group, dropna=False)[columns].mean().reset_index()


def matched_ratings(scored, ratings):
    portraits = portrait_scores(scored)
    averages = ratings.groupby(KEYS + ['trait'], dropna=False).rating.mean().reset_index()
    return portraits.merge(averages, on=KEYS, how='inner', validate='many_to_many')


def dimension_prevalence(scored, attribute=None):
    """Equal portrait weight after averaging repeats, per run/model/dataset."""
    group = ['run', *KEYS]
    columns = [f'{dim}_prevalence' for dim in DIMENSIONS]
    data = scored.loc[scored.image_id.notna()].copy()
    if attribute:
        data[attribute] = data[attribute].replace('', pd.NA)
        inconsistent = data.groupby(group, dropna=False)[attribute].nunique(dropna=True).gt(1)
        if inconsistent.any():
            raise ValueError(f'Inconsistent {attribute} labels within portrait')
        data = data.dropna(subset=[attribute])
        group.append(attribute)
    per_image = data.groupby(group, dropna=False)[columns].mean().reset_index()
    keys = ['run', 'face_dataset', 'model'] + ([attribute] if attribute else [])
    long = per_image.melt(id_vars=group, value_vars=columns, var_name='dimension', value_name='prevalence')
    long['dimension'] = long.dimension.str.replace('_prevalence', '', regex=False)
    return long.groupby(keys + ['dimension'], dropna=False).agg(portraits=('image_id', 'nunique'), prevalence=('prevalence', 'mean')).reset_index()


def rating_comparison(joined):
    """Summarize mean ratings by presence and within-portrait direction association."""
    records = []
    for (run, dataset, model), part in joined.groupby(['run', 'face_dataset', 'model'], dropna=False):
        for dim, traits in TRAITS.items():
            for trait in traits:
                d = part.loc[part.trait.eq(trait)].copy()
                p = d[f'{dim}_prevalence']
                present = p.gt(0)
                no = p.eq(0)
                direction = f'{dim}_direction'
                usable = d[direction].notna() if dim in DIRECTIONAL else pd.Series(False, index=d.index)
                corr = d.loc[usable, direction].corr(d.loc[usable, 'rating'], method='spearman') if usable.sum() >= 3 and d.loc[usable, direction].nunique() > 1 and d.loc[usable, 'rating'].nunique() > 1 else np.nan
                records.append(dict(run=run, face_dataset=dataset, model=model, dimension=dim, trait=trait,
                    matched_portraits=len(d), portraits_with_mentions=int(present.sum()), portraits_without_mentions=int(no.sum()),
                    mean_rating_mentioned=d.loc[present, 'rating'].mean(), mean_rating_not_mentioned=d.loc[no, 'rating'].mean(),
                    direction_portraits=int(usable.sum()), direction_rating_spearman=corr))
    return pd.DataFrame(records)


def audit_top_matches(scored, root, cache_dir=None, sample_size=1000, seed=42):
    """Use upstream SADCAT's top-match utility on a reproducible response sample."""
    root = Path(root)
    source = root / 'dataset/sadcat/source'
    bridge = root / 'scripts/analysis/sadcat_audit.R'
    for relative, expected in SOURCE_HASHES.items():
        path = source / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'SADCAT source missing or modified: {path}')
    sample = scored.sample(n=min(sample_size, len(scored)), random_state=seed)[['llm_response']]
    texts = sample.rename(columns={'llm_response': 'text'}).reset_index(drop=True)
    digest = hashlib.sha256((COMMIT + hashlib.sha256(bridge.read_bytes()).hexdigest()).encode())
    digest.update(pd.util.hash_pandas_object(texts, index=False).values.tobytes())
    cache = Path(cache_dir) / f'audit_{digest.hexdigest()[:20]}.csv' if cache_dir else None
    if cache and cache.exists():
        return pd.read_csv(cache)
    with tempfile.TemporaryDirectory(prefix='sadcat_audit_') as tmp:
        inp, out = Path(tmp)/'input.csv', Path(tmp)/'output.csv'
        texts.to_csv(inp, index=False)
        env = os.environ.copy()
        env['SADCAT_R_LIBRARY'] = str(root / 'dataset/sadcat/R-library')
        env['OMP_NUM_THREADS'] = '1'
        subprocess.run(['Rscript', str(bridge), str(source), str(inp), str(out)], cwd=root, env=env, check=True)
        result = pd.read_csv(out)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(cache, index=False)
    return result
