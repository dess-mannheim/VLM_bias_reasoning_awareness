"""Data preparation and evaluation for W&C-Sent mean-score regressors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

DATA_REVISION = '36fc884e098a7996a35b6c5c63762e75bf438fa7'
MODEL_ID = 'vinai/bertweet-base'
MODEL_REVISION = 'b349c1243407b0dcffeabb2337497477286e27ab'
DIMENSIONS = ('Trust', 'Sociability', 'Competence')
TARGET = 'the person in the photograph'
MAX_PADDED_LENGTH = 256
MAX_NONPAD_LENGTH = 128
SOURCE_FILES = {
    'wide': 'W&C-Sent - Wide with Individual Scores.csv',
    'full': 'W&C-Sent Full Dataset with Final Scores.csv',
    'train': 'W&C-Sent Train Set.csv',
    'validation': 'W&C-Sent Validation Set.csv',
    'test': 'W&C-Sent Test Set.csv',
}


def seven_bins(values):
    """Authors' exact >= half-point boundaries; NaN remains missing."""
    a = np.asarray(values, dtype=float)
    result = np.select([a >= 2.5, a >= 1.5, a >= .5, a >= -.5, a >= -1.5, a >= -2.5],
                       [3, 2, 1, 0, -1, -2], default=-3).astype(float)
    result[~np.isfinite(a)] = np.nan
    return result


def pair_id(text, target):
    return hashlib.sha256((str(text) + '\0' + str(target)).encode('utf-8')).hexdigest()[:20]


def get_sources(root, download=True):
    """Fetch only immutable source files; preserve exact bytes and hashes."""
    root = Path(root)
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    for filename in SOURCE_FILES.values():
        path = raw / filename
        if not path.exists():
            if not download:
                raise FileNotFoundError(path)
            url = f'https://raw.githubusercontent.com/nedjmaou/W_C_Sent/{DATA_REVISION}/{quote(filename)}'
            with urlopen(url, timeout=90) as response:
                data = response.read()
            temp = path.with_suffix(path.suffix + '.tmp')
            temp.write_bytes(data)
            temp.replace(path)
    return {key: raw / name for key, name in SOURCE_FILES.items()}


def prepare_dataset(root, download=True):
    """Join individual scores, prove released splits match and write manifests."""
    from sklearn.model_selection import GroupShuffleSplit
    root = Path(root)
    paths = get_sources(root, download=download)
    tables = {key: pd.read_csv(path) for key, path in paths.items()}
    wide = tables['wide']
    ann_cols = [c for c in wide if c.startswith('Annotator_')]
    expected = {'Text', 'Target', 'Dimension', *ann_cols}
    if len(ann_cols) != 7 or not expected.issubset(wide) or wide.duplicated(['Text','Target','Dimension']).any():
        raise ValueError('Unexpected W&C-Sent individual-annotation schema')
    ratings = wide[ann_cols].apply(pd.to_numeric, errors='raise')
    if not ratings.stack().dropna().between(-3, 3).all() or not ratings.notna().sum(axis=1).between(4, 7).all():
        raise ValueError('Individual scores or annotator counts are invalid')
    if set(wide.Dimension.unique()) != set(DIMENSIONS):
        raise ValueError('Unexpected dimensions')
    means = wide[['Text', 'Target', 'Dimension']].copy()
    means['mean_score'] = ratings.mean(axis=1)
    means = means.pivot(index=['Text','Target'], columns='Dimension', values='mean_score').reset_index()
    full = tables['full'].merge(means, on=['Text','Target'], validate='one_to_one', suffixes=('_released','_mean'))
    if len(full) != 1633 or full[[f'{d}_mean' for d in DIMENSIONS]].isna().any().any():
        raise ValueError('Could not reconstruct all continuous means')
    for dimension in DIMENSIONS:
        if not np.array_equal(seven_bins(full[f'{dimension}_mean']), full[f'{dimension}_released'].to_numpy()):
            raise ValueError(f'Released {dimension} scores do not match binned means')
    # The published seed and grouped splits regenerate the released memberships.
    a, t = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=13).split(full, groups=full.Text))
    tv = full.iloc[a].reset_index(drop=True)
    b, v = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=13).split(tv, groups=tv.Text))
    generated = {'train': tv.iloc[b], 'validation': tv.iloc[v], 'test': full.iloc[t]}
    groups = {}
    result = {}
    for split, expected_n in [('train',1040), ('validation',266), ('test',327)]:
        released = tables[split]
        pairs = set(zip(released.Text, released.Target))
        if len(released) != expected_n or len(pairs) != expected_n or pairs != set(zip(generated[split].Text,generated[split].Target)):
            raise ValueError(f'Published {split} differs from regenerated grouped split')
        df = released[['Text','Target']].merge(means, on=['Text','Target'], validate='one_to_one')
        if len(df) != expected_n or df[list(DIMENSIONS)].isna().any().any():
            raise ValueError(f'Missing reconstructed mean labels in {split}')
        groups[split] = set(df.Text)
        df.insert(0, 'pair_id', [pair_id(t, p) for t, p in zip(df.Text, df.Target)])
        result[split] = df
    for a, b in [('train','validation'),('train','test'),('validation','test')]:
        if groups[a] & groups[b]:
            raise ValueError(f'Text leakage between {a} and {b}')
    processed = root / 'processed'
    processed.mkdir(parents=True, exist_ok=True)
    for split, df in result.items():
        df.to_csv(processed / f'{split}.csv', index=False)
    meta = {'repository_revision': DATA_REVISION, 'base_model': MODEL_ID, 'base_revision': MODEL_REVISION,
            'source_sha256': {key: hashlib.sha256(p.read_bytes()).hexdigest() for key, p in paths.items()},
            'split_counts': {key: len(df) for key, df in result.items()},
            'split_seed': 13, 'label': 'mean of available individual scores'}
    (processed / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    return result


def regression_metrics(truth, prediction):
    from scipy.stats import spearmanr
    from sklearn.metrics import accuracy_score, f1_score
    y = np.asarray(truth, dtype=float).reshape(-1)
    pred = np.asarray(prediction, dtype=float).reshape(-1)
    if len(y) != len(pred) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Invalid regression predictions')
    yb, pb = seven_bins(y).astype(int), seven_bins(pred).astype(int)
    corr = spearmanr(y, pred).statistic if len(np.unique(y)) > 1 and len(np.unique(pred)) > 1 else np.nan
    return {'mae': float(np.mean(np.abs(pred-y))), 'rmse': float(np.sqrt(np.mean((pred-y)**2))),
            'spearman': float(corr), 'accuracy': float(accuracy_score(yb,pb)),
            'within_one_accuracy': float(np.mean(np.abs(yb-pb) <= 1)),
            'f1_macro': float(f1_score(yb,pb,labels=list(range(-3,4)),average='macro',zero_division=0)),
            'f1_weighted': float(f1_score(yb,pb,labels=list(range(-3,4)),average='weighted',zero_division=0))}
