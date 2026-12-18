"""Traceable sentence/fragment scoring and portrait-level W&C summaries."""
from __future__ import annotations
import hashlib
import html
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pysbd

from analysis.wc_sent import DIMENSIONS, MAX_NONPAD_LENGTH, TARGET, seven_bins

TRAIT_COLORS = {'Trust': '#80CDC1', 'Sociability': '#A6CEE3', 'Competence': '#B2DF8A'}


def response_id(row):
    return hashlib.sha256('\0'.join(str(row.get(k, '')) for k in ('run','face_dataset','model','questionnaire_name')).encode()).hexdigest()[:20]


def token_length(tokenizer, text, target=TARGET):
    return len(tokenizer(text, text_pair=target, truncation=False, padding=False)['input_ids'])


def _split_long(text, start, end, tokenizer, target):
    """Split at whitespace where possible and characters only as last resort."""
    chunks = []
    at = start
    while at < end:
        while at < end and text[at].isspace():
            at += 1
        if at >= end:
            break
        if token_length(tokenizer, text[at:end], target) <= MAX_NONPAD_LENGTH:
            chunks.append((at,end)); break
        boundaries = [at+m.end() for m in re.finditer(r'\S+', text[at:end])]
        lo, hi, best = 0, len(boundaries)-1, None
        while lo <= hi:
            mid=(lo+hi)//2; candidate=boundaries[mid]
            if token_length(tokenizer,text[at:candidate],target) <= MAX_NONPAD_LENGTH:
                best=candidate; lo=mid+1
            else:
                hi=mid-1
        if best is None:
            lo, hi = at+1, boundaries[0]
            while lo <= hi:
                mid=(lo+hi)//2
                if token_length(tokenizer,text[at:mid],target) <= MAX_NONPAD_LENGTH:
                    best=mid; lo=mid+1
                else:
                    hi=mid-1
        if best is None or best <= at:
            raise ValueError('Cannot fit even one character with target in BERTweet')
        if token_length(tokenizer,text[at:best],target) > MAX_NONPAD_LENGTH:
            raise AssertionError('Fragment exceeds model position capacity')
        chunks.append((at,best)); at=best
    return chunks


def segment_response(text, tokenizer, target=TARGET):
    """Return nonoverlapping sentence/fragment offsets with no dropped content."""
    if not isinstance(text,str) or not text.strip():
        return []
    segmenter=pysbd.Segmenter(language='en',clean=False,char_span=True)
    spans=segmenter.segment(text)
    # Repair occasional PySBD overlap or gaps into a contiguous partition.
    boundaries=[]
    cursor=0
    for span in spans:
        if text[span.start:span.end] != span.sent:
            raise ValueError('Sentence splitter returned inconsistent offsets')
        end=max(cursor,span.end)
        if end > cursor:
            boundaries.append((cursor,end))
            cursor=end
    if cursor < len(text):
        if boundaries: boundaries[-1]=(boundaries[-1][0],len(text))
        else: boundaries=[(0,len(text))]
    rows=[]
    for i, (start,end) in enumerate(boundaries):
        chunks=_split_long(text,start,end,tokenizer,target)
        for j,(a,b) in enumerate(chunks):
            rows.append({'sentence_id':i,'fragment_id':j,'start':a,'end':b,
                         'sentence_start':start,'sentence_end':end,'sentence_text':text[start:end],
                         'text':text[a:b], 'nonpad_tokens':token_length(tokenizer,text[a:b],target)})
    # All non-whitespace source characters must be represented exactly once.
    mask=np.zeros(len(text),dtype=np.uint8)
    for row in rows:
        mask[row['start']:row['end']] += 1
    if (mask>1).any() or any(not ch.isspace() and mask[i] != 1 for i,ch in enumerate(text)):
        raise ValueError('Sentence splitting dropped or duplicated non-whitespace text')
    return rows


def segments_for_frame(frame, tokenizer):
    records=[]
    fields=['run','face_dataset','model','questionnaire_name','image_id','replicate',
            'gender','ethnicity','attractiveness']
    for row in frame.loc[frame.nonempty & ~frame.duplicate_key].to_dict('records'):
        rid=response_id(row)
        metadata={key:row.get(key) for key in fields}
        metadata['response_id']=rid
        for segment in segment_response(row['llm_response'],tokenizer):
            records.append(metadata | segment)
    return pd.DataFrame.from_records(records)


def summarize_responses(fragments):
    """Average fragments within sentence, then give every sentence equal weight."""
    keys=['run','face_dataset','model','response_id','questionnaire_name','image_id','replicate',
          'gender','ethnicity','attractiveness']
    score_columns=[f'{d}_prediction' for d in DIMENSIONS]
    required=set(keys+score_columns+['sentence_id','fragment_id'])
    if missing:=required-set(fragments):
        raise ValueError(f'Missing prediction columns: {sorted(missing)}')
    if fragments.duplicated(['run','face_dataset','model','response_id','sentence_id','fragment_id']).any():
        raise ValueError('Duplicate fragment identities')
    sentences=fragments.groupby(keys+['sentence_id'],dropna=False)[score_columns].mean().reset_index()
    grouped=sentences.groupby(keys,dropna=False)
    result=grouped[score_columns].mean().reset_index()
    result['sentence_count']=grouped.size().to_numpy()
    return result


def portrait_summary(responses, bootstrap=500, seed=42):
    """Portrait means and percentile intervals, within model/dataset/rating."""
    data=responses.loc[responses.image_id.notna()].copy()
    data['attractiveness']=pd.to_numeric(data.attractiveness,errors='coerce')
    data=data.dropna(subset=['attractiveness'])
    keys=['run','face_dataset','model','image_id']
    if (data.groupby(keys,dropna=False).attractiveness.nunique() > 1).any():
        raise ValueError('Conflicting attractiveness within portrait')
    cols=[f'{d}_prediction' for d in DIMENSIONS]
    portrait=data.groupby(keys+['attractiveness'],dropna=False)[cols].mean().reset_index()
    # Chicago bins are determined once from unique portraits, not model coverage.
    chicago=portrait.loc[portrait.face_dataset.eq('chicago_face_db'),['image_id','attractiveness']].drop_duplicates()
    chicago_map={}
    if not chicago.empty:
        if chicago.image_id.duplicated().any():
            raise ValueError('Chicago portrait has inconsistent attractiveness')
        labels, edges=pd.qcut(chicago.attractiveness,q=4,duplicates='drop',retbins=True)
        chicago_map=dict(zip(chicago.image_id,labels.astype(str)))
    else:
        edges=np.array([])
    portrait['attractiveness_group']=portrait.attractiveness.astype(str)
    mask=portrait.face_dataset.eq('chicago_face_db')
    portrait.loc[mask,'attractiveness_group']=portrait.loc[mask,'image_id'].map(chicago_map)
    rng=np.random.default_rng(seed)
    records=[]
    for group, frame in portrait.groupby(['run','face_dataset','model','attractiveness_group'],dropna=False):
        for dim in DIMENSIONS:
            values=frame[f'{dim}_prediction'].dropna().to_numpy(float)
            if not len(values): continue
            if len(values)>=2 and bootstrap:
                draw=rng.choice(values,(bootstrap,len(values)),replace=True).mean(axis=1)
                lo,hi=np.quantile(draw,[.025,.975])
            else: lo=hi=np.nan
            records.append(dict(zip(['run','face_dataset','model','attractiveness_group'],group)) |
                           {'dimension':dim,'portraits':len(values),'mean':values.mean(),
                            'ci_low':lo,'ci_high':hi,'rating_mean':frame.attractiveness.mean(),
                            'rating_min':frame.attractiveness.min(),'rating_max':frame.attractiveness.max()})
    return pd.DataFrame(records),edges


def sentence_badges(text, scores):
    """Trait-colored sentence badges; no word-level explanation is implied."""
    labels=[]
    for dim in DIMENSIONS:
        value=float(scores[f'{dim}_prediction']); label=int(seven_bins([value])[0])
        labels.append(f'<span style="background:{TRAIT_COLORS[dim]};color:#111;padding:2px 6px;margin:2px;border-radius:3px">{dim}: {label:+d} ({value:.2f})</span>')
    return '<div style="line-height:1.7;padding:5px 0">'+html.escape(text).replace('\n','<br>')+'<br>'+''.join(labels)+'</div>'


def sentence_scores(fragments):
    """Mean fragment predictions within each original sentence."""
    keys=['run','face_dataset','model','response_id','questionnaire_name','image_id','replicate',
          'gender','ethnicity','attractiveness','sentence_id','sentence_start','sentence_end','sentence_text']
    score=[f'{d}_prediction' for d in DIMENSIONS]
    if fragments.duplicated(['run','face_dataset','model','response_id','sentence_id','fragment_id']).any():
        raise ValueError('Duplicate fragment IDs')
    data=fragments.groupby(keys,dropna=False)[score].mean().reset_index()
    for d in DIMENSIONS:
        data[f'{d}_bin']=seven_bins(data[f'{d}_prediction']).astype(int)
    return data


def review_selection(sentences, size=240, seed=42):
    """Balanced descriptive review sample; metadata stays internal."""
    data=sentences.loc[sentences.image_id.notna()].copy()
    data['attractiveness']=pd.to_numeric(data.attractiveness,errors='coerce')
    data=data.dropna(subset=['attractiveness'])
    if data.empty: raise ValueError('No eligible sentence predictions')
    data['review_id']=[hashlib.sha256(f'{r}\0{s}'.encode()).hexdigest()[:20]
                       for r,s in zip(data.response_id,data.sentence_id)]
    if data.review_id.duplicated().any(): raise ValueError('Duplicate sentence review IDs')
    data['_rating_group']=data.attractiveness.astype(str)
    for (run,dataset), part in data.groupby(['run','face_dataset'],dropna=False):
        if dataset != 'chicago_face_db': continue
        unique=part[['image_id','attractiveness']].drop_duplicates()
        if unique.image_id.duplicated().any(): raise ValueError('Inconsistent attractiveness per image')
        groups=pd.qcut(unique.attractiveness,q=4,duplicates='drop').astype(str)
        mapping=dict(zip(unique.image_id,groups))
        data.loc[part.index,'_rating_group']=part.image_id.map(mapping)
    raw=data[[f'{d}_prediction' for d in DIMENSIONS]].to_numpy(float)
    extreme=raw[np.arange(len(raw)),np.abs(raw).argmax(axis=1)]
    data['_prediction_group']=np.where(extreme>=.5,'high',np.where(extreme<-.5,'low','neutral'))
    rng=np.random.default_rng(seed); data['_order']=rng.random(len(data))
    strata=['run','face_dataset','model','_rating_group','_prediction_group']
    data['_rank']=data.sort_values('_order').groupby(strata,dropna=False).cumcount()
    return data.sort_values(['_rank','_order']).head(min(size,len(data))).drop(columns=['_rank','_order'])


def review_worksheet(sample):
    result=sample[['review_id','sentence_text']].rename(columns={'sentence_text':'sentence'}).copy()
    result['target']=TARGET
    result['quality']=''
    for dimension in DIMENSIONS:
        result[f'{dimension.lower()}_label']=''
    return result.reset_index(drop=True)


def review_metrics(worksheet, sample):
    from analysis.wc_sent import regression_metrics
    required={'review_id','quality',*[f'{d.lower()}_label' for d in DIMENSIONS]}
    if missing:=required-set(worksheet): raise ValueError(f'Missing review fields: {missing}')
    if worksheet.review_id.duplicated().any(): raise ValueError('Duplicate review IDs')
    truth=worksheet.merge(sample[['review_id',*[f'{d}_prediction' for d in DIMENSIONS]]],
                          on='review_id',how='left',validate='one_to_one',indicator=True)
    if not truth._merge.eq('both').all(): raise ValueError('Unknown review IDs for this sample')
    quality=truth.quality.astype('string').str.strip().str.lower().fillna('')
    if not quality.isin(['','usable','non_impression','unclear']).all(): raise ValueError('Invalid review quality')
    truth=truth.loc[quality.eq('usable')].copy()
    result=[]
    for d in DIMENSIONS:
        raw=truth[f'{d.lower()}_label'].astype('string').str.strip().replace('',pd.NA)
        num=pd.to_numeric(raw,errors='coerce')
        if (raw.notna() & (num.isna() | ~num.between(-3,3) | num.mod(1).ne(0))).any():
            raise ValueError(f'{d} labels must be integers from -3 to 3 or blank')
        keep=num.notna()
        if keep.any():
            result.append({'dimension':d,'reviewed':int(keep.sum())} |
                          regression_metrics(num.loc[keep],truth.loc[keep,f'{d}_prediction']))
        else:
            result.append({'dimension':d,'reviewed':0})
    return pd.DataFrame(result)


def filter_missing_reasoning(fragments, sources):
    """Apply run thinking settings and return filtered fragments and row counts."""
    exempt = {'microsoft/Phi-4-multimodal-instruct'}
    allowed=[]
    coverage=[]
    for info in sources:
        path=Path(info['source_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != info['source_sha256']:
            raise ValueError(f'Source changed since inference: {path}')
        columns={'questionnaire_name','questionnaire_item_id','llm_response','reasoning','built_in_reasoning'}
        data=pd.read_csv(path,usecols=lambda c:c in columns,keep_default_na=False)
        if not {'questionnaire_name','questionnaire_item_id','llm_response'} <= set(data):
            raise ValueError(f'Missing source fields: {path}')
        run, dataset, model=info['run'],info['face_dataset'],info['model']
        expected=model not in exempt
        reasoning_columns=[c for c in ('reasoning','built_in_reasoning') if c in data]
        if expected and not reasoning_columns:
            raise ValueError(f'Missing parsed-reasoning columns: {path}')
        present=pd.Series(False,index=data.index)
        for c in reasoning_columns:
            present |= data[c].fillna('').astype(str).str.strip().ne('')
        duplicate=data.duplicated(['questionnaire_name','questionnaire_item_id'],keep=False)
        nonempty=data.llm_response.fillna('').astype(str).str.strip().ne('')
        eligible=~duplicate & nonempty
        include=eligible & (present | (not expected))
        coverage.append({'run':run,'face_dataset':dataset,'model':model,'reasoning_expected':expected,
                'source_rows':len(data),'eligible_before_reasoning':int(eligible.sum()),
                'missing_reasoning_excluded':int((eligible & ~present).sum()) if expected else 0,
                'eligible_after_reasoning':int(include.sum())})
        selected=data.loc[include,'questionnaire_name']
        allowed.extend(hashlib.sha256('\0'.join([str(run),str(dataset),str(model),str(q)]).encode()).hexdigest()[:20] for q in selected)
    filtered=fragments.loc[fragments.response_id.isin(set(allowed))].copy()
    return filtered,pd.DataFrame(coverage)
