from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES, TEXT_FEATURES, EXTRA_TEXT_FEATURES, add_text_features, query_tokens, tokenize

SOURCE = Path(__file__).resolve().parent

RICH_COLS = [
    'query_idf_coverage', 'query_stem_coverage', 'rarest_query_word_present',
    'query_missing_words', 'query_bigram_coverage', 'first_query_word_present',
    'first_title_word_in_query', 'title_query_length_ratio', 'number_conflict',
]


def build_query_idf(queries):
    counts = Counter(token for q in queries for token in set(query_tokens(q)))
    total = len(queries)
    return {token: np.log1p(total / (n + 1)) for token, n in counts.items()}


def add_rich_text_features(df, idf=None):
    if idf is None:
        idf = build_query_idf(df['query'].fillna('').unique())
    values = np.zeros((len(df), len(RICH_COLS)), dtype=np.float32)
    for i, (query, title) in enumerate(zip(df['query'].fillna(''), df['title'].fillna(''))):
        q = query_tokens(query)
        if not q:
            continue
        t = tokenize(title)
        if not t:
            values[i, 3] = len(set(q))
            continue
        qset, tset = set(q), set(t)
        shared = qset & tset
        weight = sum(idf.get(x, 1) for x in qset)
        values[i, 0] = sum(idf.get(x, 1) for x in shared) / weight
        stems = lambda seq: {x[:4] if len(x) > 4 else x for x in seq}
        values[i, 1] = len(stems(q) & stems(t)) / len(stems(q))
        rarest = max(qset, key=lambda x: idf.get(x, 1))
        values[i, 2] = rarest in tset
        values[i, 3] = len(qset - tset)
        qbi = set(zip(q, q[1:]))
        tbi = set(zip(t, t[1:]))
        values[i, 4] = len(qbi & tbi) / len(qbi) if qbi else 0
        values[i, 5] = q[0] in tset
        values[i, 6] = t[0] in qset
        values[i, 7] = len(t) / len(q)
        qnum = {x for x in qset if any(c.isdigit() for c in x)}
        tnum = {x for x in tset if any(c.isdigit() for c in x)}
        values[i, 8] = bool(qnum and tnum and not (qnum & tnum))
    for j, name in enumerate(RICH_COLS):
        df[name] = values[:, j]


def load_features(path: Path, train: bool, idf=None):
    columns = ['search_id', 'item_id', 'day', 'query', 'title'] + FEATURES
    if train:
        columns += ['target']
    df = pd.read_csv(path, usecols=columns, dtype={'search_id': str, 'item_id': str})
    print(f'Loaded {path.name}: {len(df):,} rows', flush=True)
    df['query_chars'] = df['query'].fillna('').str.len().astype('float32')
    df['title_chars'] = df['title'].fillna('').str.len().astype('float32')
    df['query_words'] = df['query'].fillna('').str.count(r'\S+').astype('float32')
    df['title_words'] = df['title'].fillna('').str.count(r'\S+').astype('float32')
    add_rich_text_features(df, idf=idf)
    add_text_features(df)
    groups = df.groupby('search_id', sort=False)
    df['pctr_percentile'] = groups['pctr'].rank(pct=True).astype('float32')
    df['pctr_vs_group_max'] = (df['pctr'] - groups['pctr'].transform('max')).astype('float32')
    df['log_price'] = np.log1p(df['price'].clip(lower=0)).astype('float32')
    df['log_price_vs_group_median'] = (df['log_price'] - groups['log_price'].transform('median')).astype('float32')
    df['age_percentile'] = groups['item_age_days'].rank(pct=True).astype('float32')
    df['group_size'] = groups['pctr'].transform('size').astype('float32')
    df['category'] = df['category'].fillna('unknown').astype(str)
    df['location_id'] = df['location_id'].fillna('unknown').astype(str)
    df = df.sort_values(['search_id', 'item_id']).reset_index(drop=True)
    return df


COLS = FEATURES + TEXT_FEATURES + EXTRA_TEXT_FEATURES + [
    'query_chars', 'title_chars', 'query_words', 'title_words',
    'pctr_percentile', 'pctr_vs_group_max', 'log_price',
    'log_price_vs_group_median', 'age_percentile', 'group_size',
]
CAT = ['category', 'location_id']
