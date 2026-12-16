import argparse
import gc
import time
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker, Pool

from avito_features import CAT, COLS, RICH_COLS, SOURCE, build_query_idf, load_features
from metrics import ndcg_at_10


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--validation-day', type=int, default=4)
    p.add_argument('--full', action='store_true', help='Train on all days and predict test.')
    p.add_argument('--model-output', type=Path, default=Path('outputs/avito_catboost_v2.cbm'))
    p.add_argument('--prediction-output', type=Path, default=Path('outputs/avito_submission_v2.csv'))
    p.add_argument('--output', type=Path, default=Path('work/avito_listwise_validation.csv.gz'))
    args = p.parse_args()
    start = time.time()
    idf = None
    if args.full:
        queries = pd.read_csv(SOURCE / 'train.csv.gz', usecols=['query'])['query'].fillna('').unique()
        idf = build_query_idf(queries)
    df = load_features(SOURCE / 'train.csv.gz', True, idf=idf)
    train = df if args.full else df.loc[df.day < args.validation_day]
    valid = None if args.full else df.loc[df.day == args.validation_day]
    if not args.full and (train.empty or valid.empty):
        raise ValueError('Validation needs earlier training days and rows on the selected day.')
    train = train.loc[train.groupby('search_id', sort=False).target.transform('max').gt(0)]
    columns = COLS + RICH_COLS
    print(f'Training YetiRank on {len(train):,} rows', flush=True)
    model = CatBoostRanker(
        loss_function='YetiRank', iterations=450, depth=7,
        learning_rate=.055, l2_leaf_reg=6, random_seed=42,
        thread_count=6, allow_writing_files=False, verbose=100,
    )
    model.fit(Pool(train[columns], train.target, group_id=train.search_id, cat_features=CAT))
    if args.full:
        args.model_output.parent.mkdir(exist_ok=True, parents=True)
        model.save_model(str(args.model_output))
        del train, df
        gc.collect()
        test = load_features(SOURCE / 'test.csv.gz', False, idf=idf)
        result = test[['search_id', 'item_id']].copy()
        result['score'] = model.predict(test[columns])
        args.prediction_output.parent.mkdir(exist_ok=True, parents=True)
        result.to_csv(args.prediction_output, index=False)
        print(f'Saved model and {len(result):,} predictions; elapsed {time.time()-start:.1f}s', flush=True)
        return
    scores = model.predict(valid[columns])
    result = valid[['search_id', 'item_id', 'target', 'pctr']].copy()
    result['score'] = scores
    score, n = ndcg_at_10(result.search_id, result.item_id, result.target, result.score)
    print(f'Validation: {score:.6f} ({n} active groups); elapsed {time.time()-start:.1f}s', flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False)
    model.save_model(str(args.output.with_suffix('.cbm')))


if __name__ == '__main__':
    main()
