from collections import defaultdict
from math import log2


def ndcg_by_search(search_ids, item_ids, targets, scores):
    groups = defaultdict(list)
    for search_id, item_id, target, score in zip(search_ids, item_ids, targets, scores):
        groups[search_id].append((item_id, float(target), float(score)))

    result = {}
    for search_id, items in groups.items():
        if all(target == 0 for _, target, _ in items):
            continue

        predicted = sorted(items, key=lambda row: (-row[2], row[0]))[:10]
        ideal = sorted(items, key=lambda row: -row[1])[:10]
        dcg = sum(target / log2(position + 2) for position, (_, target, _) in enumerate(predicted))
        ideal_dcg = sum(target / log2(position + 2) for position, (_, target, _) in enumerate(ideal))
        result[search_id] = dcg / ideal_dcg

    return result


def ndcg_at_10(search_ids, item_ids, targets, scores):
    result = ndcg_by_search(search_ids, item_ids, targets, scores)

    if not result:
        raise ValueError("В проверочной выборке нет выдач с действием")
    return sum(result.values()) / len(result), len(result)
