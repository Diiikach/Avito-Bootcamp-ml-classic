import re
from functools import lru_cache

import numpy as np

CATEGORICAL_FEATURES = ["category", "location_id"]

NUMERIC_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TEXT_FEATURES = ["query_word_overlap", "query_phrase_match"]
EXTRA_TEXT_FEATURES = ["title_word_precision", "query_trigram_coverage", "query_number_coverage"]
WORD_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
NUMBER_PATTERN = re.compile(r"[0-9]+")


def tokenize(text):
    text = text.lower().replace("ё", "е").replace("[скрыто]", " ")
    return WORD_PATTERN.findall(text)


@lru_cache(maxsize=100000)
def query_tokens(query):
    return tokenize(query)


@lru_cache(maxsize=16384)
def character_trigrams(text):
    return frozenset(text[i:i + 3] for i in range(len(text) - 2))


def add_text_features(data):
    """Добавить признаки совпадения запроса с заголовком."""
    overlap = np.zeros(len(data), dtype=np.float32)
    phrase_match = np.zeros(len(data), dtype=np.int8)
    precision = np.zeros(len(data), dtype=np.float32)
    trigram_coverage = np.zeros(len(data), dtype=np.float32)
    number_coverage = np.full(len(data), np.nan, dtype=np.float32)

    for index, (query, title) in enumerate(zip(data["query"].fillna(""), data["title"].fillna(""))):
        words = query_tokens(query)
        if not words:
            continue
        title_words = tokenize(title)
        if not title_words:
            continue
        unique_words = set(words)
        matched_words = len(unique_words.intersection(title_words))
        overlap[index] = matched_words / len(unique_words)
        query_text = f" {' '.join(words)} "
        title_text = f" {' '.join(title_words)} "
        phrase_match[index] = int(query_text in title_text)
        precision[index] = matched_words / len(set(title_words))
        query_trigrams = character_trigrams(query_text)
        trigram_coverage[index] = len(query_trigrams & character_trigrams(title_text)) / len(query_trigrams)
        query_numbers = set(NUMBER_PATTERN.findall(query_text))
        if query_numbers:
            number_coverage[index] = len(query_numbers.intersection(NUMBER_PATTERN.findall(title_text))) / len(query_numbers)

    data[TEXT_FEATURES[0]] = overlap
    data[TEXT_FEATURES[1]] = phrase_match
    data[EXTRA_TEXT_FEATURES[0]] = precision
    data[EXTRA_TEXT_FEATURES[1]] = trigram_coverage
    data[EXTRA_TEXT_FEATURES[2]] = number_coverage
    data.drop(columns=["query", "title"], inplace=True)
