"""Feature engineering: Word + Character-WB TF-IDF combined with psycholinguistic signals."""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

SECOND_PERSON_PRONOUNS = {
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "u",
    "ur",
    "ya",
    "yall",
    "youre",
    "you're",
}

PROFANITY_LEXICON = {
    "fuck",
    "fucking",
    "fucked",
    "fucker",
    "shit",
    "shitty",
    "bitch",
    "bitches",
    "ass",
    "asshole",
    "bastard",
    "damn",
    "crap",
    "dick",
    "cunt",
    "hoe",
    "hoes",
    "slut",
    "whore",
    "pussy",
    "dumbass",
    "idiot",
    "moron",
    "loser",
    "stupid",
    "pathetic",
    "trash",
    "ugly",
    "kill",
    "die",
    "hate",
    "suck",
    "sucks",
    "retard",
    "retarded",
    "fag",
    "faggot",
    "nigger",
    "nigga",
}

_ELONGATED_RE = re.compile(r"(.)\1{2,}")
_WORD_RE = re.compile(r"[a-zA-Z']+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+|<URL>", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+|<USER>", re.IGNORECASE)

LINGUISTIC_FEATURE_NAMES = [
    "vader_neg",
    "vader_pos",
    "vader_neu",
    "vader_compound",
    "char_len_log",
    "word_count_log",
    "avg_word_len",
    "uppercase_ratio",
    "exclamation_count",
    "question_count",
    "hashtag_count",
    "mention_count",
    "url_count",
    "second_person_ratio",
    "profanity_count",
    "profanity_directed_interaction",
    "elongated_word_count",
]


_SHARED_ANALYZER = SentimentIntensityAnalyzer()
_EXTRACTION_CACHE: dict[str, tuple[float, ...]] = {}


class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract interpretable psycholinguistic, sentiment, and structural features from text."""

    def fit(self, X: Iterable[str], y=None) -> LinguisticFeatureExtractor:
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(LINGUISTIC_FEATURE_NAMES, dtype=object)

    def extract_single(self, text: str) -> dict[str, float]:
        text_str = text if isinstance(text, str) else ""
        cached = _EXTRACTION_CACHE.get(text_str)
        if cached is not None:
            return dict(zip(LINGUISTIC_FEATURE_NAMES, cached, strict=True))

        scores = _SHARED_ANALYZER.polarity_scores(text_str)

        alpha_chars = [c for c in text_str if c.isalpha()]
        upper_chars = [c for c in alpha_chars if c.isupper()]
        uppercase_ratio = len(upper_chars) / max(len(alpha_chars), 1)

        words = _WORD_RE.findall(text_str.lower())
        word_count = len(words)
        avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0

        second_person_hits = sum(1 for w in words if w in SECOND_PERSON_PRONOUNS)
        second_person_ratio = second_person_hits / max(word_count, 1)

        profanity_hits = sum(1 for w in words if w in PROFANITY_LEXICON)
        elongated_hits = len(_ELONGATED_RE.findall(text_str.lower()))

        vals = (
            float(scores["neg"]),
            float(scores["pos"]),
            float(scores["neu"]),
            float(scores["compound"]),
            float(np.log1p(len(text_str))),
            float(np.log1p(word_count)),
            float(avg_word_len),
            float(uppercase_ratio),
            float(min(text_str.count("!"), 10)),
            float(min(text_str.count("?"), 10)),
            float(min(text_str.count("#"), 10)),
            float(min(len(_MENTION_RE.findall(text_str)), 10)),
            float(min(len(_URL_RE.findall(text_str)), 5)),
            float(second_person_ratio),
            float(min(profanity_hits, 10)),
            float(min(profanity_hits, 5) * second_person_ratio),
            float(min(elongated_hits, 10)),
        )
        if len(_EXTRACTION_CACHE) < 120_000:
            _EXTRACTION_CACHE[text_str] = vals
        return dict(zip(LINGUISTIC_FEATURE_NAMES, vals, strict=True))

    def transform(self, X: Iterable[str]) -> sparse.csr_matrix:
        rows = []
        for text in X:
            text_str = text if isinstance(text, str) else ""
            cached = _EXTRACTION_CACHE.get(text_str)
            if cached is None:
                self.extract_single(text_str)
                cached = _EXTRACTION_CACHE.get(text_str)
            if cached is not None:
                rows.append(cached)
            else:
                feats = self.extract_single(text_str)
                rows.append(tuple(feats[name] for name in LINGUISTIC_FEATURE_NAMES))
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))


def build_feature_union(
    max_word_features: int = 30_000,
    max_char_features: int = 40_000,
) -> FeatureUnion:
    """Build a multi-view sparse feature pipeline combining word n-grams, char-wb n-grams, and linguistic features."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=max_word_features,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b[a-zA-Z0-9']{2,}\b",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=max_char_features,
                ),
            ),
            (
                "linguistic",
                Pipeline(
                    [
                        ("extract", LinguisticFeatureExtractor()),
                        ("scale", MaxAbsScaler()),
                    ]
                ),
            ),
        ],
        transformer_weights={"word_tfidf": 1.0, "char_tfidf": 0.9, "linguistic": 0.7},
    )
