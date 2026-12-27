"""Modern NLP & Data Science toolkit for Twitter Aggression & Cyberbullying Detection."""

from twitter_aggression.data import DataAuditResult, load_all_datasets, load_harmonized_dataset
from twitter_aggression.explain import TweetExplainer, TweetPrediction
from twitter_aggression.features import LinguisticFeatureExtractor, build_feature_union

__all__ = [
    "DataAuditResult",
    "LinguisticFeatureExtractor",
    "TweetExplainer",
    "TweetPrediction",
    "build_feature_union",
    "load_all_datasets",
    "load_harmonized_dataset",
]
__version__ = "2.0.0"
