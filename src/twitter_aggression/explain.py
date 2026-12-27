"""Explainable inference wrapper producing calibrated risk scores, 3-class nuance, and token attributions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from twitter_aggression.data import clean_tweet_text
from twitter_aggression.features import LINGUISTIC_FEATURE_NAMES, LinguisticFeatureExtractor


@dataclass
class TweetPrediction:
    """Structured prediction and explanation for a single tweet."""

    raw_text: str
    cleaned_text: str
    aggression_probability: float
    predicted_label: int
    threshold: float
    risk_tier: str
    three_class_probs: dict[str, float]
    top_aggressive_drivers: list[dict[str, float | str]]
    top_safe_drivers: list[dict[str, float | str]]
    linguistic_signals: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TweetExplainer:
    """Combines calibrated binary aggression detection, 3-class nuance, and exact linear attributions."""

    def __init__(
        self,
        binary_pipeline,
        explainer_pipeline,
        three_class_pipeline,
        threshold: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.binary_pipeline = binary_pipeline
        self.explainer_pipeline = explainer_pipeline
        self.three_class_pipeline = three_class_pipeline
        self.threshold = float(threshold)
        self.metadata = metadata or {}
        self._ling_extractor = LinguisticFeatureExtractor()

    @staticmethod
    def _risk_tier(prob: float, threshold: float) -> str:
        if prob >= max(threshold + 0.18, 0.72):
            return "High Aggression / Toxic"
        if prob >= threshold:
            return "Moderate Risk / Offensive"
        if prob >= max(threshold - 0.15, 0.25):
            return "Borderline / Watch"
        return "Safe / Non-Aggressive"

    def _compute_token_contributions(
        self, cleaned_text: str, top_k: int = 6
    ) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
        """Compute exact log-odds contributions from the interpretable word+linguistic linear model."""
        features_union = self.explainer_pipeline.named_steps["features"]
        clf = self.explainer_pipeline.named_steps["clf"]
        weights = clf.coef_[0]

        X_vec = features_union.transform([cleaned_text])
        word_vec = features_union.transformer_list[0][1]
        word_names = word_vec.get_feature_names_out()
        n_word = len(word_names)

        # Build aligned names for word + char + linguistic
        char_vec = features_union.transformer_list[1][1]
        n_char = len(char_vec.get_feature_names_out())

        contrib_vec = X_vec.toarray()[0] * weights

        # Collect human-readable word n-grams and linguistic features
        items: list[tuple[str, float, str]] = []
        word_slice = contrib_vec[:n_word]
        nz_words = np.nonzero(word_slice)[0]
        for idx in nz_words:
            items.append((str(word_names[idx]), float(word_slice[idx]), "phrase"))

        ling_offset = n_word + n_char
        ling_slice = contrib_vec[ling_offset:]
        friendly_ling = {
            "vader_neg": "Negative tone (VADER)",
            "vader_pos": "Positive tone (VADER)",
            "vader_compound": "Overall sentiment",
            "uppercase_ratio": "ALL-CAPS shouting",
            "exclamation_count": "Exclamation intensity",
            "second_person_ratio": "Directed at 'you'",
            "profanity_count": "Profanity / harsh lexicon",
            "profanity_directed_interaction": "Directed profanity",
            "elongated_word_count": "Elongated emphasis",
        }
        for i, name in enumerate(LINGUISTIC_FEATURE_NAMES):
            if name in friendly_ling and abs(ling_slice[i]) > 0.03:
                items.append((friendly_ling[name], float(ling_slice[i]), "signal"))

        pos = sorted([x for x in items if x[1] > 0.01], key=lambda x: x[1], reverse=True)[:top_k]
        neg = sorted([x for x in items if x[1] < -0.01], key=lambda x: x[1])[:top_k]

        pos_out = [{"feature": f, "contribution": round(c, 3), "kind": k} for f, c, k in pos]
        neg_out = [{"feature": f, "contribution": round(c, 3), "kind": k} for f, c, k in neg]
        return pos_out, neg_out

    def predict_one(self, raw_text: str) -> TweetPrediction:
        cleaned = clean_tweet_text(raw_text)
        prob = float(self.binary_pipeline.predict_proba([cleaned])[0, 1])
        pred_label = int(prob >= self.threshold)

        tc_probs_arr = self.three_class_pipeline.predict_proba([cleaned])[0]
        tc_classes = list(self.three_class_pipeline.classes_)
        tc_map = {str(cls): round(float(p), 4) for cls, p in zip(tc_classes, tc_probs_arr, strict=True)}

        pos_drivers, neg_drivers = self._compute_token_contributions(cleaned)
        ling_signals = self._ling_extractor.extract_single(raw_text)

        return TweetPrediction(
            raw_text=raw_text,
            cleaned_text=cleaned,
            aggression_probability=round(prob, 4),
            predicted_label=pred_label,
            threshold=round(self.threshold, 4),
            risk_tier=self._risk_tier(prob, self.threshold),
            three_class_probs=tc_map,
            top_aggressive_drivers=pos_drivers,
            top_safe_drivers=neg_drivers,
            linguistic_signals={
                "vader_compound": round(ling_signals["vader_compound"], 3),
                "vader_neg": round(ling_signals["vader_neg"], 3),
                "uppercase_ratio": round(ling_signals["uppercase_ratio"], 3),
                "second_person_ratio": round(ling_signals["second_person_ratio"], 3),
                "profanity_count": int(ling_signals["profanity_count"]),
                "exclamation_count": int(ling_signals["exclamation_count"]),
            },
        )
