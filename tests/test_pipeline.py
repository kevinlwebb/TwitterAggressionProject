"""Unit and integration tests for the Twitter Aggression NLP package and Flask app."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from app import app as flask_app
from twitter_aggression.data import clean_tweet_text, normalize_for_dedup
from twitter_aggression.features import LINGUISTIC_FEATURE_NAMES, LinguisticFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_clean_tweet_text_preserves_hashtag_words_and_replaces_urls_mentions():
    raw = "RT @someone: Check https://example.com &amp; stop being a #loser!!"
    cleaned = clean_tweet_text(raw)
    assert "<URL>" in cleaned
    assert "loser!!" in cleaned
    assert "&amp;" not in cleaned
    assert not cleaned.lower().startswith("rt ")


def test_normalize_for_dedup_collapses_case_and_punctuation():
    a = "I HATE you!!!"
    b = "i hate you."
    assert normalize_for_dedup(a) == normalize_for_dedup(b) == "i hate you"


def test_linguistic_feature_extractor_dimensions_and_signals():
    ext = LinguisticFeatureExtractor()
    texts = [
        "YOU ARE SO STUPID AND PATHETIC!!",
        "Have a wonderful day with your friends",
    ]
    mat = ext.transform(texts)
    assert mat.shape == (2, len(LINGUISTIC_FEATURE_NAMES))

    agg_feats = ext.extract_single(texts[0])
    safe_feats = ext.extract_single(texts[1])
    assert agg_feats["uppercase_ratio"] > 0.9
    assert agg_feats["vader_neg"] > safe_feats["vader_neg"]
    assert agg_feats["profanity_count"] >= 2
    assert agg_feats["second_person_ratio"] > 0


def test_production_explainer_stress_cases():
    model_path = PROJECT_ROOT / "app" / "models" / "classifier.pkl"
    assert model_path.exists()
    explainer = joblib.load(model_path)

    agg = explainer.predict_one("Don't come over here, we hate you #loser")
    assert agg.predicted_label == 1
    assert agg.aggression_probability >= 0.70
    assert len(agg.top_aggressive_drivers) > 0
    assert set(agg.three_class_probs.keys()) == {"neither", "offensive_language", "hate_speech"}

    safe_idiom = explainer.predict_one("I hate how much I love this song!!")
    assert safe_idiom.predicted_label == 0
    assert safe_idiom.aggression_probability < 0.30

    safe_profanity = explainer.predict_one("That movie was fucking awesome, best night ever!")
    assert safe_profanity.predicted_label == 0


@pytest.fixture()
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client


def test_flask_index_go_and_api(client):
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert b"Explainable Social Media Aggression Detector" in res_home.data

    res_go = client.get("/go?query=Don%27t+come+over+here%2C+we+hate+you+%23loser")
    assert res_go.status_code == 200
    assert b"High Aggression" in res_go.data

    res_api = client.post("/api/predict", json={"text": "Congrats on the new job! So proud of you!"})
    assert res_api.status_code == 200
    payload = res_api.get_json()
    assert payload["predicted_label"] == 0
    assert 0.0 <= payload["aggression_probability"] <= 1.0
    assert "three_class_probs" in payload

    res_bad = client.get("/api/predict")
    assert res_bad.status_code == 400
