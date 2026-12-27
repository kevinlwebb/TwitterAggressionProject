"""Modeling, leakage forensics, cross-domain evaluation, calibration, and production training."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from twitter_aggression.data import (
    load_all_datasets,
    load_harmonized_dataset,
    save_to_sqlite,
)
from twitter_aggression.explain import TweetExplainer
from twitter_aggression.features import LinguisticFeatureExtractor, build_feature_union

RANDOM_STATE = 42

STRESS_TEST_TWEETS = [
    ("Don't come over here, we hate you #loser", 1, "Original README failure case"),
    ("You are so stupid and pathetic, nobody wants you here!", 1, "Direct cyberbullying"),
    ("I hate how much I love this song!!", 0, "Benign 'hate' idiom"),
    ("This traffic sucks so bad today", 0, "Venting without a human target"),
    ("Shut the f*ck up you worthless idiot", 1, "Obfuscated profanity + directed insult"),
    ("Congrats on the new job! So proud of you!", 0, "Positive social tweet"),
    ("That movie was fucking awesome, best night ever!", 0, "Casual positive profanity"),
    ("Go back to where you came from, trash", 1, "Xenophobic / targeted hate"),
]


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1_pos": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Grid-search the probability threshold maximizing positive-class F1 on out-of-fold probabilities."""
    thresholds = np.linspace(0.20, 0.80, 121)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 4), round(best_f1, 4)


def run_leakage_experiment(project_root: Path) -> dict[str, Any]:
    """Quantify how duplicate leakage in setup/tweets.json inflated the original RandomForest accuracy."""
    raw_records = []
    with (project_root / "setup" / "tweets.json").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                raw_records.append(
                    {"text": obj["content"], "label": int(obj["annotation"]["label"][0])}
                )
    raw_df = pd.DataFrame(raw_records)

    datasets, _ = load_all_datasets(project_root)
    clean_dt = datasets["dataturks"]

    def _fit_legacy_rf(X: np.ndarray, y: np.ndarray) -> tuple[dict[str, float], dict[str, float], float]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        overlap = len(set(X_tr) & set(X_te)) / max(len(set(X_te)), 1)
        pipe = Pipeline(
            [
                ("vect", CountVectorizer(lowercase=True, stop_words="english", max_features=15_000)),
                ("tfidf", TfidfTransformer()),
                ("clf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        train_prob = pipe.predict_proba(X_tr)[:, 1]
        test_prob = pipe.predict_proba(X_te)[:, 1]
        return (
            _compute_metrics(y_tr, train_prob),
            _compute_metrics(y_te, test_prob),
            round(float(overlap), 4),
        )

    raw_train_m, raw_test_m, raw_overlap = _fit_legacy_rf(
        raw_df["text"].to_numpy(), raw_df["label"].to_numpy()
    )
    clean_train_m, clean_test_m, clean_overlap = _fit_legacy_rf(
        clean_dt["clean_text"].to_numpy(), clean_dt["label"].to_numpy()
    )

    return {
        "raw_with_duplicates": {
            "rows": len(raw_df),
            "test_leakage_overlap_rate": raw_overlap,
            "train_metrics": raw_train_m,
            "test_metrics": raw_test_m,
        },
        "deduplicated_leak_free": {
            "rows": len(clean_dt),
            "test_leakage_overlap_rate": clean_overlap,
            "train_metrics": clean_train_m,
            "test_metrics": clean_test_m,
        },
        "accuracy_inflation_pp": round((raw_test_m["accuracy"] - clean_test_m["accuracy"]) * 100, 2),
        "f1_inflation_pp": round((raw_test_m["f1_pos"] - clean_test_m["f1_pos"]) * 100, 2),
    }


def build_candidate_models() -> dict[str, Pipeline]:
    """Define the 5-model progression from legacy BoW RandomForest to modern hybrid ensembles."""
    legacy_rf = Pipeline(
        [
            ("vect", CountVectorizer(lowercase=True, stop_words="english", max_features=15_000)),
            ("tfidf", TfidfTransformer()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=100, max_depth=40, n_jobs=-1, random_state=RANDOM_STATE
                ),
            ),
        ]
    )

    logreg = Pipeline(
        [
            ("features", build_feature_union()),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    cal_svc = Pipeline(
        [
            ("features", build_feature_union()),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(C=0.6, class_weight="balanced", random_state=RANDOM_STATE),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]
    )

    lgbm_svd = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "svd_text",
                            Pipeline(
                                [
                                    (
                                        "tfidf",
                                        TfidfVectorizer(
                                            ngram_range=(1, 2),
                                            min_df=5,
                                            max_df=0.95,
                                            sublinear_tf=True,
                                            max_features=15_000,
                                        ),
                                    ),
                                    ("svd", TruncatedSVD(n_components=64, random_state=RANDOM_STATE)),
                                ]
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
                    ]
                ),
            ),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.07,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )

    hybrid_ensemble = Pipeline(
        [
            ("features", build_feature_union()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        (
                            "logreg",
                            LogisticRegression(
                                C=2.0,
                                max_iter=1000,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "calsvc",
                            CalibratedClassifierCV(
                                LinearSVC(C=0.6, class_weight="balanced", random_state=RANDOM_STATE),
                                cv=3,
                                method="sigmoid",
                            ),
                        ),
                    ],
                    voting="soft",
                    weights=[0.45, 0.55],
                ),
            ),
        ]
    )

    return {
        "Legacy RandomForest (Word BoW)": legacy_rf,
        "LogisticRegression (Word+Char+Ling)": logreg,
        "Calibrated LinearSVC (Word+Char+Ling)": cal_svc,
        "LightGBM (SVD + Linguistic)": lgbm_svd,
        "Calibrated Hybrid Ensemble": hybrid_ensemble,
    }


def benchmark_models(
    df: pd.DataFrame, n_splits: int = 5
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate all candidate models with stratified K-fold CV on the harmonized dataset."""
    X = df["clean_text"].to_numpy()
    y = df["label"].to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    results = []
    oof_probs: dict[str, np.ndarray] = {}

    for name, pipe in build_candidate_models().items():
        t0 = time.perf_counter()
        probs = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
        elapsed = time.perf_counter() - t0
        print(f"   -> {name}: finished 5-fold CV in {elapsed:.1f}s", flush=True)

        metrics_05 = _compute_metrics(y, probs, threshold=0.5)
        opt_t, opt_f1 = find_optimal_threshold(y, probs)
        metrics_opt = _compute_metrics(y, probs, threshold=opt_t)

        oof_probs[name] = probs
        results.append(
            {
                "model": name,
                "cv_seconds": round(elapsed, 2),
                "optimal_threshold": opt_t,
                "f1_at_optimal": opt_f1,
                "metrics_default_05": metrics_05,
                "metrics_optimal": metrics_opt,
            }
        )
    return results, oof_probs


def run_cross_domain_benchmark(project_root: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Train on each single dataset (and on unified) and evaluate generalization across every domain."""
    datasets, _ = load_all_datasets(project_root)
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for name, df in datasets.items():
        tr, te = train_test_split(
            df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
        )
        splits[name] = (tr, te)

    unified_train = pd.concat([tr for tr, _ in splits.values()], ignore_index=True).drop_duplicates(
        subset=["norm_text"]
    )

    train_sets = {name: tr for name, (tr, _) in splits.items()}
    train_sets["unified_multi_source"] = unified_train

    matrix: dict[str, dict[str, dict[str, float]]] = {}
    for train_name, tr_df in train_sets.items():
        pipe = Pipeline(
            [
                ("features", build_feature_union()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.6, class_weight="balanced", random_state=RANDOM_STATE),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        )
        pipe.fit(tr_df["clean_text"].to_numpy(), tr_df["label"].to_numpy())
        matrix[train_name] = {}
        for test_name, (_, te_df) in splits.items():
            probs = pipe.predict_proba(te_df["clean_text"].to_numpy())[:, 1]
            matrix[train_name][test_name] = _compute_metrics(
                te_df["label"].to_numpy(), probs, threshold=0.5
            )
    return matrix


def run_three_class_taxonomy(project_root: Path) -> tuple[dict[str, Any], Pipeline]:
    """Train and evaluate a 3-class model on Davidson et al. (Neither vs Offensive vs Hate Speech)."""
    datasets, _ = load_all_datasets(project_root)
    dv = datasets["davidson"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        dv["clean_text"].to_numpy(),
        dv["fine_label"].to_numpy(),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=dv["fine_label"],
    )

    pipe = Pipeline(
        [
            ("features", build_feature_union(20_000, 25_000)),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    classes = ["neither", "offensive_language", "hate_speech"]
    cm = confusion_matrix(y_te, y_pred, labels=classes)

    per_class_f1 = {
        cls: round(float(f1_score(y_te == cls, y_pred == cls, zero_division=0)), 4)
        for cls in classes
    }

    # Refit on full Davidson set for production nuance probabilities
    pipe.fit(dv["clean_text"].to_numpy(), dv["fine_label"].to_numpy())

    summary = {
        "classes": classes,
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
        "class_distribution": dv["fine_label"].value_counts().to_dict(),
    }
    return summary, pipe


def run_full_pipeline(project_root: Path) -> dict[str, Any]:
    """Execute the end-to-end audit, benchmarks, production model training, and artifact persistence."""
    print("1/6 Loading and auditing all 3 datasets...")
    harmonized_df, audits = load_harmonized_dataset(project_root)
    save_to_sqlite(harmonized_df, project_root / "app" / "data" / "TweetSentiment.db")
    harmonized_df.to_csv(project_root / "data" / "processed" / "tweets_harmonized.csv", index=False)

    print("2/6 Running duplicate-leakage forensics experiment...")
    leakage_report = run_leakage_experiment(project_root)

    print("3/6 Running 5-fold stratified CV model benchmark...")
    cv_results, oof_probs = benchmark_models(harmonized_df, n_splits=5)

    print("4/6 Running cross-domain generalization matrix...")
    cross_domain = run_cross_domain_benchmark(project_root)

    print("5/6 Training 3-class nuance model (Davidson et al.)...")
    three_class_summary, three_class_pipe = run_three_class_taxonomy(project_root)

    print("6/6 Training final calibrated production model & explainer...")
    ensemble_entry = next(
        r for r in cv_results if r["model"] == "Calibrated Hybrid Ensemble"
    )
    best_model_name = ensemble_entry["model"]
    optimal_threshold = ensemble_entry["optimal_threshold"]

    X_all = harmonized_df["clean_text"].to_numpy()
    y_all = harmonized_df["label"].to_numpy()

    candidates = build_candidate_models()
    production_binary = candidates["Calibrated Hybrid Ensemble"]
    production_binary.fit(X_all, y_all)

    explainer_pipe = candidates["LogisticRegression (Word+Char+Ling)"]
    explainer_pipe.fit(X_all, y_all)

    explainer = TweetExplainer(
        binary_pipeline=production_binary,
        explainer_pipeline=explainer_pipe,
        three_class_pipeline=three_class_pipe,
        threshold=optimal_threshold,
        metadata={
            "best_cv_model": best_model_name,
            "training_rows": len(harmonized_df),
            "sources": ["dataturks", "analytics_vidhya", "davidson"],
            "cv_metrics": ensemble_entry["metrics_optimal"],
        },
    )

    # Run stress tests
    stress_results = []
    for text, expected, note in STRESS_TEST_TWEETS:
        pred = explainer.predict_one(text)
        stress_results.append(
            {
                "text": text,
                "expected": expected,
                "predicted": pred.predicted_label,
                "correct": pred.predicted_label == expected,
                "probability": pred.aggression_probability,
                "risk_tier": pred.risk_tier,
                "note": note,
            }
        )

    # Persist compact production artifact (replaces 68MB legacy pickle!)
    model_path = project_root / "app" / "models" / "classifier.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(explainer, model_path, compress=3)

    # Save OOF predictions for plotting ROC, PR, and Calibration curves
    oof_df = pd.DataFrame({"y_true": y_all, **oof_probs})
    oof_df.to_csv(project_root / "data" / "processed" / "oof_predictions.csv", index=False)

    summary = {
        "audits": [a.to_dict() for a in audits],
        "harmonized_rows": len(harmonized_df),
        "harmonized_positive_rate": round(float(harmonized_df["label"].mean()), 4),
        "leakage_experiment": leakage_report,
        "cv_benchmark": cv_results,
        "cross_domain_matrix": cross_domain,
        "three_class_taxonomy": three_class_summary,
        "production_model": {
            "model_file_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
            "optimal_threshold": optimal_threshold,
            "best_cv_model": best_model_name,
        },
        "stress_tests": stress_results,
    }

    results_path = project_root / "reports" / "experiment_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Saved results to {results_path} and model ({summary['production_model']['model_file_mb']} MB) to {model_path}")
    return summary
