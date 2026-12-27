"""Flask routes: interactive dashboard, explainable tweet analyzer, and JSON API."""

from __future__ import annotations

import json

import plotly
from flask import jsonify, render_template, request
from plotly.graph_objs import Bar

from app import app, df, experiment_results, explainer

SAMPLE_TWEETS = [
    "Don't come over here, we hate you #loser",
    "I hate how much I love this song!!",
    "That movie was fucking awesome, best night ever!",
    "You are so stupid and pathetic, nobody wants you here!",
    "This traffic sucks so bad today",
    "Congrats on the new job! So proud of you!",
]


def _build_dashboard_figures() -> tuple[list[str], str]:
    # Chart 1: Harmonized dataset breakdown by source & label
    src_counts = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    source_labels = [
        {"dataturks": "Dataturks (Cyber-Trolls)", "analytics_vidhya": "Analytics Vidhya (Hate)", "davidson": "Davidson (Hate/Offensive)"}.get(s, s)
        for s in src_counts.index
    ]
    fig1 = {
        "data": [
            Bar(name="Safe / Non-Aggressive", x=source_labels, y=src_counts.get(0, 0).tolist(), marker=dict(color="#0D9488")),
            Bar(name="Aggressive / Toxic", x=source_labels, y=src_counts.get(1, 0).tolist(), marker=dict(color="#E11D48")),
        ],
        "layout": {
            "title": "Harmonized Multi-Source Corpus (67,933 Deduplicated Tweets)",
            "barmode": "stack",
            "yaxis": {"title": "Unique Tweets"},
            "margin": {"t": 50, "b": 50},
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
        },
    }

    # Chart 2: 5-Fold CV Model Benchmark
    cv = experiment_results.get("cv_benchmark", [])
    models = [entry["model"].split(" (")[0] for entry in cv]
    pr_aucs = [entry["metrics_optimal"]["pr_auc"] for entry in cv]
    roc_aucs = [entry["metrics_optimal"]["roc_auc"] for entry in cv]
    f1s = [entry["metrics_optimal"]["f1_macro"] for entry in cv]

    fig2 = {
        "data": [
            Bar(name="PR-AUC", x=models, y=pr_aucs, marker=dict(color="#E11D48")),
            Bar(name="ROC-AUC", x=models, y=roc_aucs, marker=dict(color="#2563EB")),
            Bar(name="Macro-F1", x=models, y=f1s, marker=dict(color="#0D9488")),
        ],
        "layout": {
            "title": "5-Fold Stratified CV Model Progression",
            "barmode": "group",
            "yaxis": {"title": "Score", "range": [0.75, 1.0]},
            "margin": {"t": 50, "b": 60},
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
        },
    }

    figures = [fig1, fig2]
    ids = [f"graph-{i}" for i in range(len(figures))]
    graph_json = json.dumps(figures, cls=plotly.utils.PlotlyJSONEncoder)
    return ids, graph_json


@app.route("/")
@app.route("/index")
def index():
    ids, graph_json = _build_dashboard_figures()
    meta = experiment_results.get("production_model", {})
    return render_template(
        "master.html",
        ids=ids,
        graphJSON=graph_json,
        sample_tweets=SAMPLE_TWEETS,
        total_tweets=f"{len(df):,}",
        model_size_mb=meta.get("model_file_mb", "5.2"),
        threshold=meta.get("optimal_threshold", explainer.threshold),
    )


@app.route("/go")
def go():
    query = request.args.get("query", "").strip()
    prediction = explainer.predict_one(query) if query else None
    return render_template(
        "go.html",
        query=query,
        prediction=prediction,
        sample_tweets=SAMPLE_TWEETS,
    )


@app.route("/api/predict", methods=["POST", "GET"])
def api_predict():
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
    else:
        text = request.args.get("text", "").strip()

    if not text:
        return jsonify({"error": "Missing 'text' parameter."}), 400

    return jsonify(explainer.predict_one(text).to_dict())
