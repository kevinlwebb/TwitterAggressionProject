"""Flask application factory and model/data bootstrap."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

with sqlite3.connect(BASE_DIR / "data" / "TweetSentiment.db") as _conn:
    df = pd.read_sql_query("SELECT source, label, fine_label FROM tweets", _conn)

explainer = joblib.load(BASE_DIR / "models" / "classifier.pkl")

_results_path = PROJECT_ROOT / "reports" / "experiment_results.json"
experiment_results = (
    json.loads(_results_path.read_text(encoding="utf-8")) if _results_path.exists() else {}
)

from app import views  # noqa: E402, F401
