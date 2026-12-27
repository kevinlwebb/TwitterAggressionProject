"""Data ingestion, cleaning, leakage auditing, and multi-source harmonization."""

from __future__ import annotations

import html
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

ARTIFACT_STRINGS = {"#name?", "#value!", "#ref!", "#n/a", "nan", "null", "none", ""}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_RT_RE = re.compile(r"^\s*rt\s+@?\w*:?\s*", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_MOJIBAKE_RE = re.compile(r"â\x80[\x98\x99\x9c\x9d\xa6]|Ã[\x80-\xbf]|ð\x9f[\x80-\xbf]{2}")


@dataclass(frozen=True)
class DataAuditResult:
    """Summary of data quality and duplicate/conflict leakage for a single dataset."""

    source: str
    raw_rows: int
    artifact_rows: int
    exact_duplicate_rows: int
    normalized_duplicate_rows: int
    conflicting_label_groups: int
    clean_unique_rows: int
    positive_count: int
    negative_count: int
    positive_rate: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def clean_tweet_text(text: str) -> str:
    """Clean social media text while preserving hashtags, punctuation, and capitalization cues."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = _MOJIBAKE_RE.sub(" ", cleaned)
    cleaned = _RT_RE.sub("", cleaned)
    cleaned = _URL_RE.sub(" <URL> ", cleaned)
    cleaned = _MENTION_RE.sub(" <USER> ", cleaned)
    # Keep hashtag word content while removing only the leading '#'
    cleaned = cleaned.replace("#", " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase representation used strictly for duplicate and leakage detection."""
    cleaned = clean_tweet_text(text).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", "", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _audit_and_deduplicate(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, DataAuditResult]:
    raw_rows = len(df)
    work = df.copy()
    work["raw_text"] = work["raw_text"].fillna("").astype(str)
    work["stripped"] = work["raw_text"].str.strip()

    is_artifact = work["stripped"].str.lower().isin(ARTIFACT_STRINGS)
    artifact_rows = int(is_artifact.sum())

    exact_dups = int(work.duplicated(subset=["stripped"]).sum())

    work = work.loc[~is_artifact].copy()
    work["clean_text"] = work["raw_text"].map(clean_tweet_text)
    work["norm_text"] = work["raw_text"].map(normalize_for_dedup)
    work = work.loc[work["norm_text"].str.len() >= 3].copy()

    norm_dups = int(work.duplicated(subset=["norm_text"]).sum())

    # Identify exact normalized texts that carry conflicting labels
    label_nunique = work.groupby("norm_text")["label"].nunique()
    conflicting_keys = set(label_nunique[label_nunique > 1].index)
    conflicting_groups = len(conflicting_keys)

    # Drop conflicting rows to prevent label noise, then keep first occurrence per normalized text
    clean_df = work.loc[~work["norm_text"].isin(conflicting_keys)].drop_duplicates(
        subset=["norm_text"], keep="first"
    )
    clean_df = clean_df[["source", "raw_text", "clean_text", "norm_text", "label", "fine_label"]].reset_index(
        drop=True
    )

    pos_count = int((clean_df["label"] == 1).sum())
    neg_count = int((clean_df["label"] == 0).sum())
    audit = DataAuditResult(
        source=source,
        raw_rows=raw_rows,
        artifact_rows=artifact_rows,
        exact_duplicate_rows=exact_dups,
        normalized_duplicate_rows=norm_dups,
        conflicting_label_groups=conflicting_groups,
        clean_unique_rows=len(clean_df),
        positive_count=pos_count,
        negative_count=neg_count,
        positive_rate=round(pos_count / max(len(clean_df), 1), 4),
    )
    return clean_df, audit


def load_dataturks(path: Path) -> tuple[pd.DataFrame, DataAuditResult]:
    """Load the original Dataturks Cyber-Trolls JSONL dataset."""
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            label_int = int(item["annotation"]["label"][0])
            records.append(
                {
                    "source": "dataturks",
                    "raw_text": item.get("content", ""),
                    "label": label_int,
                    "fine_label": "cyber_troll" if label_int == 1 else "non_aggressive",
                }
            )
    return _audit_and_deduplicate(pd.DataFrame(records), source="dataturks")


def load_analytics_vidhya(path: Path) -> tuple[pd.DataFrame, DataAuditResult]:
    """Load the Analytics Vidhya Twitter Hate Speech CSV dataset."""
    raw = pd.read_csv(path)
    df = pd.DataFrame(
        {
            "source": "analytics_vidhya",
            "raw_text": raw["tweet"].astype(str),
            "label": raw["label"].astype(int),
            "fine_label": raw["label"].map({0: "non_aggressive", 1: "hate_speech"}),
        }
    )
    return _audit_and_deduplicate(df, source="analytics_vidhya")


def load_davidson(path: Path) -> tuple[pd.DataFrame, DataAuditResult]:
    """Load the Davidson et al. (2017) Hate Speech & Offensive Language dataset.

    Original class mapping:
        0 -> hate_speech
        1 -> offensive_language
        2 -> neither
    Harmonized binary label:
        1 -> hate_speech or offensive_language (aggressive / toxic)
        0 -> neither (non-aggressive)
    """
    raw = pd.read_csv(path)
    fine_map = {0: "hate_speech", 1: "offensive_language", 2: "neither"}
    df = pd.DataFrame(
        {
            "source": "davidson",
            "raw_text": raw["tweet"].astype(str),
            "label": (raw["class"].astype(int) != 2).astype(int),
            "fine_label": raw["class"].astype(int).map(fine_map),
        }
    )
    return _audit_and_deduplicate(df, source="davidson")


def load_all_datasets(project_root: Path) -> tuple[dict[str, pd.DataFrame], list[DataAuditResult]]:
    """Load and audit all three datasets independently."""
    dt_df, dt_audit = load_dataturks(project_root / "setup" / "tweets.json")
    av_df, av_audit = load_analytics_vidhya(project_root / "setup" / "tweet_train.csv")
    dv_df, dv_audit = load_davidson(project_root / "data" / "external" / "davidson_hate_speech.csv")
    return (
        {"dataturks": dt_df, "analytics_vidhya": av_df, "davidson": dv_df},
        [dt_audit, av_audit, dv_audit],
    )


def load_harmonized_dataset(project_root: Path) -> tuple[pd.DataFrame, list[DataAuditResult]]:
    """Combine all three datasets and deduplicate across sources to prevent cross-source leakage."""
    datasets, audits = load_all_datasets(project_root)
    combined = pd.concat(datasets.values(), ignore_index=True)

    # Resolve any cross-source exact normalized duplicates cleanly
    label_nunique = combined.groupby("norm_text")["label"].nunique()
    cross_conflicts = set(label_nunique[label_nunique > 1].index)
    combined = combined.loc[~combined["norm_text"].isin(cross_conflicts)].drop_duplicates(
        subset=["norm_text"], keep="first"
    )
    return combined.reset_index(drop=True), audits


def save_to_sqlite(df: pd.DataFrame, db_path: Path) -> None:
    """Persist harmonized dataset to SQLite for the web app and reproducible analysis."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    export = df[["source", "raw_text", "clean_text", "label", "fine_label"]].copy()
    export = export.rename(columns={"clean_text": "cleaned_tweet"})
    with sqlite3.connect(db_path) as conn:
        export.to_sql("tweets", conn, if_exists="replace", index=False)
