"""Publication-quality visualization suite for the Twitter Aggression Data Science story."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from twitter_aggression.features import LinguisticFeatureExtractor

PALETTE = {
    "navy": "#1E293B",
    "slate": "#475569",
    "coral": "#E11D48",
    "amber": "#D97706",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "purple": "#7C3AED",
    "light": "#F8FAFC",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "font.family": "DejaVu Sans",
        }
    )


def plot_leakage_forensics(results: dict, out_path: Path) -> None:
    """Figure 1: The 91.5% accuracy mirage caused by duplicate leakage + dataset audit."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    leak = results["leakage_experiment"]
    metrics = ["accuracy", "f1_pos", "roc_auc", "pr_auc"]
    labels = ["Accuracy", "Aggression F1", "ROC-AUC", "PR-AUC"]
    raw_vals = [leak["raw_with_duplicates"]["test_metrics"][m] * 100 for m in metrics]
    clean_vals = [leak["deduplicated_leak_free"]["test_metrics"][m] * 100 for m in metrics]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, raw_vals, w, label="Raw Split (26.9% Duplicate Leakage)", color=PALETTE["coral"])
    b2 = ax1.bar(x + w / 2, clean_vals, w, label="Deduplicated Leak-Free Split", color=PALETTE["teal"])

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.0), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Test Score (%)")
    ax1.set_title("The 91% Mirage: Legacy RandomForest on Dataturks")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.annotate(
        f"-{leak['accuracy_inflation_pp']:.1f} pp accuracy drop\nonce duplicates removed",
        xy=(0.18, clean_vals[0]),
        xytext=(0.75, 42),
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.4},
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": PALETTE["coral"]},
    )

    # Panel 2: Multi-source dataset audit
    audits = results["audits"]
    src_labels = ["Dataturks\n(Cyber-Trolls)", "Analytics Vidhya\n(Hate Speech)", "Davidson et al.\n(Hate/Offensive)"]
    clean_counts = [a["clean_unique_rows"] for a in audits]
    removed_counts = [a["raw_rows"] - a["clean_unique_rows"] for a in audits]

    y_pos = np.arange(len(src_labels))
    ax2.barh(y_pos, clean_counts, color=PALETTE["blue"], label="Clean Unique Tweets")
    ax2.barh(y_pos, removed_counts, left=clean_counts, color="#CBD5E1", label="Removed (Duplicates / Conflicts / Artifacts)")

    for i, a in enumerate(audits):
        pct_removed = (a["raw_rows"] - a["clean_unique_rows"]) / a["raw_rows"] * 100
        ax2.text(
            a["raw_rows"] + 400,
            i,
            f"{a['clean_unique_rows']:,} clean\n({pct_removed:.1f}% removed)",
            va="center",
            fontsize=9,
            color=PALETTE["navy"],
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(src_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(a["raw_rows"] for a in audits) * 1.32)
    ax2.set_xlabel("Number of Tweets")
    ax2.set_title("Multi-Source Corpus Audit (3 Datasets Harmonized)")
    ax2.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_profanity_and_taxonomy(results: dict, harmonized_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Lexical ambiguity of profanity + Davidson 3-class confusion matrix."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    dt = harmonized_df[harmonized_df["source"] == "dataturks"]
    probe_words = ["hate", "suck", "ass", "stupid", "shit", "fuck", "bitch", "loser"]
    agg_rates = []
    counts = []
    for w in probe_words:
        mask = dt["clean_text"].str.lower().str.contains(rf"\b{w}", regex=True, na=False)
        sub = dt.loc[mask, "label"]
        agg_rates.append(float(sub.mean()) * 100 if len(sub) else 0.0)
        counts.append(len(sub))

    order = np.argsort(agg_rates)
    words_sorted = [probe_words[i] for i in order]
    rates_sorted = [agg_rates[i] for i in order]
    counts_sorted = [counts[i] for i in order]

    colors = [PALETTE["amber"] if r < 60 else PALETTE["coral"] for r in rates_sorted]
    bars = ax1.barh(words_sorted, rates_sorted, color=colors)
    ax1.axvline(50, color=PALETTE["slate"], linestyle="--", linewidth=1.2, label="50% Coin-Flip Ambiguity")
    for bar, r, n in zip(bars, rates_sorted, counts_sorted, strict=True):
        ax1.text(r + 1.5, bar.get_y() + bar.get_height() / 2, f"{r:.1f}% (n={n:,})", va="center", fontsize=9)

    ax1.set_xlim(0, 100)
    ax1.set_xlabel("% of Tweets Labeled Aggressive (Dataturks)")
    ax1.set_title("Why Bag-of-Words Fails: 'Bad Words' Are Ambiguous")
    ax1.legend(loc="lower right", fontsize=9)

    # Panel 2: Davidson 3-class normalized confusion matrix
    tc = results["three_class_taxonomy"]
    cm = np.asarray(tc["confusion_matrix"], dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    class_labels = ["Neither\n(Safe)", "Offensive\nLanguage", "Hate\nSpeech"]

    sns.heatmap(
        cm_norm * 100,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax2,
        cbar_kws={"label": "Row Recall (%)"},
    )
    ax2.set_xlabel("Predicted Class")
    ax2.set_ylabel("True Class")
    ax2.set_title(
        f"Davidson 3-Class Nuance (Macro-F1={tc['macro_f1']:.3f})\n"
        "Hate Speech vs. Casual Offensive Language"
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_benchmark(results: dict, out_path: Path) -> None:
    """Figure 3: 5-Fold Stratified CV benchmark across all 5 model families."""
    _apply_style()
    rows = []
    for entry in results["cv_benchmark"]:
        m = entry["metrics_optimal"]
        rows.append(
            {
                "Model": entry["model"].replace(" (Word+Char+Ling)", "\n(Word+Char+Ling)").replace(" (Word BoW)", "\n(Word BoW)").replace(" (SVD + Linguistic)", "\n(SVD + Linguistic)"),
                "PR-AUC": m["pr_auc"],
                "ROC-AUC": m["roc_auc"],
                "Macro-F1": m["f1_macro"],
                "Brier (Lower=Better)": m["brier"],
            }
        )
    df_m = pd.DataFrame(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.55, 1]})

    melted = df_m.melt(id_vars="Model", value_vars=["PR-AUC", "ROC-AUC", "Macro-F1"], var_name="Metric", value_name="Score")
    sns.barplot(
        data=melted,
        y="Model",
        x="Score",
        hue="Metric",
        ax=ax1,
        palette=[PALETTE["coral"], PALETTE["blue"], PALETTE["teal"]],
    )
    ax1.set_xlim(0.65, 1.01)
    ax1.set_xlabel("5-Fold Stratified CV Score")
    ax1.set_ylabel("")
    ax1.set_title("Model Progression: Legacy BoW RF vs. Modern NLP")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)

    # Panel 2: Brier Score (probability calibration quality)
    brier_colors = [PALETTE["coral"] if i == 0 else PALETTE["teal"] for i in range(len(df_m))]
    bars = ax2.barh(df_m["Model"], df_m["Brier (Lower=Better)"], color=brier_colors)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(df_m["Brier (Lower=Better)"]) * 1.28)
    ax2.set_xlabel("Brier Score (Lower = Better Calibration)")
    ax2.set_ylabel("")
    ax2.set_title("Probability Calibration Quality")
    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_calibration(oof_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: Out-of-fold ROC, Precision-Recall, and Calibration Reliability curves."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    y_true = oof_df["y_true"].to_numpy()
    model_cols = [c for c in oof_df.columns if c != "y_true"]
    colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["purple"], PALETTE["amber"], PALETTE["coral"]]

    for col, color in zip(model_cols, colors, strict=True):
        probs = oof_df[col].to_numpy()
        lw = 2.6 if "Hybrid" in col else 1.7
        short_name = col.split(" (")[0]

        fpr, tpr, _ = roc_curve(y_true, probs)
        axes[0].plot(fpr, tpr, label=short_name, color=color, linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_true, probs)
        axes[1].plot(rec, prec, label=short_name, color=color, linewidth=lw)

        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        axes[2].plot(mean_pred, frac_pos, marker="o", markersize=4, label=short_name, color=color, linewidth=lw)

    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1)
    axes[0].set_title("ROC Curve (5-Fold OOF)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].axhline(y_true.mean(), linestyle="--", color="#94A3B8", lw=1, label="No-Skill Baseline")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    axes[2].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1, label="Perfect Calibration")
    axes[2].set_title("Reliability (Calibration) Curve")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Positive Frequency")
    axes[2].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_domain(results: dict, out_path: Path) -> None:
    """Figure 5: Cross-domain generalization heatmap (single-source collapse vs. unified resilience)."""
    _apply_style()
    cd = results["cross_domain_matrix"]
    train_order = ["dataturks", "analytics_vidhya", "davidson", "unified_multi_source"]
    test_order = ["dataturks", "analytics_vidhya", "davidson"]
    row_labels = [
        "Train: Dataturks\n(Cyber-Trolls)",
        "Train: Analytics Vidhya\n(Hate Speech)",
        "Train: Davidson\n(Hate/Offensive)",
        "Train: Unified\n(All 3 Combined)",
    ]
    col_labels = ["Test: Dataturks", "Test: Analytics Vidhya", "Test: Davidson"]

    roc_mat = np.array([[cd[tr][te]["roc_auc"] for te in test_order] for tr in train_order])
    f1_mat = np.array([[cd[tr][te]["f1_macro"] for te in test_order] for tr in train_order])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    sns.heatmap(
        roc_mat,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.55,
        vmax=0.98,
        xticklabels=col_labels,
        yticklabels=row_labels,
        ax=ax1,
    )
    ax1.set_title("Cross-Domain ROC-AUC\n(Single-Source Collapse vs. Unified Model)")

    sns.heatmap(
        f1_mat,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0.45,
        vmax=0.95,
        xticklabels=col_labels,
        yticklabels=row_labels,
        ax=ax2,
    )
    ax2.set_title("Cross-Domain Macro-F1\n(Generalization Under Domain Shift)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_linguistic_and_drivers(harmonized_df: pd.DataFrame, model_path: Path, out_path: Path) -> None:
    """Figure 6: Psycholinguistic signal differences + top global interpretable model weights."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=180)

    sample_df = harmonized_df.sample(n=min(12_000, len(harmonized_df)), random_state=42)
    ext = LinguisticFeatureExtractor()
    feat_rows = [ext.extract_single(t) for t in sample_df["raw_text"]]
    feat_df = pd.DataFrame(feat_rows)
    feat_df["Label"] = sample_df["label"].map({0: "Safe / Non-Aggressive", 1: "Aggressive / Toxic"}).to_numpy()

    signals = [
        ("vader_neg", "VADER Negativity"),
        ("profanity_count", "Profanity Count"),
        ("second_person_ratio", "Directedness ('you/your')"),
        ("uppercase_ratio", "ALL-CAPS Ratio"),
    ]
    means = []
    for col, label in signals:
        m0 = feat_df.loc[feat_df["Label"] == "Safe / Non-Aggressive", col].mean()
        m1 = feat_df.loc[feat_df["Label"] == "Aggressive / Toxic", col].mean()
        ratio = m1 / max(m0, 1e-6)
        means.append({"Signal": label, "Aggressive / Safe Lift (x)": ratio})

    lift_df = pd.DataFrame(means).sort_values("Aggressive / Safe Lift (x)", ascending=True)
    bars = ax1.barh(lift_df["Signal"], lift_df["Aggressive / Safe Lift (x)"], color=PALETTE["purple"])
    ax1.axvline(1.0, color=PALETTE["slate"], linestyle="--", lw=1.2, label="1.0x (No Difference)")
    for bar in bars:
        w = bar.get_width()
        ax1.text(w + 0.08, bar.get_y() + bar.get_height() / 2, f"{w:.2f}x", va="center", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, lift_df["Aggressive / Safe Lift (x)"].max() * 1.25)
    ax1.set_xlabel("Relative Mean Lift in Aggressive vs. Safe Tweets")
    ax1.set_title("Psycholinguistic Signatures of Online Aggression")
    ax1.legend(loc="lower right")

    # Panel 2: Top global word weights from interpretable linear explainer
    explainer = joblib.load(model_path)
    union = explainer.explainer_pipeline.named_steps["features"]
    clf = explainer.explainer_pipeline.named_steps["clf"]
    word_names = union.transformer_list[0][1].get_feature_names_out()
    word_coefs = clf.coef_[0][: len(word_names)]

    top_pos_idx = np.argsort(word_coefs)[-8:]
    top_neg_idx = np.argsort(word_coefs)[:8]
    sel_idx = np.concatenate([top_neg_idx, top_pos_idx])
    sel_words = [str(word_names[i]) for i in sel_idx]
    sel_vals = [float(word_coefs[i]) for i in sel_idx]
    bar_colors = [PALETTE["teal"] if v < 0 else PALETTE["coral"] for v in sel_vals]

    ax2.barh(sel_words, sel_vals, color=bar_colors)
    ax2.axvline(0, color=PALETTE["navy"], lw=1)
    ax2.set_xlabel("Log-Odds Weight (Red = Aggressive, Teal = Safe)")
    ax2.set_title("Top Global Word Drivers (Interpretable Linear Model)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(project_root: Path) -> list[Path]:
    """Generate all 6 publication-quality figures in reports/figures/."""
    results = json.loads((project_root / "reports" / "experiment_results.json").read_text(encoding="utf-8"))
    harmonized_df = pd.read_csv(project_root / "data" / "processed" / "tweets_harmonized.csv")
    oof_df = pd.read_csv(project_root / "data" / "processed" / "oof_predictions.csv")
    model_path = project_root / "app" / "models" / "classifier.pkl"

    fig_dir = project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        fig_dir / "01_leakage_forensics.png",
        fig_dir / "02_profanity_vs_aggression.png",
        fig_dir / "03_model_benchmark.png",
        fig_dir / "04_roc_pr_calibration.png",
        fig_dir / "05_cross_domain_generalization.png",
        fig_dir / "06_linguistic_signals_and_drivers.png",
    ]

    plot_leakage_forensics(results, outputs[0])
    plot_profanity_and_taxonomy(results, harmonized_df, outputs[1])
    plot_model_benchmark(results, outputs[2])
    plot_roc_pr_calibration(oof_df, outputs[3])
    plot_cross_domain(results, outputs[4])
    plot_linguistic_and_drivers(harmonized_df, model_path, outputs[5])

    print(f"Generated {len(outputs)} figures in {fig_dir}")
    return outputs
