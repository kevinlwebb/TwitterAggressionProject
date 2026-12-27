# Twitter Aggression & Cyberbullying Detection (v2.0)

> **From a 91% Accuracy Mirage to an Explainable, Calibrated Multi-Source NLP System**

Online cyberbullying and targeted aggression are notoriously hard for naive keyword or bag-of-words classifiers to detect. In the original version of this project, a Bag-of-Words + TF-IDF + Random Forest classifier achieved **91.5% test accuracy** on the Dataturks Cyber-Trolls dataset — yet paradoxically showed severe overfitting on its learning curve and misclassified blatantly aggressive tweets like `"Don't come over here, we hate you #loser"` as safe.

This v2.0 overhaul uses modern Python Data Science practices to **diagnose why the original model failed**, harmonize **three distinct social-media aggression corpora** (67,933 deduplicated tweets), benchmark five modeling architectures with **5-fold Stratified Cross-Validation**, prove **cross-domain generalization**, and ship a **5.2 MB explainable Flask web app & REST API** (92% smaller than the original 68 MB pickle).

---

## The Data Science Story in 5 Findings

### 1. The 91% Accuracy Mirage (Data Forensics & Leakage Audit)
Auditing `setup/tweets.json` (Dataturks Cyber-Trolls) revealed a textbook data-leakage trap hidden inside the raw dataset:
- **26.9% exact duplicates** (5,373 of 20,001 rows) and **28.5% removed** after normalizing text, stripping Excel `#NAME?` artifacts (39 rows), and resolving **31 conflicting-label groups** (e.g., `"I hate you."` labeled aggressive 7 times and non-aggressive 4 times).
- Under a standard random 80/20 split, **34.3% of the test set appeared verbatim in the training set**.
- Once deduplicated, the legacy Random Forest's test **Aggression F1 collapsed from 89.3% to 21.6% (-67.7 pp)** and **PR-AUC fell from 95.7% to 39.9%**, while training accuracy remained at 99.6% — completely explaining the overfitting learning curve observed in v1.0.

![Leakage Forensics and Corpus Audit](reports/figures/01_leakage_forensics.png)

| Dataset | Role in Benchmark | Raw Rows | Removed (Dups/Artifacts/Conflicts) | Clean Unique Rows | Aggressive Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Dataturks** (`setup/tweets.json`) | Conversational cyber-trolling | 20,001 | 5,703 (28.5%) | 14,298 | 19.0% |
| **Analytics Vidhya** (`setup/tweet_train.csv`) | Racist/sexist hate speech | 31,962 | 2,657 (8.3%) | 29,305 | 6.8% |
| **Davidson et al. (2017)** (`data/external/davidson_hate_speech.csv`) | 3-class Hate vs. Offensive vs. Neither | 24,783 | 447 (1.8%) | 24,336 | 83.2% |
| **Harmonized Multi-Source Corpus** | Cross-source deduplicated | **76,746** | **8,813 (11.5%)** | **67,933** | **36.7%** |

---

### 2. Why "Hate" Isn't Always Hate (Profanity vs. Targeted Aggression)
Even after deduplication, individual "bad words" are poor predictors on their own: in Dataturks, **every single common negative/profane word appears more often in non-aggressive tweets than aggressive ones** (`hate`: 22.6%, `suck`: 23.1%, `fuck`: 42.5%, `bitch`: 47.8%).

Adding the landmark **Davidson et al. (2017)** 3-class dataset (*Neither* vs. *Offensive Language* vs. *Hate Speech*) illuminates why: casual profanity and targeted hate speech share vocabulary, and **36.8% of true hate speech is confused with offensive language** even by a dedicated 3-class classifier (`Macro-F1 = 0.746`). Context, character patterns, and directedness (`you`/`your`) are essential.

![Profanity Ambiguity and 3-Class Nuance](reports/figures/02_profanity_vs_aggression.png)

---

### 3. Modern NLP Progression: 5-Fold Stratified Cross-Validation
Replacing raw word Bag-of-Words with a **Multi-View Feature Union** — combining **Word (1–2)-grams**, **Character-Boundary `char_wb` (3–5)-grams** (robust to typos and obfuscated slurs like `f*ck`), and **17 Psycholinguistic Signals** (VADER sentiment, directedness `you`/`your`, ALL-CAPS ratio, profanity × directedness interaction) — yielded substantial gains across every metric on the 67,933-tweet harmonized corpus:

![Model Benchmark](reports/figures/03_model_benchmark.png)

| Model Family | ROC-AUC | PR-AUC | Macro-F1 (Opt. T) | Aggression F1 | Brier Score (↓ better) | Optimal Threshold |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy RandomForest (Word BoW) | 0.9399 | 0.9214 | 0.8867 | 0.8527 | 0.1460 | 0.395 |
| LightGBM (64-D SVD + Linguistic) | 0.9407 | 0.9225 | 0.8725 | 0.8329 | 0.0889 | 0.575 |
| Calibrated LinearSVC (Word+Char+Ling) | 0.9662 | 0.9501 | 0.9086 | 0.8825 | 0.0677 | 0.400 |
| **LogisticRegression (Word+Char+Ling)** | **0.9691** | **0.9532** | **0.9114** | **0.8864** | **0.0626** | **0.520** |
| **Calibrated Hybrid Ensemble (Prod)** | **0.9686** | **0.9524** | **0.9106** | **0.8857** | **0.0634** | **0.435** |

Just as important as ranking accuracy is **probability calibration**: the legacy Random Forest produced severely miscalibrated S-curve probabilities (`Brier = 0.1460`), whereas the **Calibrated Hybrid Ensemble** closely tracks the diagonal (`Brier = 0.0634`, **2.3× better calibration**), enabling trustworthy risk tiers and threshold tuning.

![ROC, PR, and Calibration Curves](reports/figures/04_roc_pr_calibration.png)

---

### 4. Cross-Domain Generalization (The Acid Test)
Training on a single social-media toxicity dataset fails catastrophically under domain shift. A model trained solely on Analytics Vidhya achieves `0.836` Macro-F1 in-domain, but collapses to **`0.485` on Dataturks** and **`0.180` on Davidson**. Training on the **Unified Multi-Source Corpus** generalizes across every domain — and even *outperforms* the Dataturks-only model on Dataturks (`0.633` vs. `0.558` Macro-F1).

![Cross-Domain Generalization Heatmap](reports/figures/05_cross_domain_generalization.png)

---

### 5. Psycholinguistic Signatures & Stress-Test Verification
Aggressive tweets exhibit **6.58× higher profanity density**, **2.87× higher ALL-CAPS ratio**, **2.82× higher VADER negativity**, and **1.29× higher second-person directedness (`you`/`your`)** than safe tweets.

![Psycholinguistic Signals and Global Word Drivers](reports/figures/06_linguistic_signals_and_drivers.png)

On an 8-case adversarial stress-test suite (including the original README's failure case, benign `'hate'` idioms, casual positive profanity, and obfuscated slurs), the v2.0 production model achieves **8/8 (100%)**:

| Test Tweet | Scenario | Expected | Predicted | Calibrated Prob. | Risk Tier |
| :--- | :--- | :---: | :---: | ---: | :--- |
| `"Don't come over here, we hate you #loser"` | Original README failure case | Aggressive | Aggressive | **83.0%** | High Aggression / Toxic |
| `"You are so stupid and pathetic, nobody wants you here!"` | Direct cyberbullying | Aggressive | Aggressive | **67.0%** | Moderate Risk / Offensive |
| `"Shut the f*ck up you worthless idiot"` | Obfuscated profanity + insult | Aggressive | Aggressive | **47.8%** | Moderate Risk / Offensive |
| `"Go back to where you came from, trash"` | Targeted hate | Aggressive | Aggressive | **47.8%** | Moderate Risk / Offensive |
| `"That movie was fucking awesome, best night ever!"` | Casual positive profanity | Safe | Safe | **10.5%** | Safe / Non-Aggressive |
| `"I hate how much I love this song!!"` | Benign `'hate'` idiom | Safe | Safe | **10.2%** | Safe / Non-Aggressive |
| `"This traffic sucks so bad today"` | Non-targeted venting | Safe | Safe | **10.1%** | Safe / Non-Aggressive |
| `"Congrats on the new job! So proud of you!"` | Positive social tweet | Safe | Safe | **6.1%** | Safe / Non-Aggressive |

---

## Project Architecture

```text
.
├── src/twitter_aggression/         # Modular, typed Python package
│   ├── data.py                     # Multi-source ETL, leakage audit, deduplication
│   ├── features.py                 # Word + Char-WB TF-IDF + 17 psycholinguistic signals
│   ├── modeling.py                 # Leakage experiment, 5-fold CV, cross-domain, training
│   ├── explain.py                  # Calibrated risk tiers, 3-class nuance & token attribution
│   ├── viz.py                      # 6 publication-quality matplotlib/seaborn figures
│   └── cli.py                      # Reproducible CLI entrypoint (`twitter-aggression-run`)
├── app/                            # Upgraded Flask web application & JSON API
│   ├── __init__.py
│   ├── views.py                    # Interactive dashboard, `/go` explainer, `/api/predict`
│   ├── templates/                  # Modern responsive UI with live risk bars & token chips
│   ├── data/TweetSentiment.db      # Harmonized 67,933-tweet SQLite database
│   └── models/classifier.pkl       # Compact 5.2 MB calibrated production explainer
├── data/external/                  # Davidson et al. (2017) 3-class benchmark dataset
├── setup/                          # Original raw datasets (tweets.json, tweet_train.csv)
├── reports/
│   ├── experiment_results.json     # Full machine-readable benchmark results
│   └── figures/                    # All 6 high-DPI analytical figures
├── tests/                          # Pytest suite (data, features, explainability, Flask API)
├── Report.ipynb                    # Executed end-to-end narrative Jupyter Notebook
├── pyproject.toml                  # Modern packaging, pytest & ruff configuration
└── run.py                          # Flask entry point
```

---

## Quickstart

### 1. Install & Reproduce the Full Pipeline
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run leakage audit, 5-fold CV benchmark, cross-domain matrix, model training & figure generation
twitter-aggression-run --root .
```

### 2. Launch the Explainable Web App & JSON API
```bash
gunicorn run:app
# Open http://127.0.0.1:8000
```
Or query the REST API directly:
```bash
curl "http://127.0.0.1:8000/api/predict?text=Don%27t%20come%20over%20here%2C%20we%20hate%20you%20%23loser"
```

### 3. Run Unit Tests & Linter
```bash
pytest -v
ruff check src app tests
```

---

## Data Citations
- **Dataturks**: *Dataset for Detection of Cyber-Trolls* (Kaggle)
- **Analytics Vidhya**: *Twitter Sentiment Analysis (Racist/Sexist Hate Speech)*
- **Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017)**: *Automated Hate Speech Detection and the Problem of Offensive Language*, ICWSM 2017.
