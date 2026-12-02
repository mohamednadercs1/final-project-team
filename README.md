# Movie Commercial Success Prediction 🎬

Predicts whether a film will be commercially successful from information available **before release**
(budget, genre, cast/director/studio track record, release timing), and tests whether critic scores add
predictive value on top of that.

**Live demo:** https://final-project-team-ngka34j8cngwqdmr3sccjx.streamlit.app

> **Headline result:** pre-release information gives a modest but real signal (test PR-AUC ≈ 0.66–0.69
> vs 0.50 for a random model on the ROI target). It is not a reliable greenlight oracle. The easier
> revenue ≥ $100M target reaches test PR-AUC ≈ 0.87–0.89, but it is dominated by budget.
> See [Results](#results) and [Known limitations](#known-limitations).

## Repository structure

```
final_project_team/
├── README.md
├── requirements.txt
├── pytest.ini
├── .env.example
├── src/            # config, data_cleaning, tmdb_enrichment, scraper, review_scraper,
│                   # features, history_lagged, train_models, baselines, critic_study, experiments, app
├── scripts/        # setup_repo.sh
├── notebooks/      # final_project.ipynb
├── tests/          # pytest suite (leakage tests, scraper tests)
├── dev/            # make_sample_data.py (synthetic data for smoke tests)
├── data/           # not tracked: raw Kaggle CSVs + generated files
├── models/         # deployment artifacts (.joblib), committed so the demo app runs online
└── reports/        # metrics tables and figures
```

## Pipeline

```
data/tmdb_5000_*.csv ─► data_cleaning ─► tmdb_enrichment ─► scraper + review_scraper ─► features ─► train_models ─► app
     (Kaggle)             parse, 0→NaN     TMDB API v3      OMDb       history +    4 models + ensemble,  Streamlit
                                                                       seasonality  CV + temporal test
                                                                                         │
                                                                              baselines · critic_study
```

## Setup

```bash
git clone https://github.com/mohamednadercs1/final-project-team.git final_project_team
cd final_project_team
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                       # then paste your keys (Windows: copy)
```

Python 3.11 is recommended. The final results below were produced with Python 3.11 and the latest
releases at the time (pandas 3.1, NumPy 2.4, scikit-learn 1.9, XGBoost 3.2, LightGBM 4.7, SHAP 0.51).
Different library versions can change the numbers slightly.

1. Download the **TMDB 5000 Movie Dataset** from Kaggle into `data/`
   (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`). The data is not included in this repository.
2. Free API keys: [TMDB](https://www.themoviedb.org/settings/api) (v3 key or v4 token) and
   [OMDb](https://www.omdbapi.com/apikey.aspx) (activate via the email link).

## Run

```bash
python src/data_cleaning.py          # -> data/movies_parsed.pkl
python src/tmdb_enrichment.py        # -> data/tmdb_enriched.csv   (~4,800 requests, cached/resumable)
python src/scraper.py --limit 900    # -> data/critic_scores.csv + data/enriched.csv
                                     #    (OMDb free tier = 1,000/day; re-run daily)
python src/review_scraper.py --contact you@example.com --limit 300 --merge
                                     # -> data/critic_scores_scraped.csv, gaps of critic_scores.csv filled
python src/features.py               # -> data/modeling_frame.pkl
python src/train_models.py           # ROI target (default)
python src/train_models.py --target revenue   # revenue >= $100M target (also: --target tier)
python src/baselines.py              # ablations + lag sensitivity  -> reports/
python src/critic_study.py           # critic-score comparison      -> reports/
python src/experiments.py          # CV comparison of model variants (train period only) -> reports/experiments_cv.csv
pytest -q                            # unit + leakage tests
streamlit run src/app.py
```

Notes:
- Always run `scraper.py` **before** `review_scraper.py --merge`, because `scraper.py` rewrites `critic_scores.csv`.
- `scraper.py` also writes `data/enriched.csv`, a compatibility file that `notebooks/final_project.ipynb`
  reads (section 11, critic reception). Run `scraper.py` before executing the notebook.
- After any change to the critic scores, re-run `features.py` and then `train_models.py`.
- Steps 2–3b are optional for a first run (you get a greenlight-only model from the Kaggle data).
- No keys at all? Smoke-test with synthetic data: `python dev/make_sample_data.py --n 2500 --extras`
  (the numbers from synthetic data are not real results).

## Design decisions

- **Targets:** `success_roi` = revenue ≥ 2.5× budget (default), `success_rev` = revenue ≥ $100M,
  `tier` = Low (<1×) / Medium / High (≥2.5×). Revenue is never imputed.
- **Data cleaning:** the movies and credits files are merged on movie id; JSON columns (genres,
  production companies, cast, crew, keywords) are parsed; budget/revenue/runtime = 0 are treated as
  missing. Of 4,795 films, 3,829 remain after dropping films without usable budget/revenue
  (3 are flagged as suspected foreign-currency entries).
- **Web scraping:** `review_scraper.py` reads Wikipedia film articles with `requests` + `BeautifulSoup`
  and extracts the Rotten Tomatoes (critics) percentage and the Metacritic score from the
  "Critical response" text. Rotten Tomatoes itself is not scraped because its terms of use forbid
  it. The scraper checks `robots.txt` for every URL, identifies itself with a descriptive
  User-Agent, waits ≥ 1 s between requests, backs off on 429/5xx, and is resumable.
  OMDb values take precedence when both sources have a score.
- **Look-ahead bias:** `popularity`, `vote_average`, `vote_count`, IMDb rating and RT *audience* score
  are measured after release and excluded from every model (enforced in `train_models.py` and covered
  by `tests/test_leakage.py`). Director/cast/studio history uses only earlier films. Critic scores
  (Tomatometer / Metascore) are fetched today, so the critic model is "post-screening", not strictly
  pre-release.
- **Greenlight gap:** films are greenlit 12–24 months before release, so `history_lagged.py` lets a
  film see only films released at least N days earlier (also removes same-day ties, which the
  original implementation leaked; documented as an `xfail` test). The default is
  `HISTORY_LAG_DAYS = 365` in `src/config.py`, so all reported results already assume a 365-day gap.
- **Features:** 76 greenlight features plus the critic score for the critic model. They split into
  64 non-history features (budget and budget-to-genre ratio, runtime, genres, release
  month/season/day of week, and other film attributes) and 12 history features: for the director, the
  top cast and the studio, the mean log-ROI, log-revenue and rating of earlier films and the number of
  earlier films (`*_prior_log_roi`, `*_prior_log_rev`, `*_prior_vote`, `*_n_prior`).
- **Validation:** stratified 5-fold CV for model/threshold selection; the most recent 20% of films is a
  temporal test set never used for tuning. `baselines.py` adds an expanding-window (time-respecting) CV.
- **Model-variant experiments:** `experiments.py` compares model variants with CV on the training period
  only (the test set is never used) and writes `reports/experiments_cv.csv`.
- **Thresholds:** the F1-optimal and cost-optimal decision thresholds are chosen on out-of-fold training
  predictions and then applied to the test set, so the test set is never used for tuning.
- **Models:** Logistic Regression (baseline), Random Forest, LightGBM, XGBoost, and a soft-voting
  ensemble of Logistic Regression + LightGBM + XGBoost, all with class-imbalance handling.
- **Metrics:** PR-AUC (primary, compare with the base rate), ROC-AUC, accuracy, balanced accuracy, F1,
  precision, recall, and a cost-benefit confusion matrix (`--cost-fp`, `--cost-fn`, in $M).
- **Explainability:** SHAP summary and bar plots and tree feature importance for the selected model
  (saved in `reports/`).
- **Deployed model:** the better of LightGBM / XGBoost by CV PR-AUC (XGBoost), refit on all films.
  The soft-voting ensemble is evaluated only and is not deployed.

## Results

Two targets are evaluated on the same temporal split. Train: 3,063 films (1916–2011). Temporal test
set: 766 films (2011–2016). Numbers come from the final run (`reports/metrics_roi.csv`,
`reports/metrics_revenue.csv`).

### Main target: ROI ≥ 2.5× budget

Base rate: 42.0% of train films and 49.7% of test films are successes (random PR-AUC = 0.497).

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Accuracy | Balanced Acc | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.656 | 0.658 | 0.654 | 0.597 | 0.598 | 0.661 | 0.568 | 0.790 |
| Random Forest | 0.652 | 0.662 | 0.675 | 0.617 | 0.618 | 0.673 | 0.586 | 0.790 |
| LightGBM | 0.650 | 0.677 | 0.668 | 0.604 | 0.606 | 0.672 | 0.572 | 0.814 |
| **XGBoost (deployed)** | 0.651 | 0.680 | 0.671 | 0.595 | 0.597 | 0.672 | 0.563 | 0.835 |
| Ensemble (LR + LGBM + XGB) | 0.671 | 0.685 | 0.676 | 0.614 | 0.614 | 0.654 | 0.589 | 0.735 |

**Findings**
- Pre-release information gives a modest but real signal: test PR-AUC 0.658–0.685 vs 0.497 for a
  random model (ROC-AUC 0.65–0.68).
- The models are statistically close on 766 test films. The ensemble has the highest PR-AUC, but its
  advantage over XGBoost (0.685 vs 0.680) is far inside the bootstrap CI (XGBoost: [0.632, 0.730]).
- Accuracy is 0.60–0.62 (vs about 0.50 for a constant prediction). The decision threshold maximises F1
  on out-of-fold training predictions, which favours recall over accuracy.
- With a ~50% base rate, "predict success for every film" already reaches F1 ≈ 0.66, so F1 alone does
  not show skill here (Logistic Regression and the ensemble are even slightly below it); PR-AUC and the
  cost analysis are the primary metrics.
- Test ROC-AUC is lower than CV ROC-AUC (e.g. Logistic Regression 0.714 → 0.654, XGBoost 0.704 →
  0.671), which is consistent with drift over time. CV and test PR-AUC are not directly comparable
  because the base rates differ (0.42 vs 0.50).
- Business view (false positive = $25M, false negative = $10M): the models beat the best naive policy
  ("greenlight nothing", $3,810M) by $100M–$300M (about 3–8%) while greenlighting only 31–61 of the 766
  test films. Thresholds are chosen on out-of-fold training predictions, not on the test set, but the
  result still depends strongly on the assumed costs.
- Top SHAP features: `log_budget`, `log_budget_to_genre_ratio`, `runtime`, `studio_prior_log_roi`,
  `release_dow`, `cast_prior_log_roi`.
- Critic scores (743 of the 766 test films have one) help Logistic Regression (ΔPR-AUC +0.043, 95% CI
  [+0.016, +0.071]) but not clearly XGBoost (+0.031, CI [−0.001, +0.069]; the CI only just includes 0).
  The critic model is post-screening, not strictly pre-release.

![SHAP feature importance](reports/shap_bar_roi.png)
![PR and ROC curves](reports/curves_roi.png)

### Secondary target: revenue ≥ $100M

Base rate: 27.6% of train films and 40.5% of test films (random PR-AUC = 0.405).

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Accuracy | Balanced Acc | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.729 | 0.873 | 0.900 | 0.825 | 0.817 | 0.782 | 0.789 | 0.774 |
| Random Forest | 0.740 | 0.882 | 0.908 | 0.836 | 0.828 | 0.795 | 0.801 | 0.790 |
| LightGBM | 0.734 | 0.890 | 0.908 | 0.834 | 0.827 | 0.793 | 0.800 | 0.787 |
| XGBoost | 0.735 | 0.890 | 0.910 | 0.826 | 0.825 | 0.793 | 0.767 | 0.819 |
| Ensemble (LR + LGBM + XGB) | 0.747 | 0.891 | 0.912 | 0.836 | 0.829 | 0.796 | 0.799 | 0.794 |

**Findings**
- This target is much easier (test PR-AUC 0.87–0.89 vs 0.405 random, accuracy 0.83 vs 0.595 for always
  predicting "no"), but it is dominated by budget: `log_budget` has a mean |SHAP| of 0.929, about 2.8×
  the next feature. In practice it mostly separates big-budget films from small ones, which is not the
  same as being profitable.
- CV and test PR-AUC are not comparable: the success rate rises from 27.6% (train) to 40.5% (test),
  which is consistent with nominal (not inflation-adjusted) dollars making a fixed $100M threshold
  easier over time.
- Business view: savings of $1,275M–$1,430M vs the best naive policy ("greenlight nothing", $3,100M),
  about 41–46%.
- Critic scores help both models, with the whole CI above 0: Logistic Regression +0.019
  [+0.007, +0.033], XGBoost +0.017 [+0.004, +0.032]. The gains are small.

### Robustness checks (`baselines.py`, `critic_study.py`, ROI target)

| Question | Script | Result |
|---|---|---|
| How much comes from budget alone? | `baselines.py` | Little. Budget-only XGBoost PR-AUC 0.552 vs 0.680 full (Δ +0.127, CI [+0.083, +0.172]); Logistic Regression 0.519 vs 0.658. Random baseline: 0.497. |
| Do director/cast/studio history features help? | `baselines.py` | They carry signal alone (history-only: XGBoost 0.611, Logistic Regression 0.582), but adding them to the other 64 features is not significant (XGBoost Δ +0.011, CI [−0.018, +0.043]; Logistic Regression Δ +0.007, CI [−0.009, +0.023]). |
| Does a longer greenlight gap change the results? | `baselines.py` | Barely. The main results already use a 365-day lag. At 545 and 730 days XGBoost PR-AUC changes by +0.002 and 0.000, and Logistic Regression by −0.003 and −0.008, with CIs that include or touch 0. |
| Do critic scores add value? | `critic_study.py` | Logistic Regression yes (+0.043); XGBoost not clearly (+0.031, CI [−0.001, +0.069]). Critic-only (0.58–0.60) and budget + critic (0.59) are far below the full model. |
| Is critic coverage biased? | `critic_study.py` | Coverage is 81% of the 3,829 modeled films (77% of train, 97% of test) but only 0–23% before 1975. Covered test films have a higher median budget ($30M vs $5M; only 23 test films are uncovered). |

Detailed tables are saved in `reports/` (`metrics_roi.csv`, `cost_benefit_roi.csv`, `ablation_roi.csv`,
`lag_sweep_roi.csv`, `critic_study_roi.csv`, `metrics_revenue.csv`, `cost_benefit_revenue.csv`, `experiments_cv.csv`).

## Validating the scraper on the real site

The unit tests use hand-written HTML, so they check the parsing logic, not the live pages. After the
first real run, spot-check the output:

```bash
python src/review_scraper.py --contact you@example.com --limit 30
python - <<'PY'
import pandas as pd; d = pd.read_csv('data/critic_scores_scraped.csv')
print(d['status'].value_counts()); print(d.sample(10, random_state=0)[['title','year','wiki_title','rt_critic','metacritic']])
PY
```
Open 5–10 of the printed articles and confirm the numbers and that `wiki_title` is the right film
(a remake with the same title would be a wrong match). Report the match rate in your write-up.

## Tests

`pytest -q` runs the unit tests, the scraper tests (fake network, no internet needed) and the leakage
tests: one film's outcome is perturbed and the features of every film that must not know it are checked
for equality. Currently: 37 passed, 1 xfailed (the xfail documents the old same-day-ties leak).

## Known limitations

- Nominal (not inflation-adjusted) dollars; revenue is box office only. This also makes the fixed
  $100M threshold easier to reach in later years.
- Films with missing budget/revenue are dropped (4,795 → 3,829 films), biasing toward well-documented
  releases.
- TMDB's current figures largely match the Kaggle snapshot, so API corrections fill only some zeros.
- Critic-score coverage is partial: 65% of all 4,795 films and 81% of the 3,829 modeled films, with
  very low coverage before 1975. The critic comparison covers only films with a score, and the covered
  films are larger-budget.
- Wikipedia scores are the snapshot an editor typed in (usually near release), not every article quotes
  both scores, and coverage is biased toward well-known films. `critic_study.py` reports coverage and
  compares covered vs uncovered films.
- The test set is a few hundred films, so metric differences are noisy; read the bootstrap CIs.
- Predicted probabilities come from class-weighted models and are not calibrated.
- Cost-based savings depend strongly on the assumed costs (FP = $25M, FN = $10M).
- The revenue ≥ $100M target is largely a budget-size classifier; do not read its high scores as
  evidence of strong forecasting skill.

## Data & credits

TMDB 5000 Movie Dataset (Kaggle) · TMDB API · OMDb API · critic scores extracted from Wikipedia
articles (text under CC BY-SA 4.0; only the numeric scores are stored). This product uses the TMDB API but is not
endorsed or certified by TMDB.

## Team & Contributions

| Member | Role | Main deliverables (in this repo) |
|---|---|---|
| **Ahmed Hamed Abdelazim** | Task 1: Data Cleaning & EDA | `src/data_cleaning.py` → `data/movies_parsed.pkl`; EDA in `notebooks/final_project.ipynb` |
| **Aliaa Abdelrahman Talba** | Task 2: API Integration (TMDB API) | `src/tmdb_enrichment.py` → `data/tmdb_enriched.csv` |
| **Tasneem Khaled Saad** | Task 3: Web Scraping (Critic Reception) | `src/scraper.py`, `src/review_scraper.py` → `data/critic_scores.csv`, `data/critic_scores_scraped.csv` |
| **Mohanad Yasser Ahmed Khairy** | Task 4: Feature Engineering & Data Merging | `src/features.py`, `src/history_lagged.py` → `data/modeling_frame.pkl` |
| **Mohamed Nader Galal Khaled** | Task 5: Modeling, Evaluation & Final Report | `src/train_models.py`, `src/baselines.py`, `src/critic_study.py`, `src/app.py`, final report & presentation |

The course brief names the deliverables differently from the files in this repo. The equivalents are:
`clean_tmdb.csv` → `data/movies_parsed.pkl`, `tmdb_api_features.csv` → `data/tmdb_enriched.csv`,
`scraped_scores.csv` → `data/critic_scores_scraped.csv` (merged into `data/critic_scores.csv`),
`final_dataset.csv` → `data/modeling_frame.pkl`.

### What each member did

**Task 1 — Data Cleaning & EDA (Ahmed Hamed Abdelazim)**
- Loaded the TMDB 5000 movies and credits files and merged them on movie id.
- Parsed the JSON columns (genres, production companies, cast, crew, keywords).
- Handled budget/revenue = 0 (treated as missing), other missing values, and duplicates.
- Defined the success targets (revenue ≥ $100M and ROI ≥ 2.5×) and produced the EDA (target
  distribution, budget vs. revenue, genres, seasons) with 5–7 visualizations.
- Report sections: Dataset Description, EDA, Data Cleaning.

**Task 2 — API Integration (Aliaa Abdelrahman Talba)**
- Registered for a TMDB API key and fetched, per movie id: popularity, vote average/count, production
  companies, runtime, release info, top cast.
- Implemented rate-limit handling, retries, and 404/missing-response handling.
- Cached all responses as JSON (resumable run) and cleaned the returned data (duplicates, parsing,
  unified column names).
- Report sections: API Integration, Challenges.

**Task 3 — Web Scraping (Tasneem Khaled Saad)**
- Chose the sources and checked `robots.txt` (Wikipedia articles for RT/Metacritic scores; Rotten
  Tomatoes itself is not scraped because its terms of use forbid it).
- Wrote the scraper (`requests` + `BeautifulSoup`) with a descriptive User-Agent, ≥ 1 s delay, and
  backoff on 429/5xx.
- Matched titles to TMDB (title + year), handled missing films/scores, and validated data quality.
- Report sections: Web Scraping, Ethics/Limitations.

**Task 4 — Feature Engineering & Data Merging (Mohanad Yasser Ahmed Khairy)**
- Merged TMDB CSV + API + scraped scores into one modeling dataset.
- Built features: release month/season, genre count and one-hot, director/cast/studio history, company
  size, log budget.
- Handled encoding, scaling, missing values, feature selection, and a leakage-free train/test split
  (no revenue-derived features; history uses only earlier films).
- Report sections: Feature Engineering, Data Integration.

**Task 5 — Modeling, Evaluation & Final Report (Mohamed Nader Galal Khaled)**
- Trained Logistic Regression, Random Forest, LightGBM, XGBoost and an ensemble with class-imbalance
  handling and stratified cross-validation (fixed hyperparameters; decision thresholds are tuned on
  out-of-fold predictions).
- Evaluated on a temporal test set (Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, confusion matrix,
  cost analysis) for both targets.
- Tested whether critic scores improve prediction (with vs. without, bootstrap CIs) and ran the
  ablation and greenlight-gap robustness checks.
- Produced SHAP/feature-importance explanations, the Streamlit app, the final report, and the
  presentation.