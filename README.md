# Online Shoppers Purchase Prediction

Will an online visitor buy? Five classifiers compared on the UCI Online Shoppers Purchasing
Intention dataset, plus a Streamlit app that shows the story behind the scores.

**Result:** the Decision Tree wins — accuracy **0.902**, F1 **0.674**, recall **0.644** on a
held-out test set, against a **0.844** "always predict no purchase" baseline.

## The notebook

`online_shoppers_5_models.ipynb` covers the full workflow:

1. **Data understanding** — 12,330 visits, 17 features, target `Revenue`; 125 duplicate rows
   removed, leaving 12,205.
2. **EDA** — class imbalance (15.6% of visits buy), distributions, purchase rate by month and
   visitor type, `PageValues` and `ExitRates` by outcome.
3. **Preprocessing** — one-hot encoding, `stratify=y` 80/20 split (`random_state=42`),
   `StandardScaler` fit on the training data only.
4. **Five models** — Logistic Regression, Decision Tree (depth 5), Gaussian Naive Bayes (on the
   numerical columns only), KNN (k=5), SVM (RBF).
5. **Comparison** — accuracy, precision, recall, F1, confusion matrices, tree feature importances,
   and the baseline that shows why accuracy alone is not enough.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Decision Tree (depth 5)** | **0.902** | 0.707 | **0.644** | **0.674** |
| SVM (RBF) | 0.889 | **0.776** | 0.408 | 0.535 |
| Logistic Regression | 0.888 | 0.755 | 0.419 | 0.539 |
| KNN (k=5) | 0.858 | 0.628 | 0.225 | 0.331 |
| Naive Bayes | 0.817 | 0.444 | 0.670 | 0.534 |

**Why:** `PageValues` and `ExitRates` carry the signal — 80.6% of buying visits have a non-zero
`PageValues`, against 11.6% of non-buying visits.

## The app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The story told in charts, with the metric names kept exactly as in the notebook: the
class-imbalance donut, the PageValues split, the purchase rate by month, an animated
month-by-month scatter, the accuracy leaderboard against the baseline, a radar of the four
metrics, per-model confusion matrices, and the tree's feature importances.

**Live app:** <https://rahma-shoppers-ml.streamlit.app>

Deploy your own: <https://share.streamlit.io> → New app → this repo, branch `main`, main file
`app.py`.

## Data

`online_shoppers_intention.csv` (about 1 MB) is committed so the deployed app works without
extra setup. Source: [UCI ML Repository, dataset 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).
`download_data.py` re-downloads it from UCI.

## Structure

```
├── app.py                          # Streamlit app
├── modeling.py                     # the notebook pipeline, shared by the app
├── theme.py                        # colours, CSS, chart styling
├── online_shoppers_5_models.ipynb  # the analysis
├── online_shoppers_intention.csv
├── download_data.py
├── requirements.txt
└── .streamlit/config.toml
```
