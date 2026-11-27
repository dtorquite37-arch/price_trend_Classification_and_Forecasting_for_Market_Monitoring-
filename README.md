# SF Public Market: Agricultural Commodity Price Intelligence Dashboard

Capstone Project 1 prototype. Trend classification and price forecasting for market
monitoring at the San Francisco Public Market, Agusan del Sur, with an interactive
Streamlit dashboard.

## What it does (the six required modules)

| Module | Tab in the app |
|---|---|
| Data exploration | Overview, summary statistics, missing-value analysis, distributions |
| Data mining analysis | Trend classification (Logistic Regression, Decision Tree, Random Forest) and price forecasting (Naive, Seasonal naive, ARIMA, Holt-Winters) with accuracy, macro F1, MAE, RMSE, MAPE |
| Interactive visualization | Filters, comparisons, rebasing, heatmap, drill-down to weekly records |
| Interpretation and insights | Plain-language explanations per commodity and per model |
| Decision support | Alert levels (High / Medium / Watch / Low) and recommended actions |
| Reporting | Download priority table (CSV), summary report (HTML / Markdown), cleaned data |

## IMPORTANT: demo data

`data/demo_weekly_prices_SYNTHETIC.csv` is **synthetic**. Only the last week
(June 18, 2026) comes from the real Bantay Presyo form
(`data/sample_bantay_presyo_2026-06-18.csv`). Every earlier week is simulated so the
system can be demonstrated. **Do not report results from the demo data as findings.**
Use **Upload weekly records (CSV)** in the sidebar once the real records are released.

## Real data format

One row per commodity per week (see `data/sample_bantay_presyo_2026-06-18.csv`):

| Column | Required | Notes |
|---|---|---|
| `date` | yes | Monitoring date, e.g. 2026-06-18 |
| `commodity` | yes | Commodity name |
| `prevailing_price` | yes | PHP |
| `commodity_group`, `specification`, `unit` | no | Used for grouping and labels |
| `low_price`, `high_price`, `average_price` | no | Used for range charts |
| `item_type` | no | `Food` or `Farm input` (farm inputs are hidden by default) |

Blank prices (commodity not sold that week) should simply be left out of the file.
Mining and forecasting need about 30+ weeks of history; 104 weeks (2 years) is better.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy: GitHub then Streamlit Community Cloud

1. Create a new GitHub repository and push this folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: SF Public Market price dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick the repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**. The first build installs `requirements.txt` (a few minutes).

## Project structure

```
app.py                  Streamlit dashboard (6 modules)
requirements.txt        Pinned dependencies
.streamlit/config.toml  Theme
data/                   Real one-week sample + synthetic demo history
src/data_loader.py      Load, validate, clean, weekly panel
src/features.py         Features and trend labels
src/models.py           Classification and forecasting models
src/insights.py         Interpretation text and alert rules
src/report.py           Downloadable report
src/demo_data.py        Synthetic demo generator (seeded)
```

## Method notes

- Trend label: next week's change in prevailing price, Rising / Falling beyond a
  configurable band (default +/-3%), otherwise Stable.
- Classification uses a chronological train/test split (no shuffling) and reports
  accuracy, precision, recall, macro F1, confusion matrix and a majority-class baseline.
- Forecasting holds out the latest weeks to compare models, then refits on all data.
  Decision-support ranking uses damped-trend exponential smoothing for speed.
- Prophet and LSTM are not included to keep the app light for free hosting.
