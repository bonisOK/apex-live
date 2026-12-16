# APEX live

Quarterly S&P 500 portfolio weights from the APEX model (v5 + Kronos), retrained every quarter on the newest
data, with a paper-trading record against SPY. Everything runs on GitHub Actions; the website is GitHub Pages:
**https://bonisok.github.io/apex-live/**

## What runs, and when

| Workflow | When | What it does |
|---|---|---|
| `Quarterly update, retrain and predict` | 3 Jan / Apr / Jul / Oct, 13:00 Bangkok, or by hand | Updates prices (Yahoo), SEC filings, FRED macro and Finnhub news (scored with FinBERT); runs Kronos for the new month ends; retrains the 20 models when a new quarter's outcome is known (5 parallel jobs); predicts; makes the quarter's paper trade; rebuilds the website |
| `Weekly paper-trading update` | Saturdays, or by hand | Refreshes prices of what the paper portfolio holds and SPY, updates the chart |

To run one by hand: **Actions** tab, pick the workflow, **Run workflow**.

## How retraining works

A training example is "inputs at a month end, then the return over the next 3 months", so a quarter can only be
learned from once its 3 months are over. When a new quarter's outcome is known, 20 fresh models
(10 seeds x attention and BiLSTM) are trained from scratch on all history up to then. The 8 newest quarters pick
the best training epoch; everything before is learned from. This is the recipe tested in the 2016-2026 walk-forward.
Runs inside the same quarter reuse the models and only re-predict with fresh inputs.

## Where things are

- `predictions/target_latest.csv`: the current target weights (sum to 1, no stock above 5%).
- `predictions/paper/trades.csv`: every paper trade. `predictions/paper/nav.csv`: daily value vs SPY.
- `site/`: the website; `site/data/*.json` is written by the runs.
- Branch `data`: the job's working data between runs (price history, SEC numbers, FRED series, news sentiment
  scores without headline text, Kronos forecasts, the current trained models), compressed.
- Secrets needed: `FINNHUB_API_KEY`, `SEC_USER_AGENT`.

## Running it on a Mac instead

    pip install -r requirements.txt
    python scripts/apex_live.py all      # prepare + train if due + predict
    python scripts/apex_live.py track    # update the paper-trading record

This is a class project, not investment advice.
