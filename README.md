# Sales Prediction and Advertising Budget

Forecasts sales from TV, radio and newspaper budgets, simulates budget changes, and recommends an
allocation within limits. Built for the **CodeAlpha Data Science internship, Task 4**.

> **Educational model, associations only.** 200 markets, no date, no proof of cause. The software is
> built to production standards; the *model* is not fit for real budget decisions. See [Limits](#limits).

**Live demo**: https://codealphasalesprediction-vcwppgcnwdvrhycyhw8cvp.streamlit.app/

![Application](docs/app.png)

## Problem

*How should I share my advertising budget?* The product gives a sales forecast with an 80% range, a
simulator, and a recommended allocation compared with the current one. The main metric is the mean
absolute error (MAE), in thousands of units.

**Units are an assumption**: budgets in thousands of dollars, sales in thousands of units, one row per
market. The Kaggle page gives no description.

### Why there is no time series here

The brief mentions "future sales", but the file has **no date column**: each row is a different market,
seen once. This is a cross-sectional regression, which compares markets. Inventing dates, or
customer segments, would produce a false result. The forecast answers "what sales go with this
budget?", not "what sales next month?".

## Results

All figures come from [`reports/metrics.json`](reports/metrics.json), written by the training run.

**Final test, 40 markets never used before:**

| Model | MAE | RMSE | R² | Median relative error |
|---|---|---|---|---|
| `dummy_median` | 4.747 | 5.641 | -0.008 | 34.6% |
| `ridge_quadratic` | 0.526 | 0.643 | 0.987 | 3.8% |
| `total_budget_rule` | 2.088 | 2.789 | 0.754 | 14.7% |

- 95% bootstrap interval of the MAE: 0.416 to 0.654.
- The 80% range contained 70.0% of the real sales: **too narrow**, and just at the limit accepted.

| Success criterion set before modelling | Result |
|---|---|
| Test MAE at least 50% below the median predictor | Met: 88.9% lower |
| Test MAE below a rule based on the total budget | Met: 0.526 against 2.088 |
| Coverage of the 80% range between 70% and 90% | Met, at the lower limit: 70.0% |

**Cross-validation on the 160 training markets** (5 folds x 5 repeats, mean ± standard deviation of the MAE):

| Model | MAE | Content |
|---|---|---|
| `dummy_median` | 4.161 ± 0.573 | always the median sales |
| `total_budget_rule` | 1.954 ± 0.329 | line on the total budget, any channel |
| `linear` | 1.254 ± 0.157 | one line per channel |
| `sqrt` | 1.242 ± 0.149 | square-root curves |
| `log` | 1.636 ± 0.214 | logarithmic curves |
| `linear_interaction` | 0.684 ± 0.117 | lines + TV x Radio |
| `sqrt_interaction` | 0.637 ± 0.098 | square roots + TV x Radio |
| `log_interaction` | 1.290 ± 0.181 | logs + TV x Radio |
| `ridge_quadratic` | 0.453 ± 0.084 | squares and products, regularised |
| `random_forest` | 0.640 ± 0.149 | tuned trees |
| `gradient_boosting` | 0.559 ± 0.098 | tuned trees |

The model kept is `ridge_quadratic`: the only one to beat the best simpler model by more than one standard
deviation, the rule set in advance.

![Response curves](reports/figures/response_curves.png)

### What the channels show

Interpretable regressions on the training markets, with 95% robust (HC3) confidence intervals:

| Plain model (R² 0.896) | Coefficient | 95% interval |
|---|---|---|
| Newspaper | 0.0028 | -0.0136 to 0.0191 |
| Radio | 0.1892 | 0.1637 to 0.2147 |
| TV | 0.0447 | 0.0402 to 0.0493 |
| const | 2.9791 | 2.2011 to 3.7570 |

| With interaction (R² 0.966) | Coefficient | 95% interval |
|---|---|---|
| Newspaper | 0.0019 | -0.0086 to 0.0124 |
| Radio | 0.0340 | -0.0044 to 0.0724 |
| TV | 0.0196 | 0.0153 to 0.0240 |
| TV_x_Radio | 0.0010 | 0.0009 to 0.0012 |
| const | 6.6499 | 5.8160 to 7.4838 |

- TV and radio go together: TV is associated with more sales when radio is high.
- TV shows diminishing returns.
- The newspaper interval contains zero: no detectable association in these data.
- The three budgets are not redundant (VIF of 1.18 at most).

### Example of allocation

Total budget of the median training market, 197.5 thousand USD:

| Channel | Current | Recommended |
|---|---|---|
| TV | 150.7 | 147.6 |
| Radio | 21.2 | 49.6 |
| Newspaper | 25.6 | 0.3 |

Expected difference: **+5.20 thousand units**, 95% interval +3.96 to +6.09.

> This interval covers the uncertainty of the model, **not** whether the relation is a cause. An
> optimiser also picks the most favourable point, so the real gain is usually smaller.

**Test it first, with a geographic A/B test**: choose comparable areas, draw half of them at random,
apply the new allocation there only, keep the others unchanged, and compare sales over several
weeks. Set the duration and the smallest useful gain before starting.

## Quick start

Python 3.12 or later is needed. The pinned versions were tested with 3.13. The application and the API
work right after the installation; only training and the notebook need the CSV (see [Data](#data)).

| Task | Linux / macOS | Windows PowerShell |
|---|---|---|
| Set up | `make setup` | `py -3.13 -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements-dev.txt; $env:PYTHONPATH="src"` |
| Train | `make train` | `python -m sales_prediction.train` |
| Test | `make test` | `python -m pytest` |
| Lint | `make lint` | `ruff check .; ruff format --check .` |
| API | `make api` | `uvicorn sales_prediction.api:app --port 8000` |
| Application | `make app` | `streamlit run app/streamlit_app.py` |
| Docker | `make docker` | `docker compose up --build --detach --wait` |
| Notebook | `make notebook` | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb` |
| Drift report | `make drift` | `python -m sales_prediction.monitoring` |

In a new PowerShell window, activate the environment and set `$env:PYTHONPATH="src"` again.

## Architecture

```mermaid
flowchart LR
    CSV[data/raw CSV] --> V[data.py<br/>schema validation]
    V --> T[train.py<br/>compare, select, calibrate]
    F[features.py<br/>curves, interaction] --> T
    T --> M[(models/<br/>model + metadata)]
    T --> R[reports/<br/>metrics + figures]
    M --> P[predict.py<br/>single entry point]
    O[optimizer.py<br/>budget allocation] --> P
    P --> API[FastAPI]
    P --> APP[Streamlit]
    API --> L[(prediction log)]
    APP --> L
    L --> D[monitoring.py<br/>drift report]
```

## Method

1. **Validation**: types and bounds. 200 rows, none invalid, 0 duplicates. The row number is dropped.
2. **Split**: 80/20, seed 42. Everything learned lives in a scikit-learn pipeline, refitted in each fold.
3. **Selection**: a more complex model must win by more than one cross-validation standard deviation.
4. **80% range**: cross-conformal, calibrated on training rows only: ± 0.629 thousand units.
5. **Optimiser**: grid search with zoom, on the exact total, within the limits given and the budgets
   observed in training. The gain interval comes from 200 refits on resampled markets.

The full reasoning is in [`notebooks/01_analysis.ipynb`](notebooks/01_analysis.ipynb), and in French in [`docs/GUIDE_FR.md`](docs/GUIDE_FR.md).

## API

| Route | Role |
|---|---|
| `GET /health` | state and model version |
| `GET /model-info` | metrics, date, validity domain |
| `POST /predict` | forecast, 80% range, unit, version, warnings |
| `POST /optimize` | recommended allocation, compared with the current one |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"tv": 150, "radio": 20, "newspaper": 25}'
```

```json
{
  "estimate": 14.194,
  "lower": 13.565,
  "upper": 14.824,
  "unit": "thousand units",
  "model_version": "20261222-78a82850",
  "warnings": []
}
```

```bash
curl -X POST http://127.0.0.1:8000/optimize -H "Content-Type: application/json" -d '{
  "current": {"tv": 150, "radio": 20, "newspaper": 25},
  "total_budget": 195, "limits": {"radio": {"min": 10, "max": 40}}
}'
```

```json
{
  "current": {
    "TV": 150.0,
    "Radio": 20.0,
    "Newspaper": 25.0
  },
  "recommended": {
    "TV": 154.7,
    "Radio": 40.0,
    "Newspaper": 0.3
  },
  "total_budget": 195.0,
  "current_forecast": {
    "estimate": 14.194,
    "lower": 13.565,
    "upper": 14.824,
    "unit": "thousand units",
    "model_version": "20261222-78a82850",
    "warnings": []
  },
  "recommended_forecast": {
    "estimate": 18.261,
    "lower": 17.632,
    "upper": 18.891,
    "unit": "thousand units",
    "model_version": "20261222-78a82850",
    "warnings": []
  },
  "gain": 4.067,
  "gain_low": 3.35,
  "gain_high": 4.603,
  "clear_gain": true,
  "note": "These relations are associations, not proof of cause. Validate any recommendation with a geographic A/B test before moving a real budget."
}
```

An invalid input or an impossible budget returns 422 with a message. A valid but unusual input returns a
forecast with a warning. Set `API_KEY` to require the `X-API-Key` header. Interactive
documentation: `/docs`.

## Retrain on your data

```bash
python -m sales_prediction.train --data my_markets.csv
```

Same columns: `TV`, `Radio`, `Newspaper`, `Sales`. The new model replaces the current one only if its MAE
is at least as good on rows that neither model saw in training (at least 30). Otherwise it is
stored in `models/candidate/`. After a promotion, update the figures in the documents:
`tests/test_docs.py` fails until they match `metrics.json`.

## Monitoring

Budgets and forecasts are logged to `logs/predictions.jsonl`, without personal data. Disable with
`PREDICTION_LOG_ENABLED=false`. `python -m sales_prediction.monitoring` compares recent inputs with the
training data using the Population Stability Index: below 0.10 stable, 0.10 to 0.25 watch, 0.25 or
more alert (exit code 1). It needs at least 100 predictions.

## Deployment

**Streamlit Community Cloud**: push the repository to GitHub, then on https://share.streamlit.io create
an app with main file `app/streamlit_app.py` and Python 3.13. The application needs neither the API nor
the CSV. **Docker**: `docker compose up --build --detach --wait` starts the API on port 8000 and the
application on 8501, as a non-root user.

## Limits

- **Associations, not proof of cause.** Markets with a large budget may differ in other ways.
- 200 markets, one product, no date, no online channel, no price, season or competition.
- More sales does not mean more profit: margins are unknown.
- The 80% range is too narrow, mostly for small budgets (64.3% coverage on 14 markets).
- With almost no TV budget, errors are larger.
- Outside the observed budgets, the quadratic formula gives absurd values (0 sales for a TV budget of 900).
  The product still answers, with an explicit warning not to use the result.
- With a very high TV budget and almost no radio, the quadratic formula can bend down slightly. This is
  a side effect of the formula, not a finding.

**Before any real use**: recent local data with the same columns, enough volume, retraining, validation
on the target market, a geographic A/B test, then a pilot phase with human review.

## Data

[Advertising.csv](https://www.kaggle.com/datasets/bumba5341/advertisingcsv), by Souvik Dey on Kaggle. Its licence is
listed as **Unknown**, so the CSV is **not redistributed** here. To train the model:

1. download `Advertising.csv` from the link above (a Kaggle account may be needed);
2. place it in `data/raw/Advertising.csv`.

SHA-256 of the file used: `69104adc017e75d7019f61fe66ca2eb4ab014ee6f2a9b39b452943f209352010`.

## Licence

Code under the [MIT licence](LICENSE); it does not cover the data. Project made during the
[CodeAlpha](https://www.codealpha.tech) Data Science internship.
