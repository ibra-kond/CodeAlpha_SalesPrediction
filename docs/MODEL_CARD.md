# Model card: sales from advertising budgets

| | |
|---|---|
| Model | `ridge_quadratic`: Ridge regression on budgets, their squares and their products |
| Inputs | TV, Radio, Newspaper budgets (thousand USD, assumed) |
| Output | sales (thousand units, assumed), 80% range, warnings |
| Versions | stored in `models/metadata.json` with seed, data fingerprint and training domain |

## Intended use

Learning, demonstration, and a template for retraining on better data.

## Uses to avoid

Committing a real budget without an experiment, forecasting over time, other channels, claims that a
channel *causes* sales, or deciding to stop a channel.

## Data

200 markets from Kaggle, licence unknown, not redistributed. 160 rows for training, 40 for the test.
The origin, country, period and product are not documented.

## Performance on the test set

| Total budget | Markets | MAE | Median relative error | Coverage of the 80% range |
|---|---|---|---|---|
| All | 40 | 0.526 | 3.8% | 70.0% |
| Low (up to 125) | 14 | 0.665 | 5.1% | 64.3% |
| Middle (up to 248) | 13 | 0.478 | 4.9% | 69.2% |
| High (up to 364) | 13 | 0.425 | 1.7% | 76.9% |

95% bootstrap interval of the MAE: 0.416 to 0.654. Always predicting the median gives 4.747, and a line on the
total budget 2.088.

## Biases and limits

- **Not causal**: budgets were not assigned at random. Something else, such as market size, may
  explain both budgets and sales.
- **Range too narrow** in the test, above all for small budgets. 40 markets are too few to
  measure coverage precisely.
- **Optimiser**: it selects the most favourable point, which overstates the gain. Recommendations
  often sit at the limit of the observed data.
- **Formula**: smooth curves can bend slightly at the edges of the domain.

## Maintenance

Read the drift report monthly, or every 1,000 forecasts. Retrain on alert (index of 0.25 or more), or
when real sales leave the 80% range more than 30% of the time. A new model is promoted only if it is
at least as good on rows unseen by both models.
