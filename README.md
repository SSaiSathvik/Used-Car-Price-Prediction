# Used Car Price Prediction

[![Verification](https://github.com/SSaiSathvik/Used-Car-Price-Prediction/actions/workflows/check.yml/badge.svg)](https://github.com/SSaiSathvik/Used-Car-Price-Prediction/actions/workflows/check.yml) ![Stack](https://img.shields.io/badge/Python-Linear%20regression-494484) [![Try the estimator](https://img.shields.io/badge/Try%20the%20estimator-166564)](https://ssaisathvik.github.io/Used-Car-Price-Prediction/)

How much does knowing a car’s configuration and mileage improve a price estimate? On 161 held-out cars, multiple linear regression reduced mean absolute error from **$7,214 to $1,450** compared with predicting the training median for every vehicle.

The [dataset](data/cars.csv) contains historical suggested retail prices for 804 model-year 2005 GM vehicles across six makes. All prices are in US dollars. This project is a historical benchmark and cannot estimate current market prices in India or elsewhere.

## Interactive estimator

**[Try the live estimator](https://ssaisathvik.github.io/Used-Car-Price-Prediction/)** · [Download for offline use](https://github.com/SSaiSathvik/Used-Car-Price-Prediction/raw/refs/heads/main/index.html)

Change the configuration, mileage and equipment to see each term in the price estimate. All calculations run locally.

## What the training data shows

Among the 643 training vehicles, median prices ranged from $13,706 for Saturn to $39,072 for Cadillac. Chevy accounts for 258 cars, so the sample is uneven across makes. The overall Pearson correlation between price and mileage is only −0.146. The mix of configurations helps explain why mileage alone gives an incomplete picture.

[Training summaries by make](results/by_make.csv) include counts, medians and ranges. The interactive chart uses the same data. Run `python explore.py` after training to refresh both the chart and the estimator from the exported coefficients.

## Try a prediction

The saved [coefficients](results/model.json) and Python standard library are enough to run this example from the repository root.

```sh
python predict.py Chevy sedan 4 20000 --cruise
```

A four-cylinder Chevy sedan with 20,000 miles, cruise control and the other two options off yields **$12,131.59**. The positional arguments are make, body style, cylinder count and odometer miles. Optional flags are `--cruise`, `--sound` and `--leather`. Use the spelling in the JSON file. The CLI accepts the 25 configurations seen in training and mileage between 583 and 42,691 miles.

## Held-out performance

| Model | Mean absolute error | Root mean squared error | R² |
|---|---:|---:|---:|
| Training median | $7,213.77 | $10,598.26 | −0.1114 |
| Linear regression | $1,450.35 | $2,099.09 | 0.9564 |

![Actual versus predicted retail prices and residuals for the test cars](results/evaluation.svg)

Each point represents a test car. Points above the dashed line in the residual plot indicate underestimates. [Inspect all 161 predictions](results/predictions.csv) or [view the metrics](results/metrics.json).

## Feature engineering and evaluation

- Combine make, body style and cylinder count into a categorical feature. Each configuration gets its own intercept via one-hot encoding without a global intercept. Door count is redundant with body style in these records.
- Scale mileage in units of 10,000 miles and include three binary equipment indicators. Holding the other features fixed, the fitted price falls by about $1,783 per additional 10,000 miles. This is an association within this sample.
- Use a grouped 80/20 split with seed 42. Two rows share all predictors but differ in price. Keeping them together prevents the same inputs from appearing on both sides. Fit the model and baseline on 643 rows.
- Score all 161 remaining cars, including three outside the training mileage range. The interactive command rejects extrapolation. This single split tests familiar configurations and does not establish performance on new model years or brands.

## Reproduce with Python 3.12

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python plots.py
```

The tests refit the model and verify the split, exported coefficients, predictions, metrics and input checks. Training overwrites the files in `results/` except for the plot. Run the plotting command to refresh it.

Data comes from [modeldata’s car_prices](https://modeldata.tidymodels.org/reference/car_prices.html), based on Kuiper (2008). See the [data notice](data/NOTICE.txt). To regenerate the included CSV, install `rdatasets==0.2.10` and run `python export_data.py`.
