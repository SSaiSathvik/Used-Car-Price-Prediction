"""Train ordinary least squares with a separate intercept for each vehicle configuration."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from predict import ROOT, estimate

OUT = ROOT / "results"
NUM = ["miles_10k", "cruise", "sound", "leather"]


def design(df):
    config = df.make + "/" + df.body + "/" + df.cylinder.astype(str)
    x = df[["cruise", "sound", "leather"]].copy()
    x["miles_10k"] = df.mileage / 10000
    return x[NUM], config


def split(df):
    # Keep rows with identical predictors together, even if prices differ.
    groups = df.drop(columns=["price", "id"]).groupby(
        ["make", "body", "cylinder", "doors", "mileage", "cruise", "sound", "leather"]
    ).ngroup()
    return next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(df, groups=groups))


def fit(df):
    x, config = design(df)
    x = pd.concat([x, pd.get_dummies(config, dtype=float)], axis=1)
    reg = LinearRegression(fit_intercept=False).fit(x, df.price)
    if reg.rank_ != len(x.columns):
        raise ValueError("Rank-deficient design")
    weights = dict(zip(x.columns, reg.coef_.tolist()))
    return {"coefficients": {k: weights.pop(k) for k in NUM}, "configuration_usd": weights,
            "min_miles": int(df.mileage.min()), "max_miles": int(df.mileage.max())}


def scores(y, pred):
    return {"mae_usd": mean_absolute_error(y, pred), "rmse_usd": root_mean_squared_error(y, pred),
            "r2": r2_score(y, pred)}


def train():
    df = pd.read_csv(ROOT / "data/cars.csv")
    tr, te = split(df)
    a, b = df.iloc[tr], df.iloc[te]
    model = fit(a)
    pred = np.array([estimate(model, r.make, r.body, r.cylinder, r.mileage,
                              r.cruise, r.sound, r.leather) for r in b.itertuples()])
    baseline = np.full(len(b), a.price.median())
    result = b[["id", "make", "price"]].assign(prediction=pred, residual=b.price-pred,
                                               baseline=baseline).sort_values("id")
    metrics = {"train": len(a), "test": len(b), "linear": scores(b.price, pred),
               "median": scores(b.price, baseline)}
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "predictions.csv", index=False, float_format="%.8f")
    for name, obj in [("model", model), ("metrics", metrics)]:
        (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
