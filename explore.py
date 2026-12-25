"""Generate training-only summaries and an offline single-file estimator."""
import json
import pandas as pd
from train import ROOT, OUT, split

df = pd.read_csv(ROOT / "data/cars.csv")
tr, _ = split(df)
cars = df.iloc[tr]
groups = cars.groupby("make").price.agg(["count", "median", "min", "max"]).sort_values("median", ascending=False)
groups.to_csv(OUT / "by_make.csv", float_format="%.2f")
print("Training mileage vs price correlation:", cars.mileage.corr(cars.price))
html = (ROOT / "interface.template").read_text()
html = html.replace("__MODEL__", (OUT / "model.json").read_text())
html = html.replace("__MAKES__", groups.reset_index().to_json(orient="records"))
(ROOT / "index.html").write_text(html)
