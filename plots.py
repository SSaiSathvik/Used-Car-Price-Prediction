"""Create a two-panel figure from the saved holdout predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from predict import ROOT

p = pd.read_csv(ROOT / "results/predictions.csv")
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cars", "font.size": 10})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for ax, x, y, title, xlabel, ylabel in [
    (left, p.price, p.prediction, "Actual vs predicted", "Actual price", "Predicted price"),
    (right, p.prediction, p.residual, "Where the model misses", "Predicted price", "Actual minus predicted")]:
    ax.set_axisbelow(True)
    ax.grid(color="#e1e8ee")
    ax.scatter(x/1000, y/1000, s=23, alpha=.7, color="#087574", edgecolors="none")
    ax.set_title(title, loc="left", weight="bold", color="#17334d", pad=12)
    ax.set_xlabel(xlabel + " (USD thousands)")
    ax.set_ylabel(ylabel + " (USD thousands)")
    ax.spines[:].set_visible(False)
left.plot([5, 75], [5, 75], "--", color="#bb522b", lw=1.4)
right.axhline(0, ls="--", color="#bb522b", lw=1.4)
fig.savefig(ROOT / "results/evaluation.svg", metadata={"Date": None})
