import unittest
import json
import numpy as np
import pandas as pd
from predict import ROOT, estimate
from train import fit, split, scores, OUT


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = pd.read_csv(ROOT / "data/cars.csv")
        a, b = split(df)
        cls.train, cls.test = df.iloc[a], df.iloc[b]
        cls.model = json.loads((OUT / "model.json").read_text())
        cls.pred = pd.read_csv(OUT / "predictions.csv")

    def test_split(self):
        self.assertEqual((len(self.train), len(self.test)), (643, 161))
        features = self.train.columns.difference(["id", "price"]).tolist()
        self.assertTrue(self.train.merge(self.test, on=features).empty)
        self.assertEqual(sorted(self.test.id), list(self.pred.id))

    def test_refit(self):
        fresh = fit(self.train)
        for group in ("coefficients", "configuration_usd"):
            self.assertEqual(fresh[group].keys(), self.model[group].keys())
            for key, value in fresh[group].items():
                self.assertAlmostEqual(value, self.model[group][key], places=5)

    def test_predictions(self):
        actual = self.test.sort_values("id")
        estimates = [estimate(self.model, r.make, r.body, r.cylinder, r.mileage,
                              r.cruise, r.sound, r.leather) for r in actual.itertuples()]
        np.testing.assert_allclose(self.pred.price, actual.price)
        np.testing.assert_allclose(self.pred.prediction, estimates)
        np.testing.assert_allclose(self.pred.baseline, self.train.price.median())
        np.testing.assert_allclose(self.pred.residual, self.pred.price - self.pred.prediction)

    def test_metrics(self):
        report = json.loads((OUT / "metrics.json").read_text())
        for key, column in [("linear", "prediction"), ("median", "baseline")]:
            for name, value in scores(self.pred.price, self.pred[column]).items():
                self.assertAlmostEqual(report[key][name], value, places=5)

    def test_input_checks(self):
        for make, miles in [("Unknown", 30000), ("Chevy", -1)]:
            with self.assertRaises(ValueError):
                estimate(self.model, make, "sedan", 4, miles, 0, 0, 0)
