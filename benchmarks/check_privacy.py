"""Run with the isolated Anonymeter interpreter. No external data downloads."""

import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from _anonymeter_worker import evaluate, singleton_hits, summarize


class MeasurementChecks(unittest.TestCase):
    def test_singletons(self):
        df = pl.DataFrame({"x": range(1500)})
        queries = [pl.col("x") < 0, pl.col("x") >= 0]
        for size in (1000, 1250, 1500):
            self.assertEqual(singleton_hits(df.head(size), queries), 0)
            self.assertEqual(singleton_hits(df.head(size), queries + [pl.col("x") == 0]), 1)
        self.assertIsNone(summarize(0, 0, 0, 0)["risk"])
        with self.assertWarns(UserWarning):
            self.assertTrue(summarize(10, 1, 1, 0)["insufficient_evidence"])

    def test_adult_bootstrap(self):
        frame = pd.read_csv(Path(__file__).parent / "data" / "adult_5000.csv")
        for i, (expected_queries, full_hits) in enumerate([(47, 17), (45, 14), (54, 18)]):
            seed = 20261218 + 1000*i
            order = np.random.default_rng(seed).permutation(len(frame))
            train, ctrl = (frame.iloc[ids].reset_index(drop=True) for ids in (order[1500:], order[:1500]))
            draw = np.random.default_rng(seed + 101 + i).integers(0, len(train), size=1500)
            syn = train.iloc[draw].reset_index(drop=True)

            def attack(kind, **kwargs):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    return evaluate(train, syn, ctrl, dict(kind=kind, n_attacks=200, **kwargs), 42+i)

            row = attack("singling_out_univariate")
            self.assertEqual(row["effective_attacks"], expected_queries)
            self.assertEqual(row["full_train_hits"], full_hits)
            self.assertEqual(row["matched_unique"], min(len(x.drop_duplicates()) for x in (train, ctrl)))
            self.assertEqual(row["main_rate"], row["main_hits"]/expected_queries)
            for field, reg in [("income", False), ("hours_per_week", True)]:
                r = attack("inference", aux_cols=["age", "education"], secret=field, regression=reg)
                rng = np.random.RandomState(42+i)
                y = train.sample(200, random_state=rng)[field].to_numpy()
                g = syn.sample(200, random_state=rng)[field].to_numpy()
                matches = np.abs(y-g)/(g+1e-12) <= .05 if reg else y == g
                self.assertEqual(r["baseline_hits"], int(matches.sum()))
            args = dict(aux_cols=[["age", "sex"], ["occupation", "income"]], n_neighbors=5)
            self.assertEqual(attack("linkability", **args), attack("linkability", **args))


if __name__ == "__main__":
    unittest.main()
