"""Run with the isolated Anonymeter interpreter. No external data downloads."""

import json
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

from _anonymeter_worker import evaluate, singleton_hits, summarize, target_hash
import verify_results as vr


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

    def test_boolean_serialization_and_target_contents(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for baseline in (np.int64(0), np.int64(2)):
                encoded = json.loads(json.dumps(summarize(10, 1, baseline, 0), default=float))
                self.assertIs(encoded["main_le_baseline"], bool(baseline >= 1))
                self.assertIs(encoded["insufficient_evidence"], bool(baseline >= 1))
        table = pd.DataFrame({"x": [1, 2, 3], "secret": ["a", "b", "c"]})
        index = pd.Index([2, 0])
        self.assertEqual(target_hash(table, index), target_hash(table.copy(), index))
        self.assertNotEqual(target_hash(table, index), target_hash(table.iloc[::-1].reset_index(drop=True), index))
        self.assertNotEqual(target_hash(table, index), target_hash(table, index[::-1]))

    def test_legacy_warning_isolation(self):
        # Full training has four matches for the predicate; the seed-0
        # matched reference has just one. The legacy naive hit is absent there.
        train = pd.DataFrame({"x": range(8)})
        syn = pd.DataFrame({"x": [2, 5, 6, 7]})
        control = pd.DataFrame({"x": range(100, 104)})
        from anonymeter.evaluators import singling_out_evaluator as so
        with (patch.object(so, "_generate_singling_out_queries", return_value=[pl.col("x") < 4]),
              patch.object(so, "_random_queries", return_value=[pl.col("x") == 0]),
              patch.object(so, "fit_correction_term", return_value=lambda n: 1),
              warnings.catch_warnings(record=True) as caught):
            warnings.simplefilter("always")
            row = evaluate(train, syn, control, dict(kind="singling_out_univariate", n_attacks=1), 0)
        self.assertEqual(row["status"], "estimated")
        self.assertIn("as good or worse", row["legacy_warnings"])
        self.assertFalse(any("as good or worse" in str(w.message) for w in caught))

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


class ResultChecks(unittest.TestCase):
    def test_reject_invalid_evaluation_tables(self):
        read = vr.rows
        for name, change, error in [
            ("nb3_anonymeter_attacks", lambda rs: rs.__setitem__(1, dict(rs[0])), "Duplicate main attack"),
            ("nb3_anonymeter_attacks", lambda rs: rs[0].update(target="wrong"), "Missing or unexpected main attack"),
            ("nb3_adult_income", lambda rs: rs.__setitem__(1, dict(rs[0])), "Duplicate income attack"),
            ("nb3_adult_income", lambda rs: next(r for r in rs if r["requested_attacks"] == "1000").update(sample_hash="wrong"), "Income release mismatch"),
            ("nb3_dcr_diagnostics", lambda rs: rs[0].update(sample_hash="wrong"), "DCR release mismatch"),
        ]:
            def mutated(table):
                records = read(table)
                if table == name:
                    change(records)
                return records

            with self.subTest(name=name, error=error), patch.object(vr, "rows", side_effect=mutated):
                with self.assertRaisesRegex(ValueError, error):
                    vr.validate()


if __name__ == "__main__":
    unittest.main()
