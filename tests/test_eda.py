"""Known-return and calendar edge cases, plus independent diagnostic formulas."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from tailrisk.eda import native_returns, align_intervals, dependence_tables
from reference_math import reference_acf, reference_arch, reference_ljungbox, reference_holm, reference_ranks


def fixture(dates, values, market="US"):
    return pd.DataFrame({"date": pd.to_datetime(dates), "price": values,
                         "market": market, "source_line": np.arange(2, 2+len(values))})


class ReturnTests(unittest.TestCase):
    def test_sorting_known_returns_and_provenance(self):
        prices = fixture(["2020-01-06", "2020-01-02", "2020-01-03"], [99.,100.,110.])
        untouched = prices.copy(deep=True)
        out = native_returns(prices)
        pd.testing.assert_frame_equal(prices, untouched)
        np.testing.assert_allclose(out.simple_return.iloc[1:], [.1,-.1], atol=1e-14)
        np.testing.assert_allclose(np.expm1(out.log_return.iloc[1:]), [.1,-.1], atol=1e-14)
        self.assertEqual(out.end_source_line.tolist(), [3,4,2])
        self.assertTrue(pd.isna(out.log_return.iloc[0]))

    def test_missing_blocks_both_sides_not_bridged(self):
        out = native_returns(fixture(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], [100.,np.nan,110.,121.]))
        self.assertEqual(out.native_included.tolist(), [False,False,False,True])
        self.assertTrue(out.simple_return.iloc[:3].isna().all())
        self.assertEqual(str(out.interval_start.iloc[3].date()), "2020-01-06")
        self.assertEqual(len(out), 4)

    def test_nonpositive_price_not_repaired(self):
        out = native_returns(fixture(["2020-01-02", "2020-01-03", "2020-01-06"], [100.,0.,110.]))
        self.assertFalse(out.native_included.any())
        self.assertEqual(out.price.iloc[1], 0)

    def test_duplicate_date_fails(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            native_returns(fixture(["2020-01-02", "2020-01-02"], [100.,101.]))

    def test_weekend_kept_but_flagged(self):
        out = native_returns(fixture(["2020-01-03", "2020-01-04", "2020-01-06"], [100.,101.,102.]))
        self.assertEqual(len(out), 3)
        self.assertFalse(out.native_included.any())
        self.assertIn("unverified_weekend_endpoint", out.return_status.iloc[1])

    def test_large_true_returns_are_retained(self):
        out = native_returns(fixture(["2020-01-02", "2020-01-03", "2020-01-06"], [100.,50.,150.]))
        np.testing.assert_allclose(out.simple_return.iloc[1:], [-.5,2.])
        self.assertTrue(out.native_included.iloc[1:].all())

    def test_holiday_pair_must_match_start_and_end(self):
        us = native_returns(fixture(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], [100.,101.,102.,103.]))
        ca = native_returns(fixture(["2020-01-02", "2020-01-06", "2020-01-07"], [100.,102.,103.], "CA"))
        joint = align_intervals(us, ca)
        self.assertEqual(len(joint), 1)
        self.assertEqual(str(joint.interval_start.iloc[0].date()), "2020-01-06")
        self.assertEqual(str(joint.interval_end.iloc[0].date()), "2020-01-07")

    def test_independent_formulas_on_fixed_seed_fixture(self):
        config = json.loads((ROOT/"configs/experiment1.json").read_text())
        root_seed = np.random.SeedSequence(config["master_seed"], spawn_key=(config["synthetic_check_seed_stream"],))
        streams = root_seed.spawn(2)
        data = pd.concat([pd.DataFrame({"market": market, "log_return": np.random.default_rng(seed).normal(size=250)})
                          for market,seed in zip(["US", "CA"], streams)], ignore_index=True)
        acfs, tests = dependence_tables(data, config)
        self.assertEqual(len(tests), 18)
        for row in tests.itertuples():
            x = data.loc[data.market.eq(row.market), "log_return"].to_numpy()
            if row.test == "ARCH-LM":
                statistic, p, n_eff = reference_arch(x, row.lag)
                self.assertEqual(row.n_eff, n_eff)
            else:
                values = x if row.transform == "log_return" else (x-x.mean())**2
                statistic, p = reference_ljungbox(values, row.lag)
            np.testing.assert_allclose([row.statistic, row.p_raw], [statistic,p], rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(tests.p_holm_18, reference_holm(tests.p_raw.tolist()), rtol=1e-12, atol=0)
        # No assertion that a random p-value must be significant/nonsignificant.
        for (market, transform), group in acfs.groupby(["market", "transform"]):
            x = data.loc[data.market.eq(market), "log_return"].to_numpy()
            if transform != "log_return":
                x = (x-x.mean())**2
            np.testing.assert_allclose(group.acf, reference_acf(x,20), atol=1e-12)

    def test_holm_and_rank_ties_known_answers(self):
        np.testing.assert_allclose(reference_holm([.01,.04,.03]), [.03,.06,.06])
        np.testing.assert_equal(reference_ranks([4.,2.,2.,8.]), [3.,1.5,1.5,4.])


if __name__ == "__main__":
    unittest.main()
