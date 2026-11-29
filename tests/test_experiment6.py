"""Automated correctness & mathematical invariant test suite for Experiment 6."""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailrisk import experiment6 as exp6  # noqa: E402


class TestExperiment6SubsetSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs" / "experiment6.json").read_text(encoding="utf-8")
        )
        cls.results = json.loads(
            (ROOT / cls.config["output_dir"] / "results.json").read_text(encoding="utf-8")
        )

    def test_mdd_handcrafted_paths_and_peak_includes_w0(self) -> None:
        mdd, tau = exp6.compute_portfolio_mdd_and_tau([0.0, 0.0, 0.0], 0.05)
        self.assertEqual(mdd, 0.0)
        self.assertIsNone(tau)

        mdd2, tau2 = exp6.compute_portfolio_mdd_and_tau([-0.15, 0.05], 0.15)
        self.assertAlmostEqual(mdd2, 0.15, places=12)
        self.assertEqual(tau2, 1)

        mdd3, tau3 = exp6.compute_portfolio_mdd_and_tau([0.10, -0.20, -0.05], 0.19)
        self.assertAlmostEqual(mdd3, 0.24, places=12)
        self.assertEqual(tau3, 2)

    def test_mdd_monotonicity_in_horizon_and_threshold(self) -> None:
        rets = [0.02, -0.08, 0.01, -0.12, 0.04, -0.10]
        mdds = [exp6.compute_portfolio_mdd_and_tau(rets[:h], 0.15)[0] for h in range(1, len(rets) + 1)]
        for i in range(len(mdds) - 1):
            self.assertGreaterEqual(mdds[i + 1], mdds[i])
        for d in (0.05, 0.10, 0.15, 0.20, 0.30):
            mdd, tau = exp6.compute_portfolio_mdd_and_tau(rets, d)
            self.assertEqual(tau is not None, mdd >= d)

    def test_pure_stdlib_student_t_and_chi2_identities(self) -> None:
        # Student-t(df=1) is Cauchy: F(1) = 0.75, F(-1) = 0.25
        self.assertAlmostEqual(exp6.student_t_cdf(1.0, 1.0), 0.75, places=10)
        self.assertAlmostEqual(exp6.student_t_ppf(0.75, 1.0), 1.0, places=9)
        self.assertAlmostEqual(exp6.student_t_ppf(0.25, 1.0), -1.0, places=9)
        # Round-trip symmetry for Exp 3a df = 5.839
        for q in (0.01, 0.10, 0.50, 0.90, 0.99):
            x = exp6.student_t_ppf(q, 5.839)
            self.assertAlmostEqual(exp6.student_t_cdf(x, 5.839), q, places=9)
        # Chi-square(df=2) is Exp(rate=0.5): F(2) = 1 - e^-1
        self.assertAlmostEqual(exp6.chi2_ppf(1.0 - math.exp(-1.0), 2.0), 2.0, places=9)

    def test_heavy_tail_garch_student_t_evaluator_accuracy_and_bounds(self) -> None:
        htb = self.config["financial_heavy_tail_benchmark"]
        g_ht, meta = exp6.make_garch_student_t_mdd_evaluator(
            htb["garch_student_t_params"], int(htb["horizon_H"]), float(htb["us_weight_w"])
        )
        self.assertLess(meta["max_lookup_abs_error"], 1.0e-4)
        rng = random.Random(999)
        for _ in range(25):
            u = [rng.gauss(0.0, 1.0) for _ in range(int(htb["latent_dimension"]))]
            mdd = g_ht(u)
            self.assertGreaterEqual(mdd, 0.0)
            self.assertLessEqual(mdd, 1.0)

    def test_au_beck_gamma_and_single_run_ci_validity(self) -> None:
        # Identical persistent chains (half all-1, half all-0) have strong positive gamma
        persistent_chains = [[1, 1, 1, 1, 1]] * 10 + [[0, 0, 0, 0, 0]] * 10
        gamma_pers = exp6.au_beck_level_gamma(persistent_chains, 0.5)
        self.assertGreater(gamma_pers, 3.0)
        # Alternating anti-correlated chains clamp cleanly at >= 0.0
        alt_chains = [[1, 0, 1, 0, 1]] * 10 + [[0, 1, 0, 1, 0]] * 10
        gamma_alt = exp6.au_beck_level_gamma(alt_chains, 0.5)
        self.assertGreaterEqual(gamma_alt, 0.0)

        # Single SS run produces positive log-normal 95% CI bracketing p_est
        g_lin = lambda u: sum(u) / math.sqrt(len(u))
        run_res = exp6.run_subset_simulation_once(
            "rev_mma_ss", 10, g_lin, 2.5, 200, 0.1, 0.8, 0.05, random.Random(2026)
        )
        self.assertGreater(run_res["p_est"], 0.0)
        self.assertLess(run_res["run_ci95_low"], run_res["p_est"])
        self.assertGreater(run_res["run_ci95_high"], run_res["p_est"])
        self.assertGreater(run_res["est_cv"], 0.0)

    def test_analytical_ground_truth_threshold(self) -> None:
        ab = self.config["analytical_benchmark"]
        p_calc = exp6.normal_sf(float(ab["threshold_b"]))
        self.assertAlmostEqual(p_calc, float(ab["target_probability"]), places=10)

    def test_conditional_invariance_both_kernels_and_db_break(self) -> None:
        inv_rows = self.results["invariance_audit"]
        self.assertEqual(len(inv_rows), 2)
        by_method = {r["method"]: r for r in inv_rows}
        for m in ("rev_mma", "nonrev_lifted_mma"):
            self.assertLess(by_method[m]["mean_abs_error"], 0.02)
            self.assertLess(by_method[m]["var_abs_error"], 0.02)
        self.assertLess(by_method["rev_mma"]["directional_asymmetry_error"], 0.05)
        self.assertGreater(by_method["nonrev_lifted_mma"]["directional_asymmetry_error"], 0.80)

    def test_subset_simulation_tie_handling_edge_case(self) -> None:
        res = exp6.run_subset_simulation_once(
            "rev_mma_ss", 4, lambda _: 0.0, 1.0, 50, 0.2, 0.5, 0.05, random.Random(123), max_levels=4
        )
        self.assertEqual(res["p_est"], 0.0)
        res2 = exp6.run_subset_simulation_once(
            "nonrev_lifted_ss", 4, lambda _: 2.0, 1.0, 50, 0.2, 0.5, 0.05, random.Random(123), max_levels=4
        )
        self.assertEqual(res2["p_est"], 1.0)
        self.assertEqual(res2["levels"], 1)

    def test_fixed_seed_reproducibility(self) -> None:
        g_lin = lambda u: sum(u) / math.sqrt(len(u))
        r1 = exp6.run_subset_simulation_once("nonrev_lifted_ss", 10, g_lin, 2.5, 100, 0.1, 0.5, 0.05, random.Random(777))
        r2 = exp6.run_subset_simulation_once("nonrev_lifted_ss", 10, g_lin, 2.5, 100, 0.1, 0.5, 0.05, random.Random(777))
        self.assertEqual(r1["p_est"], r2["p_est"])
        self.assertEqual(r1["evals"], r2["evals"])
        self.assertEqual(r1["est_cv"], r2["est_cv"])

    def test_analytical_subset_simulation_beats_equal_budget_direct_mc(self) -> None:
        rows = self.results["analytical_benchmark"]["primary_comparison"]
        dmc = next(r for r in rows if r["method"] == "direct_mc")
        ss_rows = [r for r in rows if r["method"] != "direct_mc"]
        for r in ss_rows:
            self.assertLess(r["rmse"], dmc["rmse"])
            self.assertEqual(r["zero_hit_rate"], 0.0)
            self.assertLess(abs(r["bias"]), 3.0 * r["se_of_mean"])
            self.assertGreater(r["per_run_ci95_coverage"], dmc["per_run_ci95_coverage"])

    def test_financial_gaussian_benchmark_matches_ref_and_beats_direct_mc(self) -> None:
        fin = self.results["financial_benchmark"]
        ref = fin["reference_mc"]
        self.assertGreater(ref["mc_se"], 0.0)
        self.assertGreater(ref["hits"], 20)
        dmc = next(r for r in fin["methods"] if r["method"] == "direct_mc")
        ss_rows = [r for r in fin["methods"] if r["method"] != "direct_mc"]
        for r in ss_rows:
            self.assertLess(r["rmse"], dmc["rmse"])
            combined_se = math.sqrt(ref["mc_se"] ** 2 + r["se_of_mean"] ** 2)
            self.assertLess(abs(r["mean_p"] - ref["p_hat"]), 3.5 * combined_se)
            self.assertGreaterEqual(r["per_run_ci95_coverage"], 0.0)
            self.assertLessEqual(r["per_run_ci95_coverage"], 1.0)

    def test_financial_heavy_tail_benchmark_uplift_and_sampler_accuracy(self) -> None:
        ht = self.results["financial_heavy_tail_benchmark"]
        cmp_d30 = ht["same_threshold_comparison_d030"]
        # Heavy-tailed Student-t + Student-t Copula substantially increases d=0.30 tail risk
        self.assertGreater(cmp_d30["uplift_vs_gaussian"], 1.3)
        ref = ht["reference_mc"]
        self.assertGreater(ref["mc_se"], 0.0)
        self.assertGreater(ref["hits"], 10)
        dmc = next(r for r in ht["methods"] if r["method"] == "direct_mc")
        ss_rows = [r for r in ht["methods"] if r["method"] != "direct_mc"]
        for r in ss_rows:
            self.assertLess(r["rmse"], dmc["rmse"])
            combined_se = math.sqrt(ref["mc_se"] ** 2 + r["se_of_mean"] ** 2)
            self.assertLess(abs(r["mean_p"] - ref["p_hat"]), 3.5 * combined_se)

    def test_scope_guardrails(self) -> None:
        self.assertFalse(self.config["allow_next_experiment"])
        self.assertIn("importance_sampling", self.config["excluded_this_step"])
        self.assertIn("extreme_value_theory", self.config["excluded_this_step"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
