"""Automated correctness & mathematical invariant test suite for Experiment 5."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailrisk import experiment5 as exp5  # noqa: E402


class TestExperiment5MarkovTheory(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs" / "experiment5.json").read_text(encoding="utf-8")
        )
        cls.tol = cls.config["tolerances"]
        cls.p = cls.config["primary_parameters"]
        cls.results = json.loads(
            (ROOT / cls.config["output_dir"] / "results.json").read_text(encoding="utf-8")
        )

    def _assert_pair_invariants(self, benchmark: str, obs_id: str, n: int, gamma: float) -> tuple:
        delta = float(self.p["lazy_stay"])
        if benchmark == "uniform_cycle":
            rev_P, nonrev_P, pi, aug_pi = exp5.build_uniform_cycle_chains(n, gamma, delta)
        else:
            rev_P, nonrev_P, pi, aug_pi = exp5.build_discrete_bimodal_chains(n, gamma, delta)

        f = exp5.evaluate_observable(obs_id, n)
        rev = exp5.audit_chain("rev", rev_P, pi, f, pi, is_augmented=False)
        nonrev = exp5.audit_chain("nonrev", nonrev_P, aug_pi, f + f, pi, is_augmented=True)

        self.assertTrue(rev.non_negative)
        self.assertTrue(nonrev.non_negative)
        self.assertLess(rev.max_row_sum_error, self.tol["row_sum_tol"])
        self.assertLess(nonrev.max_row_sum_error, self.tol["row_sum_tol"])
        self.assertLess(rev.stationarity_error, self.tol["stationarity_tol"])
        self.assertLess(nonrev.stationarity_error, self.tol["stationarity_tol"])
        self.assertLess(rev.detailed_balance_error, self.tol["reversible_detailed_balance_tol"])
        self.assertGreater(
            nonrev.detailed_balance_error, self.tol["nonreversible_detailed_balance_min"]
        )
        self.assertLess(nonrev.marginal_error, self.tol["marginal_tol"])
        self.assertTrue(rev.irreducible and rev.aperiodic)
        self.assertTrue(nonrev.irreducible and nonrev.aperiodic)
        self.assertLess(rev.poisson_residual, self.tol["poisson_residual_tol"])
        self.assertLess(nonrev.poisson_residual, self.tol["poisson_residual_tol"])
        self.assertLess(rev.poisson_mean_h, self.tol["poisson_centering_tol"])
        self.assertLess(nonrev.poisson_mean_h, self.tol["poisson_centering_tol"])
        self.assertAlmostEqual(rev.target_mean, nonrev.target_mean, places=12)
        self.assertAlmostEqual(rev.stationary_var_f, nonrev.stationary_var_f, places=12)

        return rev, nonrev

    def test_uniform_cycle_positive_benchmarks(self) -> None:
        for n in (6, 10, 14):
            rev, nonrev = self._assert_pair_invariants("uniform_cycle", "smooth_cos", n, 0.15)
            self.assertLess(nonrev.asymptotic_variance, rev.asymptotic_variance)

    def test_uniform_cycle_half_indicator(self) -> None:
        rev, nonrev = self._assert_pair_invariants("uniform_cycle", "indicator_half", 10, 0.15)
        self.assertLess(nonrev.asymptotic_variance, rev.asymptotic_variance)

    def test_uniform_cycle_counterexample_nonrev_worse(self) -> None:
        rev, nonrev = self._assert_pair_invariants(
            "uniform_cycle", "alternating_counterexample", 10, 0.45
        )
        self.assertGreater(nonrev.asymptotic_variance, rev.asymptotic_variance * 5.0)

    def test_discrete_bimodal_positive_benchmarks(self) -> None:
        for obs_id in ("mode_indicator", "linear_mean"):
            rev, nonrev = self._assert_pair_invariants("discrete_bimodal", obs_id, 10, 0.10)
            self.assertLess(nonrev.asymptotic_variance, rev.asymptotic_variance)

    def test_discrete_bimodal_counterexample_nonrev_worse(self) -> None:
        rev, nonrev = self._assert_pair_invariants(
            "discrete_bimodal", "symmetric_local_counterexample", 10, 0.50
        )
        self.assertGreater(nonrev.asymptotic_variance, rev.asymptotic_variance)

    def test_fixed_seed_reproducibility(self) -> None:
        c1 = exp5.evaluate_case("uniform_cycle", "smooth_cos", 10, 0.15, 0.10, 300, 100, 53501)
        c2 = exp5.evaluate_case("uniform_cycle", "smooth_cos", 10, 0.15, 0.10, 300, 100, 53501)
        self.assertEqual(
            c1["empirical_rev"]["empirical_mean"], c2["empirical_rev"]["empirical_mean"]
        )
        self.assertEqual(
            c1["empirical_nonrev"]["empirical_asym_var"],
            c2["empirical_nonrev"]["empirical_asym_var"],
        )

    def test_all_six_primary_cases_empirical_match_exact_finite_t_theory(self) -> None:
        rel_tol = float(self.tol["empirical_rel_tol"])
        for c in self.results["primary_cases"]:
            rev_exact = c["rev_exact_finite_t_asym_var"]
            rev_emp = c["empirical_rev"]["empirical_asym_var"]
            nonrev_exact = c["nonrev_exact_finite_t_asym_var"]
            nonrev_emp = c["empirical_nonrev"]["empirical_asym_var"]
            self.assertLess(
                abs(rev_emp - rev_exact) / rev_exact,
                rel_tol,
                msg=f"Rev empirical mismatch in {c['case_id']}: emp={rev_emp}, exact_T={rev_exact}",
            )
            self.assertLess(
                abs(nonrev_emp - nonrev_exact) / nonrev_exact,
                rel_tol,
                msg=f"NonRev empirical mismatch in {c['case_id']}: emp={nonrev_emp}, exact_T={nonrev_exact}",
            )

    def test_finite_t_exact_converges_to_poisson_limit(self) -> None:
        t_rows = self.results["t_convergence"]
        rev_gaps = [abs(r["rev_exact_finite_t_var"] - r["rev_theory_asym_var"]) for r in t_rows]
        self.assertLess(rev_gaps[-1], rev_gaps[0])
        self.assertLess(rev_gaps[-1] / t_rows[-1]["rev_theory_asym_var"], 0.015)
        last = t_rows[-1]
        self.assertLess(
            abs(last["rev_emp_asym_var"] - last["rev_theory_asym_var"]) / last["rev_theory_asym_var"],
            0.10,
        )
        self.assertLess(
            abs(last["nonrev_emp_asym_var"] - last["nonrev_theory_asym_var"])
            / last["nonrev_theory_asym_var"],
            0.10,
        )

    def test_scope_guardrail_no_exp6_leakage(self) -> None:
        self.assertTrue(self.config["scope_guardrail"]["decoupled_from_exp1_to_exp4"])
        self.assertFalse(self.config["scope_guardrail"]["contains_exp6_financial_sampler"])
        self.assertFalse(self.config["allow_next_experiment"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
