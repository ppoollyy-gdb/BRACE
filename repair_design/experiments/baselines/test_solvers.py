"""Tiny invariant test for the direct optimizer baseline implementations."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import cvxpy as cp
import numpy as np

from .solvers import Problem, solve_cell_first_misocp, solve_l1_socp, solve_support_l1
from .solvers import budget_is_valid, RMS_CERT_TOL


class OptimizerBaselineTests(unittest.TestCase):
    def test_rms_tolerance_scales_with_instance_count(self):
        for count in (1, 100, 10000):
            for k in (0., .2):
                cap = count*k*k
                self.assertTrue(budget_is_valid(
                    [count*(k+.5*RMS_CERT_TOL)**2], [cap], [count], k))
                self.assertFalse(budget_is_valid(
                    [count*(k+2*RMS_CERT_TOL)**2], [cap], [count], k))

    @staticmethod
    def one_cell_problem():
        return Problem(
            original=np.array([2.0]),
            clean=np.array([1.0]),
            matrix=np.array([[1.0]]),
            lower=np.array([0.0]),
            upper=np.array([1.0]),
            groups=np.array([0]),
            variable_lower=np.array([0.0]),
            variable_upper=np.array([2.0]),
            scale=np.array([1.0]),
            error_mask=np.array([True]),
            attribute_edit_cost=np.array([1.0]),
            k_tolerance=0.0,
            n=1,
            m=1,
            scenario="one_cell_smoke_test",
        )

    def test_l1_socp_respects_zero_rms_budget(self):
        repaired, status = solve_l1_socp(self.one_cell_problem())
        self.assertIn(str(status), {"optimal", "optimal_inaccurate"})
        np.testing.assert_allclose(repaired, [1.0], atol=1e-5)

    def test_cell_first_misocp_finds_minimum_support(self):
        repaired, status, details = solve_cell_first_misocp(self.one_cell_problem())
        self.assertIn(str(status), {"optimal", "optimal_inaccurate"})
        np.testing.assert_allclose(repaired, [1.0], atol=1e-5)
        self.assertEqual(details["count_optimum"], 1.0)
        self.assertEqual(details["solver_calls"], 2)
        self.assertEqual(details["formulation"], "linear_zero_budget")

    def test_misocp_zero_budget_formulations_agree(self):
        problem = self.one_cell_problem()
        linear, _, linear_details = solve_cell_first_misocp(problem)
        conic, _, conic_details = solve_cell_first_misocp(problem, zero_budget_linear=False)
        np.testing.assert_allclose(linear, conic, atol=1e-5)
        self.assertEqual(linear_details["count_optimum"], conic_details["count_optimum"])
        self.assertEqual(conic_details["formulation"], "socp")

    def test_misocp_linear_rejects_positive_budget(self):
        with self.assertRaises(ValueError):
            solve_cell_first_misocp(replace(self.one_cell_problem(), k_tolerance=.2),
                                   zero_budget_linear=True)

    def test_scip_amd_option_is_explicit_and_does_not_change_gaps(self):
        with patch.object(cp.Problem, "solve", side_effect=cp.error.SolverError("options probe")):
            _, _, details = solve_cell_first_misocp(
                self.one_cell_problem(), solver="SCIP", scip_nlp_ordering="amd")
        params = details["solver_options"]["scip_params"]
        from pathlib import Path
        self.assertIn("mumps_pivot_order 0", Path(params["nlpi/ipopt/optfile"]).read_text())
        self.assertEqual(params["limits/gap"], 0.)
        self.assertEqual(params["limits/absgap"], 0.)
        self.assertEqual(params["lp/threads"], 1)

    def test_amd_is_not_silently_applied_to_other_backends(self):
        with self.assertRaisesRegex(ValueError, "requires the SCIP"):
            solve_cell_first_misocp(self.one_cell_problem(), scip_nlp_ordering="amd")

    def test_stage2_optimum_does_not_certify_inaccurate_stage1(self):
        original_solve = cp.Problem.solve
        calls = 0

        def solve(model, **kwargs):
            nonlocal calls
            value = original_solve(model, **kwargs)
            calls += 1
            if calls == 1:
                model._status = cp.OPTIMAL_INACCURATE
            return value

        with patch.object(cp.Problem, "solve", new=solve):
            _, status, details = solve_cell_first_misocp(self.one_cell_problem())
        self.assertEqual(details["stage1_status"], "optimal_inaccurate")
        self.assertEqual(details["stage2_status"], "optimal")
        self.assertEqual(status, "optimal_inaccurate")

    def test_zero_budget_linear_matches_socp(self):
        problem = self.one_cell_problem()
        socp, _ = solve_l1_socp(problem)
        details = {}
        linear, status = solve_l1_socp(problem, zero_budget_linear=True, diagnostics=details)
        self.assertEqual(status, "optimal")
        np.testing.assert_allclose(linear, socp, atol=1e-5)
        event = details["solver_events"][0]
        self.assertEqual(event["status"], "Solved")
        self.assertTrue(event["certified"])
        self.assertIn("res_primal", event)

    def test_linear_diagnostic_rejects_positive_budget(self):
        with self.assertRaises(ValueError):
            solve_l1_socp(replace(self.one_cell_problem(), k_tolerance=0.2),
                          zero_budget_linear=True)

    def test_solver_exception_preserves_raw_message(self):
        details = {}
        with patch.object(cp.Problem, "solve", side_effect=cp.error.SolverError("test native error")):
            with self.assertLogs("repair_design.experiments.baselines.solvers", level="ERROR"):
                values, status = solve_l1_socp(self.one_cell_problem(), diagnostics=details)
        self.assertIsNone(values)
        self.assertEqual(status, "solver_numerical_failure")
        self.assertEqual(details["solver_events"][0]["error"], "test native error")

    def two_cell_problem(self):
        return replace(self.one_cell_problem(), original=np.array([2., 0.]),
                       clean=np.array([1., 0.]), matrix=np.array([[1., 1.]]),
                       variable_lower=np.zeros(2), variable_upper=np.full(2, 2.),
                       scale=np.ones(2), error_mask=np.array([True, False]),
                       attribute_edit_cost=np.ones(2), n=1, m=2)

    def test_support_joint_eliminates_other_cells(self):
        details = {}
        repaired, status = solve_support_l1(self.two_cell_problem(), {0}, diagnostics=details)
        self.assertIn(str(status), {"optimal", "optimal_inaccurate"})
        np.testing.assert_allclose(repaired, [1., 0.], atol=1e-5)
        self.assertEqual(repaired[1], 0.)
        self.assertEqual(details["solver_events"][0]["variables"], 1)

    def test_support_joint_cannot_activate_missing_cells(self):
        repaired, _ = solve_support_l1(self.two_cell_problem(), {1})
        self.assertIsNone(repaired)
        repaired, _ = solve_support_l1(self.two_cell_problem(), set())
        self.assertIsNone(repaired)

    def test_support_joint_retains_constant_only_constraints(self):
        problem = replace(self.two_cell_problem(), original=np.array([2., 2.]),
                          matrix=np.eye(2), lower=np.zeros(2), upper=np.ones(2),
                          groups=np.array([0, 1]))
        repaired, _ = solve_support_l1(problem, {0})
        self.assertIsNone(repaired)


if __name__ == "__main__":
    unittest.main()
