"""Unit tests lengkap untuk Algoritma Hungarian 6 langkah from scratch (Anggota 2)."""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from src.cost_matrix import apply_monotonicity, build_cost_matrix, group_similar_efficiencies
from src.hungarian_scratch import hungarian_solve, hungarian_solve_o3
from src.scenarios import (
    FIGURE_10_EFFICIENCY,
    FIGURE_11_COST_MATRIX,
    FIGURE_12_REPORTED_ASSIGNMENT,
    FIGURE_10_OPERATORS,
    FIGURE_10_PRODUCTS,
    get_scenario_diagonal_validation,
)
from src.sensitivity_duality import verify_duality_conditions


def test_hungarian_matches_scipy_on_random_square_matrices():
    rng = np.random.default_rng(123)
    for n in [1, 3, 5, 10, 20, 40]:
        for _ in range(5):
            cost = rng.uniform(0.0, 100.0, size=(n, n))
            res = hungarian_solve(cost)
            r_ref, c_ref = linear_sum_assignment(cost)
            ref_cost = float(cost[r_ref, c_ref].sum())

            assert len(res.assignments) == n
            assert len(set(res.col_ind.tolist())) == n
            assert np.isclose(res.total_cost, ref_cost, atol=1e-7)

            # Verifikasi syarat dualitas kuat pada matriks persegi
            dual_check = verify_duality_conditions(cost, res.assignments, res.dual_u, res.dual_v)
            assert dual_check["is_dual_feasible"]
            assert dual_check["satisfies_complementary_slackness"]
            assert dual_check["satisfies_strong_duality"]


def test_hungarian_handles_ties_zeros_and_penalties():
    # Matriks identik penuh (semua nol)
    zeros = np.zeros((6, 6))
    res_z = hungarian_solve(zeros)
    assert np.isclose(res_z.total_cost, 0.0)
    assert len(res_z.assignments) == 6

    # Matriks dengan penalti terlarang 10.000
    cost = np.array(
        [
            [6.0, 12.0, 0.0],
            [10_000.0, 22.0, 13.0],
            [3.0, 10_000.0, 14.0],
        ]
    )
    res = hungarian_solve(cost)
    r_ref, c_ref = linear_sum_assignment(cost)
    assert np.isclose(res.total_cost, float(cost[r_ref, c_ref].sum()), atol=1e-7)
    # Penugasan optimal menghindari sel 10.000: (0,2)=0, (1,1)=22, (2,0)=3 -> total 25
    assert np.isclose(res.total_cost, 25.0)
    assert dict(res.assignments) == {0: 2, 1: 1, 2: 0}


def test_hungarian_rectangular_matrices():
    rng = np.random.default_rng(77)
    for m, k in [(10, 8), (8, 10), (25, 12), (5, 15)]:
        cost = rng.uniform(5.0, 50.0, size=(m, k))
        res = hungarian_solve(cost)
        r_ref, c_ref = linear_sum_assignment(cost)
        ref_cost = float(cost[r_ref, c_ref].sum())
        assert len(res.assignments) == min(m, k)
        assert np.isclose(res.total_cost, ref_cost, atol=1e-7)


def test_paper_figure_11_reproduces_figure_12():
    res = hungarian_solve(FIGURE_11_COST_MATRIX, record_history=True)
    r_ref, c_ref = linear_sum_assignment(FIGURE_11_COST_MATRIX)
    assert np.isclose(res.total_cost, float(FIGURE_11_COST_MATRIX[r_ref, c_ref].sum()), atol=1e-7)

    # Bandingkan total biaya solusi kita vs total biaya solusi Figure 12 makalah
    fig12_cost = sum(
        FIGURE_11_COST_MATRIX[FIGURE_10_OPERATORS.index(op), FIGURE_10_PRODUCTS.index(prod)]
        for op, prod in FIGURE_12_REPORTED_ASSIGNMENT.items()
    )
    assert np.isclose(res.total_cost, fig12_cost, atol=1e-7)
    assert res.step_history is not None and len(res.step_history) >= 1


def test_paper_diagonal_validation_and_rules():
    sc = get_scenario_diagonal_validation()
    prep = build_cost_matrix(sc["efficiency"], use_grouping=False, use_perturbation=False)
    res = hungarian_solve(prep.cost_matrix)
    assert res.assignments == [(i, i) for i in range(10)]

    # Verifikasi fungsi monotonisitas hal. 7: 110% setelah 16 jam -> 82%
    eff_after = apply_monotonicity(np.array([[110.0, 100.0]]), np.array([[16.0, 1.0]]))
    assert np.allclose(eff_after, [[82.0, 99.0]])

    # Verifikasi pengelompokan ±1% hal. 9: 96->96, 100->99, 99->99
    grouped = group_similar_efficiencies(np.array([96.0, 100.0, 99.0]))
    assert np.allclose(grouped, [96.0, 99.0, 99.0])


def test_rejects_nan_or_inf_and_perturbation_preserves_dummy_zeros():
    with pytest.raises(ValueError):
        hungarian_solve(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        hungarian_solve(np.array([[1.0, np.inf], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        build_cost_matrix(np.array([[100.0, np.nan], [90.0, 80.0]]))

    eff_rect = np.full((4, 2), 100.0)
    prep = build_cost_matrix(eff_rect, use_perturbation=True, seed=42)
    assert np.allclose(prep.efficiency_after_rules[:, 2:], 0.0)


def test_hungarian_small_large_and_negative_cost_scales():
    # Small scale (1e-10): previously failed with absolute tol=1e-9
    c_small = np.array([[1e-10, 5e-10], [5e-10, 1e-10]])
    res_small = hungarian_solve(c_small)
    assert res_small.assignments == [(0, 0), (1, 1)]
    assert np.isclose(res_small.total_cost, 2e-10, rtol=1e-9, atol=0.0)

    # Large scale (1e11)
    rng = np.random.default_rng(99)
    c_large = rng.uniform(1e10, 1e11, size=(6, 6))
    res_large = hungarian_solve(c_large)
    r_ref, c_ref = linear_sum_assignment(c_large)
    assert np.isclose(res_large.total_cost, float(c_large[r_ref, c_ref].sum()), rtol=1e-9)

    # Negative costs
    c_neg = np.array([[-10.0, -2.0, -5.0], [-4.0, -9.0, -1.0], [-3.0, -6.0, -8.0]])
    res_neg = hungarian_solve(c_neg)
    r_ref, c_ref = linear_sum_assignment(c_neg)
    assert np.isclose(res_neg.total_cost, float(c_neg[r_ref, c_ref].sum()), atol=1e-9)
    dual_check = verify_duality_conditions(c_neg, res_neg.assignments, res_neg.dual_u, res_neg.dual_v)
    assert dual_check["is_dual_feasible"]
    assert dual_check["satisfies_strong_duality"]


def test_hungarian_rectangular_strong_duality():
    rng = np.random.default_rng(2025)
    for m, k in [(3, 2), (2, 3), (7, 4), (4, 7)]:
        for low, high in [(5.0, 50.0), (-20.0, 10.0)]:
            cost = rng.uniform(low, high, size=(m, k))
            res = hungarian_solve(cost)
            r_ref, c_ref = linear_sum_assignment(cost)
            assert np.isclose(res.total_cost, float(cost[r_ref, c_ref].sum()), atol=1e-7)

            # Dual feasibility: u_i + v_j <= c_ij
            reduced = cost - res.dual_u[:, None] - res.dual_v[None, :]
            assert float(np.min(reduced)) >= -1e-7
            # Strong duality: sum(u[:m]) + sum(v[:k]) == total_cost
            assert np.isclose(float(res.dual_u.sum() + res.dual_v.sum()), res.total_cost, atol=1e-7)
            # Complementary slackness for unassigned real rows/cols
            assigned_rows = {r for r, _ in res.assignments}
            assigned_cols = {c for _, c in res.assignments}
            if m > k:
                for r in range(m):
                    if r not in assigned_rows:
                        assert np.isclose(res.dual_u[r], 0.0, atol=1e-7)
            else:
                for c in range(k):
                    if c not in assigned_cols:
                        assert np.isclose(res.dual_v[c], 0.0, atol=1e-7)


def test_hungarian_o3_matches_6step_and_scipy_with_strong_duality():
    rng = np.random.default_rng(2026)

    # 1. Figure 11 makalah
    res11 = hungarian_solve_o3(FIGURE_11_COST_MATRIX)
    ref11 = hungarian_solve(FIGURE_11_COST_MATRIX)
    assert np.isclose(res11.total_cost, ref11.total_cost, atol=1e-9)
    dual11 = verify_duality_conditions(
        FIGURE_11_COST_MATRIX, res11.assignments, res11.dual_u, res11.dual_v
    )
    assert dual11["is_dual_feasible"] and dual11["satisfies_strong_duality"]

    # 2. Persegi acak berbagai ukuran, skala ekstrem, dan biaya negatif
    for cost in [
        rng.uniform(0.0, 100.0, size=(25, 25)),
        rng.uniform(-50.0, 20.0, size=(10, 10)),
        np.array([[1e-10, 5e-10], [5e-10, 1e-10]]),
        rng.uniform(1e10, 1e11, size=(6, 6)),
    ]:
        res = hungarian_solve_o3(cost)
        r_ref, c_ref = linear_sum_assignment(cost)
        ref_cost = float(cost[r_ref, c_ref].sum())
        assert np.isclose(res.total_cost, ref_cost, rtol=1e-9, atol=1e-9)
        dual_chk = verify_duality_conditions(cost, res.assignments, res.dual_u, res.dual_v, tol=1e-4)
        assert dual_chk["is_dual_feasible"]
        assert dual_chk["satisfies_complementary_slackness"]
        assert dual_chk["satisfies_strong_duality"]

    # 3. Persegi panjang m > k dan m < k (termasuk strong duality persegi panjang)
    for m, k in [(12, 5), (5, 12), (55, 12)]:
        cost = rng.uniform(-10.0, 40.0, size=(m, k))
        res = hungarian_solve_o3(cost)
        r_ref, c_ref = linear_sum_assignment(cost)
        assert len(res.assignments) == min(m, k)
        assert np.isclose(res.total_cost, float(cost[r_ref, c_ref].sum()), atol=1e-7)
        reduced = cost - res.dual_u[:, None] - res.dual_v[None, :]
        assert float(np.min(reduced)) >= -1e-7
        assert np.isclose(float(res.dual_u.sum() + res.dual_v.sum()), res.total_cost, atol=1e-7)
