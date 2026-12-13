"""Unit tests untuk model MILP PuLP (Anggota 1) dan Algoritma Genetika (Anggota 3)."""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from src.genetic_algorithm import (
    genetic_algorithm_solve,
    order_crossover,
    pmx_crossover,
    swap_mutation,
)
from src.hungarian_scratch import hungarian_solve
from src.milp_model import solve_assignment_lp_duals, solve_assignment_milp
from src.scenarios import FIGURE_11_COST_MATRIX
from src.sensitivity_duality import verify_duality_conditions


def test_milp_matches_hungarian_and_scipy():
    res_milp = solve_assignment_milp(FIGURE_11_COST_MATRIX)
    res_hung = hungarian_solve(FIGURE_11_COST_MATRIX)
    r_ref, c_ref = linear_sum_assignment(FIGURE_11_COST_MATRIX)

    assert res_milp.feasible
    assert res_milp.status == "Optimal"
    assert np.isclose(res_milp.total_cost, res_hung.total_cost, atol=1e-6)
    assert np.isclose(res_milp.total_cost, float(FIGURE_11_COST_MATRIX[r_ref, c_ref].sum()), atol=1e-6)


def test_milp_hard_constraints_detects_infeasibility_unlike_penalty():
    # Matriks 3x3 di mana produk ke-0 tidak boleh dikerjakan oleh operator mana pun
    cost = np.array(
        [
            [5.0, 10.0, 15.0],
            [8.0, 6.0, 12.0],
            [9.0, 11.0, 4.0],
        ]
    )
    constraint = np.array(
        [
            [0, 1, 1],
            [0, 1, 1],
            [0, 1, 1],
        ]
    )

    res_hard = solve_assignment_milp(cost, constraint, hard_constraints=True)
    res_pen = solve_assignment_milp(cost, constraint, hard_constraints=False, penalty_cost=10_000.0)

    assert not res_hard.feasible
    assert res_hard.status == "Infeasible"
    # Mode penalti 10.000 tetap mengembalikan status Optimal namun menugaskan pasangan terlarang!
    assert res_pen.feasible
    assert res_pen.total_cost >= 10_000.0


def test_lp_relaxation_duals_satisfy_strong_duality():
    res_lp = solve_assignment_lp_duals(FIGURE_11_COST_MATRIX)
    assert res_lp.feasible
    assert res_lp.dual_u is not None and res_lp.dual_v is not None
    report = verify_duality_conditions(
        FIGURE_11_COST_MATRIX, res_lp.assignments, res_lp.dual_u, res_lp.dual_v
    )
    assert report["is_dual_feasible"]
    assert report["satisfies_complementary_slackness"]
    assert report["satisfies_strong_duality"]


def test_ga_operators_preserve_valid_permutation():
    rng = np.random.default_rng(7)
    p1 = rng.permutation(12)
    p2 = rng.permutation(12)

    c1_ox, c2_ox = order_crossover(p1, p2, rng)
    c1_pmx, c2_pmx = pmx_crossover(p1, p2, rng)
    m1 = swap_mutation(c1_ox.copy(), rng)

    for chrom in [c1_ox, c2_ox, c1_pmx, c2_pmx, m1]:
        assert sorted(chrom.tolist()) == list(range(12))


def test_ga_solves_small_problem_near_optimally():
    res_hung = hungarian_solve(FIGURE_11_COST_MATRIX)
    res_ga = genetic_algorithm_solve(
        FIGURE_11_COST_MATRIX,
        pop_size=120,
        generations=250,
        crossover_rate=0.9,
        mutation_rate=0.2,
        crossover_type="ox",
        seed=42,
    )
    assert len(res_ga.assignments) == 10
    assert len(set(c for _, c in res_ga.assignments)) == 10
    gap_pct = (res_ga.best_cost - res_hung.total_cost) / res_hung.total_cost * 100.0
    assert gap_pct <= 5.0
    assert len(res_ga.best_cost_history) == 251


def test_ga_rectangular_with_forbidden_penalty_has_consistent_history():
    cost = np.array(
        [
            [10.0, 10_000.0, 10_000.0],
            [10_000.0, 12.0, 20.0],
            [10_000.0, 15.0, 8.0],
            [5.0, 10_000.0, 10_000.0],
            [10_000.0, 9.0, 14.0],
        ]
    )
    cons = (cost < 9_000.0).astype(int)
    res = genetic_algorithm_solve(
        cost,
        constraint_matrix=cons,
        pop_size=40,
        generations=40,
        repair_forbidden=True,
        seed=42,
    )
    assert len(res.assignments) == 3
    assert res.forbidden_violations == 0
    assert np.isclose(res.best_cost_history[-1], res.best_cost, atol=1e-9)


def test_ga_elitism_ge_pop_size_pmx_and_validation():
    cost = FIGURE_11_COST_MATRIX[:5, :5]
    # elitism_count >= pop_size must not crash
    res_eq = genetic_algorithm_solve(cost, pop_size=10, generations=5, elitism_count=10, seed=1)
    res_gt = genetic_algorithm_solve(cost, pop_size=10, generations=5, elitism_count=15, seed=1)
    res_zero_elites = genetic_algorithm_solve(cost, pop_size=10, generations=5, elitism_count=0, seed=1)
    assert len(res_eq.assignments) == 5
    assert len(res_gt.assignments) == 5
    assert len(res_zero_elites.assignments) == 5

    # PMX end-to-end
    res_pmx = genetic_algorithm_solve(
        FIGURE_11_COST_MATRIX, pop_size=80, generations=120, crossover_type="pmx", seed=7
    )
    res_hung = hungarian_solve(FIGURE_11_COST_MATRIX)
    assert len(res_pmx.assignments) == 10
    assert (res_pmx.best_cost - res_hung.total_cost) / res_hung.total_cost <= 0.05

    # Standard OX preserves identical parents
    rng = np.random.default_rng(11)
    p = np.arange(8)
    c1, c2 = order_crossover(p, p, rng)
    assert np.array_equal(c1, p) and np.array_equal(c2, p)

    # Parameter & shape validation
    with pytest.raises(ValueError):
        genetic_algorithm_solve(cost, pop_size=0)
    with pytest.raises(ValueError):
        genetic_algorithm_solve(cost, generations=-1)
    with pytest.raises(ValueError):
        genetic_algorithm_solve(cost, tournament_size=0)
    with pytest.raises(ValueError):
        genetic_algorithm_solve(cost, elitism_count=-1)
    with pytest.raises(ValueError):
        genetic_algorithm_solve(cost, constraint_matrix=np.ones((4, 4), dtype=int))


def test_milp_validation_and_rectangular_inputs():
    with pytest.raises(ValueError):
        solve_assignment_milp(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        solve_assignment_milp(np.empty((0, 0)))
    with pytest.raises(ValueError):
        solve_assignment_milp(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        solve_assignment_lp_duals(np.empty((0, 0)))
    with pytest.raises(ValueError):
        solve_assignment_lp_duals(np.array([[1.0, np.inf], [2.0, 3.0]]))

    for m, k in [(5, 3), (3, 5)]:
        cost = FIGURE_11_COST_MATRIX[:m, :k]
        res_milp = solve_assignment_milp(cost)
        r_ref, c_ref = linear_sum_assignment(cost)
        assert res_milp.feasible
        assert len(res_milp.assignments) == min(m, k)
        assert np.isclose(res_milp.total_cost, float(cost[r_ref, c_ref].sum()), atol=1e-6)


def test_ga_compact_rectangular_k_permutation_and_repair_modes():
    rng = np.random.default_rng(314)
    # Uji dua orientasi persegi panjang: m > k (seperti 55x12) dan m < k
    for m, k in [(20, 6), (6, 20)]:
        cost = rng.uniform(1.0, 50.0, size=(m, k))
        cons = np.ones((m, k), dtype=int)
        cons[0, 0] = 0
        cons[1, 1] = 0
        cost[cons == 0] = 10_000.0

        for cx in ("ox", "pmx"):
            for guided in (False, True):
                res = genetic_algorithm_solve(
                    cost,
                    constraint_matrix=cons,
                    pop_size=40,
                    generations=30,
                    crossover_type=cx,
                    repair_forbidden=True,
                    repair_cost_guided=guided,
                    seed=42,
                )
                assert res.params["representation"] == "k-permutation"
                assert res.params["repair_cost_guided"] is guided
                assert len(res.assignments) == min(m, k)
                rows = [r for r, _ in res.assignments]
                cols = [c for _, c in res.assignments]
                assert len(set(rows)) == min(m, k)
                assert len(set(cols)) == min(m, k)
                assert res.forbidden_violations == 0
                assert np.isclose(res.best_cost_history[-1], res.best_cost, atol=1e-9)
