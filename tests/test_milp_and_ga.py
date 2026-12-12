"""Unit tests untuk model MILP PuLP (Anggota 1) dan Algoritma Genetika (Anggota 3)."""

import numpy as np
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
