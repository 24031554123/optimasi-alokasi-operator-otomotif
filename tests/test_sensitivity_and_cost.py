"""Unit tests untuk modul transformasi biaya dan analisis sensitivitas/dualitas."""

import numpy as np
import pytest

from src.cost_matrix import (
    apply_monotonicity,
    build_cost_matrix,
    expand_multi_operator_products,
    group_similar_efficiencies,
)
from src.scenarios import FIGURE_10_EFFICIENCY, FIGURE_11_COST_MATRIX, get_scenario_e
from src.sensitivity_duality import (
    compute_assignment_sensitivity,
    monotonicity_threshold_sweep,
)
from experiments.exp4_benchmark_scaling import _holm_bonferroni, _wilcoxon_rank_biserial


def test_multi_operator_product_expansion():
    eff = np.array([[96, 102, 87], [100, 89, 101], [99, 88, 88]], dtype=float)
    cons = np.ones_like(eff, dtype=int)
    eff_exp, labels, cons_exp = expand_multi_operator_products(
        eff, ["P1", "P2", "P3"], demands=[2, 1, 1], constraint=cons
    )
    assert eff_exp.shape == (3, 4)
    assert labels == ["P1#1", "P1#2", "P2", "P3"]
    assert np.allclose(eff_exp[:, 0], eff_exp[:, 1])
    assert cons_exp is not None and cons_exp.shape == (3, 4)


def test_build_cost_matrix_padding_and_penalty_ordering():
    eff = np.array([[100, 90], [95, 85], [80, 75]], dtype=float)
    cons = np.array([[0, 1], [1, 1], [1, 1]], dtype=int)
    prep = build_cost_matrix(eff, cons, use_grouping=False, use_perturbation=False)

    assert prep.cost_matrix.shape == (3, 3)
    assert prep.is_dummy_col.tolist() == [False, False, True]
    # Sel terlarang nyata (0, 0) = 10.000 >> sel dummy kolom ~ 100 >> sel layak nyata (0..25)
    assert prep.cost_matrix[0, 0] == 10_000.0
    assert 90.0 <= prep.cost_matrix[0, 2] <= 110.0
    assert prep.cost_matrix[0, 1] < prep.cost_matrix[0, 2] < prep.cost_matrix[0, 0]


def test_sensitivity_and_monotonicity_sweep():
    df_sens, df_rc, report = compute_assignment_sensitivity(FIGURE_11_COST_MATRIX)
    assert len(df_sens) == 10
    assert df_rc.shape == (10, 10)
    assert report["satisfies_strong_duality"]
    assert (df_sens["allowable_cost_increase"] >= 0.0).all()

    df_sweep = monotonicity_threshold_sweep(
        FIGURE_10_EFFICIENCY, target_op_idx=0, target_prod_idx=0, hours_grid=[0, 8, 16]
    )
    assert len(df_sweep) == 3
    assert np.isclose(df_sweep.loc[df_sweep["hours_on_target_product"] == 16, "effective_eff_target_pair"].iloc[0], 82.0)
    assert bool(df_sweep.loc[df_sweep["hours_on_target_product"] == 16, "still_on_target"].iloc[0]) is False


def test_sensitivity_excludes_forbidden_and_dummy_and_rectangular_sweep():
    cost = np.array(
        [
            [10.0, 10_000.0, 95.0],
            [10_000.0, 15.0, 95.0],
            [10_000.0, 25.0, 95.0],
        ]
    )
    df_sens, _, _ = compute_assignment_sensitivity(
        cost,
        row_labels=["OP1", "OP2", "OP3"],
        col_labels=["P1", "P2", "DUMMY_PROD_1'"],
        is_dummy_col=np.array([False, False, True]),
    )
    row_p1 = df_sens[df_sens["assigned_task"] == "P1"].iloc[0]
    row_p2 = df_sens[df_sens["assigned_task"] == "P2"].iloc[0]
    assert np.isinf(row_p1["allowable_cost_increase"])
    assert row_p1["closest_alt_task"] == "-"
    assert row_p2["closest_alt_task"] == "-"

    eff_rect = np.array(
        [
            [110.0, 95.0],
            [98.0, 96.0],
            [90.0, 92.0],
            [85.0, 88.0],
        ]
    )
    df_rect_sweep = monotonicity_threshold_sweep(
        eff_rect, target_op_idx=0, target_prod_idx=0, hours_grid=[0, 16]
    )
    assert len(df_rect_sweep) == 2


def test_cost_matrix_input_validation_and_perturbation_clamp():
    with pytest.raises(ValueError):
        apply_monotonicity(np.array([[100.0]]), np.array([[-1.0]]))
    with pytest.raises(ValueError):
        group_similar_efficiencies(np.array([[100.0]]), step=0.0)
    with pytest.raises(ValueError):
        group_similar_efficiencies(np.array([[100.0]]), step=-3.0)
    with pytest.raises(ValueError):
        build_cost_matrix(np.array([100.0, 90.0]))
    with pytest.raises(ValueError):
        build_cost_matrix(np.empty((0, 0)))
    with pytest.raises(ValueError):
        build_cost_matrix(np.ones((2, 3)), row_labels=["OP1"])
    with pytest.raises(ValueError):
        build_cost_matrix(np.ones((2, 3)), col_labels=["P1", "P2"])

    # Perturbation on zero real efficiency must clamp to >= 0.0
    prep = build_cost_matrix(np.zeros((3, 3)), use_perturbation=True, seed=0)
    assert float(np.min(prep.efficiency_after_rules)) >= 0.0


def test_sensitivity_infeasible_base_and_sweep_base_hours_constraint():
    # Row 0 must take a forbidden cell (10_000), while rows 1 & 2 have finite swap alternatives
    cost = np.array(
        [
            [10_000.0, 10_000.0, 10_000.0],
            [10.0, 15.0, 10_000.0],
            [12.0, 11.0, 10_000.0],
        ]
    )
    df_sens, _, _ = compute_assignment_sensitivity(cost)
    non_forb = df_sens[df_sens["cost_cij"] < 9_000.0]
    assert len(non_forb) == 2
    assert np.all(np.isfinite(non_forb["allowable_cost_increase"]))

    # Scenario D uses base_hours=1.0 -> Op1 leaves Product A at 10.0h (not 9.0h)
    df_d = monotonicity_threshold_sweep(
        FIGURE_10_EFFICIENCY,
        target_op_idx=0,
        target_prod_idx=0,
        hours_grid=[9, 10],
        base_hours=1.0,
    )
    assert bool(df_d.loc[df_d["hours_on_target_product"] == 9, "still_on_target"].iloc[0]) is True
    assert bool(df_d.loc[df_d["hours_on_target_product"] == 10, "still_on_target"].iloc[0]) is False

    # Constraint support in sweep: forbid Op1 on Product E (col 4) even with 120% eff
    sc_e = get_scenario_e(exclude_op1_prod_e=True)
    df_e = monotonicity_threshold_sweep(
        sc_e["efficiency"],
        target_op_idx=0,
        target_prod_idx=0,
        hours_grid=[16],
        row_labels=sc_e["row_labels"],
        col_labels=sc_e["col_labels"],
        base_hours=1.0,
        constraint=sc_e["constraint"],
    )
    assert df_e.iloc[0]["assigned_product"] != "E"

    sc_e_unrestricted = get_scenario_e(exclude_op1_prod_e=False)
    assert "tanpa kendala" in sc_e_unrestricted["description"]


def test_holm_bonferroni_and_rank_biserial_helpers():
    raw_p = [0.001, 0.04, 0.03, 0.20]
    adj = _holm_bonferroni(raw_p)
    # Urutan terurut: 0.001*4=0.004, 0.03*3=0.09, 0.04*2=0.09 (monoton), 0.20*1=0.20
    assert np.allclose(adj, [0.004, 0.09, 0.09, 0.20])
    assert all(0.0 <= p <= 1.0 for p in adj)

    assert np.isclose(_wilcoxon_rank_biserial(np.array([1.0, 2.0, 3.0])), 1.0)
    assert np.isclose(_wilcoxon_rank_biserial(np.array([-1.0, -2.0, -3.0])), -1.0)
    assert np.isclose(_wilcoxon_rank_biserial(np.array([0.0, 0.0])), 0.0)
