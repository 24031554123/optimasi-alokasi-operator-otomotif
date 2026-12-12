"""Unit tests untuk modul transformasi biaya dan analisis sensitivitas/dualitas."""

import numpy as np

from src.cost_matrix import build_cost_matrix, expand_multi_operator_products
from src.scenarios import FIGURE_10_EFFICIENCY, FIGURE_11_COST_MATRIX
from src.sensitivity_duality import (
    compute_assignment_sensitivity,
    monotonicity_threshold_sweep,
)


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
