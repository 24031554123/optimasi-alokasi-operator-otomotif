"""Eksperimen 1: Validasi Solver & Replikasi Skenario A–F (Tugas Anggota 2).

Memvalidasi kesesuaian solusi Algoritma Hungarian from scratch (6 langkah)
terhadap:
1. `scipy.optimize.linear_sum_assignment` (pustaka standar yang dipakai makalah),
2. Model MILP eksak di PuLP (Anggota 1),
3. Skenario A–F serta kasus validasi diagonal & verifikasi langsung Figure 11–12.
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.config import DATA_PROCESSED_DIR, GLOBAL_SEED, TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.data_preprocessing import run_preprocessing_pipeline
from src.hungarian_scratch import hungarian_solve
from src.milp_model import solve_assignment_milp
from src.scenarios import (
    FIGURE_10_OPERATORS,
    FIGURE_10_PRODUCTS,
    FIGURE_11_COST_MATRIX,
    FIGURE_12_REPORTED_ASSIGNMENT,
    get_scenario_a,
    get_scenario_b,
    get_scenario_c,
    get_scenario_d,
    get_scenario_diagonal_validation,
    get_scenario_e,
    get_scenario_f_real_data,
)


def _solve_scipy(cost_matrix: np.ndarray):
    t0 = time.perf_counter()
    r, c = linear_sum_assignment(cost_matrix)
    elapsed = time.perf_counter() - t0
    assignments = sorted([(int(ri), int(ci)) for ri, ci in zip(r, c)])
    total_cost = float(cost_matrix[r, c].sum())
    return assignments, total_cost, elapsed


def run_exp1_validation() -> Dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if not (DATA_PROCESSED_DIR / "efficiency_matrix_55x12.csv").exists():
        run_preprocessing_pipeline()

    scenarios = [
        ("Diagonal Validation (Hal. 12)", get_scenario_diagonal_validation(), False, False),
        ("Scenario A (10x10, eksak)", get_scenario_a(), False, False),
        ("Scenario A (10x10, group+pert)", get_scenario_a(), True, True),
        ("Scenario B (10 op x 8 prod)", get_scenario_b(), False, False),
        ("Scenario C (8 op x 10 prod)", get_scenario_c(), False, False),
        ("Scenario D (10x10, monotonisitas)", get_scenario_d(), False, False),
        ("Scenario E1 (Op1-E=120%, tanpa larangan)", get_scenario_e(False), False, False),
        ("Scenario E2 (Op1-E=120%, larang Op1-E)", get_scenario_e(True), False, False),
        ("Scenario F (Data Riil 55x12, tanpa mono)", {**get_scenario_f_real_data(), "hours_worked": None}, False, False),
        ("Scenario F (Data Riil 55x12, dengan mono)", get_scenario_f_real_data(), False, False),
    ]

    summary_rows: List[Dict] = []

    # 1. Validasi langsung Figure 11 -> Figure 12 makalah
    res_h_f11 = hungarian_solve(FIGURE_11_COST_MATRIX, record_history=True)
    assign_s_f11, cost_s_f11, time_s_f11 = _solve_scipy(FIGURE_11_COST_MATRIX)
    res_m_f11 = solve_assignment_milp(FIGURE_11_COST_MATRIX)
    fig12_reported_cost = sum(
        FIGURE_11_COST_MATRIX[FIGURE_10_OPERATORS.index(op), FIGURE_10_PRODUCTS.index(pr)]
        for op, pr in FIGURE_12_REPORTED_ASSIGNMENT.items()
    )

    fig12_match_label = (
        "cocok eksak"
        if np.isclose(res_h_f11.total_cost, fig12_reported_cost, atol=1e-6)
        else f"selisih {abs(res_h_f11.total_cost - fig12_reported_cost):.6f}"
    )

    summary_rows.append(
        {
            "scenario": "Paper Figure 11 -> Figure 12",
            "shape_real": "10x10",
            "shape_square": "10x10",
            "hungarian_cost": round(res_h_f11.total_cost, 6),
            "real_assigned_cost": round(res_h_f11.total_cost, 6),
            "scipy_cost": round(cost_s_f11, 6),
            "milp_cost": round(res_m_f11.total_cost, 6),
            "max_abs_diff": round(
                max(
                    abs(res_h_f11.total_cost - cost_s_f11),
                    abs(res_h_f11.total_cost - res_m_f11.total_cost),
                ),
                9,
            ),
            "exact_match_all_3": bool(
                np.isclose(res_h_f11.total_cost, cost_s_f11, atol=1e-6)
                and np.isclose(res_h_f11.total_cost, res_m_f11.total_cost, atol=1e-6)
            ),
            "hungarian_iters": res_h_f11.iterations,
            "hungarian_ms": round(res_h_f11.solve_time_sec * 1000, 3),
            "scipy_ms": round(time_s_f11 * 1000, 3),
            "milp_ms": round(res_m_f11.solve_time_sec * 1000, 3),
            "real_assigned_eff_mean": np.nan,
            "forbidden_assigned": 0,
            "notes": f"Biaya Figure 12 makalah = {fig12_reported_cost:.4f} ({fig12_match_label})",
        }
    )

    # Simpan rincian penugasan Figure 11 vs Figure 12
    df_f11 = pd.DataFrame(
        [
            {
                "operator": FIGURE_10_OPERATORS[r],
                "hungarian_product": FIGURE_10_PRODUCTS[c],
                "reported_fig12_product": FIGURE_12_REPORTED_ASSIGNMENT[FIGURE_10_OPERATORS[r]],
                "cost_cij": FIGURE_11_COST_MATRIX[r, c],
                "matches_fig12": FIGURE_10_PRODUCTS[c]
                == FIGURE_12_REPORTED_ASSIGNMENT[FIGURE_10_OPERATORS[r]],
            }
            for r, c in res_h_f11.assignments
        ]
    )
    df_f11.to_csv(TABLES_DIR / "exp1_figure11_vs_figure12.csv", index=False)

    scenario_f_assignments_df = None

    # 2. Jalankan Skenario A–F
    for label, sc, use_grp, use_pert in scenarios:
        prep = build_cost_matrix(
            efficiency=sc["efficiency"],
            constraint=sc["constraint"],
            hours_worked=sc["hours_worked"],
            row_labels=sc["row_labels"],
            col_labels=sc["col_labels"],
            use_grouping=use_grp,
            use_perturbation=use_pert,
            seed=GLOBAL_SEED,
        )

        res_h = hungarian_solve(prep.cost_matrix)
        _, cost_s, time_s = _solve_scipy(prep.cost_matrix)
        res_m = solve_assignment_milp(prep.cost_matrix)

        # Evaluasi hanya pasangan nyata (bukan dummy)
        real_pairs = prep.real_assignments(res_h.assignments)
        real_effs = [prep.efficiency_after_rules[r, c] for r, c in real_pairs]
        real_cost = float(sum(prep.cost_matrix[r, c] for r, c in real_pairs))
        forbidden_count = sum(1 for r, c in real_pairs if prep.constraint_square[r, c] == 0)

        note = ""
        if "Scenario B" in label:
            unassigned_ops = [
                prep.row_labels[r]
                for r, c in res_h.assignments
                if not prep.is_dummy_row[r] and prep.is_dummy_col[c]
            ]
            note = f"Operator tanpa tugas (dummy col): {', '.join(unassigned_ops)}"
        elif "Scenario C" in label:
            queued_prods = [
                prep.col_labels[c]
                for r, c in res_h.assignments
                if prep.is_dummy_row[r] and not prep.is_dummy_col[c]
            ]
            note = f"Produk antre (dummy row): {', '.join(queued_prods)}"
        elif "Scenario D" in label:
            op1_prod = prep.col_labels[dict(res_h.assignments)[0]]
            note = f"Op 1 (A=16j -> 82%) dialihkan ke Produk {op1_prod}"
        elif "Scenario E1" in label:
            op1_prod = prep.col_labels[dict(res_h.assignments)[0]]
            note = f"Op 1 (E=120%) ditugaskan ke Produk {op1_prod}"
        elif "Scenario E2" in label:
            op1_prod = prep.col_labels[dict(res_h.assignments)[0]]
            note = f"Setelah E dilarang, Op 1 dialihkan ke Produk {op1_prod}"
        elif "Scenario F (Data Riil 55x12, tanpa mono)" in label:
            note = f"{len(real_pairs)} produk dialokasikan tanpa pelanggaran kompetensi"
            scenario_f_assignments_df = pd.DataFrame(
                [
                    {
                        "operator_id": prep.row_labels[r],
                        "product": prep.col_labels[c],
                        "efficiency_pct": round(float(sc["efficiency"][r, c]), 2),
                        "cost_cij": round(float(prep.cost_matrix[r, c]), 4),
                        "qualified": int(sc["constraint"][r, c]),
                    }
                    for r, c in sorted(real_pairs, key=lambda x: prep.col_labels[x[1]])
                ]
            )
            scenario_f_assignments_df.to_csv(
                TABLES_DIR / "exp1_scenario_f_assignments.csv", index=False
            )

        summary_rows.append(
            {
                "scenario": label,
                "shape_real": f"{prep.n_real_rows}x{prep.n_real_cols}",
                "shape_square": f"{prep.cost_matrix.shape[0]}x{prep.cost_matrix.shape[1]}",
                "hungarian_cost": round(res_h.total_cost, 6),
                "real_assigned_cost": round(real_cost, 6),
                "scipy_cost": round(cost_s, 6),
                "milp_cost": round(res_m.total_cost, 6),
                "max_abs_diff": round(
                    max(abs(res_h.total_cost - cost_s), abs(res_h.total_cost - res_m.total_cost)),
                    9,
                ),
                "exact_match_all_3": bool(
                    np.isclose(res_h.total_cost, cost_s, atol=1e-6)
                    and np.isclose(res_h.total_cost, res_m.total_cost, atol=1e-6)
                ),
                "hungarian_iters": res_h.iterations,
                "hungarian_ms": round(res_h.solve_time_sec * 1000, 3),
                "scipy_ms": round(time_s * 1000, 3),
                "milp_ms": round(res_m.solve_time_sec * 1000, 3),
                "real_assigned_eff_mean": round(float(np.mean(real_effs)), 2) if real_effs else np.nan,
                "forbidden_assigned": int(forbidden_count),
                "notes": note,
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(TABLES_DIR / "exp1_validation_scenarios.csv", index=False)

    print("=== EKSPERIMEN 1: VALIDASI & REPLIKASI SKENARIO A–F ===")
    print(
        df_summary[
            [
                "scenario",
                "hungarian_cost",
                "scipy_cost",
                "milp_cost",
                "exact_match_all_3",
                "real_assigned_eff_mean",
                "forbidden_assigned",
            ]
        ].to_string(index=False)
    )
    return {"summary": df_summary, "fig11_check": df_f11}


if __name__ == "__main__":
    run_exp1_validation()
