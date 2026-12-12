"""Eksperimen 5: Analisis Dualitas & Sensitivitas (Tugas Anggota 3).

Menghasilkan bukti komputasional lengkap untuk kriteria Dualitas & Sensitivitas:
1. Verifikasi potensial dual (u_i, v_j) Hungarian from scratch vs Relaksasi LP PuLP
   pada Skenario A (Figure 11, 10x10) dan Skenario F (data industri riil 55x12).
2. Tabel rentang sensitivitas (allowable_cost_increase / batas penurunan efisiensi
   sebelum penugasan optimal berubah) & matriks reduced cost.
3. Kurva sensitivitas monotonisitas (0..20 jam) pada Operator 1 – Produk A (Skenario D)
   untuk menentukan titik ambang pergeseran (switching threshold).
"""

from __future__ import annotations

import json
from typing import Dict

import pandas as pd

from src.config import TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.milp_model import solve_assignment_lp_duals
from src.scenarios import (
    FIGURE_10_EFFICIENCY,
    FIGURE_10_OPERATORS,
    FIGURE_10_PRODUCTS,
    FIGURE_11_COST_MATRIX,
    get_scenario_f_real_data,
)
from src.sensitivity_duality import (
    compute_assignment_sensitivity,
    monotonicity_threshold_sweep,
    verify_duality_conditions,
)


def run_exp5_sensitivity_duality() -> Dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dualitas & Sensitivitas pada Skenario A (Figure 11, 10x10)
    df_sens_a, df_rc_a, dual_h_a = compute_assignment_sensitivity(
        FIGURE_11_COST_MATRIX,
        row_labels=FIGURE_10_OPERATORS,
        col_labels=FIGURE_10_PRODUCTS,
    )
    lp_a = solve_assignment_lp_duals(FIGURE_11_COST_MATRIX)
    dual_lp_a = verify_duality_conditions(
        FIGURE_11_COST_MATRIX, lp_a.assignments, lp_a.dual_u, lp_a.dual_v
    )

    df_sens_a.to_csv(TABLES_DIR / "exp5_sensitivity_scenario_a.csv", index=False)
    df_rc_a.to_csv(TABLES_DIR / "exp5_reduced_costs_scenario_a.csv")

    # 2. Dualitas & Sensitivitas pada Skenario F (Data Industri Riil 55x12 -> persegi 55x55)
    sc_f = get_scenario_f_real_data()
    prep_f = build_cost_matrix(
        sc_f["efficiency"],
        sc_f["constraint"],
        row_labels=sc_f["row_labels"],
        col_labels=sc_f["col_labels"],
    )
    df_sens_f_all, _, dual_h_f = compute_assignment_sensitivity(
        prep_f.cost_matrix,
        row_labels=prep_f.row_labels,
        col_labels=prep_f.col_labels,
        is_dummy_col=prep_f.is_dummy_col,
    )
    lp_f = solve_assignment_lp_duals(prep_f.cost_matrix)
    dual_lp_f = verify_duality_conditions(
        prep_f.cost_matrix, lp_f.assignments, lp_f.dual_u, lp_f.dual_v
    )
    # Filter hanya 12 produk nyata (non-dummy)
    df_sens_f_real = df_sens_f_all[
        ~df_sens_f_all["assigned_task"].str.startswith("DUMMY_")
    ].sort_values("assigned_task")
    df_sens_f_real.to_csv(TABLES_DIR / "exp5_sensitivity_scenario_f_real.csv", index=False)

    # 3. Sapuan sensitivitas monotonisitas (0..20 jam) pada Operator 1 - Produk A (Skenario D: base_hours=1.0)
    df_mono_sweep = monotonicity_threshold_sweep(
        FIGURE_10_EFFICIENCY,
        target_op_idx=0,
        target_prod_idx=0,
        hours_grid=list(range(0, 21)),
        row_labels=FIGURE_10_OPERATORS,
        col_labels=FIGURE_10_PRODUCTS,
        base_hours=1.0,
    )
    df_mono_sweep.to_csv(TABLES_DIR / "exp5_monotonicity_sweep.csv", index=False)

    # Temukan titik ambang perpindahan
    switched = df_mono_sweep[~df_mono_sweep["still_on_target"]]
    switch_hour = float(switched.iloc[0]["hours_on_target_product"]) if len(switched) else None

    summary = {
        "scenario_a_hungarian_duality": dual_h_a,
        "scenario_a_lp_relaxation_duality": dual_lp_a,
        "scenario_f_real55x12_duality": dual_h_f,
        "scenario_f_lp_relaxation_duality": dual_lp_f,
        "monotonicity_switch_hour_op1_prodA": switch_hour,
        "most_sensitive_pair_scenario_a": df_sens_a.sort_values("allowable_cost_increase")
        .iloc[0]
        .to_dict(),
        "most_robust_pair_scenario_a": df_sens_a.sort_values(
            "allowable_cost_increase", ascending=False
        )
        .iloc[0]
        .to_dict(),
    }
    with open(TABLES_DIR / "exp5_duality_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("=== EKSPERIMEN 5A: SENSITIVITAS SKENARIO A (FIGURE 11) ===")
    print(df_sens_a.to_string(index=False))
    print("\n=== EKSPERIMEN 5B: SENSITIVITAS DATA RIIL 55x12 (12 PRODUK NYATA) ===")
    print(df_sens_f_real.to_string(index=False))
    print(f"\nTitik ambang pergeseran monotonisitas Op 1 - Produk A: {switch_hour} jam")
    print("Strong duality gap Scenario A (Hungarian):", dual_h_a["duality_gap"])
    print("Strong duality gap Scenario A (LP Relax): ", dual_lp_a["duality_gap"])
    print("Strong duality gap Scenario F (Hungarian):", dual_h_f["duality_gap"])
    print("Strong duality gap Scenario F (LP Relax): ", dual_lp_f["duality_gap"])
    return {
        "sens_a": df_sens_a,
        "sens_f": df_sens_f_real,
        "mono_sweep": df_mono_sweep,
        "summary": summary,
    }


if __name__ == "__main__":
    run_exp5_sensitivity_duality()
