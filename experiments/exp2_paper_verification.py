"""Eksperimen 2: Verifikasi Kritis Klaim & Aturan Makalah (Tugas Anggota 2).

Menguji secara kuantitatif dan kritis empat mekanisme utama makalah Lakatos et al. (2025):
1. Penalti 10.000 vs Kendala Keras (Hard Constraints) pada MILP:
   - Menguji kasus layak (Skenario E, F) dan dua kasus tak layak (Infeasible):
     (i) satu produk tanpa operator terlatih,
     (ii) dua produk hanya dikuasai 1 operator yang sama (bottleneck kompetensi).
   - Membuktikan bahwa penalti 10.000 tidak menjamin kepatuhan regulasi pada kasus tak layak
     karena Hungarian tetap mengembalikan penugasan terlarang, sedangkan MILP kendala keras
     secara eksplisit melaporkan status 'Infeasible'.
2. Dampak Pengelompokan Efisiensi ±1% (floor(H/3)*3) dan Perturbasi Acak U(-0.5, 0.5):
   - Mengukur trade-off antara keragaman alokasi (jumlah penugasan unik & rata-rata rotasi
     operator lintas 30 seed) dengan penurunan efisiensi produksi nyata (suboptimality cost).
3. Dampak Fungsi Monotonisitas (0..16 jam) pada Skenario D dan Skenario F (data industri riil).
4. Audit temuan minor makalah (typo nilai 11.1 pada Figure 14 sel OPERATOR 10'-A &
   klarifikasi kendala Persamaan 2 untuk matriks persegi panjang).
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import BENCHMARK_SEEDS, FORBIDDEN_PENALTY_COST, TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.hungarian_scratch import hungarian_solve
from src.milp_model import solve_assignment_milp
from src.scenarios import (
    FIGURE_10_EFFICIENCY,
    FIGURE_10_OPERATORS,
    FIGURE_10_PRODUCTS,
    get_scenario_d,
    get_scenario_e,
    get_scenario_f_real_data,
)


def _verify_penalty_vs_hard_constraints() -> pd.DataFrame:
    rows: List[Dict] = []

    # Kasus 1: Scenario E (Layak — larang Op 1 pada Produk E)
    sc_e = get_scenario_e(exclude_op1_prod_e=True)
    prep_e = build_cost_matrix(
        sc_e["efficiency"], sc_e["constraint"], sc_e["hours_worked"]
    )
    res_h_e = hungarian_solve(prep_e.cost_matrix)
    res_m_hard_e = solve_assignment_milp(
        prep_e.cost_matrix, prep_e.constraint_square, hard_constraints=True
    )
    rows.append(
        {
            "test_case": "Scenario E (Layak: Op1 dilarang di Prod E)",
            "truly_feasible": True,
            "hungarian_penalty_status": "Optimal",
            "hungarian_penalty_cost": round(res_h_e.total_cost, 2),
            "hungarian_forbidden_violations": sum(
                1 for r, c in res_h_e.assignments if prep_e.constraint_square[r, c] == 0
            ),
            "milp_hard_status": res_m_hard_e.status,
            "milp_hard_cost": round(res_m_hard_e.total_cost, 2) if res_m_hard_e.feasible else np.nan,
            "milp_hard_violations": 0 if res_m_hard_e.feasible else np.nan,
        }
    )

    # Kasus 2: Scenario F Data Industri Riil 55x12 (Layak)
    sc_f = get_scenario_f_real_data()
    prep_f = build_cost_matrix(sc_f["efficiency"], sc_f["constraint"])
    res_h_f = hungarian_solve(prep_f.cost_matrix)
    # Untuk MILP hard constraint pada matriks persegi panjang 55x12 asli (tanpa dummy):
    c_f_rect = np.max(sc_f["efficiency"]) - sc_f["efficiency"]
    res_m_hard_f = solve_assignment_milp(c_f_rect, sc_f["constraint"], hard_constraints=True)
    real_pairs_f = [
        (r, c)
        for r, c in res_h_f.assignments
        if not prep_f.is_dummy_row[r] and not prep_f.is_dummy_col[c]
    ]
    rows.append(
        {
            "test_case": "Scenario F (Data Riil 55x12, kompetensi empiris)",
            "truly_feasible": True,
            "hungarian_penalty_status": "Optimal",
            "hungarian_penalty_cost": round(
                sum(c_f_rect[r, c] for r, c in real_pairs_f), 2
            ),
            "hungarian_forbidden_violations": sum(
                1 for r, c in real_pairs_f if sc_f["constraint"][r, c] == 0
            ),
            "milp_hard_status": res_m_hard_f.status,
            "milp_hard_cost": round(res_m_hard_f.total_cost, 2) if res_m_hard_f.feasible else np.nan,
            "milp_hard_violations": 0 if res_m_hard_f.feasible else np.nan,
        }
    )

    # Kasus 3: Tak Layak — Produk J tidak punya operator terlatih (seluruh kolom J = 0)
    cons_no_op = np.ones((10, 10), dtype=int)
    cons_no_op[:, 9] = 0
    prep_infeas1 = build_cost_matrix(FIGURE_10_EFFICIENCY, cons_no_op)
    res_h_inf1 = hungarian_solve(prep_infeas1.cost_matrix)
    res_m_inf1 = solve_assignment_milp(
        prep_infeas1.cost_matrix, cons_no_op, hard_constraints=True
    )
    rows.append(
        {
            "test_case": "Infeasible 1 (Produk J tanpa operator terlatih)",
            "truly_feasible": False,
            "hungarian_penalty_status": "Optimal (SILENT VIOLATION!)",
            "hungarian_penalty_cost": round(res_h_inf1.total_cost, 2),
            "hungarian_forbidden_violations": sum(
                1 for r, c in res_h_inf1.assignments if cons_no_op[r, c] == 0
            ),
            "milp_hard_status": res_m_inf1.status,
            "milp_hard_cost": np.nan,
            "milp_hard_violations": np.nan,
        }
    )

    # Kasus 4: Tak Layak — Bottleneck (Produk I dan J keduanya hanya boleh dikerjakan Operator 1)
    cons_bottle = np.ones((10, 10), dtype=int)
    cons_bottle[1:, 8] = 0
    cons_bottle[1:, 9] = 0
    prep_infeas2 = build_cost_matrix(FIGURE_10_EFFICIENCY, cons_bottle)
    res_h_inf2 = hungarian_solve(prep_infeas2.cost_matrix)
    res_m_inf2 = solve_assignment_milp(
        prep_infeas2.cost_matrix, cons_bottle, hard_constraints=True
    )
    rows.append(
        {
            "test_case": "Infeasible 2 (Hall violation: Prod I & J hanya Op 1)",
            "truly_feasible": False,
            "hungarian_penalty_status": "Optimal (SILENT VIOLATION!)",
            "hungarian_penalty_cost": round(res_h_inf2.total_cost, 2),
            "hungarian_forbidden_violations": sum(
                1 for r, c in res_h_inf2.assignments if cons_bottle[r, c] == 0
            ),
            "milp_hard_status": res_m_inf2.status,
            "milp_hard_cost": np.nan,
            "milp_hard_violations": np.nan,
        }
    )

    # Kasus 5: Data Riil 55x12 jika operator tunggal ATY0048 tidak hadir (absen shift)
    sc_f2 = get_scenario_f_real_data()
    cons_f_absent = sc_f2["constraint"].copy()
    aty48_idx = sc_f2["col_labels"].index("ATY0048")
    cons_f_absent[:, aty48_idx] = 0  # Operator tunggal ATY0048 absen
    c_f2_rect = np.max(sc_f2["efficiency"]) - sc_f2["efficiency"]
    prep_f2 = build_cost_matrix(sc_f2["efficiency"], cons_f_absent)
    res_h_f2 = hungarian_solve(prep_f2.cost_matrix)
    res_m_f2 = solve_assignment_milp(c_f2_rect, cons_f_absent, hard_constraints=True)
    real_pairs_f2 = [
        (r, c)
        for r, c in res_h_f2.assignments
        if not prep_f2.is_dummy_row[r] and not prep_f2.is_dummy_col[c]
    ]
    rows.append(
        {
            "test_case": "Infeasible 3 (Data Riil 55x12: Op tunggal ATY0048 absen)",
            "truly_feasible": False,
            "hungarian_penalty_status": "Optimal (SILENT VIOLATION!)",
            "hungarian_penalty_cost": round(
                sum(prep_f2.cost_matrix[r, c] for r, c in real_pairs_f2), 2
            ),
            "hungarian_forbidden_violations": sum(
                1 for r, c in real_pairs_f2 if cons_f_absent[r, c] == 0
            ),
            "milp_hard_status": res_m_f2.status,
            "milp_hard_cost": np.nan,
            "milp_hard_violations": np.nan,
        }
    )

    return pd.DataFrame(rows)


def _verify_grouping_and_perturbation() -> pd.DataFrame:
    """Mengukur efek pengelompokan ±1% & perturbasi acak U(-0.5, 0.5) pada 30 seed.

    Membandingkan Skenario A (10x10 sintetis, banyak ikatan/degenerasi) dengan
    Skenario F (55x12 data industri riil, efisiensi kontinu).
    """
    sc_f = get_scenario_f_real_data()
    datasets = [
        {
            "dataset": "Scenario A (10x10)",
            "efficiency": FIGURE_10_EFFICIENCY.copy(),
            "constraint": None,
            "n_real_rows": 10,
            "n_real_cols": 10,
        },
        {
            "dataset": "Scenario F (55x12 Riil)",
            "efficiency": sc_f["efficiency"].copy(),
            "constraint": sc_f["constraint"].copy(),
            "n_real_rows": 55,
            "n_real_cols": 12,
        },
    ]

    configs = [
        ("Baseline (Eksak, tanpa grouping/perturbasi)", False, False),
        ("Grouping ±1% saja (floor(H/3)*3)", True, False),
        ("Perturbasi U(-0.5, 0.5) saja", False, True),
        ("Grouping ±1% + Perturbasi U(-0.5, 0.5) [Makalah]", True, True),
    ]

    rows: List[Dict] = []
    for ds in datasets:
        eff_base = ds["efficiency"]
        cons_base = ds["constraint"]
        n_r, n_c = ds["n_real_rows"], ds["n_real_cols"]

        prep_exact = build_cost_matrix(
            eff_base, constraint=cons_base, use_grouping=False, use_perturbation=False
        )
        res_exact = hungarian_solve(prep_exact.cost_matrix)
        exact_real_pairs = sorted(
            [(r, c) for r, c in res_exact.assignments if r < n_r and c < n_c],
            key=lambda x: x[1],
        )
        exact_total_eff = float(sum(eff_base[r, c] for r, c in exact_real_pairs))
        exact_map = {c: r for r, c in exact_real_pairs}

        for name, use_grp, use_pert in configs:
            effs = []
            solutions = []
            changed_ops_counts = []
            for seed in BENCHMARK_SEEDS:
                prep = build_cost_matrix(
                    eff_base,
                    constraint=cons_base,
                    use_grouping=use_grp,
                    use_perturbation=use_pert,
                    seed=seed,
                )
                res = hungarian_solve(prep.cost_matrix)
                real_pairs = sorted(
                    [(r, c) for r, c in res.assignments if r < n_r and c < n_c],
                    key=lambda x: x[1],
                )
                true_eff = float(sum(eff_base[r, c] for r, c in real_pairs))
                effs.append(true_eff)
                sol_tuple = tuple(real_pairs)
                solutions.append(sol_tuple)
                cur_map = {c: r for r, c in real_pairs}
                changed = sum(1 for c_idx in range(n_c) if cur_map[c_idx] != exact_map[c_idx])
                changed_ops_counts.append(changed)

            unique_sols = len(set(solutions))
            mean_eff = float(np.mean(effs))
            std_eff = float(np.std(effs))
            eff_loss_abs = exact_total_eff - mean_eff
            eff_loss_pct = (eff_loss_abs / exact_total_eff) * 100.0

            # Rata-rata jumlah operator berbeda yang terpilih per produk (atau produk per operator)
            distinct_per_col = [
                len({dict((c_idx, r_idx) for r_idx, c_idx in sol)[c_idx] for sol in solutions})
                for c_idx in range(n_c)
            ]

            rows.append(
                {
                    "dataset": ds["dataset"],
                    "mode": name,
                    "n_seeds": len(BENCHMARK_SEEDS),
                    "exact_total_eff": round(exact_total_eff, 3),
                    "true_total_eff_mean": round(mean_eff, 3),
                    "true_total_eff_std": round(std_eff, 3),
                    "true_total_eff_min": round(float(np.min(effs)), 3),
                    "eff_loss_vs_exact_abs": round(eff_loss_abs, 3),
                    "eff_loss_vs_exact_pct": round(eff_loss_pct, 4),
                    "unique_schedules_out_of_30": int(unique_sols),
                    "mean_tasks_rotated_vs_exact": round(float(np.mean(changed_ops_counts)), 2),
                    "mean_distinct_assignments_per_task": round(float(np.mean(distinct_per_col)), 2),
                }
            )

    return pd.DataFrame(rows)


def _verify_monotonicity_real_and_synthetic() -> Dict:
    # Skenario D (sintetis makalah)
    sc_d = get_scenario_d()
    prep_d_no = build_cost_matrix(sc_d["efficiency"], sc_d["constraint"], hours_worked=None)
    prep_d_yes = build_cost_matrix(
        sc_d["efficiency"], sc_d["constraint"], hours_worked=sc_d["hours_worked"]
    )
    res_no = hungarian_solve(prep_d_no.cost_matrix)
    res_yes = hungarian_solve(prep_d_yes.cost_matrix)

    op1_before = FIGURE_10_PRODUCTS[dict(res_no.assignments)[0]]
    op1_after = FIGURE_10_PRODUCTS[dict(res_yes.assignments)[0]]

    # Skenario F (data industri riil 55x12)
    sc_f = get_scenario_f_real_data()
    prep_f_no = build_cost_matrix(sc_f["efficiency"], sc_f["constraint"], hours_worked=None)
    prep_f_yes = build_cost_matrix(
        sc_f["efficiency"], sc_f["constraint"], hours_worked=sc_f["hours_worked"]
    )
    res_f_no = hungarian_solve(prep_f_no.cost_matrix)
    res_f_yes = hungarian_solve(prep_f_yes.cost_matrix)

    map_f_no = {
        sc_f["col_labels"][c]: sc_f["row_labels"][r]
        for r, c in res_f_no.assignments
        if not prep_f_no.is_dummy_row[r] and not prep_f_no.is_dummy_col[c]
    }
    map_f_yes = {
        sc_f["col_labels"][c]: sc_f["row_labels"][r]
        for r, c in res_f_yes.assignments
        if not prep_f_yes.is_dummy_row[r] and not prep_f_yes.is_dummy_col[c]
    }
    changed_prods_f = [p for p in sc_f["col_labels"] if map_f_no[p] != map_f_yes[p]]

    return {
        "scenario_d": {
            "op1_eff_prod_A_before": 110.0,
            "op1_eff_prod_A_after_16h": float(prep_d_yes.efficiency_after_rules[0, 0]),
            "op1_assigned_before": op1_before,
            "op1_assigned_after": op1_after,
            "n_operators_changed": sum(
                1 for a, b in zip(res_no.assignments, res_yes.assignments) if a != b
            ),
        },
        "scenario_f_real_data": {
            "n_products_reassigned_due_to_monotony": len(changed_prods_f),
            "reassigned_products": changed_prods_f,
            "assignment_without_monotony": map_f_no,
            "assignment_with_monotony": map_f_yes,
        },
        "paper_audit_notes": [
            "Figure 14 (hal. 13): sel (OPERATOR 10', A) tercetak 11.1, padahal secara matematis H_max - 0 ≈ 111.1 (typo desimal/digit pada makalah).",
            "Persamaan (2) (hal. 10): untuk matriks persegi n x n, kendala sum_j x_ij <= 1 seharusnya ketat menjadi == 1; tanda <= 1 hanya berlaku pada matriks persegi panjang m > k sebelum padding.",
            f"Penalti tetap {FORBIDDEN_PENALTY_COST:.0f} tidak mendeteksi ketaklayakan (infeasibility) bila kondisi Hall dilanggar atau operator tunggal absen (mis. produk ATY0048 pada data industri riil).",
        ],
    }


def run_exp2_verification() -> Dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df_pen = _verify_penalty_vs_hard_constraints()
    df_grp = _verify_grouping_and_perturbation()
    mono_audit = _verify_monotonicity_real_and_synthetic()

    df_pen.to_csv(TABLES_DIR / "exp2_penalty_vs_hard.csv", index=False)
    df_grp.to_csv(TABLES_DIR / "exp2_grouping_perturbation_impact.csv", index=False)
    with open(TABLES_DIR / "exp2_verification_summary.json", "w", encoding="utf-8") as f:
        json.dump(mono_audit, f, indent=2, ensure_ascii=False)

    print("=== EKSPERIMEN 2A: PENALTI 10.000 vs KENDALA KERAS MILP ===")
    print(df_pen.to_string(index=False))
    print("\n=== EKSPERIMEN 2B: PENGELOMPOKAN ±1% & PERTURBASI ACAK (30 SEED) ===")
    print(df_grp.to_string(index=False))
    print("\n=== EKSPERIMEN 2C: MONOTONISITAS & AUDIT MAKALAH ===")
    print(json.dumps(mono_audit, indent=2, ensure_ascii=False))
    return {"penalty_vs_hard": df_pen, "grouping_perturbation": df_grp, "mono_audit": mono_audit}


if __name__ == "__main__":
    run_exp2_verification()
