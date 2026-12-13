"""Eksperimen 3: Penyetelan Hiperparameter GA & Pencatatan Konvergensi (Tugas Anggota 3).

Menguji kombinasi parameter GA secara sistematis pada Skenario A (10x10) dan
Skenario F (55x12 data industri riil):
- Ukuran populasi: [50, 100, 150]
- Laju mutasi: [0.05, 0.15, 0.30]
- Operator crossover: ['ox', 'pmx']
- Generasi: 250 generasi untuk 10x10 dan 200 generasi untuk 55x12 (mencatat seluruh lintasan konvergensi).
- Perbandingan efek repair_forbidden (True vs False) pada data riil sparse 55x12.
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.genetic_algorithm import genetic_algorithm_solve
from src.hungarian_scratch import hungarian_solve
from src.scenarios import FIGURE_11_COST_MATRIX, get_scenario_f_real_data


def run_exp3_ga_tuning() -> Dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tuning_seeds = [42, 43, 44, 45, 46]

    # 1. Grid search pada matriks 10x10 (Figure 11)
    opt_10 = hungarian_solve(FIGURE_11_COST_MATRIX).total_cost
    pop_sizes = [50, 100, 150]
    mut_rates = [0.05, 0.15, 0.30]
    crossovers = ["ox", "pmx"]
    n_gens = 250

    grid_rows: List[Dict] = []
    best_curves: Dict[str, List[float]] = {}

    for cx in crossovers:
        for pop in pop_sizes:
            for mut in mut_rates:
                gaps = []
                times_ms = []
                best_gens = []
                histories = []
                for sd in tuning_seeds:
                    res = genetic_algorithm_solve(
                        FIGURE_11_COST_MATRIX,
                        pop_size=pop,
                        generations=n_gens,
                        crossover_rate=0.85,
                        mutation_rate=mut,
                        crossover_type=cx,
                        tournament_size=3,
                        elitism_count=2,
                        repair_forbidden=False,
                        seed=sd,
                    )
                    gap = (res.best_cost - opt_10) / opt_10 * 100.0
                    gaps.append(gap)
                    times_ms.append(res.solve_time_sec * 1000.0)
                    best_gens.append(res.best_generation)
                    histories.append(res.best_cost_history)

                key = f"{cx.upper()}_pop{pop}_mut{mut}"
                best_curves[key] = np.mean(histories, axis=0).tolist()
                grid_rows.append(
                    {
                        "config": key,
                        "crossover": cx.upper(),
                        "pop_size": pop,
                        "mutation_rate": mut,
                        "generations": n_gens,
                        "opt_cost": round(opt_10, 4),
                        "ga_mean_cost": round(
                            opt_10 * (1.0 + float(np.mean(gaps)) / 100.0), 4
                        ),
                        "gap_mean_pct": round(float(np.mean(gaps)), 4),
                        "gap_std_pct": round(float(np.std(gaps)), 4),
                        "gap_min_pct": round(float(np.min(gaps)), 4),
                        "gap_max_pct": round(float(np.max(gaps)), 4),
                        "mean_best_gen": round(float(np.mean(best_gens)), 1),
                        "mean_time_ms": round(float(np.mean(times_ms)), 2),
                    }
                )

    df_grid = pd.DataFrame(grid_rows).sort_values(
        by=["gap_mean_pct", "mean_time_ms"], ascending=[True, True]
    )
    df_grid.to_csv(TABLES_DIR / "exp3_ga_tuning_grid.csv", index=False)

    # Simpan kurva konvergensi rata-rata untuk konfigurasi kunci (termasuk pemenang grid)
    best_key = str(df_grid.iloc[0]["config"])
    selected_keys = [
        "OX_pop50_mut0.15",
        "OX_pop100_mut0.15",
        "OX_pop150_mut0.15",
        "OX_pop150_mut0.05",
        "OX_pop150_mut0.3",
        "PMX_pop150_mut0.15",
    ]
    if best_key not in selected_keys:
        selected_keys.insert(0, best_key)
    df_conv = pd.DataFrame({"generation": list(range(n_gens + 1))})
    for k in selected_keys:
        if k in best_curves:
            df_conv[k] = best_curves[k]
    df_conv["hungarian_optimal"] = opt_10
    df_conv.to_csv(TABLES_DIR / "exp3_ga_convergence_curves.csv", index=False)

    # 2. Uji efek repair_forbidden pada Data Industri Riil 55x12 (Skenario F)
    sc_f = get_scenario_f_real_data()
    prep_f = build_cost_matrix(sc_f["efficiency"], sc_f["constraint"])
    res_f_opt = hungarian_solve(prep_f.cost_matrix)
    real_opt_pairs = prep_f.real_assignments(res_f_opt.assignments)
    c_f_real = prep_f.cost_matrix[: prep_f.n_real_rows, : prep_f.n_real_cols]
    opt_f_real_cost = float(sum(c_f_real[r, c] for r, c in real_opt_pairs))

    repair_variants = [
        ("GA-OX Penalti Murni (tanpa repair)", "ox", False, False),
        ("GA-PMX Penalti Murni (tanpa repair)", "pmx", False, False),
        ("GA-PMX + Feasibility Repair", "pmx", True, False),
        ("GA-PMX + Cost-Guided Swap Repair (Memetic)", "pmx", True, True),
    ]

    repair_rows = []
    repair_curves = {"generation": list(range(201))}
    for label, cx_type, use_repair, cost_guided in repair_variants:
        costs, viols, times_ms, hists = [], [], [], []
        for sd in tuning_seeds:
            res_f = genetic_algorithm_solve(
                c_f_real,
                constraint_matrix=sc_f["constraint"],
                pop_size=120,
                generations=200,
                crossover_rate=0.85,
                mutation_rate=0.20,
                crossover_type=cx_type,
                elitism_count=4,
                repair_forbidden=use_repair,
                repair_cost_guided=cost_guided,
                seed=sd,
            )
            costs.append(res_f.best_cost)
            viols.append(res_f.forbidden_violations)
            times_ms.append(res_f.solve_time_sec * 1000.0)
            hists.append(res_f.best_cost_history)

        repair_curves[label] = np.mean(hists, axis=0).tolist()
        repair_rows.append(
            {
                "variant": label,
                "crossover": cx_type.upper(),
                "repair_forbidden": use_repair,
                "repair_cost_guided": cost_guided,
                "optimal_real_cost": round(opt_f_real_cost, 4),
                "ga_mean_cost": round(float(np.mean(costs)), 4),
                "mean_gap_pct": round(
                    (float(np.mean(costs)) - opt_f_real_cost) / opt_f_real_cost * 100.0, 2
                ),
                "mean_forbidden_violations": round(float(np.mean(viols)), 2),
                "zero_violation_runs": f"{sum(v == 0 for v in viols)}/{len(viols)}",
                "mean_time_ms": round(float(np.mean(times_ms)), 2),
            }
        )

    df_repair = pd.DataFrame(repair_rows)
    df_repair.to_csv(TABLES_DIR / "exp3_ga_repair_ablation_real55x12.csv", index=False)
    pd.DataFrame(repair_curves).to_csv(
        TABLES_DIR / "exp3_ga_convergence_real55x12.csv", index=False
    )

    best_cfg = df_grid.iloc[0].to_dict()
    with open(TABLES_DIR / "exp3_best_ga_config.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2)

    print("=== EKSPERIMEN 3A: TOP 6 KONFIGURASI PENYETELAN GA (10x10) ===")
    print(df_grid.head(6).to_string(index=False))
    print("\n=== EKSPERIMEN 3B: ABLASI REPAIR KENDALA PADA DATA RIIL 55x12 ===")
    print(df_repair.to_string(index=False))
    return {"grid": df_grid, "repair": df_repair, "best_config": best_cfg}


if __name__ == "__main__":
    run_exp3_ga_tuning()
