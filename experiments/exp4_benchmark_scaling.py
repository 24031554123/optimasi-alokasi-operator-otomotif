"""Eksperimen 4: Benchmark Hungarian vs GA vs MILP Skala n = 10–80 (Tugas Anggota 1).

Membandingkan performa metode eksak (Hungarian from scratch, SciPy linear_sum_assignment,
MILP PuLP) melawan metaheuristik (Algoritma Genetika OX & PMX) pada:
- Skala ukuran masalah: n in [10, 20, 30, 40, 50, 60, 70, 80] (rentang tenaga kerja
  pabrik otomotif 50–80 operator sesuai Bagian 3 makalah, hal. 3).
- Jumlah replikasi: 30 seed independen (BENCHMARK_SEEDS) untuk setiap ukuran n.
- Metrik evaluasi:
  1. Gap optimalitas relatif (%) terhadap solusi eksak Hungarian/SciPy.
  2. Waktu komputasi (ms).
  3. Tingkat penemuan solusi eksak (% runs dengan gap < 0.01%).
  4. Uji statistik non-parametrik (Wilcoxon signed-rank test: GA vs Hungarian,
     dan GA-OX vs GA-PMX).
"""

from __future__ import annotations

import json
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

from src.config import BENCHMARK_SEEDS, TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.genetic_algorithm import genetic_algorithm_solve
from src.hungarian_scratch import hungarian_solve
from src.milp_model import solve_assignment_milp


def _relative_gap_pct(cost: float, opt: float) -> float:
    if abs(opt) <= 1e-12:
        return 0.0 if abs(cost) <= 1e-12 else float("inf")
    return (cost - opt) / opt * 100.0


def _generate_industrial_like_matrix(n: int, seed: int) -> np.ndarray:
    """Membangkitkan matriks efisiensi realistis n x n berbasis distribusi data pabrik.

    Mean ~94%, std ~16%, dipotong pada [60%, 125%], lalu dikonversi ke matriks biaya.
    """
    rng = np.random.default_rng(seed)
    eff = np.clip(rng.normal(loc=94.0, scale=16.0, size=(n, n)), 60.0, 125.0)
    prep = build_cost_matrix(eff, use_grouping=False, use_perturbation=False)
    return prep.cost_matrix


def run_exp4_benchmark(
    scales: List[int] | None = None,
    seeds: List[int] | None = None,
) -> Dict:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if scales is None:
        scales = [10, 20, 30, 40, 50, 60, 70, 80]
    if seeds is None:
        seeds = BENCHMARK_SEEDS  # 30 seed

    raw_records: List[Dict] = []
    summary_records: List[Dict] = []

    best_cfg_path = TABLES_DIR / "exp3_best_ga_config.json"
    ga_mut_rate = 0.15
    if best_cfg_path.exists():
        with open(best_cfg_path, encoding="utf-8") as f:
            ga_mut_rate = float(json.load(f).get("mutation_rate", 0.15))

    for n in scales:
        # Anggaran evaluasi GA dibuat tetap (pop=100, gen=200) untuk perbandingan runtime praktis (< 1 detik/run)
        ga_pop = 100
        ga_gens = 200

        h_times, s_times, m_times = [], [], []
        ga_ox_gaps, ga_ox_times = [], []
        ga_pmx_gaps, ga_pmx_times = [], []
        max_exact_diff = 0.0

        for idx, sd in enumerate(seeds):
            cost = _generate_industrial_like_matrix(n, seed=10_000 * n + sd)

            # 1. Hungarian from scratch
            res_h = hungarian_solve(cost)
            h_times.append(res_h.solve_time_sec * 1000.0)

            # 2. SciPy linear_sum_assignment
            t0 = time.perf_counter()
            r_s, c_s = linear_sum_assignment(cost)
            s_ms = (time.perf_counter() - t0) * 1000.0
            s_cost = float(cost[r_s, c_s].sum())
            s_times.append(s_ms)
            max_exact_diff = max(max_exact_diff, abs(res_h.total_cost - s_cost))

            # 3. MILP PuLP (jalankan pada 5 seed pertama per skala untuk efisiensi waktu)
            if idx < 5:
                res_m = solve_assignment_milp(cost)
                m_times.append(res_m.solve_time_sec * 1000.0)
                max_exact_diff = max(max_exact_diff, abs(res_h.total_cost - res_m.total_cost))
            else:
                res_m = None

            # 4. GA (OX)
            res_ox = genetic_algorithm_solve(
                cost,
                pop_size=ga_pop,
                generations=ga_gens,
                crossover_rate=0.85,
                mutation_rate=ga_mut_rate,
                crossover_type="ox",
                tournament_size=3,
                elitism_count=2,
                repair_forbidden=False,
                seed=sd,
            )
            gap_ox = _relative_gap_pct(res_ox.best_cost, res_h.total_cost)
            ga_ox_gaps.append(gap_ox)
            ga_ox_times.append(res_ox.solve_time_sec * 1000.0)

            # 5. GA (PMX)
            res_pmx = genetic_algorithm_solve(
                cost,
                pop_size=ga_pop,
                generations=ga_gens,
                crossover_rate=0.85,
                mutation_rate=ga_mut_rate,
                crossover_type="pmx",
                tournament_size=3,
                elitism_count=2,
                repair_forbidden=False,
                seed=sd,
            )
            gap_pmx = _relative_gap_pct(res_pmx.best_cost, res_h.total_cost)
            ga_pmx_gaps.append(gap_pmx)
            ga_pmx_times.append(res_pmx.solve_time_sec * 1000.0)

            raw_records.append(
                {
                    "n": n,
                    "seed": sd,
                    "optimal_cost": round(res_h.total_cost, 4),
                    "hungarian_ms": round(res_h.solve_time_sec * 1000.0, 3),
                    "scipy_ms": round(s_ms, 3),
                    "milp_ms": round(res_m.solve_time_sec * 1000.0, 3) if res_m else np.nan,
                    "ga_ox_cost": round(res_ox.best_cost, 4),
                    "ga_ox_gap_pct": round(gap_ox, 4),
                    "ga_ox_ms": round(res_ox.solve_time_sec * 1000.0, 3),
                    "ga_pmx_cost": round(res_pmx.best_cost, 4),
                    "ga_pmx_gap_pct": round(gap_pmx, 4),
                    "ga_pmx_ms": round(res_pmx.solve_time_sec * 1000.0, 3),
                }
            )

        # Uji statistik Wilcoxon signed-rank:
        # (a) Apakah gap GA-OX > 0 secara signifikan terhadap Hungarian?
        ox_arr = np.array(ga_ox_gaps)
        pmx_arr = np.array(ga_pmx_gaps)
        p_ox_vs_hung = (
            float(wilcoxon(ox_arr, alternative="greater").pvalue)
            if np.any(ox_arr > 1e-9)
            else 1.0
        )
        # (b) Apakah gap GA-PMX > 0 secara signifikan terhadap Hungarian?
        p_pmx_vs_hung = (
            float(wilcoxon(pmx_arr, alternative="greater").pvalue)
            if np.any(pmx_arr > 1e-9)
            else 1.0
        )
        # (c) Perbandingan berpasangan GA-OX vs GA-PMX
        diff_ox_pmx = ox_arr - pmx_arr
        p_ox_vs_pmx = (
            float(wilcoxon(diff_ox_pmx, alternative="two-sided").pvalue)
            if np.any(np.abs(diff_ox_pmx) > 1e-9)
            else 1.0
        )

        summary_records.append(
            {
                "n": n,
                "n_seeds": len(seeds),
                "milp_n_seeds": len(m_times),
                "max_exact_diff": round(max_exact_diff, 9),
                "hungarian_ms_mean": round(float(np.mean(h_times)), 3),
                "hungarian_ms_std": round(float(np.std(h_times)), 3),
                "scipy_ms_mean": round(float(np.mean(s_times)), 3),
                "milp_ms_mean": round(float(np.mean(m_times)), 2),
                "ga_ox_gap_mean_pct": round(float(np.mean(ox_arr)), 3),
                "ga_ox_gap_std_pct": round(float(np.std(ox_arr)), 3),
                "ga_ox_gap_median_pct": round(float(np.median(ox_arr)), 3),
                "ga_ox_exact_hit_pct": round(float(np.mean(ox_arr < 0.01) * 100.0), 1),
                "ga_ox_ms_mean": round(float(np.mean(ga_ox_times)), 2),
                "ga_pmx_gap_mean_pct": round(float(np.mean(pmx_arr)), 3),
                "ga_pmx_gap_std_pct": round(float(np.std(pmx_arr)), 3),
                "ga_pmx_ms_mean": round(float(np.mean(ga_pmx_times)), 2),
                "wilcoxon_p_ox_vs_hung": float(f"{p_ox_vs_hung:.3e}"),
                "wilcoxon_p_pmx_vs_hung": float(f"{p_pmx_vs_hung:.3e}"),
                "wilcoxon_p_ox_vs_pmx": float(f"{p_ox_vs_pmx:.3e}"),
            }
        )
        print(
            f"[n={n:2d}] Hungarian={np.mean(h_times):6.2f} ms | "
            f"SciPy={np.mean(s_times):5.2f} ms | MILP={np.mean(m_times):6.1f} ms | "
            f"GA-OX gap={np.mean(ox_arr):6.2f}% ({np.mean(ga_ox_times):6.1f} ms) | "
            f"GA-PMX gap={np.mean(pmx_arr):6.2f}%"
        )

    df_raw = pd.DataFrame(raw_records)
    df_sum = pd.DataFrame(summary_records)
    df_raw.to_csv(TABLES_DIR / "exp4_benchmark_raw_30seeds.csv", index=False)
    df_sum.to_csv(TABLES_DIR / "exp4_benchmark_summary.csv", index=False)

    print("\n=== RINGKASAN EKSPERIMEN 4: BENCHMARK SKALA n = 10–80 (30 SEED) ===")
    print(
        df_sum[
            [
                "n",
                "hungarian_ms_mean",
                "scipy_ms_mean",
                "milp_ms_mean",
                "ga_ox_gap_mean_pct",
                "ga_pmx_gap_mean_pct",
                "ga_ox_ms_mean",
                "wilcoxon_p_ox_vs_hung",
            ]
        ].to_string(index=False)
    )
    return {"raw": df_raw, "summary": df_sum}


if __name__ == "__main__":
    run_exp4_benchmark()
