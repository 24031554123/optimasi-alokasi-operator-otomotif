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

import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, wilcoxon

from src.config import BENCHMARK_SEEDS, TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.genetic_algorithm import genetic_algorithm_solve
from src.hungarian_scratch import hungarian_solve, hungarian_solve_o3
from src.milp_model import solve_assignment_milp


def _relative_gap_pct(cost: float, opt: float) -> float:
    if abs(opt) <= 1e-12:
        return 0.0 if abs(cost) <= 1e-12 else float("inf")
    return (cost - opt) / opt * 100.0


def _holm_bonferroni(p_values: List[float]) -> List[float]:
    """Koreksi Holm–Bonferroni step-down untuk multiple hypothesis testing."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * float(p_values[orig_idx])
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = running_max
    return adjusted


def _wilcoxon_rank_biserial(diff: np.ndarray, tol: float = 1e-12) -> float:
    """Rank-biserial correlation r_rb = (W+ - W-) / (W+ + W-) pada selisih berpasangan."""
    nz = np.asarray(diff, dtype=float)
    nz = nz[np.abs(nz) > tol]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total_w = w_pos + w_neg
    if total_w <= 0.0:
        return 0.0
    return (w_pos - w_neg) / total_w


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

    # Pakai laju mutasi standar 0.15 dan anggaran evaluasi tetap (pop=100, gen=200)
    # pada benchmark utama; uji anggaran berskala dijalankan terpisah pada Eksperimen 4B.
    ga_mut_rate = 0.15

    for n in scales:
        ga_pop = 100
        ga_gens = 200

        h_times, h3_times, s_times, m_times = [], [], [], []
        ga_ox_gaps, ga_ox_times = [], []
        ga_pmx_gaps, ga_pmx_times = [], []
        max_exact_diff = 0.0

        for idx, sd in enumerate(seeds):
            cost = _generate_industrial_like_matrix(n, seed=10_000 * n + sd)

            # 1a. Hungarian 6-Step from scratch
            res_h = hungarian_solve(cost)
            h_times.append(res_h.solve_time_sec * 1000.0)

            # 1b. Hungarian O(n^3) from scratch
            res_h3 = hungarian_solve_o3(cost)
            h3_times.append(res_h3.solve_time_sec * 1000.0)
            max_exact_diff = max(max_exact_diff, abs(res_h.total_cost - res_h3.total_cost))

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
                    "hungarian_o3_ms": round(res_h3.solve_time_sec * 1000.0, 3),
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

        # Uji statistik Wilcoxon signed-rank + effect size rank-biserial
        ox_arr = np.array(ga_ox_gaps)
        pmx_arr = np.array(ga_pmx_gaps)
        p_ox_vs_hung = (
            float(wilcoxon(ox_arr, alternative="greater").pvalue)
            if np.any(ox_arr > 1e-9)
            else 1.0
        )
        p_pmx_vs_hung = (
            float(wilcoxon(pmx_arr, alternative="greater").pvalue)
            if np.any(pmx_arr > 1e-9)
            else 1.0
        )
        diff_ox_pmx = ox_arr - pmx_arr
        p_ox_vs_pmx = (
            float(wilcoxon(diff_ox_pmx, alternative="two-sided").pvalue)
            if np.any(np.abs(diff_ox_pmx) > 1e-9)
            else 1.0
        )
        rb_ox_vs_pmx = _wilcoxon_rank_biserial(diff_ox_pmx)

        summary_records.append(
            {
                "n": n,
                "n_seeds": len(seeds),
                "milp_n_seeds": len(m_times),
                "max_exact_diff": round(max_exact_diff, 9),
                "hungarian_ms_mean": round(float(np.mean(h_times)), 3),
                "hungarian_ms_std": round(float(np.std(h_times)), 3),
                "hungarian_o3_ms_mean": round(float(np.mean(h3_times)), 3),
                "hungarian_o3_ms_std": round(float(np.std(h3_times)), 3),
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
                "effect_size_rb_ox_vs_pmx": round(rb_ox_vs_pmx, 3),
            }
        )
        print(
            f"[n={n:2d}] Hung6={np.mean(h_times):6.2f} ms | HungO3={np.mean(h3_times):5.2f} ms | "
            f"SciPy={np.mean(s_times):5.2f} ms | MILP={np.mean(m_times):6.1f} ms | "
            f"GA-OX gap={np.mean(ox_arr):6.2f}% | GA-PMX gap={np.mean(pmx_arr):6.2f}%"
        )

    # Terapkan koreksi Holm–Bonferroni lintas skala untuk masing-masing keluarga uji
    holm_ox_hung = _holm_bonferroni([r["wilcoxon_p_ox_vs_hung"] for r in summary_records])
    holm_pmx_hung = _holm_bonferroni([r["wilcoxon_p_pmx_vs_hung"] for r in summary_records])
    holm_ox_pmx = _holm_bonferroni([r["wilcoxon_p_ox_vs_pmx"] for r in summary_records])
    for idx, rec in enumerate(summary_records):
        rec["wilcoxon_p_ox_vs_hung_holm"] = float(f"{holm_ox_hung[idx]:.3e}")
        rec["wilcoxon_p_pmx_vs_hung_holm"] = float(f"{holm_pmx_hung[idx]:.3e}")
        rec["wilcoxon_p_ox_vs_pmx_holm"] = float(f"{holm_ox_pmx[idx]:.3e}")

    df_raw = pd.DataFrame(raw_records)
    df_sum = pd.DataFrame(summary_records)
    df_raw.to_csv(TABLES_DIR / "exp4_benchmark_raw_30seeds.csv", index=False)
    df_sum.to_csv(TABLES_DIR / "exp4_benchmark_summary.csv", index=False)

    # Sub-eksperimen 4B: Uji keadilan anggaran berskala (GA-PMX pop=150, gen=10*n, 10 seed)
    fair_scales = [n for n in [20, 40, 60] if n in scales or scales is not None]
    fair_seeds = seeds[: min(10, len(seeds))]
    fair_rows: List[Dict] = []
    for n in fair_scales:
        scaled_pop = 150
        scaled_gens = 10 * n
        h_ms_list, h3_ms_list, s_ms_list, ga_gaps, ga_ms_list = [], [], [], [], []
        for sd in fair_seeds:
            cost = _generate_industrial_like_matrix(n, seed=10_000 * n + sd)
            res_h = hungarian_solve(cost)
            res_h3 = hungarian_solve_o3(cost)
            t0 = time.perf_counter()
            linear_sum_assignment(cost)
            s_ms = (time.perf_counter() - t0) * 1000.0
            res_ga = genetic_algorithm_solve(
                cost,
                pop_size=scaled_pop,
                generations=scaled_gens,
                crossover_rate=0.85,
                mutation_rate=ga_mut_rate,
                crossover_type="pmx",
                tournament_size=3,
                elitism_count=2,
                repair_forbidden=False,
                seed=sd,
            )
            h_ms_list.append(res_h.solve_time_sec * 1000.0)
            h3_ms_list.append(res_h3.solve_time_sec * 1000.0)
            s_ms_list.append(s_ms)
            ga_gaps.append(_relative_gap_pct(res_ga.best_cost, res_h.total_cost))
            ga_ms_list.append(res_ga.solve_time_sec * 1000.0)

        fair_rows.append(
            {
                "n": n,
                "n_seeds": len(fair_seeds),
                "ga_pop": scaled_pop,
                "ga_generations": scaled_gens,
                "ga_evaluations": scaled_pop * scaled_gens,
                "hungarian_6step_ms_mean": round(float(np.mean(h_ms_list)), 3),
                "hungarian_o3_ms_mean": round(float(np.mean(h3_ms_list)), 3),
                "scipy_ms_mean": round(float(np.mean(s_ms_list)), 3),
                "ga_pmx_scaled_gap_mean_pct": round(float(np.mean(ga_gaps)), 3),
                "ga_pmx_scaled_gap_std_pct": round(float(np.std(ga_gaps)), 3),
                "ga_pmx_scaled_ms_mean": round(float(np.mean(ga_ms_list)), 2),
                "slowdown_vs_hungarian_o3": round(
                    float(np.mean(ga_ms_list)) / max(float(np.mean(h3_ms_list)), 1e-6), 1
                ),
            }
        )
    df_fair = pd.DataFrame(fair_rows)
    df_fair.to_csv(TABLES_DIR / "exp4_fair_budget_check.csv", index=False)

    print("\n=== RINGKASAN EKSPERIMEN 4A: BENCHMARK SKALA n = 10–80 (30 SEED) ===")
    print(
        df_sum[
            [
                "n",
                "hungarian_ms_mean",
                "hungarian_o3_ms_mean",
                "scipy_ms_mean",
                "milp_ms_mean",
                "ga_ox_gap_mean_pct",
                "ga_pmx_gap_mean_pct",
                "wilcoxon_p_ox_vs_pmx_holm",
                "effect_size_rb_ox_vs_pmx",
            ]
        ].to_string(index=False)
    )
    print("\n=== EKSPERIMEN 4B: UJI KEADILAN ANGGARAN BERSKALA (GA-PMX pop=150, gen=10*n) ===")
    print(df_fair.to_string(index=False))
    return {"raw": df_raw, "summary": df_sum, "fair_budget": df_fair}


if __name__ == "__main__":
    run_exp4_benchmark()
