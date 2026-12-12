r"""Modul Analisis Dualitas & Sensitivitas Masalah Penugasan (Tugas Anggota 3).

Menyediakan:
1. Verifikasi kondisi optimalitas dual (Dual Feasibility, Complementary Slackness,
   dan Strong Duality Gap) menggunakan potensial dual (u, v) dari Hungarian from scratch
   maupun relaksasi LP PuLP.
2. Analisis Biaya Tereduksi (Reduced Cost) untuk pasangan non-basis (i, j) not in M*:
   menyatakan ambang penurunan biaya / kenaikan efisiensi yang dibutuhkan agar
   operator i dipilih mengerjakan tugas j.
3. Analisis Margin Toleransi (Allowable Cost Increase / Efficiency Drop) untuk
   setiap pasangan basis (i, j) in M*:
   Delta^+_{ij} = Z^*_{\setminus (i,j)} - Z^*.
4. Analisis Sensitivitas Monotonisitas: menemukan titik kritis jam kerja h^*
   saat algoritma mulai memindahkan operator ke tugas lain.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.cost_matrix import apply_monotonicity, build_cost_matrix
from src.hungarian_scratch import hungarian_solve


def verify_duality_conditions(
    cost_matrix: np.ndarray,
    assignments: List[Tuple[int, int]],
    u: np.ndarray,
    v: np.ndarray,
    tol: float = 1e-6,
) -> Dict:
    """Memverifikasi tiga syarat optimalitas dual pada masalah penugasan persegi."""
    c = np.asarray(cost_matrix, dtype=float)
    n = c.shape[0]
    if c.shape != (n, n):
        raise ValueError("verify_duality_conditions memerlukan matriks persegi n x n.")

    reduced = c - u[:, None] - v[None, :]
    max_dual_violation = float(np.max(np.maximum(0.0, -reduced)))

    cs_residuals = [abs(float(reduced[i, j])) for i, j in assignments]
    max_cs_residual = max(cs_residuals) if cs_residuals else 0.0

    primal_obj = float(sum(c[i, j] for i, j in assignments))
    dual_obj = float(np.sum(u) + np.sum(v))
    duality_gap = abs(primal_obj - dual_obj)

    return {
        "primal_objective": primal_obj,
        "dual_objective": dual_obj,
        "duality_gap": duality_gap,
        "max_dual_feasibility_violation": max_dual_violation,
        "max_complementary_slackness_residual": max_cs_residual,
        "is_dual_feasible": max_dual_violation <= tol,
        "satisfies_complementary_slackness": max_cs_residual <= tol,
        "satisfies_strong_duality": duality_gap <= tol,
    }


def compute_assignment_sensitivity(
    cost_matrix: np.ndarray,
    row_labels: Optional[Sequence[str]] = None,
    col_labels: Optional[Sequence[str]] = None,
    forbidden_threshold: float = 9_000.0,
    is_dummy_col: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Menghitung rentang sensitivitas pasangan optimal & reduced cost pasangan non-optimal.

    Returns:
        df_assigned: Tabel untuk setiap pasangan (i, j) terpilih berisi biaya, u_i, v_j,
                     dan allowable_cost_increase (margin sebelum penugasan berubah).
        df_reduced:  Matriks reduced cost c_ij - u_i - v_j (DataFrame).
        duality_report: Laporan verifikasi dualitas kuat.
    """
    c = np.asarray(cost_matrix, dtype=float)
    n = c.shape[0]
    r_labels = list(row_labels) if row_labels is not None else [f"OP_{i + 1}" for i in range(n)]
    c_labels = list(col_labels) if col_labels is not None else [f"PROD_{j + 1}" for j in range(n)]

    base_res = hungarian_solve(c)
    duality_report = verify_duality_conditions(
        c, base_res.assignments, base_res.dual_u, base_res.dual_v
    )

    # Hitung batas kenaikan biaya (allowable_increase) tiap pasangan basis
    # dengan melarang (i, j) sementara (set biaya sangat besar) dan menyelesaikan ulang.
    big_m = float(np.max(c)) * 10.0 + 1e5
    dummy_col_mask = (
        np.asarray(is_dummy_col, dtype=bool)
        if is_dummy_col is not None
        else np.array([lbl.startswith("DUMMY_") for lbl in c_labels], dtype=bool)
    )
    base_forbidden_count = sum(
        1 for r, col in base_res.assignments if c[r, col] >= forbidden_threshold
    )
    rows_info = []
    for i, j in base_res.assignments:
        c_alt = c.copy()
        c_alt[i, j] = big_m
        alt_res = hungarian_solve(c_alt)
        alt_forbidden_count = sum(
            1 for r, col in alt_res.assignments if c[r, col] >= forbidden_threshold
        )
        uses_forbidden = (
            c[i, j] < forbidden_threshold and alt_forbidden_count > base_forbidden_count
        )
        if alt_res.total_cost >= big_m - 1.0 or uses_forbidden:
            allowable_inc = float("inf")
        else:
            allowable_inc = max(0.0, alt_res.total_cost - base_res.total_cost)

        # Cari alternatif non-terlarang dan non-dummy terdekat (reduced cost terkecil di baris i selain j)
        rc_row = base_res.reduced_cost_matrix[i].copy()
        rc_row[j] = float("inf")
        rc_row[c[i] >= forbidden_threshold] = float("inf")
        rc_row[dummy_col_mask] = float("inf")
        best_alt_j = int(np.argmin(rc_row))
        min_alt_rc = float(rc_row[best_alt_j])

        rows_info.append(
            {
                "operator": r_labels[i],
                "assigned_task": c_labels[j],
                "cost_cij": round(float(c[i, j]), 4),
                "dual_u_i": round(float(base_res.dual_u[i]), 4),
                "dual_v_j": round(float(base_res.dual_v[j]), 4),
                "allowable_cost_increase": round(allowable_inc, 4) if np.isfinite(allowable_inc) else np.inf,
                "closest_alt_task": c_labels[best_alt_j] if np.isfinite(min_alt_rc) else "-",
                "closest_alt_reduced_cost": round(min_alt_rc, 4) if np.isfinite(min_alt_rc) else np.inf,
            }
        )

    df_assigned = pd.DataFrame(rows_info)
    df_reduced = pd.DataFrame(
        np.round(base_res.reduced_cost_matrix, 4),
        index=r_labels,
        columns=c_labels,
    )
    return df_assigned, df_reduced, duality_report


def monotonicity_threshold_sweep(
    efficiency: np.ndarray,
    target_op_idx: int,
    target_prod_idx: int,
    hours_grid: Optional[Sequence[float]] = None,
    row_labels: Optional[Sequence[str]] = None,
    col_labels: Optional[Sequence[str]] = None,
    base_hours: float = 0.0,
    constraint: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Menyapu jam kerja monotonisitas (0..20 jam) pada satu pasangan operator-produk.

    Mencatat perubahan efisiensi efektif, total biaya optimal, efisiensi total
    penugasan, dan produk baru yang diberikan kepada operator target.
    """
    eff = np.asarray(efficiency, dtype=float)
    m, k = eff.shape
    r_labels = list(row_labels) if row_labels is not None else [f"OP_{i + 1}" for i in range(m)]
    c_labels = list(col_labels) if col_labels is not None else [f"PROD_{j + 1}" for j in range(k)]

    if hours_grid is None:
        hours_grid = list(range(0, 21))

    records = []
    for h in hours_grid:
        hrs = np.full_like(eff, float(base_hours), dtype=float)
        hrs[target_op_idx, target_prod_idx] = float(h)
        eff_mono = apply_monotonicity(eff, hrs)
        prep = build_cost_matrix(
            eff,
            constraint=constraint,
            hours_worked=hrs,
            row_labels=r_labels,
            col_labels=c_labels,
            use_grouping=False,
            use_perturbation=False,
        )
        res = hungarian_solve(prep.cost_matrix)
        assign_map = dict(res.assignments)
        assigned_prod_idx = assign_map[target_op_idx]
        total_eff = float(sum(eff_mono[r, c] for r, c in res.assignments if r < m and c < k))
        records.append(
            {
                "hours_on_target_product": float(h),
                "effective_eff_target_pair": round(float(eff_mono[target_op_idx, target_prod_idx]), 2),
                "assigned_product": prep.col_labels[assigned_prod_idx],
                "still_on_target": bool(assigned_prod_idx == target_prod_idx),
                "total_cost": round(res.total_cost, 4),
                "total_effective_efficiency": round(total_eff, 2),
            }
        )
    return pd.DataFrame(records)
