"""Model MILP & Relaksasi LP Dual untuk Masalah Penugasan (Tugas Anggota 1).

Formulasi matematis eksak (Persamaan 2 makalah, diperluas untuk matriks persegi
maupun persegi panjang serta kendala keras kompetensi):

    min  Z = sum_{i=1..m} sum_{j=1..k} c_{ij} * x_{ij}
    s.t. Jika m >= k:
             sum_{i=1..m} x_{ij} = 1,   untuk setiap j = 1..k
             sum_{j=1..k} x_{ij} <= 1,  untuk setiap i = 1..m
         Jika m < k:
             sum_{j=1..k} x_{ij} = 1,   untuk setiap i = 1..m
             sum_{i=1..m} x_{ij} <= 1,  untuk setiap j = 1..k
         x_{ij} = 0                     jika R_{ij} = 0 (mode hard_constraints=True)
         x_{ij} in {0, 1}

Karena matriks kendala bersifat Totally Unimodular (TU), relaksasi LP
(0 <= x_{ij} <= 1) menjamin solusi optimum bilangan bulat sekaligus menghasilkan
potensial dual eksak (u_i, v_j) untuk analisis dualitas dan sensitivitas.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pulp


@dataclass
class MILPResult:
    """Hasil penyelesaian MILP / LP-Relaxation."""

    status: str
    feasible: bool
    total_cost: float
    assignments: List[Tuple[int, int]]
    solve_time_sec: float
    dual_u: Optional[np.ndarray] = None
    dual_v: Optional[np.ndarray] = None


def solve_assignment_milp(
    cost_matrix: np.ndarray,
    constraint_matrix: Optional[np.ndarray] = None,
    hard_constraints: bool = False,
    penalty_cost: float = 10_000.0,
) -> MILPResult:
    """Menyelesaikan masalah penugasan dengan MILP (PuLP + CBC).

    Args:
        cost_matrix: Matriks biaya m x k.
        constraint_matrix: Matriks biner m x k (1=boleh, 0=terlarang). Opsional.
        hard_constraints: Jika True, pasangan dengan R_ij == 0 dilarang keras
            (variabel dihilangkan / x_ij = 0), sehingga kasus tak layak terdeteksi
            sebagai 'Infeasible'. Jika False, digunakan penalti biaya tinggi.
        penalty_cost: Nilai penalti apabila hard_constraints=False.
    """
    t0 = time.perf_counter()
    c = np.asarray(cost_matrix, dtype=float).copy()
    if c.ndim != 2:
        raise ValueError("cost_matrix harus berbentuk matriks 2 dimensi.")
    m, k = c.shape
    if m == 0 or k == 0:
        raise ValueError("cost_matrix tidak boleh kosong.")
    if not np.isfinite(c).all():
        raise ValueError("cost_matrix mengandung NaN atau Inf.")

    if constraint_matrix is not None:
        r = np.asarray(constraint_matrix, dtype=int)
        if r.shape != c.shape:
            raise ValueError(f"Dimensi constraint {r.shape} != cost {c.shape}")
        if not hard_constraints:
            c = np.where(r == 0, float(penalty_cost), c)
    else:
        r = np.ones((m, k), dtype=int)

    prob = pulp.LpProblem("Operator_Task_Assignment_MILP", pulp.LpMinimize)

    # Buat variabel biner hanya pada pasangan yang diizinkan (jika hard_constraints=True)
    x = {}
    for i in range(m):
        for j in range(k):
            if hard_constraints and r[i, j] == 0:
                continue
            x[(i, j)] = pulp.LpVariable(f"x_{i}_{j}", cat=pulp.LpBinary)

    # Fungsi objektif
    prob += pulp.lpSum(c[i, j] * var for (i, j), var in x.items()), "Total_Assignment_Cost"

    # Kendala penugasan
    if m >= k:
        # Setiap tugas mendapat tepat 1 operator; setiap operator maks 1 tugas
        for j in range(k):
            prob += (
                pulp.lpSum(x[(i, j)] for i in range(m) if (i, j) in x) == 1,
                f"Task_{j}_Assigned",
            )
        for i in range(m):
            prob += (
                pulp.lpSum(x[(i, j)] for j in range(k) if (i, j) in x) <= 1,
                f"Operator_{i}_Capacity",
            )
    else:
        # Setiap operator mendapat tepat 1 tugas; setiap tugas maks 1 operator
        for i in range(m):
            prob += (
                pulp.lpSum(x[(i, j)] for j in range(k) if (i, j) in x) == 1,
                f"Operator_{i}_Assigned",
            )
        for j in range(k):
            prob += (
                pulp.lpSum(x[(i, j)] for i in range(m) if (i, j) in x) <= 1,
                f"Task_{j}_Capacity",
            )

    solver = pulp.PULP_CBC_CMD(msg=False)
    status_code = prob.solve(solver)
    elapsed = time.perf_counter() - t0
    status_str = pulp.LpStatus[status_code]

    if status_str != "Optimal":
        return MILPResult(
            status=status_str,
            feasible=False,
            total_cost=float("inf"),
            assignments=[],
            solve_time_sec=elapsed,
        )

    assignments = sorted(
        [(i, j) for (i, j), var in x.items() if var.value() is not None and var.value() > 0.5]
    )
    total_cost = float(sum(c[i, j] for i, j in assignments))
    return MILPResult(
        status=status_str,
        feasible=True,
        total_cost=total_cost,
        assignments=assignments,
        solve_time_sec=elapsed,
    )


def solve_assignment_lp_duals(cost_matrix: np.ndarray) -> MILPResult:
    """Menyelesaikan relaksasi LP persegi n x n untuk mengekstrak potensial dual (u, v).

    Pada masalah penugasan persegi:
        Primal: min sum c_ij x_ij  s.t. sum_j x_ij = 1 (dual u_i), sum_i x_ij = 1 (dual v_j), x_ij >= 0
        Dual:   max sum u_i + sum v_j  s.t. u_i + v_j <= c_ij
    """
    t0 = time.perf_counter()
    c = np.asarray(cost_matrix, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("solve_assignment_lp_duals memerlukan matriks biaya persegi n x n.")
    n = c.shape[0]
    if n == 0:
        raise ValueError("cost_matrix tidak boleh kosong.")
    if not np.isfinite(c).all():
        raise ValueError("cost_matrix mengandung NaN atau Inf.")

    prob = pulp.LpProblem("Assignment_LP_Relaxation", pulp.LpMinimize)
    # Tanpa upBound=1.0 karena sum_j x_ij = 1 & x_ij >= 0 sudah menjamin x_ij <= 1,
    # sehingga dual murni memenuhi u_i + v_j <= c_ij tanpa multiplier batas atas.
    x = {
        (i, j): pulp.LpVariable(f"x_{i}_{j}", lowBound=0.0, cat=pulp.LpContinuous)
        for i in range(n)
        for j in range(n)
    }

    prob += pulp.lpSum(c[i, j] * x[(i, j)] for i in range(n) for j in range(n))
    for i in range(n):
        prob += pulp.lpSum(x[(i, j)] for j in range(n)) == 1, f"Row_{i}"
    for j in range(n):
        prob += pulp.lpSum(x[(i, j)] for i in range(n)) == 1, f"Col_{j}"

    solver = pulp.PULP_CBC_CMD(msg=False)
    status_code = prob.solve(solver)
    elapsed = time.perf_counter() - t0
    status_str = pulp.LpStatus[status_code]

    if status_str != "Optimal":
        return MILPResult(
            status=status_str,
            feasible=False,
            total_cost=float("inf"),
            assignments=[],
            solve_time_sec=elapsed,
        )

    assignments = sorted(
        [(i, j) for (i, j), var in x.items() if var.value() is not None and var.value() > 0.5]
    )
    total_cost = float(sum(c[i, j] for i, j in assignments))
    u_raw = [prob.constraints[f"Row_{i}"].pi for i in range(n)]
    v_raw = [prob.constraints[f"Col_{j}"].pi for j in range(n)]
    if any(val is None for val in u_raw) or any(val is None for val in v_raw):
        raise RuntimeError("Solver LP tidak mengembalikan nilai dual (pi is None).")
    u = np.array([float(val) for val in u_raw], dtype=float)
    v = np.array([float(val) for val in v_raw], dtype=float)

    return MILPResult(
        status=status_str,
        feasible=True,
        total_cost=total_cost,
        assignments=assignments,
        solve_time_sec=elapsed,
        dual_u=u,
        dual_v=v,
    )
