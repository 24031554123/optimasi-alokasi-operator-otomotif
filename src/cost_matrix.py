"""Modul transformasi matriks efisiensi menjadi matriks biaya (Cost Matrix).

Mengimplementasikan seluruh aturan pada Tabel 1 makalah Lakatos et al. (2025):
1. Fungsi monotonisitas (penurunan 1%/jam untuk 0–8 jam, 2,5%/jam setelah 8 jam).
2. Penanganan produk multi-operator (duplikasi kolom sesuai kebutuhan operator).
3. Pengelompokan nilai efisiensi serupa ±1% (floor(H / 3) * 3).
4. Perturbasi acak seragam U(-0.5, 0.5) untuk memutus ikatan deterministik.
5. Perluasan matriks menjadi persegi n x n dengan baris/kolom dummy (efisiensi 0).
6. Konversi maksimasi efisiensi ke minimasi biaya: C_ij = H_max - H_ij (Persamaan 1).
7. Penerapan matriks kendala biner dengan penalti tinggi (10.000) untuk pasangan terlarang.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.config import (
    FORBIDDEN_PENALTY_COST,
    GROUPING_STEP,
    MONOTONY_RATE_AFTER_8H,
    MONOTONY_RATE_FIRST_8H,
    MONOTONY_THRESHOLD_HOURS,
    PERTURBATION_HIGH,
    PERTURBATION_LOW,
)


@dataclass
class PreparedAssignmentProblem:
    """Struktur data terstandar hasil transformasi matriks biaya."""

    cost_matrix: np.ndarray              # Matriks biaya persegi n x n (untuk Hungarian/GA/MILP)
    efficiency_after_rules: np.ndarray   # Matriks efisiensi n x n sebelum konversi biaya
    constraint_square: np.ndarray        # Matriks kendala biner n x n (1=boleh/dummy, 0=terlarang)
    is_dummy_row: np.ndarray             # Mask boolean panjang n untuk baris dummy
    is_dummy_col: np.ndarray             # Mask boolean panjang n untuk kolom dummy
    row_labels: List[str]                # Label operator (termasuk dummy)
    col_labels: List[str]                # Label produk/tugas (termasuk duplikat & dummy)
    n_real_rows: int
    n_real_cols: int
    h_max: float

    def real_assignments(self, assignments: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Mengembalikan pasangan penugasan nyata (membuang baris/kolom dummy)."""
        return [
            (r, c)
            for r, c in assignments
            if not self.is_dummy_row[r] and not self.is_dummy_col[c]
        ]


def apply_monotonicity(
    efficiency: np.ndarray,
    hours_worked: np.ndarray,
    threshold_hours: float = MONOTONY_THRESHOLD_HOURS,
    rate_first: float = MONOTONY_RATE_FIRST_8H,
    rate_after: float = MONOTONY_RATE_AFTER_8H,
) -> np.ndarray:
    """Menerapkan fungsi penurunan efisiensi akibat monotonisitas (Gambar 4 makalah).

    Selama 8 jam pertama efisiensi turun 1%/jam; setelah 8 jam turun 2,5%/jam.
    Contoh: H = 110%, h = 16 jam -> 110 - (8*1 + 8*2.5) = 82%.
    """
    eff = np.asarray(efficiency, dtype=float)
    hrs = np.asarray(hours_worked, dtype=float)
    if eff.shape != hrs.shape:
        raise ValueError(f"Dimensi efficiency {eff.shape} != hours_worked {hrs.shape}")
    if np.any(hrs < 0):
        raise ValueError("hours_worked tidak boleh bernilai negatif.")

    penalty = np.where(
        hrs <= threshold_hours,
        rate_first * hrs,
        rate_first * threshold_hours + rate_after * (hrs - threshold_hours),
    )
    return np.maximum(0.0, eff - penalty)


def expand_multi_operator_products(
    efficiency: np.ndarray,
    col_labels: Sequence[str],
    demands: Optional[Sequence[int]] = None,
    constraint: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray]]:
    """Menduplikasi kolom produk sesuai jumlah operator yang dibutuhkan (Gambar 6 makalah)."""
    eff = np.asarray(efficiency, dtype=float)
    n_cols = eff.shape[1]
    if demands is None:
        return eff.copy(), list(col_labels), None if constraint is None else np.asarray(constraint, dtype=int).copy()

    if len(demands) != n_cols:
        raise ValueError("Panjang demands harus sama dengan jumlah kolom produk.")

    expanded_cols = []
    expanded_labels = []
    expanded_cons = [] if constraint is not None else None
    cons_arr = None if constraint is None else np.asarray(constraint, dtype=int)

    for j, req in enumerate(demands):
        if req < 1:
            raise ValueError(f"Demand produk ke-{j} harus >= 1, diterima {req}.")
        for k in range(req):
            expanded_cols.append(eff[:, j])
            suffix = f"#{k + 1}" if req > 1 else ""
            expanded_labels.append(f"{col_labels[j]}{suffix}")
            if expanded_cons is not None and cons_arr is not None:
                expanded_cons.append(cons_arr[:, j])

    eff_exp = np.column_stack(expanded_cols)
    cons_exp = np.column_stack(expanded_cons) if expanded_cons is not None else None
    return eff_exp, expanded_labels, cons_exp


def group_similar_efficiencies(
    efficiency: np.ndarray, step: float = GROUPING_STEP
) -> np.ndarray:
    """Mengelompokkan efisiensi dalam rentang ±1%: floor(H / 3) * 3 (Gambar 8 makalah)."""
    if step <= 0:
        raise ValueError("step harus bernilai positif (> 0).")
    eff = np.asarray(efficiency, dtype=float)
    return np.floor(eff / step) * step


def apply_perturbation(
    efficiency: np.ndarray,
    rng: np.random.Generator,
    low: float = PERTURBATION_LOW,
    high: float = PERTURBATION_HIGH,
) -> np.ndarray:
    """Menambahkan perturbasi acak seragam U(-0.5, 0.5) (Gambar 9 makalah)."""
    eff = np.asarray(efficiency, dtype=float)
    noise = rng.uniform(low, high, size=eff.shape)
    return eff + noise


def build_cost_matrix(
    efficiency: np.ndarray,
    constraint: Optional[np.ndarray] = None,
    hours_worked: Optional[np.ndarray] = None,
    row_labels: Optional[Sequence[str]] = None,
    col_labels: Optional[Sequence[str]] = None,
    product_demands: Optional[Sequence[int]] = None,
    use_grouping: bool = False,
    use_perturbation: bool = False,
    penalty_cost: float = FORBIDDEN_PENALTY_COST,
    seed: Optional[int] = None,
) -> PreparedAssignmentProblem:
    """Pipeline lengkap pembentuk matriks biaya persegi sesuai Lakatos et al. (2025).

    Catatan desain penting mengenai padding dummy vs kendala terlarang:
    - Baris/kolom dummy (efisiensi 0) memperoleh biaya ~H_max (sekitar 110) setelah
      Persamaan (1), sehingga tidak diprioritaskan dibanding penugasan nyata yang valid
      (biaya 0..40), namun tetap lebih murah daripada pasangan nyata terlarang (10.000).
      Ini selaras persis dengan Gambar 13 dan Gambar 14 pada makalah.
    """
    eff = np.asarray(efficiency, dtype=float).copy()
    if eff.ndim != 2:
        raise ValueError("efficiency harus berbentuk matriks 2 dimensi.")
    m_orig, k_orig = eff.shape
    if m_orig == 0 or k_orig == 0:
        raise ValueError("efficiency tidak boleh kosong.")
    if not np.isfinite(eff).all():
        raise ValueError("efficiency mengandung NaN atau Inf.")

    if row_labels is not None and len(row_labels) != m_orig:
        raise ValueError(f"Panjang row_labels ({len(row_labels)}) != jumlah baris ({m_orig}).")
    if col_labels is not None and len(col_labels) != k_orig:
        raise ValueError(f"Panjang col_labels ({len(col_labels)}) != jumlah kolom ({k_orig}).")
    r_labels = list(row_labels) if row_labels is not None else [f"OP_{i + 1}" for i in range(m_orig)]
    c_labels = list(col_labels) if col_labels is not None else [f"PROD_{j + 1}" for j in range(k_orig)]

    cons = (
        np.ones_like(eff, dtype=int)
        if constraint is None
        else np.asarray(constraint, dtype=int).copy()
    )
    if cons.shape != eff.shape:
        raise ValueError(f"Dimensi constraint {cons.shape} != efficiency {eff.shape}")

    # 1. Monotonisitas (sebelum ekspansi multi-operator jika hours_worked diberikan)
    if hours_worked is not None:
        eff = apply_monotonicity(eff, hours_worked)

    # 2. Ekspansi produk multi-operator
    eff, c_labels, cons = expand_multi_operator_products(
        eff, c_labels, demands=product_demands, constraint=cons
    )
    m, k = eff.shape

    # 3. Pengelompokan ±1% pada sel nyata
    if use_grouping:
        eff = group_similar_efficiencies(eff)

    # 4. Perturbasi acak pada sel nyata saja (sebelum padding agar sel dummy tetap 0.0)
    if use_perturbation:
        rng = np.random.default_rng(seed)
        eff = np.maximum(0.0, apply_perturbation(eff, rng))

    # 5. Perluasan menjadi matriks persegi n x n (Gambar 5 makalah)
    n = max(m, k)
    eff_sq = np.zeros((n, n), dtype=float)
    eff_sq[:m, :k] = eff

    # Constraint square: sel dummy ditandai 1 (diizinkan sebagai slot parkir biaya H_max)
    cons_sq = np.ones((n, n), dtype=int)
    cons_sq[:m, :k] = cons

    is_dummy_row = np.zeros(n, dtype=bool)
    is_dummy_col = np.zeros(n, dtype=bool)
    if m < n:
        is_dummy_row[m:] = True
        r_labels.extend([f"DUMMY_OP_{idx + 1}'" for idx in range(n - m)])
    if k < n:
        is_dummy_col[k:] = True
        c_labels.extend([f"DUMMY_PROD_{idx + 1}'" for idx in range(n - k)])

    # 6. Konversi efisiensi -> biaya: C_ij = H_max - H_ij (Persamaan 1)
    h_max = float(np.max(eff_sq))
    cost_sq = h_max - eff_sq

    # 7. Penerapan penalti tinggi (10.000) hanya pada pasangan nyata yang terlarang (R_ij = 0)
    real_forbidden = np.zeros((n, n), dtype=bool)
    real_forbidden[:m, :k] = cons == 0
    cost_sq = np.where(real_forbidden, float(penalty_cost), cost_sq)

    return PreparedAssignmentProblem(
        cost_matrix=cost_sq,
        efficiency_after_rules=eff_sq,
        constraint_square=cons_sq,
        is_dummy_row=is_dummy_row,
        is_dummy_col=is_dummy_col,
        row_labels=r_labels,
        col_labels=c_labels,
        n_real_rows=m,
        n_real_cols=k,
        h_max=h_max,
    )
