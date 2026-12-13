"""Implementasi Algoritma Hungarian (Kuhn–Munkres) dari awal / from scratch (Tugas Anggota 2).

Mengikuti tepat 6 langkah pada makalah Lakatos et al. (2025), hal. 2:
1. Pengurangan baris (kurangi elemen terkecil tiap baris).
2. Pengurangan kolom (kurangi elemen terkecil tiap kolom).
3. Penutupan semua angka nol dengan jumlah garis minimum (Teorema König melalui
   pencocokan bipartit maksimum pada graf nol).
4. Uji kondisi berhenti: jumlah garis == n.
5. Penyesuaian matriks: cari elemen tak tertutup terkecil (delta), kurangkan dari
   semua elemen tak tertutup dan tambahkan pada elemen yang tertutup dua garis.
6. Ulangi langkah 3–5 hingga kondisi berhenti terpenuhi, lalu pilih n angka nol
   independen dan hapus baris/kolom dummy jika matriks awal tidak persegi.

Implementasi ini sekaligus melacak potensial dual (u, v) secara eksak sehingga
memenuhi teorema dualitas kuat (Strong Duality):
    u_i + v_j <= c_{ij}  (dual feasibility)
    sum(u) + sum(v) == sum(c_{i, assign(i)})  (complementary slackness)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class HungarianResult:
    """Hasil lengkap penyelesaian Algoritma Hungarian from scratch."""

    row_ind: np.ndarray
    col_ind: np.ndarray
    assignments: List[Tuple[int, int]]
    total_cost: float
    dual_u: np.ndarray
    dual_v: np.ndarray
    reduced_cost_matrix: np.ndarray
    iterations: int
    solve_time_sec: float
    step_history: Optional[List[Dict]] = None


def _augment_matching(
    zero_adj: List[List[int]],
    row_to_col: List[int],
    col_to_row: List[int],
) -> int:
    """Memperbesar pencocokan bipartit maksimum pada graf nol via DFS augmenting paths."""
    n = len(zero_adj)

    def dfs(r: int, visited_cols: List[bool]) -> bool:
        for c in zero_adj[r]:
            if not visited_cols[c]:
                visited_cols[c] = True
                if col_to_row[c] == -1 or dfs(col_to_row[c], visited_cols):
                    row_to_col[r] = c
                    col_to_row[c] = r
                    return True
        return False

    for r in range(n):
        if row_to_col[r] == -1:
            visited = [False] * n
            dfs(r, visited)

    return sum(1 for c in row_to_col if c != -1)


def _minimum_line_cover_konig(
    zero_adj: List[List[int]],
    row_to_col: List[int],
    col_to_row: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Konstruksi Teorema König untuk memperoleh penutup garis minimum atas seluruh nol.

    Returns:
        covered_rows: array boolean panjang n (baris yang digaris)
        covered_cols: array boolean panjang n (kolom yang digaris)
    """
    n = len(zero_adj)
    visited_rows = np.zeros(n, dtype=bool)
    visited_cols = np.zeros(n, dtype=bool)

    stack: List[int] = [r for r in range(n) if row_to_col[r] == -1]
    for r in stack:
        visited_rows[r] = True

    while stack:
        r = stack.pop()
        for c in zero_adj[r]:
            if not visited_cols[c] and row_to_col[r] != c:
                visited_cols[c] = True
                matched_r = col_to_row[c]
                if matched_r != -1 and not visited_rows[matched_r]:
                    visited_rows[matched_r] = True
                    stack.append(matched_r)

    covered_rows = ~visited_rows
    covered_cols = visited_cols
    return covered_rows, covered_cols


def hungarian_solve(
    cost_matrix: np.ndarray,
    tol: float = 1e-9,
    record_history: bool = False,
) -> HungarianResult:
    """Menyelesaikan masalah penugasan minimasi biaya menggunakan Hungarian 6 langkah.

    Mendukung matriks persegi n x n maupun matriks persegi panjang m x k
    (otomatis menambahkan dummy dengan biaya pad = 0.0 lalu membuangnya di Langkah 6
    dan menggeser potensial dual agar tetap memenuhi dualitas kuat persegi panjang).
    """
    t0 = time.perf_counter()
    c_orig = np.asarray(cost_matrix, dtype=float)
    if c_orig.ndim != 2:
        raise ValueError("cost_matrix harus berbentuk matriks 2 dimensi.")
    if not np.isfinite(c_orig).all():
        raise ValueError("cost_matrix mengandung NaN atau Inf.")

    m, k = c_orig.shape
    if m == 0 or k == 0:
        raise ValueError("cost_matrix tidak boleh kosong.")

    scale = float(np.max(np.abs(c_orig)))
    eff_tol = tol * scale if scale > 0.0 else tol

    # Jika matriks tidak persegi, perluas sementara menjadi n x n dengan pad 0.0
    n = max(m, k)
    if m != k:
        c_sq = np.zeros((n, n), dtype=float)
        c_sq[:m, :k] = c_orig
    else:
        c_sq = c_orig.copy()

    # Inisialisasi potensial dual: reduced[i, j] = c_sq[i, j] - u[i] - v[j]
    u = np.zeros(n, dtype=float)
    v = np.zeros(n, dtype=float)
    history: Optional[List[Dict]] = [] if record_history else None

    # --- LANGKAH 1: Pengurangan Baris ---
    row_mins = np.min(c_sq, axis=1)
    u += row_mins
    reduced = c_sq - u[:, None] - v[None, :]

    # --- LANGKAH 2: Pengurangan Kolom ---
    col_mins = np.min(reduced, axis=0)
    v += col_mins
    reduced = c_sq - u[:, None] - v[None, :]
    reduced[np.abs(reduced) <= eff_tol] = 0.0

    row_to_col = [-1] * n
    col_to_row = [-1] * n
    iterations = 0
    max_iterations = n * n + 10

    while True:
        iterations += 1
        if iterations > max_iterations:
            raise RuntimeError("Algoritma Hungarian melebihi batas iterasi maksimum.")

        # Bangun daftar ketetanggaan graf nol
        zero_mask = reduced <= eff_tol
        zero_adj = [np.flatnonzero(zero_mask[r]).tolist() for r in range(n)]

        # Pastikan pencocokan sebelumnya masih berada di sel nol
        for r in range(n):
            c_idx = row_to_col[r]
            if c_idx != -1 and not zero_mask[r, c_idx]:
                row_to_col[r] = -1
                col_to_row[c_idx] = -1

        # --- LANGKAH 3: Pencocokan maksimum & penutupan garis minimum (König) ---
        match_size = _augment_matching(zero_adj, row_to_col, col_to_row)
        covered_rows, covered_cols = _minimum_line_cover_konig(zero_adj, row_to_col, col_to_row)
        n_lines = int(covered_rows.sum() + covered_cols.sum())

        if record_history and history is not None:
            history.append(
                {
                    "iteration": iterations,
                    "matching_size": match_size,
                    "n_lines": n_lines,
                    "dual_objective": float(np.sum(u) + np.sum(v)),
                }
            )

        # --- LANGKAH 4: Uji Kondisi Berhenti ---
        if n_lines == n and match_size == n:
            break

        # --- LANGKAH 5: Penyesuaian Matriks dengan Elemen Tak Tertutup Terkecil (delta) ---
        uncovered_rows = ~covered_rows
        uncovered_cols = ~covered_cols
        uncovered_sub = reduced[np.ix_(uncovered_rows, uncovered_cols)]
        delta = float(np.min(uncovered_sub))

        # Kurangkan delta pada sel tak tertutup & tambahkan delta pada sel tertutup 2 garis
        # Ekuivalen eksak dengan pembaruan potensial dual:
        u[uncovered_rows] += delta
        v[covered_cols] -= delta

        reduced = c_sq - u[:, None] - v[None, :]
        # Hilangkan error pembulatan negatif mikroskopis
        reduced[np.abs(reduced) <= eff_tol] = 0.0

    # --- LANGKAH 6: Ekstraksi Penugasan Optimal & Hapus Baris/Kolom Dummy ---
    assignments = sorted(
        [(r, row_to_col[r]) for r in range(n) if r < m and row_to_col[r] < k]
    )
    row_ind = np.array([r for r, _ in assignments], dtype=int)
    col_ind = np.array([c for _, c in assignments], dtype=int)
    total_cost = float(sum(c_orig[r, c] for r, c in assignments))
    elapsed = time.perf_counter() - t0

    # Geser dual pada matriks persegi panjang agar baris/kolom tak tertugaskan bernilai 0
    if m > k:
        d = float(v[k])
        u += d
        v -= d
    elif m < k:
        d = float(u[m])
        u -= d
        v += d

    return HungarianResult(
        row_ind=row_ind,
        col_ind=col_ind,
        assignments=assignments,
        total_cost=total_cost,
        dual_u=u[:m].copy(),
        dual_v=v[:k].copy(),
        reduced_cost_matrix=reduced[:m, :k].copy(),
        iterations=iterations,
        solve_time_sec=elapsed,
        step_history=history,
    )


def hungarian_solve_o3(
    cost_matrix: np.ndarray,
    tol: float = 1e-9,
) -> HungarianResult:
    """Menyelesaikan masalah penugasan minimasi biaya dengan Kuhn–Munkres O(n^3).

    Menggunakan algoritma *shortest augmenting path* (Jonker–Volgenant / array slack
    1-indexed) sehingga kompleksitas waktu worst-case adalah O(n^3), sekaligus
    menghasilkan potensial dual eksak (u, v) yang memenuhi Strong Duality.
    """
    t0 = time.perf_counter()
    c_orig = np.asarray(cost_matrix, dtype=float)
    if c_orig.ndim != 2:
        raise ValueError("cost_matrix harus berbentuk matriks 2 dimensi.")
    if not np.isfinite(c_orig).all():
        raise ValueError("cost_matrix mengandung NaN atau Inf.")

    m, k = c_orig.shape
    if m == 0 or k == 0:
        raise ValueError("cost_matrix tidak boleh kosong.")

    scale = float(np.max(np.abs(c_orig)))
    eff_tol = tol * scale if scale > 0.0 else tol

    n = max(m, k)
    if m != k:
        c_sq = np.zeros((n, n), dtype=float)
        c_sq[:m, :k] = c_orig
    else:
        c_sq = c_orig

    # Konversi ke list Python 2D untuk loop dalam O(n^3) yang cepat tanpa overhead indexing NumPy
    c_rows = c_sq.tolist()
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    inf = float("inf")

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = c_rows[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    assignments = sorted(
        [(r, row_to_col[r]) for r in range(n) if r < m and row_to_col[r] < k]
    )
    row_ind = np.array([r for r, _ in assignments], dtype=int)
    col_ind = np.array([c for _, c in assignments], dtype=int)
    total_cost = float(sum(c_orig[r, c] for r, c in assignments))

    u_arr = np.array(u[1:], dtype=float)
    v_arr = np.array(v[1:], dtype=float)
    if m > k:
        d = float(v_arr[k])
        u_arr += d
        v_arr -= d
    elif m < k:
        d = float(u_arr[m])
        u_arr -= d
        v_arr += d

    dual_u = u_arr[:m].copy()
    dual_v = v_arr[:k].copy()
    reduced = c_orig - dual_u[:, None] - dual_v[None, :]
    reduced[np.abs(reduced) <= eff_tol] = 0.0
    elapsed = time.perf_counter() - t0

    return HungarianResult(
        row_ind=row_ind,
        col_ind=col_ind,
        assignments=assignments,
        total_cost=total_cost,
        dual_u=dual_u,
        dual_v=dual_v,
        reduced_cost_matrix=reduced,
        iterations=n,
        solve_time_sec=elapsed,
        step_history=None,
    )
