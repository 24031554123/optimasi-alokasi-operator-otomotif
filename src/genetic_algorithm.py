"""Implementasi Algoritma Genetika (GA) dari awal / from scratch (Tugas Anggota 3).

Representasi:
    Kromosom berbentuk permutasi pi = [pi_0, pi_1, ..., pi_{n-1}] pada matriks
    biaya persegi n x n, di mana pi_i = j berarti operator i ditugaskan ke tugas j.

Komponen Utama:
- Inisialisasi populasi: permutasi acak (opsional perbaikan lokal untuk kendala sparse).
- Seleksi: Tournament Selection.
- Crossover: Order Crossover (OX) dan Partially Mapped Crossover (PMX).
- Mutasi: Swap Mutation (menukar dua gen secara acak).
- Elitisme: Mempertahankan individu terbaik lintas generasi.
- Penanganan pasangan terlarang:
  (1) Biaya penalti tinggi pada cost_matrix (mis. 10.000), dan
  (2) Operator perbaikan lokal opsional (swap-repair) untuk mengurangi pelanggaran
      kendala R_{ij} == 0 sambil tetap mempertahankan validitas permutasi.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class GAResult:
    """Hasil lengkap penyelesaian Algoritma Genetika."""

    assignments: List[Tuple[int, int]]
    best_cost: float
    forbidden_violations: int
    best_cost_history: List[float]
    mean_cost_history: List[float]
    std_cost_history: List[float]
    violations_history: List[int]
    best_generation: int
    solve_time_sec: float
    params: Dict


def _two_distinct_indices(n: int, py_rng: random.Random) -> Tuple[int, int]:
    """Memilih dua indeks berbeda terurut dalam waktu O(1) tanpa alokasi array."""
    a = py_rng.randrange(n)
    b = py_rng.randrange(n - 1)
    if b >= a:
        b += 1
    return (a, b) if a < b else (b, a)


def _ox_lists(p1: List[int], p2: List[int], py_rng: random.Random) -> Tuple[List[int], List[int]]:
    """Order Crossover (OX) cepat pada list Python."""
    n = len(p1)
    if n < 2:
        return p1[:], p2[:]
    a, b = _two_distinct_indices(n, py_rng)

    def _one(a_par: List[int], b_par: List[int]) -> List[int]:
        child = [-1] * n
        seg = a_par[a : b + 1]
        child[a : b + 1] = seg
        in_seg = set(seg)
        pos = (b + 1) % n
        for g in b_par[b + 1 :] + b_par[: b + 1]:
            if g not in in_seg:
                child[pos] = g
                pos += 1
                if pos == n:
                    pos = 0
        return child

    return _one(p1, p2), _one(p2, p1)


def _pmx_lists(p1: List[int], p2: List[int], py_rng: random.Random) -> Tuple[List[int], List[int]]:
    """Partially Mapped Crossover (PMX) cepat pada list Python."""
    n = len(p1)
    if n < 2:
        return p1[:], p2[:]
    a, b = _two_distinct_indices(n, py_rng)

    def _one(a_par: List[int], b_par: List[int]) -> List[int]:
        child = [-1] * n
        seg = a_par[a : b + 1]
        child[a : b + 1] = seg
        in_seg = set(seg)
        pos_in_b = [0] * n
        for idx, val in enumerate(b_par):
            pos_in_b[val] = idx

        for idx in range(a, b + 1):
            val = b_par[idx]
            if val in in_seg:
                continue
            cur = idx
            while a <= cur <= b:
                cur = pos_in_b[a_par[cur]]
            child[cur] = val

        for idx in range(n):
            if child[idx] == -1:
                child[idx] = b_par[idx]
        return child

    return _one(p1, p2), _one(p2, p1)


def order_crossover(
    parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Order Crossover (OX) untuk representasi permutasi (antarmuka NumPy)."""
    py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
    c1, c2 = _ox_lists(parent1.tolist(), parent2.tolist(), py_rng)
    return np.array(c1, dtype=int), np.array(c2, dtype=int)


def pmx_crossover(
    parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Partially Mapped Crossover (PMX) untuk representasi permutasi (antarmuka NumPy)."""
    py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
    c1, c2 = _pmx_lists(parent1.tolist(), parent2.tolist(), py_rng)
    return np.array(c1, dtype=int), np.array(c2, dtype=int)


def swap_mutation(chrom: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mutasi swap: menukar dua posisi acak pada permutasi."""
    n = len(chrom)
    if n < 2:
        return chrom
    i = int(rng.integers(0, n))
    j = int(rng.integers(0, n - 1))
    if j >= i:
        j += 1
    chrom[i], chrom[j] = chrom[j], chrom[i]
    return chrom


def _repair_list(
    chrom: List[int],
    cost_list: List[List[float]],
    cons_list: List[List[int]],
    py_rng: random.Random,
    max_swaps: int = 5,
) -> List[int]:
    """Perbaikan lokal cepat pada list Python untuk meminimalkan pasangan terlarang R_ij == 0."""
    n = len(chrom)
    bad_rows = [i for i in range(n) if cons_list[i][chrom[i]] == 0]
    if not bad_rows:
        return chrom

    py_rng.shuffle(bad_rows)
    swaps = 0
    for r in bad_rows:
        if swaps >= max_swaps:
            break
        c_r = chrom[r]
        if cons_list[r][c_r] == 1:
            continue
        best_partner = -1
        best_delta = 0.0
        cons_r = cons_list[r]
        cost_r = cost_list[r]
        for other in range(n):
            if other == r:
                continue
            c_o = chrom[other]
            old_viol = (1 - cons_r[c_r]) + (1 - cons_list[other][c_o])
            new_viol = (1 - cons_r[c_o]) + (1 - cons_list[other][c_r])
            if new_viol < old_viol:
                delta_cost = (
                    cost_r[c_o] + cost_list[other][c_r] - cost_r[c_r] - cost_list[other][c_o]
                )
                if best_partner == -1 or delta_cost < best_delta:
                    best_partner = other
                    best_delta = delta_cost
        if best_partner != -1:
            chrom[r], chrom[best_partner] = chrom[best_partner], chrom[r]
            swaps += 1
    return chrom


def genetic_algorithm_solve(
    cost_matrix: np.ndarray,
    constraint_matrix: Optional[np.ndarray] = None,
    pop_size: int = 100,
    generations: int = 200,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.15,
    crossover_type: str = "ox",
    tournament_size: int = 3,
    elitism_count: int = 2,
    repair_forbidden: bool = True,
    seed: int = 42,
) -> GAResult:
    """Menyelesaikan masalah penugasan dengan Algoritma Genetika from scratch."""
    t0 = time.perf_counter()
    c_orig = np.asarray(cost_matrix, dtype=float)
    if c_orig.ndim != 2:
        raise ValueError("cost_matrix harus matriks 2 dimensi.")
    if c_orig.shape[0] == 0 or c_orig.shape[1] == 0:
        raise ValueError("cost_matrix tidak boleh kosong.")
    if not np.isfinite(c_orig).all():
        raise ValueError("cost_matrix mengandung NaN atau Inf.")
    if pop_size < 1:
        raise ValueError("pop_size harus >= 1.")
    if generations < 0:
        raise ValueError("generations harus >= 0.")
    if tournament_size < 1:
        raise ValueError("tournament_size harus >= 1.")
    if elitism_count < 0:
        raise ValueError("elitism_count harus >= 0.")

    m, k = c_orig.shape
    n = max(m, k)

    # Padding ke n x n dengan 0.0 agar peringkat tetap identik dan histori biaya sejajar dengan biaya nyata
    if m != k:
        c_sq = np.zeros((n, n), dtype=float)
        c_sq[:m, :k] = c_orig
    else:
        c_sq = c_orig.copy()

    if constraint_matrix is not None:
        r_orig = np.asarray(constraint_matrix, dtype=int)
        if r_orig.shape != c_orig.shape:
            raise ValueError(f"Dimensi constraint_matrix {r_orig.shape} != cost_matrix {c_orig.shape}.")
        r_sq = np.ones((n, n), dtype=int)
        r_sq[:m, :k] = r_orig
        r_list: Optional[List[List[int]]] = r_sq.tolist()
    else:
        r_sq = None
        r_list = None

    c_list = c_sq.tolist()

    cx_key = crossover_type.lower()
    if cx_key not in {"ox", "pmx"}:
        raise ValueError("crossover_type harus 'ox' atau 'pmx'.")
    cx_fn = _ox_lists if cx_key == "ox" else _pmx_lists

    py_rng = random.Random(int(seed))
    row_idx = np.arange(n)

    # Inisialisasi populasi permutasi acak
    base_perm = list(range(n))
    population: List[List[int]] = []
    for _ in range(pop_size):
        p = base_perm[:]
        py_rng.shuffle(p)
        if repair_forbidden and r_list is not None:
            p = _repair_list(p, c_list, r_list, py_rng, max_swaps=n)
        population.append(p)

    def evaluate_population(pop_lists: List[List[int]]) -> np.ndarray:
        pop_arr = np.asarray(pop_lists, dtype=int)
        return c_sq[row_idx[None, :], pop_arr].sum(axis=1)

    def count_violations(chrom: List[int]) -> int:
        if r_list is None:
            return 0
        return sum(1 for i in range(n) if r_list[i][chrom[i]] == 0)

    costs = evaluate_population(population)
    best_idx = int(np.argmin(costs))
    best_chrom = population[best_idx][:]
    best_cost = float(costs[best_idx])
    best_gen = 0

    best_history: List[float] = [best_cost]
    mean_history: List[float] = [float(np.mean(costs))]
    std_history: List[float] = [float(np.std(costs))]
    viol_history: List[int] = [count_violations(best_chrom)]

    elites = min(elitism_count, pop_size)
    t_size = min(tournament_size, pop_size)
    repair_max_swaps = min(n, max(5, n // 4))

    for gen in range(1, generations + 1):
        costs_list = costs.tolist()

        # Elitisme: simpan individu terbaik
        if elites == 0:
            new_pop: List[List[int]] = []
        elif elites == pop_size:
            elite_indices = np.argsort(costs)
            new_pop = [population[int(i)][:] for i in elite_indices]
        else:
            elite_indices = np.argpartition(costs, elites)[:elites]
            elite_indices = elite_indices[np.argsort(costs[elite_indices])]
            new_pop = [population[int(i)][:] for i in elite_indices]

        while len(new_pop) < pop_size:
            # Tournament selection (2 induk) dalam O(t_size)
            b1 = py_rng.randrange(pop_size)
            b1_c = costs_list[b1]
            for _ in range(t_size - 1):
                cand = py_rng.randrange(pop_size)
                if costs_list[cand] < b1_c:
                    b1 = cand
                    b1_c = costs_list[cand]

            b2 = py_rng.randrange(pop_size)
            b2_c = costs_list[b2]
            for _ in range(t_size - 1):
                cand = py_rng.randrange(pop_size)
                if costs_list[cand] < b2_c:
                    b2 = cand
                    b2_c = costs_list[cand]

            p1 = population[b1]
            p2 = population[b2]

            # Crossover
            if py_rng.random() < crossover_rate:
                c1, c2 = cx_fn(p1, p2, py_rng)
            else:
                c1, c2 = p1[:], p2[:]

            # Mutasi swap
            if py_rng.random() < mutation_rate and n >= 2:
                i, j = _two_distinct_indices(n, py_rng)
                c1[i], c1[j] = c1[j], c1[i]
            if py_rng.random() < mutation_rate and n >= 2:
                i, j = _two_distinct_indices(n, py_rng)
                c2[i], c2[j] = c2[j], c2[i]

            # Perbaikan kendala terlarang opsional
            if repair_forbidden and r_list is not None:
                c1 = _repair_list(c1, c_list, r_list, py_rng, max_swaps=repair_max_swaps)
                c2 = _repair_list(c2, c_list, r_list, py_rng, max_swaps=repair_max_swaps)

            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        population = new_pop
        costs = evaluate_population(population)

        gen_best_idx = int(np.argmin(costs))
        gen_best_cost = float(costs[gen_best_idx])
        if gen_best_cost < best_cost - 1e-12:
            best_cost = gen_best_cost
            best_chrom = population[gen_best_idx][:]
            best_gen = gen

        best_history.append(best_cost)
        mean_history.append(float(np.mean(costs)))
        std_history.append(float(np.std(costs)))
        viol_history.append(count_violations(best_chrom))

    # Ekstrak penugasan nyata (buang padding dummy jika input persegi panjang)
    assignments = sorted([(r, best_chrom[r]) for r in range(n) if r < m and best_chrom[r] < k])
    real_cost = float(sum(c_orig[r, c] for r, c in assignments))
    real_violations = (
        0
        if constraint_matrix is None
        else int(sum(1 for r, c in assignments if int(constraint_matrix[r, c]) == 0))
    )
    elapsed = time.perf_counter() - t0

    return GAResult(
        assignments=assignments,
        best_cost=real_cost,
        forbidden_violations=real_violations,
        best_cost_history=best_history,
        mean_cost_history=mean_history,
        std_cost_history=std_history,
        violations_history=viol_history,
        best_generation=best_gen,
        solve_time_sec=elapsed,
        params={
            "pop_size": pop_size,
            "generations": generations,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "crossover_type": cx_key,
            "tournament_size": tournament_size,
            "elitism_count": elitism_count,
            "repair_forbidden": repair_forbidden,
            "seed": seed,
        },
    )
