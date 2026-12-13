"""Implementasi Algoritma Genetika (GA) dari awal / from scratch (Tugas Anggota 3).

Representasi:
    - Untuk matriks persegi n x n: kromosom berbentuk permutasi pi = [pi_0, ..., pi_{n-1}],
      di mana pi_i = j berarti operator i ditugaskan ke tugas j.
    - Untuk matriks persegi panjang m x k (m != k, mis. 55 x 12): kromosom menggunakan
      representasi k-permutasi kompak berpanjang p = min(m, k) yang memilih p indeks
      unik dari himpunan {0, ..., max(m, k) - 1} tanpa padding kolom/baris dummy.
      Ini menghilangkan ruang pencarian netral (dummy-ke-dummy) sekaligus mempercepat
      konvergensi secara signifikan pada data industri sparse.

Komponen Utama:
- Inisialisasi populasi: permutasi / k-permutasi acak (opsional perbaikan lokal).
- Seleksi: Tournament Selection.
- Crossover: Order Crossover (OX) dan Partially Mapped Crossover (PMX) — termasuk
  varian k-permutasi untuk matriks persegi panjang.
- Mutasi: Swap Mutation (dan external replacement untuk k-permutasi persegi panjang).
- Elitisme: Mempertahankan individu terbaik lintas generasi.
- Penanganan pasangan terlarang:
  (1) Biaya penalti tinggi pada cost_matrix (mis. 10.000), dan
  (2) Operator perbaikan lokal opsional:
      - repair_cost_guided=False: Pure Feasibility Swap/Substitution Repair.
      - repair_cost_guided=True : Cost-Guided Memetic Repair (greedy delta_cost).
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
    cost_guided: bool = True,
) -> List[int]:
    """Perbaikan lokal cepat pada list Python untuk meminimalkan pasangan terlarang R_ij == 0.

    Jika cost_guided=True, memilih swap yang meminimalkan delta biaya (Memetic Repair).
    Jika cost_guided=False, memilih swap layak pertama yang mengurangi pelanggaran (Pure Feasibility).
    """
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
        candidates = list(range(n))
        if not cost_guided:
            py_rng.shuffle(candidates)
        for other in candidates:
            if other == r:
                continue
            c_o = chrom[other]
            old_viol = (1 - cons_r[c_r]) + (1 - cons_list[other][c_o])
            new_viol = (1 - cons_r[c_o]) + (1 - cons_list[other][c_r])
            if new_viol < old_viol:
                if not cost_guided:
                    best_partner = other
                    break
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


def _rect_crossover(
    p1: List[int],
    p2: List[int],
    q: int,
    cx_key: str,
    py_rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Crossover k-permutasi untuk kromosom panjang p dari pool {0..q-1}."""
    p = len(p1)
    if p < 2:
        return p1[:], p2[:]
    a, b = _two_distinct_indices(p, py_rng)

    def _one_pmx(a_par: List[int], b_par: List[int]) -> List[int]:
        child = [-1] * p
        seg = a_par[a : b + 1]
        child[a : b + 1] = seg
        used = set(seg)

        # Pertahankan posisi absolut dari b_par di luar segmen bila gen belum terpakai
        for idx in range(p):
            if a <= idx <= b:
                continue
            val = b_par[idx]
            if val not in used:
                child[idx] = val
                used.add(val)

        # Isi sisa slot kosong dengan gen dari b_par (urutan) lalu pool sisa acak
        empties = [idx for idx in range(p) if child[idx] == -1]
        if empties:
            pool = [g for g in b_par if g not in used]
            if len(pool) < len(empties):
                extra = [g for g in range(q) if g not in used and g not in pool]
                py_rng.shuffle(extra)
                pool.extend(extra)
            for idx, val in zip(empties, pool):
                child[idx] = val
                used.add(val)
        return child

    def _one_ox(a_par: List[int], b_par: List[int]) -> List[int]:
        child = [-1] * p
        seg = a_par[a : b + 1]
        child[a : b + 1] = seg
        used = set(seg)
        seq = [g for g in b_par[b + 1 :] + b_par[: b + 1] if g not in used]
        needed = p - (b - a + 1)
        if len(seq) < needed:
            extra = [g for g in range(q) if g not in used and g not in seq]
            py_rng.shuffle(extra)
            seq.extend(extra)
        pos = (b + 1) % p
        for val in seq[:needed]:
            child[pos] = val
            pos = (pos + 1) % p
        return child

    fn = _one_pmx if cx_key == "pmx" else _one_ox
    return fn(p1, p2), fn(p2, p1)


def _rect_mutate(chrom: List[int], q: int, py_rng: random.Random) -> None:
    """Mutasi campuran k-permutasi: 50% internal swap, 50% external replacement."""
    p = len(chrom)
    if q <= p:
        if p >= 2:
            i, j = _two_distinct_indices(p, py_rng)
            chrom[i], chrom[j] = chrom[j], chrom[i]
        return

    if p >= 2 and py_rng.random() < 0.5:
        i, j = _two_distinct_indices(p, py_rng)
        chrom[i], chrom[j] = chrom[j], chrom[i]
    else:
        used = set(chrom)
        unused = [g for g in range(q) if g not in used]
        if unused:
            pos = py_rng.randrange(p)
            chrom[pos] = py_rng.choice(unused)


def _repair_rect_list(
    chrom: List[int],
    cost_oriented: List[List[float]],
    cons_oriented: List[List[int]],
    q: int,
    py_rng: random.Random,
    max_ops: int = 5,
    cost_guided: bool = True,
) -> List[int]:
    """Perbaikan lokal k-permutasi (matriks persegi panjang) tanpa padding dummy.

    Untuk tiap posisi `pos` berbiaya terlarang (`cons_oriented[pos][chrom[pos]] == 0`),
    mengevaluasi baik *internal swap* maupun *external substitution* dari elemen tak terpakai.
    """
    p = len(chrom)
    bad_pos = [pos for pos in range(p) if cons_oriented[pos][chrom[pos]] == 0]
    if not bad_pos:
        return chrom

    py_rng.shuffle(bad_pos)
    used = set(chrom)
    ops = 0
    for pos in bad_pos:
        if ops >= max_ops:
            break
        g_cur = chrom[pos]
        if cons_oriented[pos][g_cur] == 1:
            continue

        cons_pos = cons_oriented[pos]
        cost_pos = cost_oriented[pos]
        best_action: Optional[Tuple[str, int, float]] = None  # ("sub"|"swap", target, delta)

        # 1. Coba substitusi langsung dari elemen tak terpakai
        unused = [g for g in range(q) if g not in used and cons_pos[g] == 1]
        if unused:
            if not cost_guided:
                g_new = py_rng.choice(unused)
                best_action = ("sub", g_new, 0.0)
            else:
                g_best = min(unused, key=lambda g: cost_pos[g])
                delta = cost_pos[g_best] - cost_pos[g_cur]
                best_action = ("sub", g_best, delta)

        # 2. Coba internal swap (jika belum dapat atau jika cost_guided=True untuk cari lebih baik)
        if best_action is None or cost_guided:
            others = list(range(p))
            if not cost_guided:
                py_rng.shuffle(others)
            for other in others:
                if other == pos:
                    continue
                g_other = chrom[other]
                old_viol = (1 - cons_pos[g_cur]) + (1 - cons_oriented[other][g_other])
                new_viol = (1 - cons_pos[g_other]) + (1 - cons_oriented[other][g_cur])
                if new_viol < old_viol:
                    if not cost_guided:
                        best_action = ("swap", other, 0.0)
                        break
                    delta = (
                        cost_pos[g_other]
                        + cost_oriented[other][g_cur]
                        - cost_pos[g_cur]
                        - cost_oriented[other][g_other]
                    )
                    if best_action is None or delta < best_action[2]:
                        best_action = ("swap", other, delta)

        if best_action is not None:
            kind, target, _ = best_action
            if kind == "sub":
                used.remove(g_cur)
                chrom[pos] = target
                used.add(target)
            else:
                chrom[pos], chrom[target] = chrom[target], chrom[pos]
            ops += 1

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
    repair_cost_guided: bool = True,
    seed: int = 42,
) -> GAResult:
    """Menyelesaikan masalah penugasan dengan Algoritma Genetika from scratch.

    Catatan:
        - Untuk matriks persegi (m == k): menggunakan permutasi standar panjang n.
        - Untuk matriks persegi panjang (m != k): menggunakan k-permutasi kompak
          berpanjang p = min(m, k) atas pool {0..max(m, k)-1} tanpa padding dummy.
        - Jika repair_forbidden=True dan repair_cost_guided=True, operator repair
          bersifat *cost-guided memetic local search* (bukan sekadar feasibility repair).
    """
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
    cx_key = crossover_type.lower()
    if cx_key not in {"ox", "pmx"}:
        raise ValueError("crossover_type harus 'ox' atau 'pmx'.")

    if constraint_matrix is not None:
        r_orig = np.asarray(constraint_matrix, dtype=int)
        if r_orig.shape != c_orig.shape:
            raise ValueError(f"Dimensi constraint_matrix {r_orig.shape} != cost_matrix {c_orig.shape}.")
    else:
        r_orig = None

    py_rng = random.Random(int(seed))
    is_rectangular = m != k

    if not is_rectangular:
        # Mode persegi n x n (permutasi penuh standar)
        n = m
        c_eval = c_orig
        c_list = c_eval.tolist()
        r_list: Optional[List[List[int]]] = r_orig.tolist() if r_orig is not None else None
        row_idx = np.arange(n)

        base_perm = list(range(n))
        population: List[List[int]] = []
        for _ in range(pop_size):
            p_ind = base_perm[:]
            py_rng.shuffle(p_ind)
            if repair_forbidden and r_list is not None:
                p_ind = _repair_list(
                    p_ind, c_list, r_list, py_rng, max_swaps=n, cost_guided=repair_cost_guided
                )
            population.append(p_ind)

        def evaluate_population(pop_lists: List[List[int]]) -> np.ndarray:
            pop_arr = np.asarray(pop_lists, dtype=int)
            return c_eval[row_idx[None, :], pop_arr].sum(axis=1)

        def count_violations(chrom: List[int]) -> int:
            if r_list is None:
                return 0
            return sum(1 for i in range(n) if r_list[i][chrom[i]] == 0)

        cx_fn = _ox_lists if cx_key == "ox" else _pmx_lists
        repair_max_ops = min(n, max(5, n // 4))
    else:
        # Mode persegi panjang kompak (k-permutasi panjang p = min(m, k) dari {0..q-1})
        rows_are_positions = m < k
        if rows_are_positions:
            # p = m posisi baris; gen memilih kolom unik in {0..k-1}
            p_len, q_pool = m, k
            c_oriented = c_orig
            r_oriented = r_orig
        else:
            # p = k posisi kolom (tugas); gen memilih baris unik (operator) in {0..m-1}
            p_len, q_pool = k, m
            c_oriented = c_orig.T
            r_oriented = r_orig.T if r_orig is not None else None

        c_list = c_oriented.tolist()
        r_list = r_oriented.tolist() if r_oriented is not None else None
        pos_idx = np.arange(p_len)

        population = []
        pool_base = list(range(q_pool))
        for _ in range(pop_size):
            p_ind = py_rng.sample(pool_base, p_len)
            if repair_forbidden and r_list is not None:
                p_ind = _repair_rect_list(
                    p_ind, c_list, r_list, q_pool, py_rng, max_ops=p_len, cost_guided=repair_cost_guided
                )
            population.append(p_ind)

        def evaluate_population(pop_lists: List[List[int]]) -> np.ndarray:
            pop_arr = np.asarray(pop_lists, dtype=int)
            return c_oriented[pos_idx[None, :], pop_arr].sum(axis=1)

        def count_violations(chrom: List[int]) -> int:
            if r_list is None:
                return 0
            return sum(1 for pos in range(p_len) if r_list[pos][chrom[pos]] == 0)

        repair_max_ops = min(p_len, max(5, p_len // 2))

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

    for gen in range(1, generations + 1):
        costs_list = costs.tolist()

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

            if not is_rectangular:
                if py_rng.random() < crossover_rate:
                    c1, c2 = cx_fn(p1, p2, py_rng)
                else:
                    c1, c2 = p1[:], p2[:]

                if py_rng.random() < mutation_rate and m >= 2:
                    i, j = _two_distinct_indices(m, py_rng)
                    c1[i], c1[j] = c1[j], c1[i]
                if py_rng.random() < mutation_rate and m >= 2:
                    i, j = _two_distinct_indices(m, py_rng)
                    c2[i], c2[j] = c2[j], c2[i]

                if repair_forbidden and r_list is not None:
                    c1 = _repair_list(
                        c1, c_list, r_list, py_rng, max_swaps=repair_max_ops, cost_guided=repair_cost_guided
                    )
                    c2 = _repair_list(
                        c2, c_list, r_list, py_rng, max_swaps=repair_max_ops, cost_guided=repair_cost_guided
                    )
            else:
                if py_rng.random() < crossover_rate:
                    c1, c2 = _rect_crossover(p1, p2, q_pool, cx_key, py_rng)
                else:
                    c1, c2 = p1[:], p2[:]

                if py_rng.random() < mutation_rate:
                    _rect_mutate(c1, q_pool, py_rng)
                if py_rng.random() < mutation_rate:
                    _rect_mutate(c2, q_pool, py_rng)

                if repair_forbidden and r_list is not None:
                    c1 = _repair_rect_list(
                        c1, c_list, r_list, q_pool, py_rng, max_ops=repair_max_ops, cost_guided=repair_cost_guided
                    )
                    c2 = _repair_rect_list(
                        c2, c_list, r_list, q_pool, py_rng, max_ops=repair_max_ops, cost_guided=repair_cost_guided
                    )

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

    if not is_rectangular:
        assignments = sorted([(r, best_chrom[r]) for r in range(m)])
    elif m < k:
        assignments = sorted([(r, best_chrom[r]) for r in range(m)])
    else:
        assignments = sorted([(best_chrom[c], c) for c in range(k)])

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
            "repair_cost_guided": repair_cost_guided,
            "representation": "k-permutation" if is_rectangular else "permutation",
            "seed": seed,
        },
    )
