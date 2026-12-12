"""Definisi Skenario A–F dari makalah Lakatos et al. (2025).

- Matriks efisiensi dasar 10 x 10 (Gambar 10, hal. 11 makalah).
- Skenario A: 10 produk, 10 operator, tanpa monotonisitas dan tanpa kendala.
- Skenario B: 8 produk (A–H), 10 operator, tanpa monotonisitas dan tanpa kendala.
- Skenario C: 10 produk, 8 operator (Op 1–8), tanpa monotonisitas dan tanpa kendala.
- Skenario D: 10 produk, 10 operator, dengan monotonisitas (Op 1 pada Produk A = 16 jam,
  seluruh sel lain = 1 jam -> cocok persis dengan Gambar 15, hal. 14).
- Skenario E: 10 produk, 10 operator, dengan monotonisitas & kendala (Op 1 pada Produk E
  diberi efisiensi 120% lalu dilarang melalui matriks kendala biner -> penalti 10.000).
- Skenario F: Data industri riil 55 operator x 12 produk dari `operator_booking_data.csv`.
- Kasus Validasi Diagonal (hal. 12): semua efisiensi 100%, diagonal 105% -> penugasan tepat A–J.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR

# Matriks efisiensi dasar 10 x 10 persis dari Figure 10 (hal. 11) makalah Lakatos et al. (2025)
FIGURE_10_PRODUCTS: List[str] = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
FIGURE_10_OPERATORS: List[str] = [f"OPERATOR {i}" for i in range(1, 11)]

FIGURE_10_EFFICIENCY: np.ndarray = np.array(
    [
        [110, 85, 90, 100, 90, 95, 99, 97, 70, 70],   # OPERATOR 1
        [105, 110, 95, 100, 90, 95, 98, 98, 80, 70],  # OPERATOR 2
        [102, 105, 100, 90, 95, 99, 97, 90, 70, 70],  # OPERATOR 3
        [101, 102, 101, 90, 95, 98, 98, 100, 80, 70], # OPERATOR 4
        [100, 101, 102, 100, 90, 95, 99, 97, 70, 70], # OPERATOR 5
        [99, 100, 105, 100, 90, 95, 98, 98, 80, 70],  # OPERATOR 6
        [98, 99, 110, 90, 95, 98, 97, 90, 70, 70],    # OPERATOR 7
        [95, 98, 85, 90, 95, 99, 98, 100, 80, 70],    # OPERATOR 8
        [90, 95, 90, 100, 90, 95, 99, 97, 70, 70],    # OPERATOR 9
        [85, 90, 95, 100, 90, 95, 98, 98, 80, 70],    # OPERATOR 10
    ],
    dtype=float,
)

# Matriks biaya Scenario A dari Figure 11 (hal. 11) makalah untuk verifikasi langsung Figure 12
FIGURE_11_COST_MATRIX: np.ndarray = np.array(
    [
        [0.4, 24.1, 18.2, 9.2, 18.0, 14.9, 9.4, 12.6, 39.4, 39.0],
        [3.2, 0.2, 15.4, 9.4, 18.5, 15.1, 12.1, 12.6, 29.9, 39.0],
        [5.7, 3.5, 9.7, 18.2, 14.8, 8.8, 12.7, 18.1, 39.3, 39.2],
        [9.4, 6.4, 9.0, 17.9, 15.0, 12.3, 11.8, 9.3, 30.1, 39.1],
        [9.6, 8.8, 6.1, 9.7, 18.5, 15.1, 9.5, 12.5, 39.3, 39.5],
        [9.5, 9.1, 3.4, 9.2, 18.4, 15.3, 12.3, 11.9, 30.5, 39.1],
        [12.3, 9.3, 0.0, 18.3, 14.8, 12.5, 11.7, 17.7, 38.7, 39.3],
        [15.5, 12.4, 23.7, 18.4, 15.6, 9.6, 12.3, 8.9, 30.0, 39.3],
        [18.3, 15.2, 18.3, 9.1, 18.1, 15.4, 8.7, 11.9, 39.6, 39.1],
        [23.9, 18.1, 15.0, 9.1, 17.8, 15.6, 11.8, 12.4, 30.5, 39.3],
    ],
    dtype=float,
)

# Penugasan optimal Scenario A yang dilaporkan pada Figure 12 (hal. 12)
FIGURE_12_REPORTED_ASSIGNMENT: Dict[str, str] = {
    "OPERATOR 1": "A",
    "OPERATOR 2": "B",
    "OPERATOR 3": "F",
    "OPERATOR 4": "E",
    "OPERATOR 5": "J",
    "OPERATOR 6": "I",
    "OPERATOR 7": "C",
    "OPERATOR 8": "H",
    "OPERATOR 9": "G",
    "OPERATOR 10": "D",
}


def get_scenario_a() -> Dict:
    """Skenario A: 10 produk x 10 operator, tanpa monotonisitas & tanpa kendala."""
    return {
        "name": "Scenario A",
        "description": "10 produk, 10 operator, tanpa monotonisitas dan kendala",
        "efficiency": FIGURE_10_EFFICIENCY.copy(),
        "constraint": np.ones((10, 10), dtype=int),
        "hours_worked": None,
        "row_labels": FIGURE_10_OPERATORS.copy(),
        "col_labels": FIGURE_10_PRODUCTS.copy(),
    }


def get_scenario_b() -> Dict:
    """Skenario B: 8 produk (A–H), 10 operator, tanpa monotonisitas & tanpa kendala."""
    return {
        "name": "Scenario B",
        "description": "8 produk (A–H), 10 operator, tanpa monotonisitas dan kendala",
        "efficiency": FIGURE_10_EFFICIENCY[:, :8].copy(),
        "constraint": np.ones((10, 8), dtype=int),
        "hours_worked": None,
        "row_labels": FIGURE_10_OPERATORS.copy(),
        "col_labels": FIGURE_10_PRODUCTS[:8].copy(),
    }


def get_scenario_c() -> Dict:
    """Skenario C: 10 produk, 8 operator (Op 1–8), tanpa monotonisitas & tanpa kendala."""
    return {
        "name": "Scenario C",
        "description": "10 produk, 8 operator, tanpa monotonisitas dan kendala",
        "efficiency": FIGURE_10_EFFICIENCY[:8, :].copy(),
        "constraint": np.ones((8, 10), dtype=int),
        "hours_worked": None,
        "row_labels": FIGURE_10_OPERATORS[:8].copy(),
        "col_labels": FIGURE_10_PRODUCTS.copy(),
    }


def get_scenario_d() -> Dict:
    """Skenario D: 10x10 dengan monotonisitas (Op 1 Prod A = 16 jam, lainnya = 1 jam)."""
    hours = np.ones((10, 10), dtype=float)
    hours[0, 0] = 16.0  # Operator 1 pada Produk A -> 110% turun ke 82% (Figure 15)
    return {
        "name": "Scenario D",
        "description": "10 produk, 10 operator, dengan monotonisitas (Op1-A=16j, lainnya=1j)",
        "efficiency": FIGURE_10_EFFICIENCY.copy(),
        "constraint": np.ones((10, 10), dtype=int),
        "hours_worked": hours,
        "row_labels": FIGURE_10_OPERATORS.copy(),
        "col_labels": FIGURE_10_PRODUCTS.copy(),
    }


def get_scenario_e(exclude_op1_prod_e: bool = True) -> Dict:
    """Skenario E: 10x10 dengan monotonisitas, Op 1 Prod E = 120%, lalu dikendala."""
    eff = FIGURE_10_EFFICIENCY.copy()
    eff[0, 4] = 120.0  # OPERATOR 1 pada PRODUCT E = 120% (hal. 14 makalah)
    hours = np.ones((10, 10), dtype=float)
    hours[0, 0] = 16.0
    cons = np.ones((10, 10), dtype=int)
    if exclude_op1_prod_e:
        cons[0, 4] = 0  # Larang OPERATOR 1 mengerjakan PRODUCT E
    desc_suffix = (
        "dengan kendala larangan Op1-E"
        if exclude_op1_prod_e
        else "tanpa kendala larangan Op1-E (sebelum pembatasan)"
    )
    return {
        "name": "Scenario E" + (" (with restriction)" if exclude_op1_prod_e else " (before restriction)"),
        "description": f"10x10, monotonisitas, Op1-E=120%, {desc_suffix}",
        "efficiency": eff,
        "constraint": cons,
        "hours_worked": hours,
        "row_labels": FIGURE_10_OPERATORS.copy(),
        "col_labels": FIGURE_10_PRODUCTS.copy(),
    }


def get_scenario_diagonal_validation() -> Dict:
    """Kasus validasi diagonal (hal. 12): semua 100%, diagonal 105% -> optimal tepat A–J."""
    eff = np.full((10, 10), 100.0, dtype=float)
    np.fill_diagonal(eff, 105.0)
    return {
        "name": "Diagonal Validation",
        "description": "Validasi diagonal: semua 100%, diagonal 105%",
        "efficiency": eff,
        "constraint": np.ones((10, 10), dtype=int),
        "hours_worked": None,
        "row_labels": FIGURE_10_OPERATORS.copy(),
        "col_labels": FIGURE_10_PRODUCTS.copy(),
    }


def get_scenario_f_real_data(processed_dir=DATA_PROCESSED_DIR) -> Dict:
    """Skenario F: Matriks industri riil 55 operator x 12 produk dari dataset CSV."""
    eff_df = pd.read_csv(processed_dir / "efficiency_matrix_55x12.csv", index_col=0)
    cons_df = pd.read_csv(processed_dir / "constraint_matrix_55x12.csv", index_col=0)
    mono_df = pd.read_csv(processed_dir / "monotony_hours_55x12.csv", index_col=0)

    return {
        "name": "Scenario F (Real Industrial Data 55x12)",
        "description": "Data industri riil: 55 operator x 12 produk dengan kendala kompetensi empiris",
        "efficiency": eff_df.values.astype(float),
        "constraint": cons_df.values.astype(int),
        "hours_worked": mono_df.values.astype(float),
        "row_labels": [str(op) for op in eff_df.index.tolist()],
        "col_labels": [str(p) for p in eff_df.columns.tolist()],
    }
