"""Modul pra-pemrosesan data industri (Tugas Anggota 1).

Membersihkan data mentah `operator_booking_data.csv` (2.085 catatan produksi)
dan membangun:
1. Matriks efisiensi norm-weighted berukuran 55 x 12 (operator x produk).
2. Matriks kendala/kompetensi biner berukuran 55 x 12 berdasarkan histori valid.
3. Matriks estimasi jam monotonisitas terakhir per pasangan operator-produk.
4. Ringkasan pembersihan data (cleaning_summary.json) untuk pelaporan ilmiah.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_NEW_EFFICIENCY,
    MAX_BOOKING_SECONDS,
    MAX_VALID_EFFICIENCY,
    MIN_BOOKING_SECONDS,
    MIN_VALID_EFFICIENCY,
    RAW_CSV_PATH,
)


def load_raw_booking_data(csv_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Memuat file CSV mentah dengan pemisah titik koma."""
    df = pd.read_csv(csv_path, sep=";")
    df["BOOKING_START_DT"] = pd.to_datetime(
        df["BOOKING_START"], format="%Y.%m.%d %H:%M", errors="coerce"
    )
    df["BOOKING_END_DT"] = pd.to_datetime(
        df["BOOKING_END"], format="%Y.%m.%d %H:%M", errors="coerce"
    )
    return df


def clean_booking_data(
    df_raw: pd.DataFrame,
    min_eff: float = MIN_VALID_EFFICIENCY,
    max_eff: float = MAX_VALID_EFFICIENCY,
    min_sec: float = MIN_BOOKING_SECONDS,
    max_sec: float = MAX_BOOKING_SECONDS,
) -> Tuple[pd.DataFrame, Dict]:
    """Membersihkan anomali pencatatan produksi dan menghitung efisiensi berbasis norma.

    Rumus efisiensi berbasis norma (Lakatos et al., 2025, hal. 14):
        Efisiensi (%) = (COUNT * CYCLE / NE_TIME_SEC) * 100
    """
    n_raw = len(df_raw)
    all_operators = sorted(df_raw["OP_ID"].dropna().astype(int).unique().tolist())
    all_products = sorted(df_raw["PRODUCT_NUMBER"].dropna().astype(str).unique().tolist())

    df = df_raw.copy()
    mask_count_null = df["COUNT"].isna()
    mask_count_nonpos = (~mask_count_null) & (df["COUNT"] <= 0)
    mask_time_nonpos = df["NE_TIME_SEC"].isna() | (df["NE_TIME_SEC"] <= 0)
    mask_cycle_invalid = df["CYCLE"].isna() | (df["CYCLE"] <= 0)

    df_valid_basic = df[
        ~(mask_count_null | mask_count_nonpos | mask_time_nonpos | mask_cycle_invalid)
    ].copy()
    df_valid_basic["NORM_TIME_SEC"] = df_valid_basic["COUNT"] * df_valid_basic["CYCLE"]
    df_valid_basic["EFFICIENCY_PCT"] = (
        df_valid_basic["NORM_TIME_SEC"] / df_valid_basic["NE_TIME_SEC"]
    ) * 100.0

    # Identifikasi anomali durasi & efisiensi ekstrem (error batch-logging/lupa logout)
    mask_time_outlier = (df_valid_basic["NE_TIME_SEC"] < min_sec) | (
        df_valid_basic["NE_TIME_SEC"] > max_sec
    )
    mask_eff_outlier = (df_valid_basic["EFFICIENCY_PCT"] < min_eff) | (
        df_valid_basic["EFFICIENCY_PCT"] > max_eff
    )

    df_clean = df_valid_basic[~(mask_time_outlier | mask_eff_outlier)].copy()

    # Pastikan tidak ada operator/produk yang kehilangan seluruh catatan karena filter outlier
    dropped_ops = set(all_operators) - set(df_clean["OP_ID"].dropna().astype(int).unique())
    dropped_prods = set(all_products) - set(df_clean["PRODUCT_NUMBER"].dropna().astype(str).unique())

    if len(df_valid_basic) > 0:
        eff_raw_s = df_valid_basic["EFFICIENCY_PCT"]
        raw_efficiency_distribution = {
            "p50": round(float(eff_raw_s.quantile(0.50)), 2),
            "p90": round(float(eff_raw_s.quantile(0.90)), 2),
            "p95": round(float(eff_raw_s.quantile(0.95)), 2),
            "p99": round(float(eff_raw_s.quantile(0.99)), 2),
            "max": round(float(eff_raw_s.max()), 2),
            "count_below_10": int((eff_raw_s < min_eff).sum()),
            "count_150_to_200": int(((eff_raw_s >= 150.0) & (eff_raw_s <= 200.0)).sum()),
            "count_200_to_300": int(((eff_raw_s > 200.0) & (eff_raw_s <= 300.0)).sum()),
            "count_above_300": int((eff_raw_s > 300.0).sum()),
        }
    else:
        raw_efficiency_distribution = {
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "count_below_10": 0,
            "count_150_to_200": 0,
            "count_200_to_300": 0,
            "count_above_300": 0,
        }

    if len(df_clean) > 0:
        eff_s = df_clean["EFFICIENCY_PCT"]
        std_val = eff_s.std()
        clean_eff_stats = {
            "mean": round(float(eff_s.mean()), 2),
            "median": round(float(eff_s.median()), 2),
            "std": round(float(std_val), 2) if pd.notna(std_val) else 0.0,
            "min": round(float(eff_s.min()), 2),
            "max": round(float(eff_s.max()), 2),
        }
    else:
        clean_eff_stats = {"mean": None, "median": None, "std": None, "min": None, "max": None}

    summary = {
        "n_raw_rows": int(n_raw),
        "n_count_missing": int(mask_count_null.sum()),
        "n_count_nonpositive": int(mask_count_nonpos.sum()),
        "n_time_nonpositive": int(mask_time_nonpos.sum()),
        "n_cycle_invalid": int(mask_cycle_invalid.sum()),
        "n_after_basic_filter": int(len(df_valid_basic)),
        "n_time_outliers": int(mask_time_outlier.sum()),
        "n_efficiency_outliers": int(mask_eff_outlier.sum()),
        "n_clean_rows": int(len(df_clean)),
        "retention_rate_pct": round(len(df_clean) / n_raw * 100.0, 2) if n_raw > 0 else 0.0,
        "n_unique_operators_raw": len(all_operators),
        "n_unique_products_raw": len(all_products),
        "n_unique_operators_clean": int(df_clean["OP_ID"].nunique()),
        "n_unique_products_clean": int(df_clean["PRODUCT_NUMBER"].nunique()),
        "operators_without_clean_records": sorted(list(dropped_ops)),
        "products_without_clean_records": sorted(list(dropped_prods)),
        "efficiency_bounds_pct": [min_eff, max_eff],
        "booking_seconds_bounds": [min_sec, max_sec],
        "raw_efficiency_distribution": raw_efficiency_distribution,
        "clean_efficiency_stats": clean_eff_stats,
    }
    return df_clean, summary


def build_matrices(
    df_clean: pd.DataFrame,
    all_operators: list[int],
    all_products: list[str],
    default_efficiency: float = DEFAULT_NEW_EFFICIENCY,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membangun matriks efisiensi (55 x 12), matriks kendala biner, dan jam monotonisitas.

    Efisiensi agregat menggunakan norm-weighted efficiency:
        H_ij = (sum(COUNT * CYCLE) / sum(NE_TIME_SEC)) * 100
    untuk mengatasi bias kotak tunggal (single-box distortion) yang dibahas pada hal. 14 makalah.

    Returns:
        eff_filled: Matriks efisiensi 55 x 12 dengan nilai default 70% untuk pasangan tak teramati.
        eff_observed: Matriks efisiensi 55 x 12 dengan NaN pada pasangan tak teramati.
        constraint_mat: Matriks biner 55 x 12 (1 = pernah memproduksi valid, 0 = tidak/terlarang).
        monotony_hours: Estimasi jam produksi pada 2 hari terakhir (maks. 16 jam).
    """
    agg = (
        df_clean.groupby(["OP_ID", "PRODUCT_NUMBER"], as_index=False)
        .agg(
            total_norm_sec=("NORM_TIME_SEC", "sum"),
            total_actual_sec=("NE_TIME_SEC", "sum"),
        )
    )
    agg["WEIGHTED_EFF_PCT"] = (agg["total_norm_sec"] / agg["total_actual_sec"]) * 100.0

    eff_observed = agg.pivot(
        index="OP_ID", columns="PRODUCT_NUMBER", values="WEIGHTED_EFF_PCT"
    ).reindex(index=all_operators, columns=all_products)

    constraint_mat = eff_observed.notna().astype(int)
    eff_filled = eff_observed.fillna(default_efficiency)

    # shortcut: 48h window sum as proxy for consecutive hours, upgrade if shift-sequence logs exist
    max_dt = df_clean["BOOKING_END_DT"].max()
    if pd.isna(max_dt):
        recent_df = df_clean.iloc[0:0]
    else:
        recent_cutoff = max_dt - np.timedelta64(48, "h")
        recent_df = df_clean[df_clean["BOOKING_START_DT"] >= recent_cutoff]

    recent_hours = (
        recent_df.groupby(["OP_ID", "PRODUCT_NUMBER"], as_index=False)["NE_TIME_SEC"]
        .sum()
        .assign(HOURS=lambda d: np.minimum(d["NE_TIME_SEC"] / 3600.0, 16.0))
        .pivot(index="OP_ID", columns="PRODUCT_NUMBER", values="HOURS")
        .reindex(index=all_operators, columns=all_products)
        .fillna(0.0)
    )

    eff_filled.index.name = "OP_ID"
    eff_observed.index.name = "OP_ID"
    constraint_mat.index.name = "OP_ID"
    recent_hours.index.name = "OP_ID"

    return eff_filled, eff_observed, constraint_mat, recent_hours


def run_preprocessing_pipeline(
    raw_csv_path: Path = RAW_CSV_PATH,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> Dict:
    """Menjalankan seluruh pipeline pembersihan data dan menyimpan hasilnya ke disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df_raw = load_raw_booking_data(raw_csv_path)
    all_operators = sorted(df_raw["OP_ID"].dropna().astype(int).unique().tolist())
    all_products = sorted(df_raw["PRODUCT_NUMBER"].dropna().astype(str).unique().tolist())

    df_clean, summary = clean_booking_data(df_raw)
    eff_filled, eff_observed, constraint_mat, monotony_hours = build_matrices(
        df_clean, all_operators, all_products
    )

    # Tambahkan metrik matriks ke ringkasan
    n_qualified = int(constraint_mat.values.sum())
    n_total_cells = int(constraint_mat.size)
    summary["matrix_shape"] = [int(eff_filled.shape[0]), int(eff_filled.shape[1])]
    summary["qualified_pairs_count"] = n_qualified
    summary["matrix_density_pct"] = (
        round(n_qualified / n_total_cells * 100.0, 2) if n_total_cells > 0 else 0.0
    )
    summary["operators_per_product"] = {
        col: int(constraint_mat[col].sum()) for col in constraint_mat.columns
    }
    if len(df_clean) > 0:
        pair_counts = df_clean.groupby(["OP_ID", "PRODUCT_NUMBER"]).size()
        summary["competency_depth_diagnostics"] = {
            "pairs_with_1_record": int((pair_counts == 1).sum()),
            "pairs_with_ge_2_records": int((pair_counts >= 2).sum()),
            "pairs_with_ge_5_records": int((pair_counts >= 5).sum()),
            "median_records_per_qualified_pair": round(float(pair_counts.median()), 2),
        }
    else:
        summary["competency_depth_diagnostics"] = {
            "pairs_with_1_record": 0,
            "pairs_with_ge_2_records": 0,
            "pairs_with_ge_5_records": 0,
            "median_records_per_qualified_pair": None,
        }

    # Simpan berkas hasil
    df_clean.to_csv(output_dir / "cleaned_booking_data.csv", index=False)
    eff_filled.round(4).to_csv(output_dir / "efficiency_matrix_55x12.csv")
    eff_observed.round(4).to_csv(output_dir / "efficiency_matrix_observed_55x12.csv")
    constraint_mat.to_csv(output_dir / "constraint_matrix_55x12.csv")
    monotony_hours.round(4).to_csv(output_dir / "monotony_hours_55x12.csv")
    with open(output_dir / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "df_clean": df_clean,
        "eff_filled": eff_filled,
        "eff_observed": eff_observed,
        "constraint_mat": constraint_mat,
        "monotony_hours": monotony_hours,
        "summary": summary,
    }


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print(json.dumps(result["summary"], indent=2))
