"""Unit tests untuk modul pra-pemrosesan data industri (Anggota 1)."""

import numpy as np

from src.config import RAW_CSV_PATH
from src.data_preprocessing import (
    build_matrices,
    clean_booking_data,
    load_raw_booking_data,
    run_preprocessing_pipeline,
)


def test_raw_csv_loads_with_expected_dimensions():
    df_raw = load_raw_booking_data(RAW_CSV_PATH)
    assert len(df_raw) == 2085
    assert df_raw["OP_ID"].nunique() == 55
    assert df_raw["PRODUCT_NUMBER"].nunique() == 12


def test_cleaning_removes_invalid_and_extreme_outliers():
    df_raw = load_raw_booking_data(RAW_CSV_PATH)
    df_clean, summary = clean_booking_data(df_raw)

    assert len(df_clean) > 0
    assert (df_clean["COUNT"] > 0).all()
    assert (df_clean["NE_TIME_SEC"] > 0).all()
    assert (df_clean["EFFICIENCY_PCT"] >= 10.0).all()
    assert (df_clean["EFFICIENCY_PCT"] <= 200.0).all()
    assert summary["n_raw_rows"] == 2085
    assert summary["n_clean_rows"] == len(df_clean)


def test_matrices_shape_55x12_and_valid_ranges():
    df_raw = load_raw_booking_data(RAW_CSV_PATH)
    all_ops = sorted(df_raw["OP_ID"].dropna().astype(int).unique().tolist())
    all_prods = sorted(df_raw["PRODUCT_NUMBER"].dropna().astype(str).unique().tolist())
    df_clean, _ = clean_booking_data(df_raw)
    eff_filled, eff_obs, cons, mono = build_matrices(df_clean, all_ops, all_prods)

    assert eff_filled.shape == (55, 12)
    assert eff_obs.shape == (55, 12)
    assert cons.shape == (55, 12)
    assert mono.shape == (55, 12)

    # Pasangan tak teramati harus terisi default 70.0%
    unobserved = eff_obs.isna().values
    assert np.allclose(eff_filled.values[unobserved], 70.0)
    assert set(np.unique(cons.values)).issubset({0, 1})
    assert (mono.values >= 0.0).all() and (mono.values <= 16.0).all()


def test_pipeline_creates_processed_artifacts(tmp_path):
    res = run_preprocessing_pipeline(RAW_CSV_PATH, output_dir=tmp_path)
    assert (tmp_path / "efficiency_matrix_55x12.csv").exists()
    assert (tmp_path / "constraint_matrix_55x12.csv").exists()
    assert (tmp_path / "cleaning_summary.json").exists()
    assert res["summary"]["matrix_shape"] == [55, 12]
