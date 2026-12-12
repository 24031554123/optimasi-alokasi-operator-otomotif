"""Skrip orkestrator satu-klik untuk mereproduksi seluruh pipeline proyek.

Menjalankan secara berurutan:
1. Pra-pemrosesan data industri (`operator_booking_data.csv` -> matriks 55x12).
2. Eksperimen 1: Validasi Hungarian vs SciPy vs MILP & replikasi Skenario A–F.
3. Eksperimen 2: Verifikasi kritis (penalti 10.000 vs hard constraint, ±1% grouping,
   perturbasi acak, monotonisitas, dan audit makalah).
4. Eksperimen 3: Penyetelan hiperparameter GA & ablasi swap-repair pada data riil 55x12.
5. Eksperimen 4: Benchmark penskalaan n = 10–80 (30 seed + uji Wilcoxon).
6. Eksperimen 5: Analisis dualitas kuat (potensial dual) & sensitivitas.
7. Visualisasi seluruh 6 grafik 300 DPI ke `results/figures/`.
"""

from __future__ import annotations

import time

from experiments.exp1_validation_scenarios import run_exp1_validation
from experiments.exp2_paper_verification import run_exp2_verification
from experiments.exp3_ga_tuning import run_exp3_ga_tuning
from experiments.exp4_benchmark_scaling import run_exp4_benchmark
from experiments.exp5_sensitivity_duality import run_exp5_sensitivity_duality
from experiments.generate_plots import generate_all_plots
from src.data_preprocessing import run_preprocessing_pipeline


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 72)
    print("PIPELINE REPRODUKSI PROYEK UAS TEKNIK OPTIMASI")
    print("Optimasi Alokasi Tugas Operator Manufaktur Otomotif: Hungarian vs GA")
    print("=" * 72)

    print("\n[1/7] Pra-pemrosesan dataset industri 55 x 12...")
    run_preprocessing_pipeline()

    print("\n[2/7] Eksperimen 1: Validasi & Replikasi Skenario A–F...")
    run_exp1_validation()

    print("\n[3/7] Eksperimen 2: Verifikasi Kritis Aturan Makalah...")
    run_exp2_verification()

    print("\n[4/7] Eksperimen 3: Penyetelan Parameter GA & Konvergensi...")
    run_exp3_ga_tuning()

    print("\n[5/7] Eksperimen 4: Benchmark Skala n = 10–80 (30 Seed + Wilcoxon)...")
    run_exp4_benchmark()

    print("\n[6/7] Eksperimen 5: Analisis Dualitas & Sensitivitas...")
    run_exp5_sensitivity_duality()

    print("\n[7/7] Pembuatan 6 grafik publikasi 300 DPI...")
    generate_all_plots()

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print(f"SELESAI! Seluruh tabel & grafik berhasil direproduksi dalam {elapsed:.1f} detik.")
    print("=" * 72)


if __name__ == "__main__":
    main()
