"""Konfigurasi global dan konstanta eksperimen.

Mengacu pada makalah Lakatos et al. (2025),
'Organization of the Optimal Shift Start in an Automotive Environment',
Computation 2025, 13, 181.
"""

from pathlib import Path

# Direktori proyek
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

RAW_CSV_PATH = DATA_RAW_DIR / "operator_booking_data.csv"

# Seed reproduktibilitas global
GLOBAL_SEED = 42
BENCHMARK_SEEDS = list(range(42, 72))  # 30 seed deterministik

# Parameter domain sesuai makalah Lakatos et al. (2025)
DEFAULT_NEW_EFFICIENCY = 70.0       # Efisiensi default produk/operator baru (%)
FORBIDDEN_PENALTY_COST = 10_000.0   # Biaya penalti kendala matriks biner (0)
GROUPING_STEP = 3.0                 # Pengelompokan ±1% -> floor(H/3)*3
PERTURBATION_LOW = -0.5             # Batas bawah perturbasi acak seragam
PERTURBATION_HIGH = 0.5             # Batas atas perturbasi acak seragam

# Parameter fungsi monotonisitas (hal. 7 makalah)
MONOTONY_THRESHOLD_HOURS = 8.0      # Batas jam awal (shift 8 jam pertama)
MONOTONY_RATE_FIRST_8H = 1.0        # Penurunan 1% per jam untuk 0..8 jam
MONOTONY_RATE_AFTER_8H = 2.5        # Penurunan 2.5% per jam setelah 8 jam

# Parameter pembersihan anomali dataset industri
MIN_VALID_EFFICIENCY = 10.0         # Batas bawah wajar efisiensi (%)
MAX_VALID_EFFICIENCY = 200.0        # Batas atas wajar efisiensi (%) -> menyaring error logging
MIN_BOOKING_SECONDS = 30.0          # Durasi minimum wajar pencatatan (detik)
MAX_BOOKING_SECONDS = 36_000.0      # Durasi maksimum wajar (10 jam = 36.000 detik)
