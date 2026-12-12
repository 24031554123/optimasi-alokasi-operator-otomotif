"""Skrip pembangun Jupyter Notebook mandiri (`notebooks/eksplorasi_dan_eksperimen.ipynb`).

Memastikan notebook bersifat reproducible, terdokumentasi rapi dalam bahasa Indonesia
akademik, dan menampilkan seluruh tahapan: pembersihan data 55x12, formulasi MILP,
Hungarian 6 langkah from scratch, Algoritma Genetika, verifikasi makalah, benchmark
n=10..80, serta analisis dualitas & sensitivitas.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Optimasi Alokasi Tugas Operator pada Lingkungan Manufaktur Otomotif
## Replikasi & Verifikasi Komputasional: Algoritma Hungarian vs MILP vs Algoritma Genetika

**Rujukan Utama:** Lakatos, G., Vámos, B. Z., Aupek, I., & Andó, M. (2025). *Organization of the Optimal Shift Start in an Automotive Environment*. **Computation**, 13(8), 181. https://doi.org/10.3390/computation13080181

Notebook ini dirancang **mandiri dan reproducible** (dengan `GLOBAL_SEED = 42`) untuk memverifikasi seluruh tahapan komputasional proyek UAS Mata Kuliah Teknik Optimasi (S1 Sains Data, UNESA):
1. Pra-pemrosesan data industri `operator_booking_data.csv` menjadi matriks efisiensi & kompetensi **55 × 12** (Anggota 1).
2. Formulasi matematis & model MILP eksak di **PuLP** (Anggota 1).
3. Implementasi **Algoritma Hungarian (Kuhn–Munkres) 6 langkah *from scratch*** beserta validasi terhadap `scipy.optimize.linear_sum_assignment` & replikasi Skenario A–F (Anggota 2).
4. Verifikasi kritis aturan makalah: penalti 10.000 vs kendala keras, pengelompokan ±1%, perturbasi acak, dan monotonisitas (Anggota 2).
5. Implementasi **Algoritma Genetika (GA) *from scratch*** (permutasi, OX/PMX, mutasi swap, elitisme, swap-repair) dan penyetelan parameter (Anggota 3).
6. Benchmark penskalaan ($n = 10\\text{--}80$, 30 seed, uji Wilcoxon) (Anggota 1).
7. Analisis dualitas kuat (potensial dual $u_i, v_j$) & sensitivitas monotonisitas serta visualisasi hasil (Anggota 3).
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

from src.config import GLOBAL_SEED, DATA_PROCESSED_DIR, TABLES_DIR, FIGURES_DIR
from src.data_preprocessing import run_preprocessing_pipeline
from src.cost_matrix import build_cost_matrix
from src.hungarian_scratch import hungarian_solve
from src.milp_model import solve_assignment_milp, solve_assignment_lp_duals
from src.genetic_algorithm import genetic_algorithm_solve
from src.scenarios import FIGURE_11_COST_MATRIX, get_scenario_f_real_data

print("Project root:", PROJECT_ROOT)
print("Global seed:", GLOBAL_SEED)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Pra-pemrosesan Data Industri (`operator_booking_data.csv` → Matriks 55 × 12)
Dataset asli memiliki 2.085 catatan produksi dari 55 operator pada 12 produk. Pembersihan menyaring `COUNT` kosong/non-positif, `NE_TIME_SEC <= 0`, serta anomali *batch-logging* ekstrem (efisiensi > 200% atau < 10%). Agregasi dilakukan dengan **efisiensi berbobot norma**:
$$H_{ij} = \\frac{\\sum_{b \\in \\mathcal{B}_{ij}} (\\text{COUNT}_b \\times \\text{CYCLE}_b)}{\\sum_{b \\in \\mathcal{B}_{ij}} \\text{NE\\_TIME\\_SEC}_b} \\times 100\\%$$
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """prep_res = run_preprocessing_pipeline()
print(json.dumps(prep_res["summary"], indent=2))
display(prep_res["eff_filled"].head(10).round(2))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Validasi Algoritma Hungarian 6 Langkah (*From Scratch*) vs SciPy vs MILP & Replikasi Skenario A–F
Menampilkan hasil validasi lintas seluruh skenario makalah serta kecocokan langsung terhadap Figure 11 → Figure 12.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """df_exp1 = pd.read_csv(TABLES_DIR / "exp1_validation_scenarios.csv")
display(df_exp1[["scenario", "shape_real", "hungarian_cost", "scipy_cost", "milp_cost", "exact_match_all_3", "real_assigned_eff_mean", "notes"]])

print("\\nPenugasan Optimal pada Data Industri Riil 55x12 (Skenario F):")
display(pd.read_csv(TABLES_DIR / "exp1_scenario_f_assignments.csv"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Verifikasi Kritis Aturan Makalah
Menguji:
- **Penalti 10.000 vs Kendala Keras MILP** pada kasus layak dan tak layak (*infeasible*).
- **Pengelompokan ±1% & Perturbasi Acak $U(-0.5, 0.5)$** pada 30 seed (trade-off keragaman rotasi vs degradasi efisiensi).
- **Monotonisitas & Audit Minor Makalah**.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print("A. Penalti 10.000 vs Kendala Keras MILP:")
display(pd.read_csv(TABLES_DIR / "exp2_penalty_vs_hard.csv"))

print("B. Dampak Pengelompokan ±1% & Perturbasi Acak (30 Seed):")
display(pd.read_csv(TABLES_DIR / "exp2_grouping_perturbation_impact.csv"))

with open(TABLES_DIR / "exp2_verification_summary.json", encoding="utf-8") as f:
    audit = json.load(f)
print("C. Catatan Audit Makalah:")
for note in audit["paper_audit_notes"]:
    print(" -", note)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Penyetelan Hiperparameter GA & Benchmark Penskalaan ($n = 10\\text{--}80$, 30 Seed)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print("Top 8 Konfigurasi Penyetelan GA (10x10):")
display(pd.read_csv(TABLES_DIR / "exp3_ga_tuning_grid.csv").head(8))

print("Ablasi Swap-Repair pada Data Industri Riil 55x12:")
display(pd.read_csv(TABLES_DIR / "exp3_ga_repair_ablation_real55x12.csv"))

print("Ringkasan Benchmark Skala n = 10–80 (30 Seed + Uji Wilcoxon):")
display(pd.read_csv(TABLES_DIR / "exp4_benchmark_summary.csv"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Analisis Dualitas Kuat (Potensial Dual) & Sensitivitas
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """with open(TABLES_DIR / "exp5_duality_summary.json", encoding="utf-8") as f:
    dual_sum = json.load(f)
print("Verifikasi Dualitas Kuat Skenario A (Hungarian):", dual_sum["scenario_a_hungarian_duality"])
print("Verifikasi Dualitas Kuat Skenario A (LP Relax): ", dual_sum["scenario_a_lp_relaxation_duality"])
print("Titik ambang pergeseran monotonisitas Op 1 - Produk A:", dual_sum["monotonicity_switch_hour_op1_prodA"], "jam")

print("\\nTabel Sensitivitas & Potensial Dual (Skenario A):")
display(pd.read_csv(TABLES_DIR / "exp5_sensitivity_scenario_a.csv"))

print("\\nTabel Sensitivitas Data Industri Riil 55x12 (12 Produk Nyata):")
display(pd.read_csv(TABLES_DIR / "exp5_sensitivity_scenario_f_real.csv"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Visualisasi Hasil Eksperimen (300 DPI)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """for img_path in sorted(FIGURES_DIR.glob("*.png")):
    print(f"--- {img_path.name} ---")
    display(Image(filename=str(img_path), width=850))
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    out_path = Path(__file__).resolve().parent / "eksplorasi_dan_eksperimen.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Notebook dibuat:", out_path)
    return out_path


if __name__ == "__main__":
    build_notebook()
