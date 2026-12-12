# Optimasi Alokasi Tugas Operator pada Lingkungan Manufaktur Otomotif Menggunakan Algoritma Hungarian dan Perbandingan dengan Algoritma Genetika

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Teknik Optimasi** — Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya (UNESA), Tahun Akademik 2026/2027.

Proyek ini merupakan **replikasi dan verifikasi komputasional** atas artikel ilmiah bereputasi (Scopus Q2):

> Lakatos, G., Vámos, B. Z., Aupek, I., & Andó, M. (2025). *Organization of the Optimal Shift Start in an Automotive Environment*. **Computation**, 13(8), 181. https://doi.org/10.3390/computation13080181

---

## Ringkasan Temuan Utama

1. **Pembersihan Data Industri (`operator_booking_data.csv`)**:
   - Dari **2.085** catatan produksi mentah, sebanyak **2.031 baris (97,41%)** lolos penyaringan anomali (`COUNT` kosong/non-positif, `NE_TIME_SEC <= 0`, serta kesalahan *batch-logging* efisiensi di luar `[10%, 200%]`).
   - Dihasilkan matriks efisiensi berbobot norma (*norm-weighted*) berukuran **55 operator × 12 produk** beserta matriks kompetensi biner dengan kepadatan **29,24%** (193 pasangan terlatih; pasangan tak teramati diisi nilai default makalah **70,0%**).
   - Teridentifikasi kerentanan *single point of failure* pada produk **`ATY0048`** (hanya 1 operator kompeten: `10732`), serta produk `ATY0043` dan `ATY0047` (masing-masing hanya 2 operator kompeten).

2. **Validasi 100% Eksak & Replikasi Skenario A–F**:
   - Implementasi **Algoritma Hungarian 6 langkah *from scratch*** cocok eksak (`max_abs_diff = 0.0`) dengan `scipy.optimize.linear_sum_assignment` dan model **MILP (PuLP)** pada seluruh 11 skenario uji (termasuk verifikasi langsung Figure 11 → Figure 12 dengan total biaya **121,10** serta 240 instans acak $n = 10\text{--}80$).
   - Pada data industri riil **55 × 12 (Skenario F)**, seluruh 12 produk teralokasi dengan **0 pelanggaran kompetensi** dan rata-rata efisiensi aktual **111,69%**.

3. **Verifikasi Kritis Aturan Makalah**:
   - **Penalti 10.000 vs Kendala Keras MILP**: Pada 3 skenario tak layak (*infeasible*, termasuk absennya operator tunggal `ATY0048`), metode penalti 10.000 pada Hungarian tetap mengembalikan status *Optimal* secara diam-diam dengan 1 pelanggaran regulasi (`cost > 10.000`), sedangkan MILP berkendala keras melaporkan **`Infeasible`** secara eksplisit.
   - **Pengelompokan ±1% & Perturbasi Acak $U(-0.5, 0.5)$ (30 Seed)**: Meningkatkan keragaman jadwal pada Skenario A dari **1/30** menjadi **17/30 jadwal unik** (rata-rata 4,27 operator berotasi per shift) dengan degradasi efisiensi nyata **0,000%** akibat keberadaan solusi optimum alternatif (degenerasi); pada data riil Skenario F (55 × 12), seluruh 30 seed tetap stabil pada **1/30 jadwal unik** (degradasi **0,000%**) karena margin sensitivitas minimum ($\Delta^+ = 3{,}22$) melampaui amplitudo perturbasi.
   - **Monotonisitas**: Penurunan efisiensi 110% → 82% setelah 16 jam (Skenario D) memindahkan Operator 1 dari Produk A ke Produk J; titik ambang pergeseran (*switching threshold*) tepat pada **10,0 jam**.
   - **Audit Minor Makalah**: Ditemukan salah cetak pada Figure 14 hal. 13 sel `(OPERATOR 10', A)` tertulis `11.1` (seharusnya $\approx 111.1$), serta klarifikasi tanda $\le 1$ pada Persamaan (2) hal. 10 yang berlaku untuk matriks persegi panjang sebelum *padding*.

4. **Perbandingan Hungarian vs Algoritma Genetika (Skala $n = 10\text{--}80$, 30 Seed)**:
   - Pada *Assignment Problem*, operator **PMX** unggul signifikan secara statistik dibanding **OX** ($p < 0{,}02$ untuk seluruh $n \ge 20$ dan $p = 1{,}86 \times 10^{-9}$ untuk $n \ge 50$, uji Wilcoxon) karena PMX mempertahankan **posisi absolut** gen $\pi[i]=j$.
   - Pada data riil *sparse* 55 × 12, GA penalti murni mencapai 5/5 run bebas pelanggaran dengan gap rata-rata **8,93%**, sedangkan **GA + Swap Repair** mencapai solusi eksak optimal (**0,00% gap**, **0 pelanggaran di 5/5 run**).
   - Pada skala tenaga kerja industri ($n = 50\text{--}80$), metode eksak Hungarian tetap jauh lebih unggul baik dari sisi akurasi (**0,00% gap**) maupun waktu komputasi (**8,5–14,3 ms** di Python *from scratch* dan **0,10–0,21 ms** di SciPy, dibanding GA PMX **243–308 ms** dengan gap 137,6%–646,1% pada anggaran 200 generasi; $p = 9{,}31 \times 10^{-10}$).

5. **Dualitas Kuat & Analisis Sensitivitas**:
   - Potensial dual $(u_i, v_j)$ dari Hungarian *from scratch* dan Relaksasi LP PuLP pada Skenario A dan F memenuhi *Dual Feasibility*, *Complementary Slackness*, dan *Strong Duality* dengan gap $\le 5 \times 10^{-12}$.
   - Pada data riil 55 × 12, pasangan paling sensitif adalah Operator `11114 → C` ($\Delta^+ = 3{,}22$) dan paling kritis adalah Operator `10732 → ATY0048` ($\Delta^+ = \infty$, *single point of failure* tanpa operator pengganti layak).

---

## Struktur Repositori

```text
optimasi-alokasi-operator-otomotif/
├── README.md
├── requirements.txt
├── pytest.ini
├── run_all.py                             # Reproduksi satu-klik seluruh eksperimen & grafik
├── app_streamlit.py                       # Dasbor interaktif Streamlit (demo presentasi)
├── data/
│   ├── raw/
│   │   └── operator_booking_data.csv      # Dataset asli (2.085 baris, 55 operator, 12 produk)
│   └── processed/                         # Matriks 55x12 hasil pembersihan & ringkasan JSON
├── src/
│   ├── config.py                          # Konstanta global & GLOBAL_SEED = 42
│   ├── data_preprocessing.py              # [Anggota 1] Pembersihan data & matriks 55x12
│   ├── cost_matrix.py                     # [Anggota 1/2] Aturan Tabel 1 makalah
│   ├── milp_model.py                      # [Anggota 1] Model MILP & Relaksasi LP Dual (PuLP)
│   ├── hungarian_scratch.py               # [Anggota 2] Hungarian 6 langkah from scratch + dual
│   ├── scenarios.py                       # [Anggota 2] Definisi Skenario A–F & Figure 10–12
│   ├── genetic_algorithm.py               # [Anggota 3] GA from scratch (OX/PMX, swap, repair)
│   └── sensitivity_duality.py             # [Anggota 3] Dualitas kuat, reduced cost, sensitivitas
├── experiments/
│   ├── exp1_validation_scenarios.py       # [Anggota 2] Validasi 3 solver & replikasi A–F
│   ├── exp2_paper_verification.py         # [Anggota 2] Verifikasi penalti, grouping, perturbasi, mono
│   ├── exp3_ga_tuning.py                  # [Anggota 3] Penyetelan GA & ablasi swap-repair 55x12
│   ├── exp4_benchmark_scaling.py          # [Anggota 1] Benchmark n=10..80 (30 seed + Wilcoxon)
│   ├── exp5_sensitivity_duality.py        # [Anggota 3] Potensial dual & sensitivitas monotonisitas
│   └── generate_plots.py                  # [Anggota 3] 6 grafik publikasi 300 DPI
├── tests/
│   ├── test_data_preprocessing.py         # Unit test pembersihan & matriks 55x12
│   ├── test_hungarian.py                  # Unit test Hungarian 6 langkah vs SciPy & Figure 11–12
│   ├── test_milp_and_ga.py                # Unit test MILP, LP dual, & operator GA
│   └── test_sensitivity_and_cost.py       # Unit test transformasi biaya & sensitivitas
├── notebooks/
│   ├── create_notebook.py
│   └── eksplorasi_dan_eksperimen.ipynb    # Notebook mandiri & reproducible
└── results/
    ├── tables/                            # Seluruh tabel CSV & ringkasan JSON
    └── figures/                           # 6 grafik PNG (300 DPI) untuk Laporan & Salindia
```

---

## Cara Menjalankan & Reproduksi

### 1. Instalasi Dependensi
Disarankan menggunakan Python 3.10–3.13:
```bash
pip install -r requirements.txt
```
*(Catatan: `pulp>=2.9,<4.0` dipin agar solver CBC terbundel otomatis tanpa instalasi biner eksternal.)*

### 2. Menjalankan Unit Test (28 Tes)
```bash
pytest -v
```

### 3. Mereproduksi Seluruh Pipeline Eksperimen & Grafik (Fixed Seed = 42)
```bash
python run_all.py
```
Seluruh tabel hasil tersimpan di `results/tables/` dan 6 grafik 300 DPI tersimpan di `results/figures/`.

### 4. Menjalankan Dasbor Interaktif Streamlit (Untuk Demonstrasi Presentasi)
```bash
streamlit run app_streamlit.py
```

---

## Pembagian Peran Tim

| Peran | Tanggung Jawab Teknis Utama | Modul & Eksperimen Terkait |
| :--- | :--- | :--- |
| **Anggota 1** *(Data, Model & Benchmark)* | Pembersihan data & matriks 55×12, formulasi matematis & model MILP di PuLP, benchmark skala $n=10\text{--}80$ (30 seed + uji statistik) | `src/data_preprocessing.py`, `src/milp_model.py`, `experiments/exp4_benchmark_scaling.py` |
| **Anggota 2** *(Hungarian & Verifikasi)* | Hungarian 6 langkah *from scratch* + unit test, validasi terhadap SciPy & MILP, replikasi Skenario A–F, verifikasi penalti 10.000 vs kendala keras, pengelompokan ±1%, perturbasi, monotonisitas, manajemen repo GitHub | `src/hungarian_scratch.py`, `src/cost_matrix.py`, `src/scenarios.py`, `tests/test_hungarian.py`, `experiments/exp1_validation_scenarios.py`, `experiments/exp2_paper_verification.py` |
| **Anggota 3** *(GA & Visualisasi)* | GA *from scratch* (OX/PMX, mutasi swap, elitisme, swap-repair), penyetelan hiperparameter & konvergensi, analisis dualitas/sensitivitas, 6 grafik publikasi 300 DPI, dasbor demo | `src/genetic_algorithm.py`, `src/sensitivity_duality.py`, `experiments/exp3_ga_tuning.py`, `experiments/exp5_sensitivity_duality.py`, `experiments/generate_plots.py`, `app_streamlit.py` |
