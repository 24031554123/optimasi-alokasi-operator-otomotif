# Optimasi Alokasi Tugas Operator pada Lingkungan Manufaktur Otomotif Menggunakan Algoritma Hungarian dan Perbandingan dengan Algoritma Genetika

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Teknik Optimasi** — Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya (UNESA), Tahun Akademik 2026/2027.

Proyek ini merupakan **replikasi dan verifikasi komputasional** atas artikel ilmiah bereputasi (Scopus Q2):

> Lakatos, G., Vámos, B. Z., Aupek, I., & Andó, M. (2025). *Organization of the Optimal Shift Start in an Automotive Environment*. **Computation**, 13(8), 181. https://doi.org/10.3390/computation13080181

---

## Ringkasan Temuan Utama

1. **Pembersihan Data Industri (`operator_booking_data.csv`)**:
   - Dari **2.085** catatan produksi mentah, sebanyak **2.031 baris (97,41%)** lolos penyaringan anomali (`COUNT` kosong/non-positif, `NE_TIME_SEC <= 0`, serta kesalahan *batch-logging* efisiensi di luar `[10%, 200%]`). Diagnostik ekor distribusi sebelum pemotongan menunjukkan `p95 = 137,14%`, `p99 = 412,69%`, dan `max = 2.093,02%` (41 baris `> 200%`, 28 baris `> 300%`, 0 baris `< 10%`).
   - Dihasilkan matriks efisiensi berbobot norma (*norm-weighted*) berukuran **55 operator × 12 produk** beserta matriks kompetensi biner dengan kepadatan **29,24%** (193 pasangan terlatih; median kedalaman **6,0 catatan/pasangan**, 178/193 memiliki $\ge 2$ catatan, dan 15/193 pasangan hanya memiliki 1 catatan; pasangan tak teramati diisi nilai default makalah **70,0%**).
   - Teridentifikasi kerentanan *single point of failure* pada produk **`ATY0048`** (hanya 1 operator kompeten: `10732`), serta produk `ATY0043` dan `ATY0047` (masing-masing hanya 2 operator kompeten).

2. **Validasi 100% Eksak & Replikasi Skenario A–F**:
   - Implementasi **Algoritma Hungarian 6 langkah *from scratch*** dan varian cepat **$O(n^3)$ (*shortest augmenting path*)** cocok eksak (`max_abs_diff = 0.0`) dengan `scipy.optimize.linear_sum_assignment` dan model **MILP (PuLP)** pada seluruh 11 skenario uji (termasuk verifikasi langsung Figure 11 → Figure 12 dengan total biaya **121,10** serta 240 instans acak $n = 10\text{--}80$).
   - Pada data industri riil **55 × 12 (Skenario F)**, seluruh 12 produk teralokasi dengan **0 pelanggaran kompetensi** dan rata-rata efisiensi aktual **111,69%**.

3. **Verifikasi Kritis Aturan Makalah**:
   - **Penalti 10.000 vs Kendala Keras MILP**: Pada 3 skenario tak layak (*infeasible*, termasuk absennya operator tunggal `ATY0048`), metode penalti 10.000 pada Hungarian tetap mengembalikan status *Optimal* secara diam-diam dengan 1 pelanggaran regulasi (`cost > 10.000`), sedangkan MILP berkendala keras melaporkan **`Infeasible`** secara eksplisit.
   - **Pengelompokan ±1% & Perturbasi Acak $U(-0.5, 0.5)$ (30 Seed)**: Meningkatkan keragaman jadwal pada Skenario A dari **1/30** menjadi **17/30 jadwal unik** (rata-rata 4,27 operator berotasi per shift; 2,20 operator unik per produk) dengan degradasi efisiensi nyata **0,000%** akibat keberadaan solusi optimum alternatif (degenerasi); pada data riil Skenario F (55 × 12), seluruh 30 seed tetap stabil pada **1/30 jadwal unik** (degradasi **0,000%**) karena margin sensitivitas minimum ($\Delta^+ = 3{,}22$) melampaui amplitudo perturbasi.
   - **Monotonisitas**: Penurunan efisiensi 110% → 82% setelah 16 jam (Skenario D) memindahkan Operator 1 dari Produk A ke Produk J; titik ambang pergeseran (*switching threshold*) tepat pada **10,0 jam**.
   - **Audit Minor Makalah**: Ditemukan salah cetak pada Figure 14 hal. 13 sel `(OPERATOR 10', A)` tertulis `11.1` (seharusnya $\approx 111.1$), serta klarifikasi tanda $\le 1$ pada Persamaan (2) hal. 10 yang berlaku untuk matriks persegi panjang sebelum *padding*.

4. **Perbandingan Hungarian vs Algoritma Genetika (Skala $n = 10\text{--}80$, 30 Seed & Uji Anggaran Berskala)**:
   - Pada *Assignment Problem*, operator **PMX** unggul signifikan secara statistik dibanding **OX** untuk $n \ge 30$ setelah koreksi *multiple testing* Holm–Bonferroni ($p_{\text{Holm}} \le 0{,}0371$, dengan $p_{\text{Holm}} = 1{,}49 \times 10^{-8}$ dan *effect size* rank-biserial $r_{rb} = 1{,}000$ untuk $n \ge 60$) karena PMX mempertahankan **posisi absolut** gen $\pi[i]=j$.
   - Pada data riil *sparse* 55 × 12 dengan representasi **$k$-permutasi kompak** (tanpa *padding* 43 kolom *dummy*), `GA-OX Penalti Murni` mencatat gap **5,17%** (203,47 ms), `GA-PMX Penalti Murni` **4,67%** (187,92 ms), sedangkan **`GA-PMX + Feasibility Repair`** (287,70 ms) maupun **`GA-PMX + Cost-Guided Swap Repair (Memetic)`** (276,37 ms) mencapai solusi eksak optimal (**0,00% gap**, **0 pelanggaran di 5/5 run**).
   - Pada skala tenaga kerja industri ($n = 50\text{--}80$), metode eksak Hungarian tetap jauh lebih unggul baik dari sisi akurasi (**0,00% gap**) maupun waktu komputasi: **2,96–9,99 ms** pada `Hungarian O(n^3)` Python (2–3× lebih cepat dibanding 6-Step **9,04–17,97 ms**) dan **0,10–0,25 ms** di SciPy, dibanding GA-PMX **251,51–378,36 ms** dengan gap **174,81%–816,92%** pada anggaran 200 generasi ($p_{\text{Holm}} = 7{,}45 \times 10^{-9}$).
   - **Uji Keadilan Anggaran Berskala (Eksperimen 4B, `GA-PMX pop=150, gen=10*n`, 10 seed)**: Bahkan ketika diberi anggaran 30.000–90.000 evaluasi (**270–530× lebih lambat** daripada `Hungarian O(n^3)`), gap GA-PMX masih **16,13%** ($n=20$), **70,94%** ($n=40$), dan **165,01%** ($n=60$).

5. **Dualitas Kuat & Analisis Sensitivitas**:
   - Potensial dual $(u_i, v_j)$ dari Hungarian *from scratch* dan Relaksasi LP PuLP pada Skenario A dan F memenuhi *Dual Feasibility*, *Complementary Slackness*, dan *Strong Duality* dengan gap $\le 5 \times 10^{-12}$.
   - Pada data riil 55 × 12, pasangan paling sensitif adalah Operator `11114 → C` ($\Delta^+ = 3{,}22$) dan paling kritis adalah Operator `10732 → ATY0048` ($\Delta^+ = \infty$, *single point of failure* tanpa operator pengganti layak).

---

## Struktur Repositori

```text
optimasi-alokasi-operator-otomotif/
├── .github/workflows/ci.yml               # GitHub Actions CI untuk pytest otomatis
├── pyproject.toml                         # Metadata paket & konfigurasi pytest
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
│   ├── hungarian_scratch.py               # [Anggota 2] Hungarian 6 langkah & O(n^3) + dual
│   ├── scenarios.py                       # [Anggota 2] Definisi Skenario A–F & Figure 10–12
│   ├── genetic_algorithm.py               # [Anggota 3] GA from scratch (OX/PMX, k-perm, repair)
│   └── sensitivity_duality.py             # [Anggota 3] Dualitas kuat, reduced cost, sensitivitas
├── experiments/
│   ├── exp1_validation_scenarios.py       # [Anggota 2] Validasi 3 solver & replikasi A–F
│   ├── exp2_paper_verification.py         # [Anggota 2] Verifikasi penalti, grouping, perturbasi, mono
│   ├── exp3_ga_tuning.py                  # [Anggota 3] Penyetelan GA & ablasi 4 varian pada 55x12
│   ├── exp4_benchmark_scaling.py          # [Anggota 1] Benchmark n=10..80 (30 seed, Holm, fair budget)
│   ├── exp5_sensitivity_duality.py        # [Anggota 3] Potensial dual & sensitivitas monotonisitas
│   └── generate_plots.py                  # [Anggota 3] 6 grafik publikasi 300 DPI
├── tests/
│   ├── test_data_preprocessing.py         # Unit test pembersihan, diagnostik & matriks 55x12
│   ├── test_hungarian.py                  # Unit test Hungarian 6-step & O(n^3) vs SciPy & dualitas
│   ├── test_milp_and_ga.py                # Unit test MILP, LP dual, & GA (persegi + k-permutasi)
│   └── test_sensitivity_and_cost.py       # Unit test transformasi biaya, sensitivitas & statistik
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

### 2. Menjalankan Unit Test (31 Tes)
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

---

## Batasan Penelitian & *Threats to Validity*

1. **Proxy Monotonisitas Jendela 48 Jam (`src/data_preprocessing.py`)**:
   - Dataset mentah `operator_booking_data.csv` tidak menyimpan urutan *shift* berkesinambungan secara eksplisit; oleh karena itu, jam monotonisitas diaproksimasi menggunakan akumulasi `NE_TIME_SEC` dalam jendela 48 jam terakhir (dibatasi maksimal 16 jam). Pendekatan ini dapat melebih-lebihkan efek kelelahan apabila dua pencatatan terpisah jeda istirahat antar-*shift* yang panjang.
2. **Asumsi Kompetensi Biner dari Histori Log (`constraint_mat`)**:
   - Pasangan operator–produk dianggap kompeten (`1`) jika pernah memiliki minimal 1 catatan produksi valid, dan terlarang (`0`) jika belum pernah tercatat. Diagnostik kedalaman menunjukkan **15 dari 193 pasangan kompeten (7,77%)** hanya ditopang 1 catatan histori (meskipun 178 pasangan memiliki $\ge 2$ catatan dan mediannya 6,0 catatan). Di lingkungan pabrik nyata, matriks ini sebaiknya divalidasi silang dengan sertifikasi pelatihan HR.
3. **Ambang Batas *Outlier* Efisiensi `[10%, 200%]`**:
   - Pemotongan pada batas `200%` menyaring 41 dari 2.072 baris valid dasar (`1,98%`), di mana **28 baris bernilai `> 300%`** hingga `max = 2.093,02%` (`p95 = 137,14%`, `p99 = 412,69%`), yang kuat mengindikasikan kesalahan *batch-logging*. Namun, 13 baris pada rentang `(200%, 300%]` berpotensi memuat kombinasi error pencatatan ringan maupun performa ekstrem yang terpotong keras (*hard cutoff*).
4. **Pembedaan GA Murni vs *Memetic GA* (*Cost-Guided Swap Repair*)**:
   - Operator repair yang memilih pertukaran berdasarkan `delta_cost` terendah (`repair_cost_guided=True`) secara metodologis merupakan *Memetic Algorithm* (GA + pencarian lokal rakus). Oleh karena itu, Eksperimen 3B memisahkannya secara eksplisit dari *Pure Feasibility Repair* (`repair_cost_guided=False`) dan GA penalti murni agar evaluasi adil dan bebas bias.
