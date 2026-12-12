"""Dasbor Interaktif Streamlit (Nilai Tambah Opsional untuk Demonstrasi Presentasi UAS).

Jalankan dari root proyek dengan perintah:
    streamlit run app_streamlit.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, GLOBAL_SEED, TABLES_DIR
from src.cost_matrix import build_cost_matrix
from src.data_preprocessing import run_preprocessing_pipeline
from src.genetic_algorithm import genetic_algorithm_solve
from src.hungarian_scratch import hungarian_solve
from src.milp_model import solve_assignment_milp
from src.scenarios import (
    FIGURE_10_EFFICIENCY,
    FIGURE_10_OPERATORS,
    FIGURE_10_PRODUCTS,
    get_scenario_a,
    get_scenario_b,
    get_scenario_c,
    get_scenario_d,
    get_scenario_e,
    get_scenario_f_real_data,
)
from src.sensitivity_duality import monotonicity_threshold_sweep

st.set_page_config(
    page_title="Optimasi Alokasi Operator Otomotif (Hungarian vs GA)",
    layout="wide",
)

st.title("Optimasi Alokasi Tugas Operator Manufaktur Otomotif")
st.caption(
    "Replikasi & Verifikasi Komputasional Lakatos et al. (2025) — "
    "Algoritma Hungarian (6 Langkah) vs MILP (PuLP) vs Algoritma Genetika"
)

@st.cache_data
def _run_cached_simulation(
    scenario_choice: str,
    use_grouping: bool,
    use_perturbation: bool,
    hard_milp: bool,
    seed_val: int,
    ga_pop: int,
    ga_gen: int,
    ga_mut: float,
    ga_cx: str,
    ga_repair: bool,
):
    sc_map = {
        "Scenario A (10x10 Dasar)": get_scenario_a,
        "Scenario B (10 Operator x 8 Produk)": get_scenario_b,
        "Scenario C (8 Operator x 10 Produk)": get_scenario_c,
        "Scenario D (10x10 + Monotonisitas)": get_scenario_d,
        "Scenario E (10x10 + Kendala Op1-E)": lambda: get_scenario_e(True),
        "Scenario F (Data Industri Riil 55x12)": get_scenario_f_real_data,
    }
    sc = sc_map[scenario_choice]()
    prep = build_cost_matrix(
        efficiency=sc["efficiency"],
        constraint=sc["constraint"],
        hours_worked=sc["hours_worked"],
        row_labels=sc["row_labels"],
        col_labels=sc["col_labels"],
        use_grouping=use_grouping,
        use_perturbation=use_perturbation,
        seed=int(seed_val),
    )

    res_h = hungarian_solve(prep.cost_matrix)
    c_real_sub = prep.cost_matrix[: prep.n_real_rows, : prep.n_real_cols]
    r_real_sub = prep.constraint_square[: prep.n_real_rows, : prep.n_real_cols]
    res_m = solve_assignment_milp(
        c_real_sub,
        constraint_matrix=r_real_sub,
        hard_constraints=hard_milp,
    )
    res_ga = genetic_algorithm_solve(
        c_real_sub,
        constraint_matrix=r_real_sub,
        pop_size=ga_pop,
        generations=ga_gen,
        mutation_rate=ga_mut,
        crossover_type=ga_cx,
        repair_forbidden=ga_repair,
        seed=int(seed_val),
    )

    real_pairs_h = prep.real_assignments(res_h.assignments)
    real_cost_h = float(sum(prep.cost_matrix[r, c] for r, c in real_pairs_h))
    df_assign = pd.DataFrame(
        [
            {
                "Operator": prep.row_labels[r],
                "Produk Ditugaskan": prep.col_labels[c],
                "Efisiensi Efektif (%)": round(float(prep.efficiency_after_rules[r, c]), 2),
                "Biaya c_ij": round(float(prep.cost_matrix[r, c]), 3),
                "Kompeten (R_ij)": int(prep.constraint_square[r, c]),
            }
            for r, c in sorted(real_pairs_h, key=lambda x: prep.col_labels[x[1]])
        ]
    )
    return {
        "real_cost_h": real_cost_h,
        "h_ms": res_h.solve_time_sec * 1000.0,
        "m_status": res_m.status,
        "m_ms": res_m.solve_time_sec * 1000.0,
        "ga_best_cost": res_ga.best_cost,
        "ga_violations": res_ga.forbidden_violations,
        "ga_best_hist": res_ga.best_cost_history,
        "ga_mean_hist": res_ga.mean_cost_history,
        "df_assign": df_assign,
    }


@st.cache_data
def _cached_mono_sweep() -> pd.DataFrame:
    return monotonicity_threshold_sweep(
        FIGURE_10_EFFICIENCY,
        target_op_idx=0,
        target_prod_idx=0,
        hours_grid=list(range(0, 21)),
        row_labels=FIGURE_10_OPERATORS,
        col_labels=FIGURE_10_PRODUCTS,
        base_hours=1.0,
    )


if not (DATA_PROCESSED_DIR / "efficiency_matrix_55x12.csv").exists():
    run_preprocessing_pipeline()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Simulator Alokasi Live",
        "2. Konvergensi GA vs Hungarian",
        "3. Dualitas & Sensitivitas",
        "4. Ringkasan Eksperimen & Grafik",
    ]
)

with tab1:
    st.subheader("Simulasi Interaktif Skenario A–F")
    col_cfg, col_res = st.columns([1, 2.2])

    with col_cfg:
        scenario_choice = st.selectbox(
            "Pilih Skenario",
            [
                "Scenario A (10x10 Dasar)",
                "Scenario B (10 Operator x 8 Produk)",
                "Scenario C (8 Operator x 10 Produk)",
                "Scenario D (10x10 + Monotonisitas)",
                "Scenario E (10x10 + Kendala Op1-E)",
                "Scenario F (Data Industri Riil 55x12)",
            ],
        )
        use_grouping = st.checkbox("Aktifkan Pengelompokan Efisiensi ±1% (floor(H/3)*3)", value=False)
        use_perturbation = st.checkbox("Aktifkan Perturbasi Acak U(-0.5, 0.5)", value=False)
        hard_milp = st.checkbox("Gunakan Kendala Keras pada MILP (vs Penalti 10.000)", value=True)
        seed_val = st.number_input("Seed Reproduktibilitas", min_value=1, max_value=9999, value=GLOBAL_SEED)

        st.markdown("---")
        st.markdown("**Parameter Algoritma Genetika**")
        ga_pop = st.slider("Ukuran Populasi", 30, 200, 100, step=10)
        ga_gen = st.slider("Jumlah Generasi", 50, 400, 200, step=25)
        ga_mut = st.slider("Laju Mutasi (Swap)", 0.02, 0.50, 0.20, step=0.02)
        ga_cx = st.selectbox("Operator Crossover", ["ox", "pmx"])
        ga_repair = st.checkbox("Aktifkan Swap Repair untuk Kendala Terlarang", value=True)

    sim = _run_cached_simulation(
        scenario_choice,
        use_grouping,
        use_perturbation,
        hard_milp,
        int(seed_val),
        ga_pop,
        ga_gen,
        ga_mut,
        ga_cx,
        ga_repair,
    )
    real_cost_h = sim["real_cost_h"]
    if abs(real_cost_h) <= 1e-12:
        gap_ga = 0.0 if abs(sim["ga_best_cost"]) <= 1e-12 else float("inf")
    else:
        gap_ga = (sim["ga_best_cost"] - real_cost_h) / real_cost_h * 100.0

    with col_res:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Biaya Optimal Hungarian", f"{real_cost_h:.2f}", f"{sim['h_ms']:.2f} ms")
        m2.metric(
            "MILP PuLP",
            f"{sim['m_status']}",
            f"{sim['m_ms']:.1f} ms",
        )
        m3.metric(
            "Biaya Terbaik GA",
            f"{sim['ga_best_cost']:.2f}",
            f"Gap {gap_ga:+.2f}%",
            delta_color="inverse",
        )
        m4.metric("Pelanggaran Kendala GA", f"{sim['ga_violations']}")

        st.markdown("**Hasil Penugasan Optimal (Hungarian From Scratch):**")
        st.dataframe(sim["df_assign"], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Lintasan Konvergensi Algoritma Genetika vs Solusi Eksak Hungarian")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    gens = list(range(len(sim["ga_best_hist"])))
    ax.plot(gens, sim["ga_best_hist"], label="GA Best Cost", color="#2563EB", lw=2)
    ax.plot(gens, sim["ga_mean_hist"], label="GA Population Mean", color="#94A3B8", lw=1.2, alpha=0.8)
    ax.axhline(real_cost_h, color="#16A34A", linestyle="--", lw=1.8, label=f"Hungarian Optimal ({real_cost_h:.2f})")
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Nilai Fungsi Objektif (Total Biaya)")
    ax.set_title(f"Konvergensi GA ({ga_cx.upper()}, pop={ga_pop}, mut={ga_mut}) pada {scenario_choice}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    st.subheader("Analisis Dualitas & Sensitivitas Monotonisitas")
    hours_slider = st.slider("Simulasi Jam Kerja Operator 1 pada Produk A (Skenario A/D)", 0, 20, 16)
    df_mono = _cached_mono_sweep()
    row_now = df_mono[df_mono["hours_on_target_product"] == hours_slider].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Efisiensi Efektif Op 1 – Produk A", f"{row_now['effective_eff_target_pair']:.1f}%")
    c2.metric("Produk Terpilih untuk Op 1", str(row_now["assigned_product"]))
    c3.metric("Total Efisiensi Efektif Tim", f"{row_now['total_effective_efficiency']:.1f}%")

    fig2, ax2 = plt.subplots(figsize=(8.5, 3.8))
    ax2.plot(df_mono["hours_on_target_product"], df_mono["effective_eff_target_pair"], marker="o", lw=2)
    ax2.axvline(hours_slider, color="#DC2626", linestyle="--", label=f"Jam dipilih: {hours_slider} jam")
    ax2.axvline(8, color="#64748B", linestyle=":", label="Batas shift 8 jam")
    ax2.set_xlabel("Akumulasi Jam Kerja pada Produk A")
    ax2.set_ylabel("Efisiensi Efektif (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)
    plt.close(fig2)

    if (TABLES_DIR / "exp5_sensitivity_scenario_a.csv").exists():
        st.markdown("**Tabel Potensial Dual & Margin Sensitivitas (Skenario A):**")
        st.dataframe(pd.read_csv(TABLES_DIR / "exp5_sensitivity_scenario_a.csv"), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Galeri Grafik & Tabel Hasil Eksperimen")
    fig_files = sorted(FIGURES_DIR.glob("*.png"))
    if fig_files:
        for fpath in fig_files:
            st.image(str(fpath), caption=fpath.name, use_container_width=True)
    else:
        st.info("Jalankan `python run_all.py` terlebih dahulu untuk menghasilkan seluruh grafik dan tabel.")
