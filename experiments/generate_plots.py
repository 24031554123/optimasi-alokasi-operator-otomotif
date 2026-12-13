"""Modul Visualisasi Grafik Kualitas Publikasi 300 DPI (Tugas Anggota 3).

Menghasilkan 6 gambar siap pakai untuk Laporan Akhir dan Salindia Presentasi:
1. fig1_data_matrix_heatmap.png          - Matriks efisiensi & kompetensi 55x12 data industri riil
2. fig2_ga_convergence_tuning.png        - Kurva konvergensi GA (10x10 & ablasi repair 55x12)
3. fig3_benchmark_gap_boxplot.png        - Boxplot gap optimalitas GA vs Hungarian (n=10..80, 30 seed)
4. fig4_scaling_runtime.png              - Grafik penskalaan waktu komputasi Hungarian vs SciPy vs MILP vs GA
5. fig5_verification_grouping_pert.png   - Trade-off pengelompokan ±1% & perturbasi (keragaman vs efisiensi)
6. fig6_sensitivity_duality.png          - Analisis sensitivitas margin biaya & kurva ambang monotonisitas
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, TABLES_DIR

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)
sns.set_theme(style="whitegrid", context="paper")


def plot_fig1_data_overview() -> None:
    eff_obs = pd.read_csv(DATA_PROCESSED_DIR / "efficiency_matrix_observed_55x12.csv", index_col=0)
    cons = pd.read_csv(DATA_PROCESSED_DIR / "constraint_matrix_55x12.csv", index_col=0)
    df_clean = pd.read_csv(DATA_PROCESSED_DIR / "cleaned_booking_data.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.6, 1.0, 1.0]})

    # Panel A: Heatmap matriks efisiensi 55x12 (sel tak teramati = abu-abu)
    cmap = sns.color_palette("viridis", as_cmap=True)
    cmap.set_bad(color="#E8ECEF")
    sns.heatmap(
        eff_obs,
        ax=axes[0],
        cmap=cmap,
        vmin=50,
        vmax=150,
        cbar_kws={"label": "Efisiensi Berbobot Norma (%)"},
        yticklabels=5,
    )
    axes[0].set_title("(a) Matriks Efisiensi Empiris 55 Operator × 12 Produk")
    axes[0].set_xlabel("Produk")
    axes[0].set_ylabel("ID Operator (55 Operator)")

    # Panel B: Distribusi efisiensi bersih
    sns.histplot(df_clean["EFFICIENCY_PCT"], bins=30, kde=True, color="#2563EB", ax=axes[1])
    axes[1].axvline(df_clean["EFFICIENCY_PCT"].median(), color="#DC2626", linestyle="--", lw=1.8,
                    label=f"Median = {df_clean['EFFICIENCY_PCT'].median():.1f}%")
    axes[1].axvline(70.0, color="#F59E0B", linestyle=":", lw=1.8, label="Default Baru = 70%")
    axes[1].set_title("(b) Distribusi Efisiensi Pasca-Pembersihan")
    axes[1].set_xlabel("Efisiensi (%)")
    axes[1].set_ylabel("Jumlah Catatan Produksi")
    axes[1].legend(frameon=True)

    # Panel C: Jumlah operator kompeten per produk (menyorot bottleneck ATY0048)
    op_counts = cons.sum(axis=0).sort_values(ascending=True)
    colors = ["#DC2626" if v <= 2 else "#2563EB" for v in op_counts.values]
    axes[2].barh(op_counts.index, op_counts.values, color=colors)
    for idx, v in enumerate(op_counts.values):
        axes[2].text(v + 0.6, idx, str(int(v)), va="center", fontsize=8.5)
    axes[2].set_title("(c) Cakupan Kompetensi Operator per Produk")
    axes[2].set_xlabel("Jumlah Operator Kompeten")
    axes[2].set_ylabel("Produk")
    axes[2].set_xlim(0, max(op_counts.values) + 7)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_data_matrix_heatmap.png")
    plt.close(fig)


def plot_fig2_ga_convergence() -> None:
    df_conv = pd.read_csv(TABLES_DIR / "exp3_ga_convergence_curves.csv")
    df_real = pd.read_csv(TABLES_DIR / "exp3_ga_convergence_real55x12.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel A: Konvergensi 10x10 lintas konfigurasi GA
    cols = [c for c in df_conv.columns if c not in ("generation", "hungarian_optimal")]
    palette = sns.color_palette("tab10", len(cols))
    for idx, col in enumerate(cols):
        axes[0].plot(df_conv["generation"], df_conv[col], lw=1.9, label=col, color=palette[idx])
    axes[0].axhline(
        df_conv["hungarian_optimal"].iloc[0],
        color="black",
        linestyle="--",
        lw=1.8,
        label=f"Optimal Eksak Hungarian ({df_conv['hungarian_optimal'].iloc[0]:.2f})",
    )
    axes[0].set_title("(a) Konvergensi GA pada Skenario A (10×10, Rata-rata 5 Seed)")
    axes[0].set_xlabel("Generasi")
    axes[0].set_ylabel("Total Biaya Terbaik (Best Cost)")
    axes[0].legend(fontsize=8, frameon=True, loc="upper right")

    # Panel B: Ablasi Swap Repair pada data riil 55x12 (skala log karena penalti 10.000)
    df_abl = pd.read_csv(TABLES_DIR / "exp3_ga_repair_ablation_real55x12.csv")
    opt_real = float(df_abl["optimal_real_cost"].iloc[0])
    for col, color, ls in [
        ("GA-OX Penalti Murni (tanpa repair)", "#DC2626", "-"),
        ("GA-PMX Penalti Murni (tanpa repair)", "#F97316", "-."),
        ("GA-PMX + Feasibility Repair", "#2563EB", "--"),
        ("GA-PMX + Cost-Guided Swap Repair (Memetic)", "#16A34A", "-"),
    ]:
        if col in df_real.columns:
            axes[1].plot(df_real["generation"], df_real[col], lw=2.0, linestyle=ls, label=col, color=color)
    axes[1].axhline(
        opt_real,
        color="black",
        linestyle="--",
        lw=1.8,
        label=f"Optimal Eksak Hungarian ({opt_real:.2f})",
    )
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Konvergensi GA Kompak pada Data Riil 55×12 (Skala Log)")
    axes[1].set_xlabel("Generasi")
    axes[1].set_ylabel("Biaya Terbaik + Penalti (Skala Log)")
    axes[1].legend(fontsize=8, frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_ga_convergence_tuning.png")
    plt.close(fig)


def plot_fig3_benchmark_gap_boxplot() -> None:
    df_raw = pd.read_csv(TABLES_DIR / "exp4_benchmark_raw_30seeds.csv")
    df_long = df_raw.melt(
        id_vars=["n", "seed"],
        value_vars=["ga_ox_gap_pct", "ga_pmx_gap_pct"],
        var_name="method",
        value_name="gap_pct",
    )
    df_long["method"] = df_long["method"].map(
        {"ga_ox_gap_pct": "GA (OX Crossover)", "ga_pmx_gap_pct": "GA (PMX Crossover)"}
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    sns.boxplot(
        data=df_long,
        x="n",
        y="gap_pct",
        hue="method",
        palette={"GA (OX Crossover)": "#2563EB", "GA (PMX Crossover)": "#F97316"},
        ax=ax,
        width=0.65,
    )
    ax.axhline(0.0, color="#16A34A", linestyle="--", lw=1.6, label="Optimal Eksak Hungarian (Gap = 0%)")
    ax.set_title("Distribusi Gap Optimalitas GA terhadap Hungarian pada Skala n = 10–80 (30 Seed)")
    ax.set_xlabel("Ukuran Matriks Penugasan (n × n)")
    ax.set_ylabel("Gap Optimalitas Relatif (%)")
    ax.legend(frameon=True, loc="upper left")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_benchmark_gap_boxplot.png")
    plt.close(fig)


def plot_fig4_scaling_runtime() -> None:
    df_sum = pd.read_csv(TABLES_DIR / "exp4_benchmark_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel A: Runtime (skala log) vs n
    axes[0].plot(df_sum["n"], df_sum["scipy_ms_mean"], marker="o", lw=2, color="#16A34A",
                 label="SciPy linear_sum_assignment (C++)")
    if "hungarian_o3_ms_mean" in df_sum.columns:
        axes[0].plot(df_sum["n"], df_sum["hungarian_o3_ms_mean"], marker="P", lw=2, color="#0EA5E9",
                     label="Hungarian O(n^3) From Scratch (Python)")
    axes[0].plot(df_sum["n"], df_sum["hungarian_ms_mean"], marker="s", lw=2, color="#2563EB",
                 label="Hungarian 6-Step From Scratch (Python)")
    axes[0].plot(df_sum["n"], df_sum["milp_ms_mean"], marker="^", lw=2, color="#7C3AED",
                 label="MILP PuLP (Exact Solver, 5 seeds)")
    axes[0].plot(df_sum["n"], df_sum["ga_ox_ms_mean"], marker="D", lw=2, color="#DC2626",
                 label="GA-OX (pop=100, gen=200)")
    axes[0].plot(df_sum["n"], df_sum["ga_pmx_ms_mean"], marker="v", lw=1.8, linestyle="--",
                 color="#F97316", label="GA-PMX (pop=100, gen=200)")
    axes[0].set_yscale("log")
    axes[0].set_title("(a) Penskalaan Waktu Komputasi vs Ukuran Masalah (Skala Log)")
    axes[0].set_xlabel("Ukuran Matriks (n × n)")
    axes[0].set_ylabel("Rata-rata Waktu Komputasi (ms)")
    axes[0].legend(fontsize=8.5, frameon=True)

    # Panel B: Pertumbuhan Mean Gap (%) GA vs n dengan pita ±1 SD
    axes[1].plot(df_sum["n"], df_sum["ga_ox_gap_mean_pct"], marker="o", lw=2.1,
                 color="#2563EB", label="GA-OX (Mean ± SD)")
    axes[1].fill_between(
        df_sum["n"],
        df_sum["ga_ox_gap_mean_pct"] - df_sum["ga_ox_gap_std_pct"],
        df_sum["ga_ox_gap_mean_pct"] + df_sum["ga_ox_gap_std_pct"],
        color="#2563EB",
        alpha=0.18,
    )
    axes[1].plot(df_sum["n"], df_sum["ga_pmx_gap_mean_pct"], marker="s", lw=2.1,
                 color="#F97316", label="GA-PMX (Mean ± SD)")
    axes[1].fill_between(
        df_sum["n"],
        df_sum["ga_pmx_gap_mean_pct"] - df_sum["ga_pmx_gap_std_pct"],
        df_sum["ga_pmx_gap_mean_pct"] + df_sum["ga_pmx_gap_std_pct"],
        color="#F97316",
        alpha=0.18,
    )
    axes[1].axhline(0.0, color="#16A34A", linestyle="--", lw=1.5, label="Hungarian / MILP (0%)")
    axes[1].set_title("(b) Degradasi Kualitas Solusi GA seiring Peningkatan Skala")
    axes[1].set_xlabel("Ukuran Matriks (n × n)")
    axes[1].set_ylabel("Gap Optimalitas Relatif (%)")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_scaling_runtime.png")
    plt.close(fig)


def plot_fig5_verification_tradeoff() -> None:
    df_grp = pd.read_csv(TABLES_DIR / "exp2_grouping_perturbation_impact.csv")
    short_labels = ["Baseline\n(Eksak)", "Grouping\n±1% Saja", "Perturbasi\nU(-0.5,0.5)", "Grouping +\nPerturbasi\n[Makalah]"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    if "scenario" in df_grp.columns and df_grp["scenario"].nunique() > 1:
        scenarios = list(df_grp["scenario"].drop_duplicates())
        x = np.arange(len(short_labels))
        width = 0.36
        sc_colors = ["#2563EB", "#EA580C"]

        for s_idx, sc_name in enumerate(scenarios):
            sub = df_grp[df_grp["scenario"] == sc_name].reset_index(drop=True)
            offset = (s_idx - (len(scenarios) - 1) / 2.0) * width
            b1 = axes[0].bar(
                x + offset,
                sub["unique_schedules_out_of_30"],
                width=width,
                label=sc_name,
                color=sc_colors[s_idx % len(sc_colors)],
            )
            for b in b1:
                h = b.get_height()
                axes[0].text(b.get_x() + b.get_width() / 2, h + 0.5, f"{int(h)}", ha="center", fontsize=8.5)

            b2 = axes[1].bar(
                x + offset,
                sub["eff_loss_vs_exact_pct"],
                width=width,
                label=sc_name,
                color=sc_colors[s_idx % len(sc_colors)],
            )
            for b in b2:
                h = b.get_height()
                axes[1].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}%", ha="center", fontsize=8)

        axes[0].set_xticks(x)
        axes[0].set_xticklabels(short_labels)
        axes[0].legend(frameon=True, fontsize=8.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_labels)
        axes[1].legend(frameon=True, fontsize=8.5)
    else:
        bars1 = axes[0].bar(short_labels, df_grp["unique_schedules_out_of_30"], color=["#64748B", "#0EA5E9", "#F59E0B", "#16A34A"])
        for b in bars1:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.6, f"{int(h)}/30", ha="center", fontsize=9)
        bars2 = axes[1].bar(short_labels, df_grp["eff_loss_vs_exact_pct"], color=["#64748B", "#0EA5E9", "#F59E0B", "#DC2626"])
        for b in bars2:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}%", ha="center", fontsize=9)

    axes[0].set_title("(a) Keragaman Jadwal Lintas 30 Shift (Anti-Monotonisitas)")
    axes[0].set_ylabel("Jumlah Jadwal Unik (dari 30 Seed)")
    axes[0].set_ylim(0, 35)

    axes[1].set_title("(b) Pengorbanan Efisiensi Nyata (Suboptimality Cost)")
    axes[1].set_ylabel("Penurunan Efisiensi Total vs Eksak (%)")
    axes[1].set_ylim(0, max(df_grp["eff_loss_vs_exact_pct"].max() * 1.35, 0.25))

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_verification_grouping_pert.png")
    plt.close(fig)


def plot_fig6_sensitivity_duality() -> None:
    df_sens_a = pd.read_csv(TABLES_DIR / "exp5_sensitivity_scenario_a.csv")
    df_mono = pd.read_csv(TABLES_DIR / "exp5_monotonicity_sweep.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: Margin toleransi kenaikan biaya per pasangan optimal (Skenario A)
    df_sorted = df_sens_a.sort_values("allowable_cost_increase", ascending=True)
    pair_labels = [f"{r['operator'].replace('OPERATOR ', 'Op ')} → {r['assigned_task']}" for _, r in df_sorted.iterrows()]
    colors = ["#DC2626" if v < 0.5 else "#F59E0B" if v < 2.0 else "#2563EB" for v in df_sorted["allowable_cost_increase"]]
    axes[0].barh(pair_labels, df_sorted["allowable_cost_increase"], color=colors)
    for idx, v in enumerate(df_sorted["allowable_cost_increase"]):
        axes[0].text(v + 0.12, idx, f"{v:.2f}", va="center", fontsize=8.5)
    axes[0].set_title("(a) Margin Sensitivitas Penugasan Optimal (Skenario A)")
    axes[0].set_xlabel(r"Allowable Cost Increase $\Delta^+$ (Batas Penurunan Efisiensi)")
    axes[0].set_ylabel("Pasangan Optimal (Operator → Produk)")
    axes[0].set_xlim(0, df_sorted["allowable_cost_increase"].max() * 1.18)

    # Panel B: Kurva ambang monotonisitas (0..20 jam) pada Op 1 - Produk A
    axes[1].plot(
        df_mono["hours_on_target_product"],
        df_mono["effective_eff_target_pair"],
        marker="o",
        lw=2.2,
        color="#2563EB",
        label="Efisiensi Efektif Op 1 pada Produk A (%)",
    )
    switched = df_mono[~df_mono["still_on_target"]]
    if len(switched) > 0:
        sw_h = switched.iloc[0]["hours_on_target_product"]
        sw_eff = switched.iloc[0]["effective_eff_target_pair"]
        sw_prod = switched.iloc[0]["assigned_product"]
        axes[1].axvline(sw_h, color="#DC2626", linestyle="--", lw=1.8,
                        label=f"Ambang Pergeseran = {int(sw_h)} jam (pindah ke {sw_prod})")
        axes[1].scatter([sw_h], [sw_eff], color="#DC2626", s=80, zorder=5)
    axes[1].axvline(8, color="#64748B", linestyle=":", lw=1.5, label="Batas Shift 8 Jam (laju -1% → -2,5%/jam)")
    axes[1].set_title("(b) Sensitivitas Fungsi Monotonisitas (Op 1 – Produk A)")
    axes[1].set_xlabel("Akumulasi Jam Kerja pada Produk A (jam)")
    axes[1].set_ylabel("Efisiensi Efektif (%)")
    axes[1].legend(fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_sensitivity_duality.png")
    plt.close(fig)


def generate_all_plots() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_data_overview()
    plot_fig2_ga_convergence()
    plot_fig3_benchmark_gap_boxplot()
    plot_fig4_scaling_runtime()
    plot_fig5_verification_tradeoff()
    plot_fig6_sensitivity_duality()
    print(f"Semua 6 grafik berhasil disimpan di: {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_plots()
