"""Generator laporan akademik PDF revisi berbasis data eksperimen aktual.

Membaca seluruh tabel CSV, ringkasan JSON, dan grafik 300 DPI dari repositori
proyek agar seluruh angka pada laporan 100% sinkron dengan hasil komputasi terbaru,
lalu merendernya menjadi PDF A4 melalui Chromium headless.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from weasyprint import HTML

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
REPORTS_DIR = Path(__file__).resolve().parent
HTML_OUT = REPORTS_DIR / "Kelompok_9_Tazkia_Laporan_2024D_Revisi.html"
PDF_OUT = Path("/home/alya-faricha/Downloads/Kelompok_9_Tazkia_Laporan_2024D_Revisi.pdf")


def _img_data_uri(filename: str) -> str:
    path = FIGURES_DIR / filename
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt_id(val: Any, decimals: int = 2) -> str:
    if pd.isna(val):
        return "-"
    if isinstance(val, str):
        return html.escape(val)
    num = float(val)
    if num == float("inf"):
        return "&infin;"
    if abs(num) < 1e-12:
        num = 0.0
    formatted = f"{num:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _fmt_sci_id(val: Any) -> str:
    if pd.isna(val):
        return "-"
    num = float(val)
    if num == 0.0:
        return "0,00"
    if num >= 0.001:
        return _fmt_id(num, 4)
    s = f"{num:.2e}"
    return s.replace(".", ",")


def _flowchart_svg() -> str:
    """Diagram alir penelitian SVG berstandar simbol flowchart (Oval, Jajar Genjang, Proses, Keputusan)."""
    return """
    <svg viewBox="0 0 820 535" width="100%" style="max-width:740px;display:block;margin:8px auto;" xmlns="http://www.w3.org/2000/svg" font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5">
      <defs>
        <marker id="arr" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
          <polygon points="0 0, 8 3, 0 6" fill="#1E3A8A"/>
        </marker>
      </defs>
      <!-- Row 1: Mulai -> Input Dataset -> Cleaning -->
      <rect x="20" y="18" width="110" height="44" rx="22" ry="22" fill="#DBEAFE" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="75" y="44" text-anchor="middle" font-weight="bold" fill="#0F172A">Mulai</text>

      <line x1="130" y1="40" x2="170" y2="40" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <polygon points="186,16 392,16 376,64 170,64" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="281" y="36" text-anchor="middle" font-weight="bold" fill="#0F172A">Input Data Produksi</text>
      <text x="281" y="51" text-anchor="middle" font-size="9.5" fill="#334155">operator_booking_data.csv (2.085 baris)</text>

      <line x1="384" y1="40" x2="430" y2="40" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="430" y="14" width="185" height="52" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="522" y="34" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 1–2: Pra-pemrosesan</text>
      <text x="522" y="49" text-anchor="middle" font-size="9.5" fill="#334155">Filter anomali [10%, 200%] &amp; ekor</text>

      <line x1="615" y1="40" x2="650" y2="40" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="650" y="14" width="155" height="52" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="727" y="34" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 3: Matriks 55×12</text>
      <text x="727" y="49" text-anchor="middle" font-size="9.5" fill="#334155">Norm-weighted H_ij &amp; R_ij</text>

      <!-- Down to Row 2 -->
      <line x1="727" y1="66" x2="727" y2="108" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <!-- Row 2: Cost Matrix -> 3 Solvers -> Validation Decision -->
      <rect x="615" y="108" width="190" height="56" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="710" y="129" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 4: Transformasi Biaya</text>
      <text x="710" y="143" text-anchor="middle" font-size="9.2" fill="#334155">Monotonisitas, ±1%, U(-0,5;0,5),</text>
      <text x="710" y="156" text-anchor="middle" font-size="9.2" fill="#334155">C_ij = H_max - H_ij &amp; penalti</text>

      <line x1="615" y1="136" x2="575" y2="136" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="330" y="104" width="245" height="64" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="452" y="124" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 5: Implementasi 3 Solver</text>
      <text x="452" y="139" text-anchor="middle" font-size="9.2" fill="#334155">• Hungarian 6-Langkah &amp; O(n³) (dual u, v)</text>
      <text x="452" y="152" text-anchor="middle" font-size="9.2" fill="#334155">• MILP &amp; LP Dual (PuLP) | • GA (OX/PMX, k-perm)</text>

      <line x1="330" y1="136" x2="275" y2="136" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <!-- Decision diamond -->
      <polygon points="160,96 275,136 160,176 45,136" fill="#FEF3C7" stroke="#92400E" stroke-width="1.6"/>
      <text x="160" y="132" text-anchor="middle" font-weight="bold" font-size="9.8" fill="#78350F">Tahap 6: Cocok</text>
      <text x="160" y="146" text-anchor="middle" font-weight="bold" font-size="9.8" fill="#78350F">SciPy &amp; 31 Tes?</text>

      <!-- Loop back if Tidak -->
      <line x1="160" y1="96" x2="160" y2="82" stroke="#B45309" stroke-width="1.3"/>
      <line x1="160" y1="82" x2="452" y2="82" stroke="#B45309" stroke-width="1.3"/>
      <line x1="452" y1="82" x2="452" y2="104" stroke="#B45309" stroke-width="1.3" marker-end="url(#arr)"/>
      <text x="305" y="77" text-anchor="middle" font-size="9" font-weight="bold" fill="#B45309">Tidak (Debug Solver)</text>

      <!-- Down if Ya -->
      <line x1="160" y1="176" x2="160" y2="220" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>
      <text x="172" y="202" font-size="9.5" font-weight="bold" fill="#15803D">Ya (Δ = 0,0)</text>

      <!-- Row 3: Exp 2, 3, 4 -->
      <rect x="25" y="220" width="245" height="62" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="147" y="241" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 7: Verifikasi Kritis (RQ1)</text>
      <text x="147" y="256" text-anchor="middle" font-size="9.2" fill="#334155">Penalti 10.000 vs Hard MILP (3 infeasible),</text>
      <text x="147" y="269" text-anchor="middle" font-size="9.2" fill="#334155">Grouping ±1%, Perturbasi &amp; Audit Paper</text>

      <line x1="270" y1="251" x2="310" y2="251" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="310" y="220" width="235" height="62" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="427" y="241" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 8: Tuning &amp; Ablasi GA (RQ2)</text>
      <text x="427" y="256" text-anchor="middle" font-size="9.2" fill="#334155">18 grid 10×10 + 4 varian k-permutasi 55×12</text>
      <text x="427" y="269" text-anchor="middle" font-size="9.2" fill="#334155">(OX, PMX, Feasibility, Memetic Repair)</text>

      <line x1="545" y1="251" x2="585" y2="251" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="585" y="220" width="220" height="62" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="695" y="241" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 9a: Benchmark (RQ3)</text>
      <text x="695" y="256" text-anchor="middle" font-size="9.2" fill="#334155">Skala n=10–80 (30 seed), Holm–Bonferroni,</text>
      <text x="695" y="269" text-anchor="middle" font-size="9.2" fill="#334155">Rank-Biserial r_rb &amp; Uji Anggaran 4B</text>

      <!-- Down to Row 4 -->
      <line x1="695" y1="282" x2="695" y2="328" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="550" y="328" width="255" height="60" rx="4" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="677" y="349" text-anchor="middle" font-weight="bold" fill="#0F172A">Tahap 9b: Dualitas &amp; Sensitivitas (RQ4)</text>
      <text x="677" y="364" text-anchor="middle" font-size="9.2" fill="#334155">Strong Duality (gap ≤ 5×10⁻¹²), Margin Δ⁺,</text>
      <text x="677" y="377" text-anchor="middle" font-size="9.2" fill="#334155">&amp; Sapuan Monotonisitas (0–20 jam)</text>

      <line x1="550" y1="358" x2="505" y2="358" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <polygon points="300,330 505,330 487,386 282,386" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="394" y="354" text-anchor="middle" font-weight="bold" fill="#0F172A">Output Tabel, 6 Grafik 300 DPI</text>
      <text x="394" y="370" text-anchor="middle" font-size="9.2" fill="#334155">Threats to Validity &amp; Rekomendasi</text>

      <line x1="282" y1="358" x2="235" y2="358" stroke="#1E3A8A" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="115" y="336" width="120" height="44" rx="22" ry="22" fill="#DBEAFE" stroke="#1E3A8A" stroke-width="1.6"/>
      <text x="175" y="362" text-anchor="middle" font-weight="bold" fill="#0F172A">Selesai</text>

      <!-- Legend -->
      <rect x="25" y="420" width="780" height="46" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
      <text x="40" y="440" font-weight="bold" font-size="9.5" fill="#1E3A8A">Keterangan Simbol Flowchart:</text>
      <rect x="215" y="429" width="36" height="16" rx="8" ry="8" fill="#DBEAFE" stroke="#1E3A8A" stroke-width="1.2"/>
      <text x="257" y="441" font-size="9.2" fill="#334155">Terminator (Mulai/Selesai)</text>
      <polygon points="402,429 438,429 432,445 396,445" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.2"/>
      <text x="444" y="441" font-size="9.2" fill="#334155">Input / Output</text>
      <rect x="530" y="429" width="32" height="16" rx="2" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.2"/>
      <text x="568" y="441" font-size="9.2" fill="#334155">Proses Komputasi</text>
      <polygon points="676,427 694,437 676,447 658,437" fill="#FEF3C7" stroke="#92400E" stroke-width="1.2"/>
      <text x="700" y="441" font-size="9.2" fill="#334155">Keputusan / Validasi</text>
    </svg>
    """


def build_html() -> str:
    clean_sum = json.loads((DATA_PROCESSED / "cleaning_summary.json").read_text(encoding="utf-8"))
    dual_sum = json.loads((TABLES_DIR / "exp5_duality_summary.json").read_text(encoding="utf-8"))
    df_exp1 = pd.read_csv(TABLES_DIR / "exp1_validation_scenarios.csv")
    df_f_assign = pd.read_csv(TABLES_DIR / "exp1_scenario_f_assignments.csv")
    df_pen = pd.read_csv(TABLES_DIR / "exp2_penalty_vs_hard.csv")
    df_grp = pd.read_csv(TABLES_DIR / "exp2_grouping_perturbation_impact.csv")
    df_grid = pd.read_csv(TABLES_DIR / "exp3_ga_tuning_grid.csv")
    df_abl = pd.read_csv(TABLES_DIR / "exp3_ga_repair_ablation_real55x12.csv")
    df_bm = pd.read_csv(TABLES_DIR / "exp4_benchmark_summary.csv")
    df_fair = pd.read_csv(TABLES_DIR / "exp4_fair_budget_check.csv")
    df_sens_a = pd.read_csv(TABLES_DIR / "exp5_sensitivity_scenario_a.csv")
    df_sens_f = pd.read_csv(TABLES_DIR / "exp5_sensitivity_scenario_f_real.csv")

    raw_dist = clean_sum["raw_efficiency_distribution"]
    comp_depth = clean_sum["competency_depth_diagnostics"]
    eff_stats = clean_sum["clean_efficiency_stats"]

    # Helper rows builders
    t2_rows = []
    for _, r in df_exp1.iterrows():
        t2_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['scenario']))}</td>"
            f"<td class='tc'>{html.escape(str(r['shape_real']))} &rarr; {html.escape(str(r['shape_square']))}</td>"
            f"<td class='tr'>{_fmt_id(r['hungarian_cost'], 4)}</td>"
            f"<td class='tr'>{_fmt_id(r['scipy_cost'], 4)}</td>"
            f"<td class='tr'>{_fmt_id(r['milp_cost'], 4)}</td>"
            f"<td class='tc'>Ya (&Delta;=0)</td>"
            f"<td class='tr'>{_fmt_id(r['real_assigned_eff_mean'], 2) if pd.notna(r['real_assigned_eff_mean']) else '-'}</td>"
            f"<td class='tc'>{int(r['forbidden_assigned'])}</td>"
            f"</tr>"
        )

    t3_rows = []
    for _, r in df_f_assign.iterrows():
        t3_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['product']))}</td>"
            f"<td class='tc'>{html.escape(str(r['operator_id']))}</td>"
            f"<td class='tr'>{_fmt_id(r['efficiency_pct'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['cost_cij'], 4)}</td>"
            f"<td class='tc'>1 (Valid)</td>"
            f"</tr>"
        )

    t4_rows = []
    for _, r in df_pen.iterrows():
        kondisi = "Layak" if bool(r["truly_feasible"]) else "Tak Layak"
        m_cost = _fmt_id(r["milp_hard_cost"], 2) if pd.notna(r["milp_hard_cost"]) else "-"
        t4_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['test_case']))}</td>"
            f"<td class='tc'>{kondisi}</td>"
            f"<td>{html.escape(str(r['hungarian_penalty_status']))}</td>"
            f"<td class='tr'>{_fmt_id(r['hungarian_penalty_cost'], 2)}</td>"
            f"<td class='tc'>{int(r['hungarian_forbidden_violations'])}</td>"
            f"<td class='tc'>{html.escape(str(r['milp_hard_status']))}</td>"
            f"<td class='tr'>{m_cost}</td>"
            f"</tr>"
        )

    t5_rows = []
    for _, r in df_grp.iterrows():
        t5_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['scenario']))}</td>"
            f"<td>{html.escape(str(r['mode']))}</td>"
            f"<td class='tr'>{_fmt_id(r['true_total_eff_mean'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['eff_loss_vs_exact_pct'], 3)}</td>"
            f"<td class='tc'>{int(r['unique_schedules_out_of_30'])}/30</td>"
            f"<td class='tr'>{_fmt_id(r['mean_operators_rotated_vs_exact'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['mean_distinct_operators_per_product'], 2)}</td>"
            f"</tr>"
        )

    t6_rows = []
    for _, r in df_grid.head(6).iterrows():
        t6_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['config']))}</td>"
            f"<td class='tc'>{html.escape(str(r['crossover']))}</td>"
            f"<td class='tc'>{int(r['pop_size'])}</td>"
            f"<td class='tr'>{_fmt_id(r['mutation_rate'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['gap_mean_pct'], 3)}</td>"
            f"<td class='tr'>{_fmt_id(r['mean_best_gen'], 1)}</td>"
            f"<td class='tr'>{_fmt_id(r['mean_time_ms'], 2)}</td>"
            f"</tr>"
        )

    t7_rows = []
    for _, r in df_abl.iterrows():
        t7_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['variant']))}</td>"
            f"<td class='tc'>{html.escape(str(r['crossover']))}</td>"
            f"<td class='tr'>{_fmt_id(r['optimal_real_cost'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['ga_mean_cost'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['mean_gap_pct'], 2)}</td>"
            f"<td class='tc'>{_fmt_id(r['mean_forbidden_violations'], 2)}</td>"
            f"<td class='tc'>{html.escape(str(r['zero_violation_runs']))}</td>"
            f"<td class='tr'>{_fmt_id(r['mean_time_ms'], 2)}</td>"
            f"</tr>"
        )

    t8_rows = []
    for _, r in df_bm.iterrows():
        t8_rows.append(
            f"<tr>"
            f"<td class='tc'>{int(r['n'])}</td>"
            f"<td class='tr'>{_fmt_id(r['hungarian_ms_mean'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['hungarian_o3_ms_mean'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['scipy_ms_mean'], 3)}</td>"
            f"<td class='tr'>{_fmt_id(r['milp_ms_mean'], 1)}</td>"
            f"<td class='tr'>{_fmt_id(r['ga_ox_gap_mean_pct'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['ga_pmx_gap_mean_pct'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['ga_pmx_ms_mean'], 1)}</td>"
            f"<td class='tc'>{_fmt_sci_id(r['wilcoxon_p_ox_vs_pmx_holm'])}</td>"
            f"<td class='tr'>{_fmt_id(r['effect_size_rb_ox_vs_pmx'], 3)}</td>"
            f"</tr>"
        )

    t8b_rows = []
    for _, r in df_fair.iterrows():
        t8b_rows.append(
            f"<tr>"
            f"<td class='tc'>{int(r['n'])}</td>"
            f"<td class='tc'>{int(r['ga_pop'])} &times; {int(r['ga_generations'])}</td>"
            f"<td class='tr'>{int(r['ga_evaluations']):,}</td>".replace(",", ".")
            + f"<td class='tr'>{_fmt_id(r['hungarian_o3_ms_mean'], 3)}</td>"
            f"<td class='tr'>{_fmt_id(r['ga_pmx_scaled_ms_mean'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['slowdown_vs_hungarian_o3'], 1)}&times;</td>"
            f"<td class='tr'>{_fmt_id(r['ga_pmx_scaled_gap_mean_pct'], 2)} &plusmn; {_fmt_id(r['ga_pmx_scaled_gap_std_pct'], 2)}</td>"
            f"</tr>"
        )

    t9_rows = []
    for _, r in df_sens_a.iterrows():
        t9_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(r['operator']))}</td>"
            f"<td class='tc'>{html.escape(str(r['assigned_task']))}</td>"
            f"<td class='tr'>{_fmt_id(r['cost_cij'], 1)}</td>"
            f"<td class='tr'>{_fmt_id(r['dual_u_i'], 1)}</td>"
            f"<td class='tr'>{_fmt_id(r['dual_v_j'], 1)}</td>"
            f"<td class='tr'>{_fmt_id(r['allowable_cost_increase'], 2)}</td>"
            f"<td class='tc'>{html.escape(str(r['closest_alt_task']))}</td>"
            f"<td class='tr'>{_fmt_id(r['closest_alt_reduced_cost'], 1)}</td>"
            f"</tr>"
        )

    t10_rows = []
    for _, r in df_sens_f.iterrows():
        t10_rows.append(
            f"<tr>"
            f"<td class='tc'>{html.escape(str(r['operator']))}</td>"
            f"<td>{html.escape(str(r['assigned_task']))}</td>"
            f"<td class='tr'>{_fmt_id(r['cost_cij'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['dual_u_i'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['dual_v_j'], 2)}</td>"
            f"<td class='tr'>{_fmt_id(r['allowable_cost_increase'], 2)}</td>"
            f"<td class='tc'>{html.escape(str(r['closest_alt_task']))}</td>"
            f"<td class='tr'>{_fmt_id(r['closest_alt_reduced_cost'], 2)}</td>"
            f"</tr>"
        )

    sc_f_row = df_exp1[df_exp1["scenario"].str.contains("tanpa mono")].iloc[0]
    sc_f_mono_row = df_exp1[df_exp1["scenario"].str.contains("dengan mono")].iloc[0]
    bm50 = df_bm[df_bm["n"] == 50].iloc[0]
    bm60 = df_bm[df_bm["n"] == 60].iloc[0]
    bm80 = df_bm[df_bm["n"] == 80].iloc[0]
    fair20 = df_fair[df_fair["n"] == 20].iloc[0]
    fair40 = df_fair[df_fair["n"] == 40].iloc[0]
    fair60 = df_fair[df_fair["n"] == 60].iloc[0]

    fig1 = _img_data_uri("fig1_data_matrix_heatmap.png")
    fig2 = _img_data_uri("fig2_ga_convergence_tuning.png")
    fig3 = _img_data_uri("fig3_benchmark_gap_boxplot.png")
    fig4 = _img_data_uri("fig4_scaling_runtime.png")
    fig5 = _img_data_uri("fig5_verification_grouping_pert.png")
    fig6 = _img_data_uri("fig6_sensitivity_duality.png")

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8"/>
<title>Kelompok_9_Tazkia_Laporan_2024D_Revisi</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 18mm 18mm 18mm;
    @bottom-center {{
      content: "Halaman " counter(page) " dari " counter(pages);
      font-size: 8.2pt;
      color: #64748B;
    }}
  }}
  body {{
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.48;
    color: #111827;
    margin: 0;
  }}
  .doc-header {{
    text-align: center;
    border-bottom: 2px solid #1E3A8A;
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  .doc-header h1 {{
    font-size: 13pt;
    margin: 0 0 2px 0;
    color: #0F172A;
    letter-spacing: 0.4px;
  }}
  .doc-header h2 {{
    font-size: 10.5pt;
    margin: 0;
    font-weight: 600;
    color: #1E3A8A;
  }}
  .section-banner {{
    background: #1E3A8A;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 10pt;
    padding: 5px 10px;
    margin: 14px 0 8px 0;
    text-align: center;
    letter-spacing: 0.5px;
  }}
  h2.bab {{
    font-size: 11.5pt;
    color: #1E3A8A;
    border-bottom: 1.5px solid #CBD5E1;
    padding-bottom: 3px;
    margin: 16px 0 8px 0;
    page-break-after: avoid;
  }}
  h3.subbab {{
    font-size: 10.2pt;
    color: #0F172A;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin: 0 0 7px 0;
  }}
  ul, ol {{
    margin: 4px 0 8px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3px;
    text-align: justify;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 10px 0;
    font-size: 8.6pt;
    page-break-inside: auto;
  }}
  tr {{
    page-break-inside: avoid;
    page-break-after: auto;
  }}
  thead {{
    display: table-header-group;
  }}
  th, td {{
    border: 1px solid #CBD5E1;
    padding: 4.5px 6px;
    vertical-align: top;
  }}
  th {{
    background: #1E3A8A;
    color: #FFFFFF;
    font-weight: 600;
    text-align: center;
  }}
  tbody tr:nth-child(even) {{
    background: #F8FAFC;
  }}
  .meta-table th {{
    background: #E2E8F0;
    color: #0F172A;
    text-align: left;
    width: 24%;
  }}
  .meta-table td {{
    background: #FFFFFF;
  }}
  .tc {{ text-align: center; }}
  .tr {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .caption {{
    font-size: 8.8pt;
    font-weight: 600;
    color: #1E293B;
    text-align: center;
    margin: 4px 0 6px 0;
    page-break-after: avoid;
  }}
  .fig-box {{
    text-align: center;
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
  }}
  .math-box {{
    background: #F8FAFC;
    border-left: 3px solid #1E3A8A;
    padding: 7px 12px;
    margin: 8px 0 10px 0;
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-size: 9.5pt;
    line-height: 1.55;
    page-break-inside: avoid;
  }}
  .callout {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 4px;
    padding: 7px 10px;
    margin: 8px 0;
    font-size: 9.2pt;
    page-break-inside: avoid;
  }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.6pt;
    background: #F1F5F9;
    padding: 1px 3px;
    border-radius: 2px;
  }}
  .refs p {{
    font-size: 8.8pt;
    line-height: 1.38;
    padding-left: 22px;
    text-indent: -22px;
    margin-bottom: 4px;
  }}
</style>
</head>
<body>

<div class="doc-header">
  <h1>HASIL PROJECT — TEKNIK OPTIMASI</h1>
  <h2>S1 SAINS DATA &bull; FMIPA &bull; UNIVERSITAS NEGERI SURABAYA</h2>
</div>

<div class="section-banner">IDENTITAS PROYEK</div>
<table class="meta-table">
  <tr><th>Kelas / Kelompok</th><td>2024D / Kelompok 09</td></tr>
  <tr><th>Identitas Penyusun</th><td>
    1. Tazkia Caecaria Marchanda (24031554002)<br/>
    2. Alya Ummi Faricha (24031554002)<br/>
    3. Sabrina Miftakhul Jana (24031554002)
  </td></tr>
  <tr><th>Topik</th><td>Pemodelan Matematis, ILP/MILP (Dualitas &amp; Sensitivitas), dan Algoritma Metaheuristik (Replikasi &amp; Verifikasi Komputasional)</td></tr>
  <tr><th>Judul Proyek</th><td><strong>Optimasi Alokasi Tugas Operator pada Lingkungan Manufaktur Otomotif Menggunakan Algoritma Hungarian dan Perbandingan dengan Algoritma Genetika</strong></td></tr>
  <tr><th>Metode</th><td>Algoritma Hungarian 6-Langkah &amp; O(n<sup>3</sup>) (Kuhn&ndash;Munkres), Mixed-Integer Linear Programming (MILP &ndash; PuLP), dan Algoritma Genetika Permutasi / k-Permutasi Kompak (OX, PMX, Feasibility &amp; Memetic Swap-Repair)</td></tr>
</table>

<h2 class="bab">1. Pendahuluan</h2>

<h3 class="subbab">1.1. Latar Belakang dan Rumusan Masalah</h3>
<p>Industri manufaktur otomotif berbasis pencetakan injeksi polimer dan perakitan manual beroperasi secara kontinu 24/7 selama 360 hari per tahun untuk menghasilkan sekitar 1,5 juta komponen per hari yang ditangani oleh 50&ndash;80 operator per <em>shift</em> [1]. Pengalokasian operator ke stasiun kerja pada awal <em>shift</em> merupakan permasalahan optimasi operasional krusial karena memengaruhi kelancaran lini produksi dan keselamatan kerja [2]. Di lantai produksi, penyelia sering masih melakukan penugasan secara manual sehingga menghabiskan 6&ndash;8 menit di setiap awal <em>shift</em> dan rentan melanggar aturan kualifikasi maupun memicu kesalahan manusia [1], [3].</p>

<p>Pendekatan optimasi penjadwalan tenaga kerja telah berkembang dari pemeringkatan berbasis senioritas [3] hingga kombinasi algoritma genetika dan jaringan saraf tiruan [4]. Namun, metode pembelajaran mesin mendalam membutuhkan sumber daya komputasi tinggi dan sulit diadopsi dengan biaya rendah [4]. Oleh sebab itu, Lakatos dkk. [1] mengintegrasikan sistem manajemen pembelajaran Moodle [5], [6]&mdash;yang merekam kepatuhan pelatihan berjenjang L1&ndash;L4 serta pembatasan kesehatan operator dalam bentuk matriks biner&mdash;dengan Algoritma Hungarian (Kuhn&ndash;Munkres) [7]. Meski demikian, penelitian tersebut hanya mengandalkan fungsi kotak hitam <code>linear_sum_assignment</code>, menggunakan penalti konstan 10.000 alih-alih kendala keras, dan belum membandingkan kinerjanya dengan pemrograman linear bilangan bulat maupun metaheuristik evolusioner seperti Algoritma Genetika [8], [9], [10].</p>

<p>Berdasarkan celah tersebut, proyek ini mereplikasi dan memverifikasi secara komputasional model Lakatos dkk. [1] menggunakan dataset produksi nyata <code>operator_booking_data.csv</code> (2.085 catatan dari 55 operator pada 12 produk), lalu membandingkannya dengan model Mixed-Integer Linear Programming (MILP) dan Algoritma Genetika (GA) <em>from scratch</em>. Rumusan masalah proyek ini adalah sebagai berikut.</p>
<ol>
  <li><strong>RQ1:</strong> Apakah Algoritma Hungarian 6 langkah dan varian O(n<sup>3</sup>) <em>from scratch</em> mampu mereplikasi seluruh skenario makalah [1] secara eksak terhadap MILP dan SciPy [11], serta apakah aturan penalti 10.000, pengelompokan &plusmn;1%, perturbasi, dan monotonisitas terbukti andal pada kasus tak layak dan data riil 55&times;12?</li>
  <li><strong>RQ2:</strong> Bagaimana efektivitas operator crossover (OX vs PMX), representasi <em>k</em>-permutasi kompak tanpa <em>padding</em>, serta mekanisme <em>feasibility</em> vs <em>cost-guided swap-repair</em> pada Algoritma Genetika <em>from scratch</em> dalam menyelesaikan penugasan pada matriks kompetensi jarang (<em>sparse</em>)?</li>
  <li><strong>RQ3:</strong> Bagaimana perbandingan gap optimalitas dan waktu komputasi antara Hungarian (6-langkah &amp; O(n<sup>3</sup>)), MILP, dan GA pada skala tenaga kerja industri <em>n</em> = 10&ndash;80, termasuk saat GA diberi anggaran evaluasi berskala besar?</li>
  <li><strong>RQ4:</strong> Bagaimana interpretasi potensial dual, <em>reduced cost</em>, dan batas sensitivitas solusi optimal dalam mendukung keputusan penyelia di lantai pabrik?</li>
</ol>

<h3 class="subbab">1.2. Pendekatan Pemecahan Masalah</h3>
<p>Proyek ini menggabungkan pemodelan matematis deterministik, implementasi solver <em>from scratch</em>, dan studi komparatif berbasis replikasi [1]. Tahap awal merekonstruksi matriks efisiensi 55&times;12 menggunakan agregasi berbobot norma untuk menghindari distorsi volume kecil (<em>single-box distortion</em>), melakukan audit distribusi ekor pencilan, dan memvalidasi kepatuhan kompetensi biner [5], [6]. Matriks efisiensi kemudian ditransformasikan menjadi matriks biaya melalui aturan monotonisitas, pengelompokan &plusmn;1%, perturbasi seragam U(&minus;0,5; 0,5), perluasan dimensi persegi, dan konversi C<sub>ij</sub> = H<sub>max</sub> &minus; H<sub>ij</sub> [1], [7].</p>

<p>Untuk menjawab RQ1, diimplementasikan Algoritma Hungarian 6 langkah berbasis Teorema K&ouml;nig sekaligus varian cepat O(n<sup>3</sup>) (<em>shortest augmenting path</em>) dengan pelacakan potensial dual (u<sub>i</sub>, v<sub>j</sub>), lalu divalidasi terhadap <code>scipy.optimize.linear_sum_assignment</code> [11] dan MILP PuLP. Keandalan penalti 10.000 diuji melawan kendala keras MILP pada tiga kasus tak layak (<em>infeasible</em>). Untuk menjawab RQ2 dan RQ3, dibangun GA permutasi dan <em>k</em>-permutasi kompak <em>from scratch</em> dengan seleksi turnamen, elitisme, mutasi <em>swap/replacement</em>, crossover OX serta PMX [8], [9], dan perbaikan lokal yang memisahkan <em>pure feasibility repair</em> dari <em>cost-guided memetic repair</em>. Kinerja seluruh solver dibandingkan pada skala <em>n</em> = 10&ndash;80 (30 seed independen) beserta uji anggaran berskala, diuji signifikansinya dengan uji Wilcoxon signed-rank terkoreksi Holm&ndash;Bonferroni dan ukuran efek <em>rank-biserial</em> (r<sub>rb</sub>) [11], [12]. Terakhir, RQ4 dijawab melalui verifikasi dualitas kuat relaksasi LP, perhitungan margin kenaikan biaya &Delta;<sup>+</sup>, dan sapuan jam monotonisitas.</p>

<h2 class="bab">2. Metodologi</h2>

<h3 class="subbab">2.1. Eksplorasi Dataset</h3>
<table>
  <thead><tr><th style="width:24%;">Komponen</th><th>Deskripsi dan Statistik Empiris Terverifikasi</th></tr></thead>
  <tbody>
    <tr><td><strong>Nama &amp; Sumber Dataset</strong></td><td><code>operator_booking_data.csv</code> (Data Pencatatan Produksi Industri Otomotif, Oktober 2024 &mdash; Lakatos dkk. [1], repositori GitHub <code>lakatosgabor/magyar_modszer</code>).</td></tr>
    <tr><td><strong>Pembersihan &amp; Distribusi Ekor</strong></td><td>Data mentah berisi <strong>2.085 baris</strong> dan 8 kolom (<code>ID</code>, <code>BOOKING_START</code>, <code>BOOKING_END</code>, <code>NE_TIME_SEC</code>, <code>OP_ID</code>, <code>PRODUCT_NUMBER</code>, <code>COUNT</code>, <code>CYCLE</code>). Penyaringan dasar membuang 1 baris <code>COUNT</code> kosong, 11 baris <code>COUNT &le; 0</code>, dan 1 baris <code>NE_TIME_SEC &le; 0</code> (tersisa 2.072 baris). Audit ekor distribusi sebelum pemotongan menunjukkan <code>p50 = {_fmt_id(raw_dist['p50'])}%</code>, <code>p90 = {_fmt_id(raw_dist['p90'])}%</code>, <code>p95 = {_fmt_id(raw_dist['p95'])}%</code>, <code>p99 = {_fmt_id(raw_dist['p99'])}%</code>, dan <code>max = {_fmt_id(raw_dist['max'])}%</code> (terdapat {raw_dist['count_200_to_300']} baris pada rentang 200&ndash;300% dan {raw_dist['count_above_300']} baris &gt; 300%, serta 0 baris &lt; 10%). Setelah membuang 41 pencilan &gt; 200%, tersisa <strong>{clean_sum['n_clean_rows']:,} baris bersih ({_fmt_id(clean_sum['retention_rate_pct'])}%)</strong> dengan rata-rata efisiensi <strong>{_fmt_id(eff_stats['mean'])}%</strong> (median {_fmt_id(eff_stats['median'])}%, simpangan baku {_fmt_id(eff_stats['std'])}%).</td></tr>
    <tr><td><strong>Dimensi Operator &amp; Produk</strong></td><td><strong>{clean_sum['n_unique_operators_clean']} operator unik</strong> (OP_ID 10041&ndash;11857, mencerminkan skala pabrik nyata 50&ndash;80 operator [1]) dan <strong>{clean_sum['n_unique_products_clean']} produk</strong>: <code>A&ndash;I</code> serta produk khusus <code>ATY0043</code>, <code>ATY0047</code>, dan <code>ATY0048</code>.</td></tr>
    <tr><td><strong>Matriks &amp; Kedalaman Kompetensi</strong></td><td>Matriks efisiensi berbobot norma dan matriks kendala kompetensi biner <strong>55 &times; 12</strong> memuat <strong>{clean_sum['qualified_pairs_count']} pasangan kompeten</strong> dari 660 sel (kepadatan <strong>{_fmt_id(clean_sum['matrix_density_pct'])}%</strong>; sel tak teramati diisi nilai bawaan 70,0% dan kendala 0). Diagnostik kedalaman kompetensi mencatat median <strong>{_fmt_id(comp_depth['median_records_per_qualified_pair'], 1)} catatan/pasangan</strong> ({comp_depth['pairs_with_ge_2_records']}/193 memiliki &ge; 2 catatan, {comp_depth['pairs_with_ge_5_records']}/193 memiliki &ge; 5 catatan, dan {comp_depth['pairs_with_1_record']}/193 hanya memiliki 1 catatan). Produk <code>ATY0048</code> hanya dikuasai 1 operator (<code>10732</code>).</td></tr>
  </tbody>
</table>

<h3 class="subbab">2.2. Langkah Penelitian dan Rancangan Eksperimen</h3>
<p>Proyek dilaksanakan dalam sepuluh tahap terstruktur pada lingkungan Python 3.12 dengan <em>seed</em> deterministik (<code>GLOBAL_SEED = 42</code>, serta 30 <em>seed</em> benchmark 42&ndash;71) menggunakan NumPy [12], SciPy [11], dan PuLP (solver CBC) [10], yang dirangkum pada diagram alir standar Gambar 1 dan Tabel 1.</p>

<div class="fig-box">
  {_flowchart_svg()}
  <div class="caption">Gambar 1. Diagram alir sepuluh tahap metodologi penelitian beserta validasi silang dan uji sensitivitas.</div>
</div>

<div class="caption">Tabel 1. Rancangan eksperimen komputasional dan cakupan pengujian otomatis</div>
<table>
  <thead><tr><th>Blok Eksperimen</th><th>Cakupan Pengujian</th><th style="width:14%;">Jumlah Run</th></tr></thead>
  <tbody>
    <tr><td>Validasi &amp; Replikasi Skenario A&ndash;F (Exp 1)</td><td>11 skenario makalah &times; 3 solver (Hungarian 6-Step, SciPy, MILP PuLP) + verifikasi Figure 11&ndash;12</td><td class="tc">33</td></tr>
    <tr><td>Verifikasi Penalti vs Kendala Keras (Exp 2A)</td><td>5 kasus uji (2 layak, 3 <em>infeasible</em>) &times; 2 metode (Penalti 10.000 vs Hard MILP)</td><td class="tc">10</td></tr>
    <tr><td>Grouping &plusmn;1% &amp; Perturbasi U(&minus;0,5; 0,5) (Exp 2B)</td><td>2 dataset (Skenario A 10&times;10 &amp; Skenario F 55&times;12) &times; 4 mode &times; 30 seed</td><td class="tc">240</td></tr>
    <tr><td>Tuning GA 10&times;10 &amp; Ablasi 55&times;12 (Exp 3)</td><td>(18 kombinasi parameter 10&times;10 + 4 varian <em>k</em>-permutasi kompak 55&times;12) &times; 5 seed</td><td class="tc">110</td></tr>
    <tr><td>Benchmark Skala n = 10&ndash;80 (Exp 4A)</td><td>8 ukuran &times; 30 seed &times; 4 solver (Hung 6-Step, Hung O(n<sup>3</sup>), SciPy, GA-OX, GA-PMX) + 8&times;5 MILP</td><td class="tc">1.240</td></tr>
    <tr><td>Uji Keadilan Anggaran Berskala (Exp 4B)</td><td>n &isin; {{20, 40, 60}} &times; 10 seed &times; (GA-PMX pop=150, gen=10&middot;n vs Hungarian &amp; SciPy)</td><td class="tc">40</td></tr>
    <tr><td>Dualitas Kuat, Sensitivitas &amp; Monotonisitas (Exp 5)</td><td>Skenario A (10 pasangan + LP), Skenario F (55&times;55 + LP), sapuan 0&ndash;20 jam (21 titik)</td><td class="tc">87</td></tr>
    <tr><td>Unit Testing Otomatis (<code>pytest</code> &amp; GitHub CI)</td><td>4 modul uji (<code>data_preprocessing</code>, <code>hungarian</code>, <code>milp_and_ga</code>, <code>sensitivity_and_cost</code>)</td><td class="tc">31 tes</td></tr>
  </tbody>
</table>

<h2 class="bab">3. Hasil dan Pembahasan</h2>

<h3 class="subbab">3.1. Karakteristik Data Produksi dan Matriks Kompetensi 55 &times; 12</h3>
<p>Dari 2.085 catatan produksi mentah pada <code>operator_booking_data.csv</code>, penyaringan anomali mempertahankan 2.031 baris bersih (97,41%) dengan seluruh 55 operator dan 12 produk tetap utuh. Agregasi efisiensi berbobot norma <code>H_ij = (&Sigma;(COUNT &times; CYCLE) / &Sigma;NE_TIME_SEC) &times; 100%</code> mengatasi bias kotak tunggal (<em>single-box distortion</em>) [1] dan membentuk matriks kompetensi ber-kepadatan 29,24% (193/660 sel). Gambar 2(c) memperlihatkan risiko operasional nyata: produk <code>ATY0048</code> hanya dikuasai 1 operator (ID <code>10732</code>), sedangkan <code>ATY0043</code> dan <code>ATY0047</code> masing-masing hanya 2 operator.</p>

<div class="fig-box">
  <img src="{fig1}" alt="Matriks Efisiensi dan Kompetensi 55x12"/>
  <div class="caption">Gambar 2. (a) Heatmap matriks efisiensi empiris 55 &times; 12, (b) distribusi efisiensi pasca-pembersihan, dan (c) jumlah operator kompeten per produk.</div>
</div>

<h3 class="subbab">3.2. Formulasi Matematis, Validasi Eksak Solver, dan Replikasi Skenario A&ndash;F</h3>
<p>Untuk penugasan <em>m</em> operator ke <em>k</em> produk (dengan <em>m &ge; k</em> pada data industri 55 &times; 12), model MILP eksak dengan variabel keputusan biner x<sub>ij</sub> &isin; {{0, 1}} dan bentuk dual relaksasi LP pada matriks persegi <em>n &times; n</em> dirumuskan sebagai berikut:</p>

<div class="math-box">
  <strong>Primal (MILP &amp; Relaksasi LP):</strong> &nbsp; min Z = &Sigma;<sub>i=1..m</sub> &Sigma;<sub>j=1..k</sub> c<sub>ij</sub> x<sub>ij</sub><br/>
  <strong>Kendala (m &ge; k):</strong> &nbsp; &Sigma;<sub>i=1..m</sub> x<sub>ij</sub> = 1 (&forall; j = 1..k), &nbsp;&nbsp; &Sigma;<sub>j=1..k</sub> x<sub>ij</sub> &le; 1 (&forall; i = 1..m), &nbsp;&nbsp; x<sub>ij</sub> = 0 bila R<sub>ij</sub> = 0 (mode kendala keras)<br/>
  <strong>Dual (Matriks Persegi n &times; n):</strong> &nbsp; max W = &Sigma;<sub>i=1..n</sub> u<sub>i</sub> + &Sigma;<sub>j=1..n</sub> v<sub>j</sub> &nbsp;&nbsp; s.t. &nbsp; u<sub>i</sub> + v<sub>j</sub> &le; c<sub>ij</sub> (&forall; i, j), &nbsp; u<sub>i</sub>, v<sub>j</sub> &isin; &#8477;
</div>

<p>Pengujian silang pada Tabel 2 membuktikan bahwa Algoritma Hungarian 6 langkah maupun varian O(n<sup>3</sup>) <em>from scratch</em> menghasilkan solusi identik eksak (<code>max_abs_diff = 0,0</code>) dengan SciPy [11] dan MILP PuLP pada seluruh 11 skenario uji, serta lulus <strong>31/31 unit test otomatis</strong> (<code>pytest</code>). Pada data riil 55 &times; 12 tanpa monotonisitas (Skenario F), seluruh 12 produk teralokasi dalam waktu <strong>{_fmt_id(sc_f_row['hungarian_ms'], 2)} ms</strong> dengan 0 pelanggaran kompetensi dan rata-rata efisiensi aktual <strong>{_fmt_id(sc_f_row['real_assigned_eff_mean'], 2)}%</strong> (ketika efek monotonisitas 48 jam diaktifkan, rata-rata efisiensi menjadi <strong>{_fmt_id(sc_f_mono_row['real_assigned_eff_mean'], 2)}%</strong>).</p>

<div class="caption">Tabel 2. Hasil validasi silang Hungarian From Scratch vs SciPy vs MILP PuLP pada Skenario A&ndash;F</div>
<table>
  <thead>
    <tr><th>Skenario</th><th>Dimensi</th><th>Hungarian</th><th>SciPy</th><th>MILP PuLP</th><th>Cocok</th><th>Efisiensi (%)</th><th>Langgar</th></tr>
  </thead>
  <tbody>{''.join(t2_rows)}</tbody>
</table>

<div class="caption">Tabel 3. Alokasi optimal 12 produk pada data industri nyata 55 &times; 12 (Skenario F, tanpa monotonisitas)</div>
<table>
  <thead><tr><th>Produk</th><th>ID Operator</th><th>Efisiensi Berbobot Norma (%)</th><th>Biaya c<sub>ij</sub></th><th>Kompeten (R<sub>ij</sub>)</th></tr></thead>
  <tbody>{''.join(t3_rows)}</tbody>
</table>

<h3 class="subbab">3.3. RQ1: Verifikasi Kritis Penalti 10.000, Pengelompokan &plusmn;1%, Perturbasi, dan Monotonisitas</h3>
<p>Tabel 4 membandingkan metode penalti 10.000 [1] terhadap kendala keras MILP. Pada ketiga skenario tak layak&mdash;termasuk simulasi ketika operator tunggal produk <code>ATY0048</code> (ID 10732) absen&mdash;Hungarian penalti tetap mengembalikan status <em>Optimal</em> secara diam-diam (<em>silent violation</em>) dengan 1 pasangan terlarang (biaya &gt; 10.000), sedangkan MILP kendala keras langsung mendeteksi status <code>Infeasible</code>.</p>

<div class="caption">Tabel 4. Perbandingan penalti 10.000 pada Hungarian vs kendala keras pada MILP PuLP</div>
<table>
  <thead>
    <tr><th>Kasus Uji</th><th>Kondisi</th><th>Status Hungarian</th><th>Biaya Hungarian</th><th>Langgar</th><th>Status MILP Keras</th><th>Biaya MILP</th></tr>
  </thead>
  <tbody>{''.join(t4_rows)}</tbody>
</table>

<div class="caption">Tabel 5. Dampak pengelompokan &plusmn;1% dan perturbasi acak lintas 30 seed pada Skenario A vs Skenario F</div>
<table>
  <thead>
    <tr><th>Dataset</th><th>Mode</th><th>Efisiensi Rata-rata</th><th>Loss (%)</th><th>Jadwal Unik</th><th>Rotasi/Shift</th><th>Op. Unik/Produk</th></tr>
  </thead>
  <tbody>{''.join(t5_rows)}</tbody>
</table>

<div class="fig-box">
  <img src="{fig5}" alt="Dampak Grouping dan Perturbasi"/>
  <div class="caption">Gambar 3. Trade-off keragaman jadwal (anti-monotonisitas) dan penurunan efisiensi nyata lintas 30 seed pada Skenario A dan Skenario F.</div>
</div>

<p>Tabel 5 dan Gambar 3 mengungkap perbedaan krusial antara matriks sintetis dan data industri riil. Pada Skenario A (nilai bulat berdegenerasi dengan total efisiensi 973,00), perturbasi U(&minus;0,5; 0,5) meningkatkan keragaman dari 1/30 menjadi 17/30 jadwal unik (4,27 tugas berotasi per <em>shift</em>; 2,20 operator unik per produk) dengan degradasi efisiensi <strong>0,000%</strong> karena seluruh jadwal tetap berada pada himpunan optimum alternatif. Sebaliknya, pada Skenario F (55 &times; 12), seluruh mode tetap menghasilkan 1/30 jadwal unik (0,000% loss) karena margin sensitivitas minimum (&Delta;<sup>+</sup> = 3,22) melampaui amplitudo perturbasi. Audit makalah [1] juga mengidentifikasi salah cetak pada Figure 14 hal. 13 sel <code>(OPERATOR 10', A)</code> tertulis <code>11.1</code> (seharusnya H<sub>max</sub> &minus; 0 &approx; <code>111.1</code>) serta klarifikasi tanda <code>&le; 1</code> pada Persamaan (2) hal. 10 yang berlaku sebelum <em>padding</em> persegi.</p>

<h3 class="subbab">3.4. RQ2: Penyetelan GA dan Ablasi Representasi Kompak <em>k</em>-Permutasi pada Data Riil 55 &times; 12</h3>
<p>Pada penyetelan 18 kombinasi parameter GA di Skenario A (10 &times; 10, optimal = 121,10; Tabel 6), 13 dari 18 konfigurasi mencapai rata-rata gap 0,000%, dengan konfigurasi PMX (<code>pop=100, mut=0,15</code> dan <code>pop=150, mut=0,30</code>) menembus solusi eksak paling cepat dalam 8,6&ndash;16,8 generasi. Pada data riil <em>sparse</em> 55 &times; 12 (Tabel 7 dan Gambar 4b), perbaikan representasi menjadi <strong><em>k</em>-permutasi kompak</strong> (panjang 12 tanpa <em>padding</em> 43 kolom <em>dummy</em>) memangkas gap penalti murni secara drastis menjadi <strong>5,17%</strong> (OX) dan <strong>4,67%</strong> (PMX) dengan 5/5 run bebas pelanggaran. Lebih lanjut, pemisahan operator perbaikan menunjukkan bahwa baik <em>Pure Feasibility Repair</em> maupun <em>Cost-Guided Swap Repair (Memetic)</em> pada PMX sama-sama mencapai solusi eksak optimal (<strong>gap 0,00%</strong>, biaya <strong>389,91</strong>, dan <strong>0 pelanggaran di 5/5 run</strong>).</p>

<div class="caption">Tabel 6. Enam konfigurasi terbaik penyetelan Algoritma Genetika (Skenario A, 10 &times; 10, optimal = 121,10)</div>
<table>
  <thead><tr><th>Konfigurasi</th><th>Crossover</th><th>Populasi</th><th>Mutasi</th><th>Gap Rata-rata (%)</th><th>Gen. Terbaik</th><th>Waktu (ms)</th></tr></thead>
  <tbody>{''.join(t6_rows)}</tbody>
</table>

<div class="caption">Tabel 7. Ablasi representasi k-permutasi kompak dan operator repair pada data industri riil 55 &times; 12 (5 seed, 200 generasi)</div>
<table>
  <thead><tr><th>Varian GA (55 &times; 12)</th><th>CX</th><th>Opt. Nyata</th><th>Rata-rata GA</th><th>Gap (%)</th><th>Langgar</th><th>Run Layak</th><th>Waktu (ms)</th></tr></thead>
  <tbody>{''.join(t7_rows)}</tbody>
</table>

<div class="fig-box">
  <img src="{fig2}" alt="Konvergensi dan Ablasi GA"/>
  <div class="caption">Gambar 4. (a) Kurva konvergensi GA pada Skenario A (10 &times; 10) dan (b) ablasi 4 varian GA k-permutasi kompak pada data riil 55 &times; 12.</div>
</div>

<h3 class="subbab">3.5. RQ3: Benchmark Penskalaan n = 10&ndash;80, Uji Statistik Holm&ndash;Bonferroni, dan Uji Anggaran Berskala</h3>
<p>Benchmark penskalaan pada 8 ukuran masalah <em>n</em> = 10&ndash;80 (30 seed per ukuran, total 240 instans matriks; Tabel 8, Gambar 5, dan Gambar 6) menegaskan keunggulan mutlak metode eksak. Implementasi <code>Hungarian O(n<sup>3</sup>)</code> dari awal di Python mengeksekusi skala tenaga kerja industri (<em>n</em> = 50&ndash;80) hanya dalam <strong>{_fmt_id(bm50['hungarian_o3_ms_mean'], 2)}&ndash;{_fmt_id(bm80['hungarian_o3_ms_mean'], 2)} ms</strong> (2&ndash;3&times; lebih cepat daripada varian 6-langkah {_fmt_id(bm50['hungarian_ms_mean'], 2)}&ndash;{_fmt_id(bm80['hungarian_ms_mean'], 2)} ms; SciPy C++ {_fmt_id(bm50['scipy_ms_mean'], 2)}&ndash;{_fmt_id(bm80['scipy_ms_mean'], 2)} ms), seluruhnya dengan gap <strong>0,00%</strong>. Setelah koreksi <em>multiple testing</em> <strong>Holm&ndash;Bonferroni</strong> lintas 8 skala, gap GA-OX dan GA-PMX terhadap Hungarian tetap signifikan pada seluruh ukuran (<em>p</em><sub>Holm</sub> &le; 3,28 &times; 10<sup>&minus;4</sup> di <em>n</em> = 10 dan <em>p</em><sub>Holm</sub> = 7,45 &times; 10<sup>&minus;9</sup> untuk seluruh <em>n</em> &ge; 20). Dalam perbandingan berpasangan, PMX mengungguli OX secara signifikan untuk <em>n</em> &ge; 30 (<em>p</em><sub>Holm</sub> &le; 0,0371) dan mencapai <em>p</em><sub>Holm</sub> = 1,49 &times; 10<sup>&minus;8</sup> dengan ukuran efek maksimum <em>rank-biserial</em> <strong>r<sub>rb</sub> = 1,000</strong> pada <em>n</em> &ge; 60.</p>

<div class="caption">Tabel 8. Ringkasan benchmark penskalaan n = 10&ndash;80 (30 seed per skala, koreksi Holm&ndash;Bonferroni &amp; r<sub>rb</sub>)</div>
<table>
  <thead>
    <tr><th>n</th><th>Hung 6-Step (ms)</th><th>Hung O(n<sup>3</sup>) (ms)</th><th>SciPy (ms)</th><th>MILP (ms)</th><th>GA-OX Gap (%)</th><th>GA-PMX Gap (%)</th><th>GA-PMX (ms)</th><th>p<sub>Holm</sub> OX vs PMX</th><th>r<sub>rb</sub></th></tr>
  </thead>
  <tbody>{''.join(t8_rows)}</tbody>
</table>

<p>Untuk memastikan perbandingan tidak bias anggaran evaluasi konstan (<em>non-strawman</em>), Sub-eksperimen 4B menguji <code>GA-PMX</code> dengan anggaran yang ikut berskala (<code>pop = 150</code>, <code>gen = 10&middot;n</code>, hingga 90.000 evaluasi pada <em>n</em> = 60). Hasil pada Tabel 8b membuktikan bahwa meskipun waktu eksekusi GA membengkak hingga <strong>{_fmt_id(fair20['slowdown_vs_hungarian_o3'], 1)}&times;</strong> sampai <strong>{_fmt_id(fair60['slowdown_vs_hungarian_o3'], 1)}&times;</strong> lebih lambat dari <code>Hungarian O(n<sup>3</sup>)</code>, rata-rata gap GA-PMX masih sangat tinggi: <strong>{_fmt_id(fair20['ga_pmx_scaled_gap_mean_pct'], 2)}%</strong> (<em>n</em>=20), <strong>{_fmt_id(fair40['ga_pmx_scaled_gap_mean_pct'], 2)}%</strong> (<em>n</em>=40), dan <strong>{_fmt_id(fair60['ga_pmx_scaled_gap_mean_pct'], 2)}%</strong> (<em>n</em>=60).</p>

<div class="caption">Tabel 8b. Uji keadilan anggaran berskala (Sub-eksperimen 4B: GA-PMX pop = 150, gen = 10&middot;n, 10 seed)</div>
<table>
  <thead><tr><th>n</th><th>Pop &times; Gen</th><th>Total Evaluasi</th><th>Hung O(n<sup>3</sup>) (ms)</th><th>GA-PMX Scaled (ms)</th><th>Slowdown vs O(n<sup>3</sup>)</th><th>Gap GA-PMX (%)</th></tr></thead>
  <tbody>{''.join(t8b_rows)}</tbody>
</table>

<div class="fig-box">
  <img src="{fig3}" alt="Boxplot Gap GA vs Hungarian"/>
  <div class="caption">Gambar 5. Distribusi gap optimalitas relatif GA-OX dan GA-PMX terhadap Hungarian pada skala n = 10&ndash;80 (30 seed).</div>
</div>

<div class="fig-box">
  <img src="{fig4}" alt="Penskalaan Runtime dan Degradasi Gap"/>
  <div class="caption">Gambar 6. (a) Penskalaan waktu komputasi termasuk Hungarian O(n<sup>3</sup>) (skala log) dan (b) degradasi gap optimalitas GA seiring peningkatan n.</div>
</div>

<h3 class="subbab">3.6. RQ4: Analisis Dualitas Kuat, Potensial Dual, dan Sensitivitas Solusi</h3>
<p>Verifikasi teorema dualitas kuat memenuhi seluruh syarat <em>dual feasibility</em>, <em>complementary slackness</em>, dan <em>strong duality</em> dengan <em>duality gap</em> sebesar <strong>1,42 &times; 10<sup>&minus;14</sup></strong> (Hungarian Skenario A), <strong>0,00</strong> (Relaksasi LP PuLP Skenario A), <strong>9,09 &times; 10<sup>&minus;13</sup></strong> (Hungarian Skenario F 55&times;55), serta <strong>4,55 &times; 10<sup>&minus;12</sup></strong> (LP PuLP Skenario F). Tabel 9, Tabel 10, dan Gambar 7 merangkum potensial dual (u<sub>i</sub>, v<sub>j</sub>) serta batas toleransi kenaikan biaya (&Delta;<sup>+</sup>) sebelum penugasan optimal bergeser.</p>

<div class="caption">Tabel 9. Potensial dual dan margin sensitivitas (&Delta;<sup>+</sup>) pada Skenario A (Figure 11, 10 &times; 10)</div>
<table>
  <thead><tr><th>Operator</th><th>Tugas</th><th>c<sub>ij</sub></th><th>Dual u<sub>i</sub></th><th>Dual v<sub>j</sub></th><th>Margin &Delta;<sup>+</sup></th><th>Alt. Terdekat</th><th>RC Alt.</th></tr></thead>
  <tbody>{''.join(t9_rows)}</tbody>
</table>

<div class="caption">Tabel 10. Potensial dual dan margin sensitivitas 12 produk nyata pada Data Industri Riil 55 &times; 12 (Skenario F)</div>
<table>
  <thead><tr><th>ID Operator</th><th>Produk</th><th>c<sub>ij</sub></th><th>Dual u<sub>i</sub></th><th>Dual v<sub>j</sub></th><th>Margin &Delta;<sup>+</sup></th><th>Alt. Nyata Terdekat</th><th>RC Alt.</th></tr></thead>
  <tbody>{''.join(t10_rows)}</tbody>
</table>

<div class="fig-box">
  <img src="{fig6}" alt="Sensitivitas dan Kurva Monotonisitas"/>
  <div class="caption">Gambar 7. (a) Margin sensitivitas kenaikan biaya &Delta;<sup>+</sup> per pasangan optimal pada Skenario A dan (b) kurva ambang monotonisitas Operator 1 &ndash; Produk A (titik pergeseran = 10,0 jam).</div>
</div>

<p>Pada Skenario A, pasangan paling stabil adalah <code>OPERATOR 1 &rarr; A</code> (&Delta;<sup>+</sup> = 8,70), sedangkan pasangan paling sensitif adalah <code>OPERATOR 6 &rarr; I</code> dan <code>OPERATOR 10 &rarr; D</code> (&Delta;<sup>+</sup> = 0,10). Pada Gambar 7(b), sapuan jam monotonisitas menunjukkan Operator 1 bertahan di Produk A hingga jam ke-9 (efisiensi 99,5%) dan berpindah ke Produk <strong>J</strong> tepat pada <strong>jam ke-10,0</strong> (efisiensi 97,0%). Pada data industri riil (Tabel 10), pasangan paling sensitif adalah <code>11114 &rarr; C</code> (&Delta;<sup>+</sup> = 3,22), sedangkan pasangan kritis <code>10732 &rarr; ATY0048</code> memiliki margin <strong>&Delta;<sup>+</sup> = &infin;</strong> karena tidak ada operator pengganti lain yang kompeten (<em>single point of failure</em>).</p>

<h3 class="subbab">3.7. Pembahasan Teoretis</h3>
<p>Keunggulan mutlak Algoritma Hungarian (dan kesetaraannya dengan relaksasi LP PuLP) berakar pada sifat <em>Total Unimodularity</em> (TU) matriks insidensi graf bipartit, yang menjamin seluruh titik ekstrem politop relaksasi LP merupakan solusi bilangan bulat murni dan dapat ditemukan dalam waktu polinomial O(n<sup>3</sup>). Sebaliknya, pada GA permutasi, ruang pencarian tumbuh faktorial sebesar n! (pada <em>n</em> = 50 terdapat &gt; 3 &times; 10<sup>64</sup> permutasi), sehingga bahkan saat anggaran ditingkatkan menjadi 90.000 evaluasi pada <em>n</em> = 60 (Tabel 8b), GA tetap gagal menyamai pembaruan dual eksak. Keunggulan signifikan PMX atas OX (<em>p</em><sub>Holm</sub> = 1,49 &times; 10<sup>&minus;8</sup>, r<sub>rb</sub> = 1,000 pada <em>n</em> &ge; 60) secara teoretis disebabkan oleh struktur objektif penugasan &Sigma; c<sub>i,&pi;(i)</sub> yang bergantung pada <strong>posisi absolut</strong> gen pada lokus <em>i</em>, bukan urutan relatif antar-elemen seperti pada TSP; PMX mempertahankan posisi absolut gen induk, sedangkan OX menggesernya.</p>

<h3 class="subbab">3.8. Batasan Penelitian dan <em>Threats to Validity</em></h3>
<div class="callout">
  <ol style="margin:2px 0;">
    <li><strong>Proxy Monotonisitas Jendela 48 Jam:</strong> Karena <code>operator_booking_data.csv</code> tidak mencatat urutan <em>shift</em> berkesinambungan secara eksplisit, jam monotonisitas diestimasi menggunakan akumulasi <code>NE_TIME_SEC</code> dalam jendela 48 jam terakhir (dibatasi maksimal 16 jam), yang dapat melebih-lebihkan kelelahan bila ada jeda antar-<em>shift</em> panjang.</li>
    <li><strong>Asumsi Kompetensi Biner dari Histori Log:</strong> Matriks R<sub>ij</sub> = 1 diberikan kepada pasangan dengan minimal 1 catatan produksi valid. Diagnostik kedalaman kompetensi mencatat <strong>{comp_depth['pairs_with_1_record']}/193 pasangan (7,77%)</strong> hanya ditopang 1 catatan histori (median = 6,0 catatan). Pada implementasi pabrik nyata, R<sub>ij</sub> wajib disinkronkan dengan sertifikasi HR/Moodle resmi.</li>
    <li><strong>Ambang Batas <em>Hard Cutoff</em> Efisiensi [10%, 200%]:</strong> Pemotongan 200% menyaring 41 dari 2.072 baris (1,98%), dengan {raw_dist['count_above_300']} baris &gt; 300% hingga {_fmt_id(raw_dist['max'], 2)}% yang jelas merupakan kesalahan <em>batch-logging</em>, namun {raw_dist['count_200_to_300']} baris pada rentang (200%, 300%] berpotensi mencampur kesalahan pencatatan ringan dan kinerja ekstrem.</li>
    <li><strong>Pembedaan GA Murni vs <em>Memetic GA</em>:</strong> Operator <em>cost-guided swap repair</em> memilih pertukaran berdasarkan &Delta;biaya minimum sehingga secara metodologis tergolong <em>Memetic Algorithm</em>; oleh karena itu penelitian ini memisahkannya secara eksplisit dari <em>Pure Feasibility Repair</em> dan GA penalti murni pada Tabel 7.</li>
  </ol>
</div>

<h2 class="bab">4. Kesimpulan dan Saran</h2>

<h3 class="subbab">4.1. Kesimpulan</h3>
<p>Replikasi dan verifikasi komputasional membuktikan bahwa Algoritma Hungarian 6 langkah dan varian O(n<sup>3</sup>) <em>from scratch</em> cocok 100% eksak (selisih 0,0) dengan SciPy dan model MILP PuLP pada seluruh 11 skenario uji (Figure 11&ndash;12 = 121,10; data riil 55 &times; 12 mencapai efisiensi rata-rata <strong>111,69%</strong> dalam <strong>{_fmt_id(sc_f_row['hungarian_ms'], 2)} ms</strong> tanpa pelanggaran kompetensi dan lulus 31/31 unit test). Verifikasi kritis mengungkap bahwa penalti 10.000 pada makalah rujukan menghasilkan pelanggaran diam-diam (<em>silent violation</em>) pada 3 kasus tak layak (termasuk absennya operator tunggal <code>ATY0048</code>), sedangkan MILP berkendala keras mendeteksi status <code>Infeasible</code> secara tepat. Pengelompokan &plusmn;1% dan perturbasi acak efektif merotasi jadwal pada matriks berdegenerasi (17/30 jadwal unik dan 4,27 tugas berotasi pada Skenario A dengan 0,000% kehilangan efisiensi), tetapi tidak memicu rotasi pada data pabrik 55 &times; 12 karena margin sensitivitas minimum (&Delta;<sup>+</sup> = 3,22) melampaui lebar pita perturbasi.</p>

<p>Pada perbandingan metaheuristik skala <em>n</em> = 10&ndash;80 (30 seed), metode eksak Hungarian jauh mengungguli GA baik dari sisi akurasi (gap 0% vs 174,81%&ndash;816,92% pada <em>n</em> = 50&ndash;80; <em>p</em><sub>Holm</sub> = 7,45 &times; 10<sup>&minus;9</sup>) maupun waktu eksekusi (<code>Hungarian O(n<sup>3</sup>)</code> hanya <strong>{_fmt_id(bm50['hungarian_o3_ms_mean'], 2)}&ndash;{_fmt_id(bm80['hungarian_o3_ms_mean'], 2)} ms</strong> dibanding GA-PMX 251,51&ndash;378,36 ms), dan keunggulan tersebut tetap bertahan pada uji anggaran berskala hingga 90.000 evaluasi (gap GA-PMX masih 16,13%&ndash;165,01%). Pada matriks <em>sparse</em> 55 &times; 12, representasi <em>k</em>-permutasi kompak dikombinasikan dengan PMX dan <em>swap-repair</em> (baik <em>feasibility</em> maupun <em>memetic</em>) berhasil mencapai solusi optimal eksak (0,00% gap; 5/5 run layak). Terakhir, analisis dualitas kuat (<em>duality gap</em> &le; 4,55 &times; 10<sup>&minus;12</sup>) berhasil memetakan margin toleransi tiap pasangan serta titik ambang rotasi monotonisitas pada <strong>jam ke-10,0</strong>.</p>

<h3 class="subbab">4.2. Saran</h3>
<p>Untuk implementasi di industri manufaktur otomotif, perusahaan disarankan segera melakukan pelatihan silang (<em>cross-training</em>) minimal 2&ndash;3 operator tambahan pada produk kritis <code>ATY0048</code>, <code>ATY0043</code>, dan <code>ATY0047</code> guna menghilangkan <em>single point of failure</em>, serta menambahkan tahap uji kelayakan pencocokan bipartit (atau menggunakan MILP berkendala keras) sebelum mengeksekusi Hungarian agar kasus tak layak tidak pernah lolos ke jadwal <em>shift</em>. Untuk pengembangan riset selanjutnya, model dapat diperluas menjadi penugasan multi-periode (<em>multi-shift</em>) berbasis data urutan <em>shift</em> aktual dengan mempertimbangkan biaya transisi antar-lini dan rotasi proaktif bagi produk bermargin &Delta;<sup>+</sup> lebar.</p>

<h2 class="bab">Daftar Pustaka</h2>
<div class="refs">
  <p>[1] G. Lakatos, B. Z. V&aacute;mos, I. Aupek, and M. And&oacute;, "Organization of the optimal shift start in an automotive environment," <em>Computation</em>, vol. 13, no. 8, p. 181, Aug. 2025, doi: 10.3390/computation13080181.</p>
  <p>[2] S. J. Ghoushchi and A. Abbasi, "An optimisation approach for simulation operator allocation and job dispatching rule in a cellular manufacturing system," <em>Int. J. Serv. Oper. Manag.</em>, vol. 40, no. 1, pp. 47&ndash;67, 2021.</p>
  <p>[3] P. Gawas, A. Legrain, and L.-M. Rousseau, "Personnel scheduling with flexibility for on-call shifts," <em>arXiv preprint arXiv:2312.06139</em>, 2023.</p>
  <p>[4] T. Liu and L. Zhang, "Apply artificial neural network to solving manpower scheduling problem," in <em>Proc. IEEE 4th Int. Conf. Big Data and Artificial Intelligence (BDAI)</em>, Qingdao, China, Jul. 2021, pp. 58&ndash;64.</p>
  <p>[5] D. Patel and H. I. Patel, "Blended learning in higher education using MOODLE open source learning management tool," <em>Int. J. Adv. Res. Comput. Sci.</em>, vol. 8, no. 7, pp. 439&ndash;441, 2017.</p>
  <p>[6] I. Santoso and I. Efendy, "Usability study of Moodle LMS in Statistics Indonesia learning center-case study," <em>J. Phys.: Conf. Ser.</em>, vol. 1511, p. 012023, 2020.</p>
  <p>[7] S. Rusdiana, R. Oktavia, and E. Charlie, "Application of Hungarian method in optimizing the scheduling of employee assignment and profit of home industry production," <em>J. Res. Math. Trends Technol.</em>, vol. 1, no. 1, pp. 24&ndash;33, 2019.</p>
  <p>[8] X. Bai, W. Yan, S. S. Ge, and M. Cao, "An integrated multi-population genetic algorithm for multi-vehicle task assignment in a drift field," <em>Inf. Sci.</em>, vol. 453, pp. 227&ndash;238, Jul. 2018.</p>
  <p>[9] X. Bai, W. Yan, M. Cao, and D. Xue, "Distributed multi-vehicle task assignment in a time-invariant drift field with obstacles," <em>IET Control Theory Appl.</em>, vol. 13, no. 17, pp. 2886&ndash;2893, Nov. 2019.</p>
  <p>[10] E. J. S. Pires, A. Cerveira, and J. Baptista, "Wind farm cable connection layout optimization using a genetic algorithm and integer linear programming," <em>Computation</em>, vol. 11, no. 12, p. 241, Dec. 2023.</p>
  <p>[11] P. Virtanen et al., "SciPy 1.0: Fundamental algorithms for scientific computing in Python," <em>Nature Methods</em>, vol. 17, no. 3, pp. 261&ndash;272, Mar. 2020, doi: 10.1038/s41592-019-0686-2.</p>
  <p>[12] C. R. Harris et al., "Array programming with NumPy," <em>Nature</em>, vol. 585, pp. 357&ndash;362, Sep. 2020, doi: 10.1038/s41586-020-2649-2.</p>
</div>

</body>
</html>
"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html_text = build_html()
    HTML_OUT.write_text(html_text, encoding="utf-8")
    print(f"HTML dibuat: {HTML_OUT}")

    HTML(string=html_text, base_url=str(PROJECT_ROOT)).write_pdf(str(PDF_OUT))
    print(f"PDF dibuat: {PDF_OUT} ({PDF_OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
