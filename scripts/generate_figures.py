#!/usr/bin/env python3
"""
Generate 8 clean, publication-grade vector PDF figures (and PNG previews for visual QA)
for Elsevier Computers & Security from frozen results_v2_final/ CSVs and JSONs.
Design principles:
- High whitespace, zero formula walls, editable TrueType fonts (pdf.fonttype=42).
- Consistent colorblind-safe publication palette across all 8 figures.
- Direct labels where uncluttered; clean top/right spine removal; >= 8 pt legible typography.
"""
import os, sys, csv, json
from collections import defaultdict, Counter
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results_v2_final"
FIG = f"{ROOT}/manuscript/figures"
os.makedirs(FIG, exist_ok=True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# Global Elsevier Computers & Security publication styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
})

# Unified restrained publication palette
COL = {
    "exact":   "#1B365D",  # Deep Navy (Hero exact)
    "dual":    "#0D9488",  # Teal (Hero scalable dual)
    "maxsat":  "#D97706",  # Warm Amber
    "mono":    "#B91C1C",  # Crimson
    "mincut":  "#7C3AED",  # Violet
    "wgrd":    "#475569",  # Slate
    "mwgrd":   "#64748B",  # Light Slate
    "deg":     "#2563EB",  # Royal Blue
    "local":   "#0284C7",  # Sky Blue
    "rule":    "#9A3412",  # Burnt Rust
    "noscope": "#78716C",  # Warm Stone
    "accent":  "#E11D48",  # Highlight Rose
    "bg_soft": "#F8FAFC",
    "border":  "#CBD5E1",
}

def save_fig(fig, name):
    pdf_path = f"{FIG}/{name}.pdf"
    png_path = f"{FIG}/{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")

def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

with open(f"{RES}/CONFIRMATION_SUMMARY_v2_FINAL.json") as f:
    SUM = json.load(f)
with open(f"{RES}/PLAN_A_SUPPLEMENT_SUMMARY.json") as f:
    SUP = json.load(f)


# ============================================================================
# FIGURE 1: Clean Conceptual CMFH Architecture & Closed-Loop CEGLI Workflow
# ============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.08, 1.0]}, layout="constrained")
    ax1.set_xlim(0, 10.0); ax1.set_ylim(0, 6.2); ax1.axis("off")
    ax2.set_xlim(0, 11.15); ax2.set_ylim(0, 6.2); ax2.axis("off")

    def box(ax, x, y, w, h, title, sub="", fc="#F8FAFC", ec="#1B365D", tc="#0F172A", lw=1.2, title_fs=8.5, sub_fs=7.3):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if sub:
            ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc)
            ax.text(x + w/2, y + h*0.28, sub, ha="center", va="center", fontsize=sub_fs, color="#334155")
        else:
            ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc)

    def arrow(ax, x1, y1, x2, y2, col="#334155", rad=0.0, ls="-", lw=1.3):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=5,head_width=3.2",
                              color=col, linestyle=ls, linewidth=lw)
        ax.add_patch(arr)

    # Panel (a): Unified Cloud-Native CMFH Abstraction
    ax1.text(0.0, 5.95, "(a) Unified Coupled Monotone Fixed-Point Hypergraph (CMFH)",
             fontsize=9.5, fontweight="bold", color="#0F172A")

    # Left: two cloud ecosystems
    box(ax1, 0.2, 3.85, 3.3, 1.45, "AWS IAM Policy Graph",
        "Roles, AssumeRole, PassRole\nPolicy attachments & grants", fc="#EFF6FF", ec="#2563EB")
    box(ax1, 0.2, 1.75, 3.3, 1.45, "Kubernetes RBAC State",
        "Rules, Bindings, Aggregated Roles\nPod/SA pivots & cluster-admin", fc="#F0FDFA", ec="#0D9488")

    # Center: CMFH compilation
    box(ax1, 4.15, 2.75, 2.35, 1.65, "CMFH Compiler",
        "AND hyperedges\nOR escalation paths\nShared control cuts", fc="#FEF3C7", ec="#D97706")

    # Right: two failure modes of prior abstractions
    box(ax1, 7.1, 3.9, 2.7, 1.35, "Conjunctive Pivot",
        "Requires multi-fact AND\n(MinCut misses coupling)", fc="#FFF1F2", ec="#E11D48")
    box(ax1, 7.1, 1.85, 2.7, 1.35, "Unbounded Closure",
        "Depth > H relay chains\n(Fixed-H MaxSAT unsafe)", fc="#FFF1F2", ec="#E11D48")

    # Bottom banner
    box(ax1, 0.2, 0.22, 9.6, 1.02, "Exact Interdiction Objective",
        "Select minimum-cost control subset S so exact fixed-point closure has zero escalation paths",
        fc="#F1F5F9", ec="#1B365D", lw=1.1, sub_fs=7.1)

    arrow(ax1, 3.55, 4.55, 4.12, 3.85, col="#2563EB")
    arrow(ax1, 3.55, 2.45, 4.12, 3.35, col="#0D9488")
    arrow(ax1, 6.55, 3.85, 7.08, 4.50, col="#D97706")
    arrow(ax1, 6.55, 3.30, 7.08, 2.55, col="#D97706")
    arrow(ax1, 5.32, 2.70, 5.32, 1.25, col="#1B365D")

    # Panel (b): Closed-Loop CEGLI-Exact & CEGLI-Dual Engine
    ax2.text(0.0, 5.95, "(b) Counterexample-Guided Lazy Interdiction (CEGLI)",
             fontsize=9.5, fontweight="bold", color="#0F172A")

    box(ax2, 0.2, 4.45, 4.0, 1.05, "1. Sound Kernelization",
        "Prune dead/dominated controls;\nlock forced single-control cuts", fc="#F1F5F9", ec="#475569")
    box(ax2, 5.05, 4.45, 4.2, 1.05, "2. Master Hitting-Set Solver",
        "CEGLI-Exact: Lazy ILP Master\nCEGLI-Dual: LP Dual + Restricted ILP", fc="#EFF6FF", ec="#1B365D", lw=1.5)
    box(ax2, 5.05, 2.35, 4.2, 1.25, "3. Fixed-Point Witness Oracle",
        "Exact closure check (unbounded depth)\n1-minimal core shrink + disjoint pack", fc="#F0FDFA", ec="#0D9488", lw=1.5)
    box(ax2, 0.2, 2.35, 4.0, 1.25, "4. Certified Safe Policy",
        "Exact OPT (CEGLI-Exact) or\nCertified Dual Gap UB/LB (CEGLI-Dual)", fc="#ECFDF5", ec="#059669", lw=1.4)

    box(ax2, 0.2, 0.22, 10.1, 1.32, "Key Algorithmic Separation",
        "• Integer Master uses unweighted BFS + disjoint packing (fast cut batches, low overhead)\n"
        "• Dual Lower Bound uses Dijkstra fractional separation (exact violated cut iff cost < 1)\n"
        "• Independent forward verifier confirms zero residual escalation paths on every output",
        fc="#F8FAFC", ec="#94A3B8", lw=1.0, sub_fs=7.1)

    arrow(ax2, 4.26, 4.98, 5.00, 4.98, col="#1B365D")
    arrow(ax2, 7.15, 4.40, 7.15, 3.65, col="#1B365D")
    ax2.text(6.95, 4.02, "Candidate S", fontsize=7.4, color="#1B365D", fontweight="bold", ha="right", va="center")

    # Feedback cut arrow cleanly on the right margin
    arrow(ax2, 9.32, 2.98, 9.32, 4.98, col="#E11D48", rad=0.38, lw=1.5)
    ax2.text(10.48, 4.02, "Minimal\nCut(s)", fontsize=7.4, color="#E11D48", fontweight="bold", ha="center", va="center")

    # Safe exit arrow
    arrow(ax2, 5.00, 2.98, 4.26, 2.98, col="#059669", lw=1.5)
    ax2.text(4.63, 3.24, "Safe", fontsize=7.6, color="#059669", fontweight="bold", ha="center")

    save_fig(fig, "fig1_cmfh_architecture")


# ============================================================================
# FIGURE 2: E1 AWS IAM Sealed Benchmark (Optimality Gap + Runtime ECDF)
# ============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]}, layout="constrained")

    # Panel (a): Grouped bar chart of Exact-98 mean gap (%) + 95% CI
    methods = [
        ("CEGLI-Exact", "CEGLI-Exact"),
        ("CEGLI-Dual", "CEGLI-Dual"),
        ("Local-Greedy", "Local-Grd"),
        ("W-Greedy", "W-Greedy"),
        ("MW-Greedy", "MW-Greedy"),
        ("Directed-MinCut", "MinCut*"),
        ("Deg-Greedy", "Deg-Greedy"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    u_means, u_lo, u_hi = [], [], []
    s_means, s_lo, s_hi = [], [], []
    for k, _ in methods:
        for mode, ms, los, his in [("unit", u_means, u_lo, u_hi), ("structural_disruption", s_means, s_lo, s_hi)]:
            d = SUM["E1_IAM_sealed_test"][mode]["methods"][k]
            if k == "CEGLI-Exact":
                m, ci = 0.0, [0.0, 0.0]
            else:
                m, ci = d["exact_cohort_mean_gap_pct"], d["exact_cohort_ci95"]
            ms.append(m)
            los.append(max(0.0, m - ci[0]))
            his.append(max(0.0, ci[1] - m))

    b1 = ax1.bar(x - w/2, u_means, width=w, color=COL["exact"], alpha=0.90, label="Unit Cost",
                 yerr=[u_lo, u_hi], capsize=2.8, error_kw={"elinewidth": 0.9, "ecolor": "#0F172A"})
    b2 = ax1.bar(x + w/2, s_means, width=w, color=COL["dual"], alpha=0.88, label="Structural Disruption Cost",
                 yerr=[s_lo, s_hi], capsize=2.8, error_kw={"elinewidth": 0.9, "ecolor": "#0F172A"})

    for rect, val in zip(b1, u_means):
        if val > 0.1:
            ax1.text(rect.get_x() + rect.get_width()/2, val + u_hi[list(b1).index(rect)] + 3.0,
                     f"{val:.1f}%", ha="center", va="bottom", fontsize=6.8, color=COL["exact"], fontweight="bold")
    for idx, (rect, val) in enumerate(zip(b2, s_means)):
        if val > 0.1:
            ax1.text(rect.get_x() + rect.get_width()/2, val + s_hi[idx] + 3.0,
                     f"{val:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#0F766E", fontweight="bold")
    ax1.text(0.5, 5.0, "0.00% gap\n(98/98 OPT)", ha="center", va="bottom", fontsize=7.4, color=COL["exact"], fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods], rotation=18, ha="right")
    ax1.set_ylabel("Mean Optimality Gap vs. OPT (%)")
    ax1.set_ylim(0, 195)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) AWS IAM Exact-Solved Cohort (n = 98, 95% Bootstrap CI)")
    ax1.legend(loc="upper left")
    ax1.text(0.02, 0.72, "*MinCut raw output unsafe\n on 76/100 tasks (repaired)",
             transform=ax1.transAxes, fontsize=7.2, color=COL["mincut"],
             bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#DDD6FE", lw=0.7))

    # Panel (b): Runtime ECDF on sealed IAM structural_disruption (100 tasks)
    rows = read_csv(f"{RES}/e1_iam_structural_disruption_raw.csv")
    series = [
        ("CEGLI-Exact (98/100 OPT)", [float(r["exact_ms"]) for r in rows if r["exact_status"] == "OPTIMAL"], COL["exact"], "-", 2.0),
        ("CEGLI-Dual (100/100 Safe)", [float(r["dual_ms"]) for r in rows], COL["dual"], "--", 2.0),
        ("MaxSAT RC2 (91/100; 7 unsafe)", [float(r["mono_maxsat_ms"]) for r in rows if r["mono_maxsat_status"] == "OPTIMAL"], COL["maxsat"], "-.", 1.8),
        ("Mono-MILP (92/100; 5 unsafe)", [float(r["mono_milp_ms"]) for r in rows if r["mono_milp_status"] == "OPTIMAL"], COL["mono"], ":", 2.0),
    ]
    for lbl, vals, col, ls, lw in series:
        sv = np.sort(vals)
        y = np.arange(1, len(sv) + 1) / 100.0 * 100.0
        ax2.step(sv, y, where="post", label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax2.set_xscale("log")
    ax2.set_xlim(0.25, 25000)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Single-Core Wall-Clock Runtime (ms, log scale)")
    ax2.set_ylabel("Tasks Solved & Verified Safe (%)")
    ax2.grid(True, which="major")
    ax2.set_title("(b) Runtime ECDF on Sealed IAM Benchmark (Structural Cost)")
    ax2.legend(loc="lower right", fontsize=7.5)
    ax2.annotate("108.6× faster vs. MILP\n18.2× faster vs. MaxSAT",
                 xy=(1.74, 50), xytext=(12, 28),
                 arrowprops=dict(arrowstyle="->", color=COL["exact"], lw=1.0),
                 fontsize=7.5, fontweight="bold", color=COL["exact"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#BFDBFE", lw=0.7))

    save_fig(fig, "fig2_e1_iam_comparison")


# ============================================================================
# FIGURE 3: E2 K8s Held-Out Clusters + Cross-Ecosystem Heuristic Inversion
# ============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0]}, layout="constrained")

    # Panel (a): Horizontal bar chart of E2 K8s held-out mean gap (%)
    order = [
        ("Rule-Only", "Rule-Only", COL["rule"]),
        ("No-Scope-Down", "No-Scope-Down", COL["noscope"]),
        ("MW-Greedy", "MW-Greedy", COL["mwgrd"]),
        ("W-Greedy", "W-Greedy", COL["wgrd"]),
        ("Binding-Only", "Binding-Only", COL["local"]),
        ("Local-Greedy", "Local-Greedy", COL["local"]),
        ("Directed-MinCut", "MinCut (100% unsafe*)", COL["mincut"]),
        ("Deg-Greedy", "Deg-Greedy", COL["deg"]),
        ("CEGLI-Dual", "CEGLI-Dual (6.7 ms)", COL["dual"]),
        ("CEGLI-Exact", "CEGLI-Exact (42.2 ms)", COL["exact"]),
    ]
    y = np.arange(len(order))
    means, lo, hi, cols, lbls = [], [], [], [], []
    for k, lbl, c in order:
        d = SUM["E2_K8s_sealed_heldout"]["methods"][k]
        m, ci = d["mean_gap"], d["ci95"]
        means.append(m); lo.append(max(0.0, m - ci[0])); hi.append(max(0.0, ci[1] - m))
        cols.append(c); lbls.append(lbl)

    bars = ax1.barh(y, means, color=cols, alpha=0.88, height=0.66,
                    xerr=[lo, hi], capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#0F172A"})
    for idx, (m, h) in enumerate(zip(means, hi)):
        txt = "0.00% (51/51 OPT)" if m == 0.0 else f"{m:.2f}%"
        ax1.text(m + h + 3.5, idx, txt, va="center", ha="left", fontsize=7.4,
                 fontweight="bold" if m < 1.0 else "normal",
                 color=cols[idx] if m < 1.0 else "#1E293B")

    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls)
    ax1.set_xlim(0, 260)
    ax1.set_xlabel("Mean Optimality Gap vs. OPT (%, 95% Bootstrap CI)")
    ax1.xaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Sealed Kubernetes Held-Out Clusters (n = 51, 12 Unseen Charts)")

    # Panel (b): Cross-Ecosystem Heuristic Inversion Scatter (IAM Struct Gap vs K8s Gap)
    pts = [
        ("CEGLI-Exact & Dual", 0.0, 0.0, COL["exact"], "*", 180, (8.0, 8.0), False),
        ("Deg-Greedy", 100.02, 0.28, COL["deg"], "D", 65, (68.0, 16.0), True),
        ("W-Greedy", 14.58, 123.95, COL["wgrd"], "s", 60, (44.0, 134.0), True),
        ("MW-Greedy", 20.84, 126.46, COL["mwgrd"], "^", 65, (56.0, 118.0), True),
        ("Local-Greedy", 22.90, 112.64, COL["local"], "v", 65, (56.0, 101.0), True),
        ("Directed-MinCut", 24.13, 109.01, COL["mincut"], "o", 65, (42.0, 84.0), True),
    ]
    ax2.axvspan(10, 118, color="#FEF2F2", alpha=0.45, zorder=0)
    ax2.axhspan(15, 148, color="#FFF7ED", alpha=0.45, zorder=0)
    ax2.axhline(0, color="#CBD5E1", lw=0.7, zorder=1)
    ax2.axvline(0, color="#CBD5E1", lw=0.7, zorder=1)

    for name, gx, gy, col, mk, sz, tpos, use_arr in pts:
        ax2.scatter([gx], [gy], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.7)
        lbl = f"{name} ({gx:.1f}%, {gy:.1f}%)" if (gx > 0 or gy > 0) else "CEGLI-Exact & Dual\n(0.0%, 0.0%)"
        kw = dict(arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8)) if use_arr else {}
        ax2.annotate(lbl, xy=(gx, gy), xytext=tpos, textcoords="data",
                     fontsize=7.2, fontweight="bold" if gx == 0 else "normal",
                     color=col if gx == 0 else "#1E293B", va="center", **kw)

    ax2.set_xlim(-6, 116)
    ax2.set_ylim(-10, 146)
    ax2.set_xlabel("AWS IAM Structural-Cost Gap (%)")
    ax2.set_ylabel("Kubernetes RBAC Held-Out Gap (%)")
    ax2.grid(True)
    ax2.set_title("(b) Cross-Ecosystem Heuristic Inversion")
    ax2.text(72, 54, "No single heuristic\ngeneralizes across\nboth cloud ecosystems",
             ha="center", va="center", fontsize=7.8, style="italic", color="#991B1B",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#FCA5A5", lw=0.8))

    save_fig(fig, "fig3_e2_k8s_heldout")


# ============================================================================
# FIGURE 4: E3 Component Ablation Ladder (3 Panels)
# ============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), layout="constrained")
    variants = [
        ("CEGLI-Basic", "Basic"),
        ("CEGLI+Kernel", "+Kernel"),
        ("CEGLI+Shrink", "+Shrink"),
        ("CEGLI-Exact(Full)", "Exact\n(BFS)"),
        ("CEGLI+CostOracle", "+Dijkstra\n(Int)"),
        ("CEGLI-Dual", "CEGLI-\nDual"),
    ]
    panels = [
        ("IAM-unit", "(a) AWS IAM (Unit Cost)", SUM["E1_IAM_sealed_test"]["unit"]["ablation"]),
        ("IAM-struct", "(b) AWS IAM (Structural Cost)", SUM["E1_IAM_sealed_test"]["structural_disruption"]["ablation"]),
        ("K8s-HO", "(c) K8s Held-Out (51 Clusters)", SUM["E2_K8s_sealed_heldout"]["ablation"]),
    ]

    x = np.arange(len(variants))
    w = 0.36
    for ax, (_, title, abl) in zip(axes, panels):
        meds = [abl[k]["med_ms"] for k, _ in variants]
        p95s = [abl[k]["p95_ms"] for k, _ in variants]
        b1 = ax.bar(x - w/2, meds, width=w, color=COL["exact"], alpha=0.90, label="Median (p50)")
        b2 = ax.bar(x + w/2, p95s, width=w, color=COL["dual"], alpha=0.78, label="Tail (p95)")
        ax.set_yscale("log")
        ax.set_ylim(0.8, max(p95s) * 3.0)
        for rect, v in zip(b1, meds):
            ax.text(rect.get_x() + rect.get_width()/2, v * 1.15, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=6.5, color=COL["exact"], fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in variants], fontsize=7.4)
        ax.set_title(title)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        # Highlight winner Exact(Full) & Dual
        ax.axvspan(2.55, 3.45, color="#EFF6FF", alpha=0.55, zorder=0)
        ax.axvspan(4.55, 5.45, color="#F0FDFA", alpha=0.55, zorder=0)

    axes[0].set_ylabel("Single-Core Runtime (ms, log scale)")
    axes[0].legend(loc="upper right")
    # Annotate iteration drop on K8s
    axes[2].annotate("Iters: 25 → 5\n(7.7× faster)", xy=(3, 42.17), xytext=(1.2, 16),
                     arrowprops=dict(arrowstyle="->", color=COL["exact"], lw=1.0),
                     fontsize=7.2, fontweight="bold", color=COL["exact"],
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#93C5FD", lw=0.7))

    save_fig(fig, "fig4_e3_ablation")


# ============================================================================
# FIGURE 5: E4 Enterprise Scaling — Latency & OS-Level Peak RSS (2x2 Grid)
# ============================================================================
def make_fig5():
    rows = read_csv(f"{RES}/e4_scaling_rss_raw.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), layout="constrained")

    suites = [("K8s-MultiTenant", "Kubernetes Multi-Tenant (x1–x16)"), ("IAM-MultiAccount", "AWS IAM Multi-Account (x1–x16)")]
    scales = [1, 2, 4, 8, 12, 16]

    for col_idx, (suite, stitle) in enumerate(suites):
        ax_lat = axes[0, col_idx]
        ax_rss = axes[1, col_idx]
        ctrls, ex_ms, du_ms, wg_ms, mo_ms_x, mo_ms_y = [], [], [], [], [], []
        ex_rss, du_rss, mo_rss_x, mo_rss_y = [], [], [], []
        blow_x = []
        for sc in scales:
            grp = [r for r in rows if r["suite"] == suite and int(r["scale"]) == sc]
            mc = float(np.median([float(r["n_controls"]) for r in grp]))
            ctrls.append(mc)
            ex_ms.append(float(np.median([float(r["exact_ms"]) for r in grp])))
            du_ms.append(float(np.median([float(r["dual_ms"]) for r in grp])))
            wg_ms.append(float(np.median([float(r["w_greedy_ms"]) for r in grp])))
            ex_rss.append(float(np.median([float(r["exact_rss_peak_mb"]) for r in grp])))
            du_rss.append(float(np.median([float(r["dual_rss_peak_mb"]) for r in grp])))
            valid_mo_ms = [float(r["mono_ms_valid"]) for r in grp if r["mono_ms_valid"] != ""]
            valid_mo_rss = [float(r["mono_rss_peak_mb"]) for r in grp if r["mono_rss_peak_mb"] != ""]
            if valid_mo_ms:
                mo_ms_x.append(mc); mo_ms_y.append(float(np.median(valid_mo_ms)))
                mo_rss_x.append(mc); mo_rss_y.append(float(np.median(valid_mo_rss)))
            else:
                blow_x.append(mc)

        # Top row: Latency
        ax_lat.plot(ctrls, ex_ms, marker="o", color=COL["exact"], lw=2.0, ms=5.5, label="CEGLI-Exact (18/18 OPT)")
        ax_lat.plot(ctrls, du_ms, marker="s", color=COL["dual"], lw=2.0, ms=5.2, ls="--",
                    label="CEGLI-Dual (0.00% gap)" if col_idx == 0 else "CEGLI-Dual (≤0.59% cert)")
        ax_lat.plot(ctrls, wg_ms, marker="^", color=COL["wgrd"], lw=1.4, ms=4.8, ls=":", label="W-Greedy (suboptimal)")
        if mo_ms_x:
            ax_lat.plot(mo_ms_x, mo_ms_y, marker="X", color=COL["mono"], lw=1.8, ms=7.0, label="Monolithic-MILP (valid)")
        if blow_x:
            ax_lat.scatter(blow_x, [12000]*len(blow_x), marker="x", s=55, color=COL["mono"], lw=1.8, label="Mono-MILP MEM_BLOWUP")
            ax_lat.text(np.mean(blow_x), 16500, "Mono-MILP: 0/3 MEM_BLOWUP", ha="center", va="bottom",
                        fontsize=7.3, color=COL["mono"], fontweight="bold")
        ax_lat.set_yscale("log")
        ax_lat.set_ylim(2, 42000)
        ax_lat.set_xlabel("Controllable Policy Entities (|C|)")
        ax_lat.set_ylabel("Median Single-Core Latency (ms)")
        ax_lat.set_title(f"({'a' if col_idx==0 else 'b'}) {stitle} — Runtime")
        ax_lat.grid(True)
        ax_lat.legend(loc="lower right", fontsize=7.2)

        # Bottom row: OS Peak RSS (VmHWM)
        ax_rss.plot(ctrls, ex_rss, marker="o", color=COL["exact"], lw=2.0, ms=5.5, label="CEGLI-Exact Peak RSS")
        ax_rss.plot(ctrls, du_rss, marker="s", color=COL["dual"], lw=2.0, ms=5.2, ls="--", label="CEGLI-Dual Peak RSS")
        if mo_rss_x:
            ax_rss.plot(mo_rss_x, mo_rss_y, marker="X", color=COL["mono"], lw=1.9, ms=7.2, label="Monolithic-MILP Peak RSS")
            for mx, my in zip(mo_rss_x, mo_rss_y):
                ax_rss.text(mx, my + 28, f"{my:.0f} MB", ha="center", va="bottom", fontsize=7.2,
                            color=COL["mono"], fontweight="bold")
        ax_rss.axhline(129.0 if col_idx == 0 else 121.0, color="#94A3B8", lw=0.9, ls=":", label="Python/SciPy base RSS")
        ax_rss.set_ylim(80, 920 if col_idx == 0 else 440)
        ax_rss.set_xlabel("Controllable Policy Entities (|C|)")
        ax_rss.set_ylabel("OS Peak RSS VmHWM (MB)")
        ax_rss.set_title(f"({'c' if col_idx==0 else 'd'}) {stitle} — Isolated OS Peak RSS")
        ax_rss.grid(True)
        ax_rss.legend(loc="upper right", fontsize=7.2)
        ax_rss.annotate(f"x16 solver delta:\nExact +{ex_rss[-1]-(129.0 if col_idx==0 else 121.0):.1f} MB\nDual +{du_rss[-1]-(129.0 if col_idx==0 else 121.0):.1f} MB",
                        xy=(ctrls[-1], ex_rss[-1]), xytext=(ctrls[-1]*0.55, 420 if col_idx==0 else 255),
                        arrowprops=dict(arrowstyle="->", color=COL["exact"], lw=1.0),
                        fontsize=7.3, color=COL["exact"], fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#BFDBFE", lw=0.7))

    save_fig(fig, "fig5_e4_scaling_latency_rss")


# ============================================================================
# FIGURE 6: E5 Dual-Ecosystem Weight Sensitivity & Certified Budget Pareto
# ============================================================================
def make_fig6():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.65), layout="constrained")
    sigmas = [0.10, 0.25, 0.50]

    # Panel (a): K8s weight sensitivity
    k8s_s = SUM["E5a_weight_sensitivity"]
    for name, key, col, mk, ls in [
        ("CEGLI-Dual", "CEGLI-Dual", COL["dual"], "o", "-"),
        ("Deg-Greedy", "Deg-Greedy", COL["deg"], "D", "--"),
        ("MinCut", "MinCut", COL["mincut"], "^", "-."),
        ("W-Greedy", "W-Greedy", COL["wgrd"], "s", ":"),
    ]:
        ys = [k8s_s[f"sigma_{s:.2f}"][key]["mean"] for s in sigmas]
        ax1.plot(sigmas, ys, marker=mk, color=col, lw=1.9, ls=ls, label=name)
    ax1.set_xticks(sigmas)
    ax1.set_xticklabels(["0.10", "0.25", "0.50"])
    ax1.set_xlabel("Log-Normal Weight Noise (σ)")
    ax1.set_ylabel("Mean Optimality Gap (%)")
    ax1.set_ylim(-5, 120)
    ax1.grid(True)
    ax1.set_title("(a) K8s Weight Perturbation (n = 300)")
    ax1.legend(loc="upper right", fontsize=7.3)

    # Panel (b): IAM weight sensitivity
    iam_s = SUP["E5a_iam_sensitivity"]
    for name, key, col, mk, ls in [
        ("CEGLI-Dual", "CEGLI-Dual_true_gap", COL["dual"], "o", "-"),
        ("W-Greedy", "W-Greedy", COL["wgrd"], "s", ":"),
        ("MinCut", "MinCut", COL["mincut"], "^", "-."),
        ("Deg-Greedy", "Deg-Greedy", COL["deg"], "D", "--"),
    ]:
        ys = [iam_s[f"sigma_{s:.2f}"][key] for s in sigmas]
        ax2.plot(sigmas, ys, marker=mk, color=col, lw=1.9, ls=ls, label=name)
    ax2.set_xticks(sigmas)
    ax2.set_xticklabels(["0.10", "0.25", "0.50"])
    ax2.set_xlabel("Log-Normal Weight Noise (σ)")
    ax2.set_ylabel("Mean Optimality Gap (%)")
    ax2.set_ylim(-6, 160)
    ax2.grid(True)
    ax2.set_title("(b) AWS IAM Weight Perturbation (n = 300)")
    ax2.legend(loc="center right", fontsize=7.3)

    # Panel (c): Certified Budgeted Max-Shielding Pareto Frontier
    bdata = SUP["E5c_budget_certified"]["by_budget"]
    pcts = [0, 20, 40, 60, 80, 100]
    cb = [bdata[f"B_{p}pct"]["cegli_budget_pct"] for p in pcts]
    wg = [bdata[f"B_{p}pct"]["w_greedy_pct"] for p in pcts]
    ro = [bdata[f"B_{p}pct"]["rule_only_pct"] for p in pcts]

    ax3.plot(pcts, cb, marker="o", color=COL["exact"], lw=2.2, ms=5.8, label="CEGLI-Budget (120/120 OPT)")
    ax3.plot(pcts, ro, marker="^", color=COL["rule"], lw=1.7, ms=5.2, ls="--", label="Rule-Only Prefix")
    ax3.plot(pcts, wg, marker="s", color=COL["wgrd"], lw=1.7, ms=5.0, ls=":", label="W-Greedy Prefix")
    ax3.fill_between(pcts, ro, cb, color=COL["exact"], alpha=0.10)
    delta_pp = cb[-1] - ro[-1]
    ax3.annotate(f"+{delta_pp:.1f} pp at\n100% OPT budget", xy=(99, 98), xytext=(52, 46),
                 arrowprops=dict(arrowstyle="->", color=COL["exact"], lw=1.1, connectionstyle="arc3,rad=-0.15"),
                 fontsize=7.4, fontweight="bold", color=COL["exact"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#93C5FD", lw=0.7))
    ax3.set_xticks(pcts)
    ax3.set_xlabel("Hardening Budget (% of Full OPT)")
    ax3.set_ylabel("Shielded Untrusted Subjects (%)")
    ax3.set_ylim(-4, 108)
    ax3.grid(True)
    ax3.set_title("(c) Budgeted Max-Shielding Pareto (n = 120)")
    ax3.legend(loc="upper left", fontsize=7.2)

    save_fig(fig, "fig6_e5_robustness_pareto")


# ============================================================================
# FIGURE 7: Residual Boundary & Bounded-Horizon Safety Failures (E5b)
# ============================================================================
def make_fig7():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85), gridspec_kw={"width_ratios": [1.05, 1.0]}, layout="constrained")

    # Panel (a): HORIZON_UNSAFE under-remediation cases on IAM structural_disruption
    cases = [
        ("pt-93\n(|C|=37)", 4.0, 2.0, 2.0),
        ("pt-14\n(|C|=77)", 20.0, 18.0, 18.0),
        ("pt-49\n(|C|=88)", 26.0, 22.0, 22.0),
        ("pt-34\n(|C|=270)", 87.0, 84.0, 84.0),
        ("pt-78\n(|C|=627)", 23.0, np.nan, 15.0),
    ]
    x = np.arange(len(cases))
    w = 0.27
    opt_v = [c[1] for c in cases]
    milp_v = [c[2] if not np.isnan(c[2]) else 0.0 for c in cases]
    sat_v = [c[3] for c in cases]

    ax1.bar(x - w, opt_v, width=w, color=COL["exact"], label="CEGLI-Exact (Verified Safe OPT)")
    ax1.bar(x, milp_v, width=w, color=COL["mono"], alpha=0.82, hatch="//", edgecolor="white", label="Mono-MILP H=6 (UNSAFE)")
    ax1.bar(x + w, sat_v, width=w, color=COL["maxsat"], alpha=0.85, hatch="\\\\", edgecolor="white", label="MaxSAT RC2 H=6 (UNSAFE)")

    for i, (nm, o, m, s) in enumerate(cases):
        ax1.text(i - w, o + 1.8, f"{o:.0f}", ha="center", va="bottom", fontsize=7.2, color=COL["exact"], fontweight="bold")
        if np.isnan(m):
            ax1.text(i, 3.5, "MEM\nBLOW", ha="center", va="bottom", fontsize=6.4, color=COL["mono"], fontweight="bold")
        else:
            ax1.text(i, m + 1.8, f"{m:.0f}", ha="center", va="bottom", fontsize=7.0, color=COL["mono"])
        ax1.text(i + w, s + 1.8, f"{s:.0f}", ha="center", va="bottom", fontsize=7.0, color="#B45309")

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cases])
    ax1.set_ylabel("Remediation Cost (Structural Weight)")
    ax1.set_ylim(0, 104)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Bounded-Horizon (H = 6) Silent Safety Failures")
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel (b): Dense residual boundary tasks pt-36 (|C|=1230) & pt-43 (|C|=4223) on unit cost
    b_labels = ["Dual LB\n(Valid Lower)", "CEGLI-Dual\n(Safe UB)", "MinCut\n(Repaired)", "MW-Greedy", "W-Greedy"]
    pt36 = [58.0, 58.0, 95.0, 210.0, 115.0]
    pt43 = [93.0, 213.0, 150.0, 521.0, 945.0]
    xb = np.arange(len(b_labels))
    wb = 0.36
    b1 = ax2.bar(xb - wb/2, pt36, width=wb, color=COL["dual"], alpha=0.90, label="pt-36 (|C| = 1,230)")
    b2 = ax2.bar(xb + wb/2, pt43, width=wb, color=COL["exact"], alpha=0.88, label="pt-43 (|C| = 4,223)")
    ax2.set_yscale("log")
    ax2.set_ylim(20, 2200)
    for rect, v in zip(b1, pt36):
        ax2.text(rect.get_x() + rect.get_width()/2, v * 1.12, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, color="#0F766E", fontweight="bold")
    for rect, v in zip(b2, pt43):
        ax2.text(rect.get_x() + rect.get_width()/2, v * 1.12, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, color=COL["exact"], fontweight="bold")

    ax2.annotate("Exact OPT\ncertified\n(58 = 58)", xy=(0.82, 58), xytext=(0.15, 290),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.0),
                 fontsize=7.2, fontweight="bold", color="#0F766E",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec="#99F6E4", lw=0.7))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_labels, fontsize=7.6)
    ax2.set_ylabel("Unit Remediation Cost (log scale)")
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Residual Boundary on Dense IAM Instances")
    ax2.legend(loc="upper left", fontsize=7.5)

    save_fig(fig, "fig7_horizon_unsafe_anatomy")


# ============================================================================
# FIGURE 8: K8s Mechanistic Control Breakdown & Per-Cluster Cost Savings
# ============================================================================
def make_fig8():
    # Compute exact control-type breakdown on the 51 held-out K8s clusters using the frozen builder
    import run_all_v2_final as rv
    from cmfh_core import solve_cegli_exact, solve_greedy_baseline
    heldout_parsed = rv.load_heldout_k8s_charts()
    clusters = rv.build_k8s_heldout_clusters_v2(heldout_parsed)

    method_counts = {m: Counter() for m in ("CEGLI-Exact", "Deg-Greedy", "W-Greedy", "Rule-Only")}
    for cid, _seed, _charts, m, o in clusters:
        ex = solve_cegli_exact(o, True, False, True, True, time_limit=15.0)
        dg = solve_greedy_baseline(o, mode="deg_greedy", time_limit=10.0)
        wg = solve_greedy_baseline(o, mode="w_greedy", time_limit=10.0)
        ro = solve_greedy_baseline(o, mode="w_greedy", allowed_filter=lambda c: c[0] == "RULE", time_limit=10.0)
        for mname, sol in [("CEGLI-Exact", ex["solution"]), ("Deg-Greedy", dg["solution"]),
                           ("W-Greedy", wg["solution"]), ("Rule-Only", ro["solution"])]:
            for c in sol:
                method_counts[mname][c[0]] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), gridspec_kw={"width_ratios": [1.0, 1.15]}, layout="constrained")

    # Panel (a): Normalized stacked bar chart of control action composition across 51 clusters
    all_tkeys = sorted({k for c in method_counts.values() for k in c.keys()})
    print("K8s control type keys:", all_tkeys, {m: dict(v) for m, v in method_counts.items()})
    type_keys = ["BIND_SCOPE", "SA_ISOLATE", "RULE", "AGG_DECOUPLE"] + [k for k in all_tkeys if k not in ("BIND_SCOPE", "SA_ISOLATE", "RULE", "AGG_DECOUPLE")]
    mnames = ["CEGLI-Exact", "Deg-Greedy", "W-Greedy", "Rule-Only"]
    t_cols = {"BIND_SCOPE": COL["exact"], "SA_ISOLATE": COL["dual"], "RULE": COL["maxsat"], "AGG_DECOUPLE": COL["mincut"], "BIND_REVOKE": "#64748B", "BIND": "#64748B"}
    t_lbls = {"BIND_SCOPE": "Binding Scope-Down", "SA_ISOLATE": "SA Isolation", "RULE": "Rule Revocation", "AGG_DECOUPLE": "Role Agg. Decouple", "BIND_REVOKE": "Binding Revocation", "BIND": "Binding Revocation"}
    xm = np.arange(len(mnames))
    bottoms = np.zeros(len(mnames))
    for tk in type_keys:
        vals = []
        for mn in mnames:
            tot = sum(method_counts[mn].values())
            vals.append(method_counts[mn][tk] / tot * 100.0 if tot > 0 else 0.0)
        vals = np.array(vals)
        ax1.bar(xm, vals, bottom=bottoms, width=0.52, color=t_cols.get(tk, "#94A3B8"), alpha=0.90, label=t_lbls.get(tk, tk))
        for i, v in enumerate(vals):
            if v >= 9.0:
                ax1.text(i, bottoms[i] + v/2, f"{v:.0f}%", ha="center", va="center",
                         fontsize=7.4, color="white", fontweight="bold")
        bottoms += vals

    ax1.set_xticks(xm)
    ax1.set_xticklabels(mnames)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Selected Remediation Controls (%)")
    ax1.set_title("(a) Remediation Action Composition (51 K8s Clusters)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.4)

    # Panel (b): Per-cluster cost reduction (%) of CEGLI-Exact vs W-Greedy and MinCut across cluster size
    e2 = read_csv(f"{RES}/e2_k8s_heldout_raw.csv")
    nc = np.array([int(r["n_controls"]) for r in e2])
    opt = np.array([float(r["opt_cost"]) for r in e2])
    wg_c = np.array([float(r["w_greedy_cost"]) for r in e2])
    mc_c = np.array([float(r["mincut_cost"]) for r in e2])
    ro_c = np.array([float(r["rule_only_cost"]) for r in e2])

    sav_wg = (wg_c - opt) / wg_c * 100.0
    sav_mc = (mc_c - opt) / mc_c * 100.0
    sav_ro = (ro_c - opt) / ro_c * 100.0

    ax2.scatter(nc, sav_ro, color=COL["rule"], alpha=0.72, s=30, marker="^", label=f"vs. Rule-Only (mean {np.mean(sav_ro):.1f}%)")
    ax2.scatter(nc, sav_wg, color=COL["wgrd"], alpha=0.78, s=32, marker="s", label=f"vs. W-Greedy (mean {np.mean(sav_wg):.1f}%)")
    ax2.scatter(nc, sav_mc, color=COL["mincut"], alpha=0.78, s=32, marker="o", label=f"vs. MinCut (mean {np.mean(sav_mc):.1f}%)")
    ax2.axhline(np.mean(sav_wg), color=COL["wgrd"], ls="--", lw=1.0, alpha=0.7)
    ax2.axhline(np.mean(sav_ro), color=COL["rule"], ls=":", lw=1.0, alpha=0.7)

    ax2.set_xlabel("Cluster Controllable RBAC Entities (|C|)")
    ax2.set_ylabel("Operational Disruption Cost Saved by CEGLI (%)")
    ax2.set_ylim(28, 84)
    ax2.grid(True)
    ax2.set_title("(b) Per-Cluster Cost Savings Across Held-Out K8s Scale")
    ax2.legend(loc="lower right", fontsize=7.4)

    save_fig(fig, "fig8_k8s_control_composition")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("ALL 8 PUBLICATION VECTOR FIGURES GENERATED SUCCESSFULLY!")
