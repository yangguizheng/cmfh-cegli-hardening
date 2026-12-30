#!/usr/bin/env python3
"""
Nature/Elsevier editorial-grade quantitative figures (Figures 2-8) matching Figure 1's SVG palette:
- Unified restrained palette: Deep Nature Blue (#0F4D92), Editorial Teal (#2A7B5F/#2A8C82),
  Muted Crimson (#B64342), Muted Ochre (#C97A16), Cool Slate Neutrals (#475569/#768396/#A3B1C2).
- Zero floating rounded speech-bubble callout boxes, zero vertical grids, clean top/right spine off.
- Consistent bold lowercase panel letters (a, b, c, d) at top-left matching Figure 1.
- Editable TrueType fonts (pdf.fonttype=42, svg.fonttype='none'), >= 6.5 pt print glyphs.
"""
import os, sys, csv, json
from collections import Counter
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results_v2_final"
FIG = f"{ROOT}/manuscript/figures"
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "normal",
    "axes.titlepad": 6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.color": "#1B2430",
    "ytick.color": "#1B2430",
    "text.color": "#1B2430",
    "axes.labelcolor": "#1B2430",
    "axes.edgecolor": "#334155",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
})

# Unified Nature-editorial palette synchronized with Figure 1 SVG
C = {
    "exact":   "#0F4D92",  # Hero Deep Nature Blue
    "dual":    "#2A8C82",  # Secondary Hero Editorial Teal
    "green":   "#2A7B5F",  # Certified safe accent
    "mono":    "#B64342",  # Muted Crimson (Monolithic MILP / unsafe)
    "maxsat":  "#C97A16",  # Muted Ochre (MaxSAT RC2)
    "steel":   "#4B79A1",  # Muted Steel Blue (Deg-Greedy / structural)
    "slate_d": "#475569",  # Dark Slate (W-Greedy)
    "slate_m": "#748396",  # Mid Slate (MW-Greedy / MinCut)
    "slate_l": "#A0AEC0",  # Light Slate (Local / Binding)
    "rust":    "#8C4A32",  # Muted Terracotta (Rule-Only)
    "stone":   "#8D877E",  # Warm Stone (No-Scope-Down)
    "grid":    "#E8EDF2",
    "ink":     "#1B2430",
}

def panel_label(ax, letter, title, dx=-0.10, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            color=C["ink"], ha="left", va="bottom")
    ax.set_title(title, loc="left", fontsize=8.4, color=C["ink"], pad=5)

def subtle_ygrid(ax):
    ax.yaxis.grid(True, color=C["grid"], linewidth=0.55, linestyle="-")
    ax.set_axisbelow(True)

def subtle_xgrid(ax):
    ax.xaxis.grid(True, color=C["grid"], linewidth=0.55, linestyle="-")
    ax.set_axisbelow(True)

def save_fig(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(f"{FIG}/{name}.svg", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(f"{FIG}/{name}.png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {name} (.pdf/.svg/.png)")

def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))

SUM = json.load(open(f"{RES}/CONFIRMATION_SUMMARY_v2_FINAL.json"))
SUP = json.load(open(f"{RES}/PLAN_A_SUPPLEMENT_SUMMARY.json"))


# ============================================================================
# FIG 2: E1 AWS IAM (Clean Grouped Bars + Runtime ECDF, zero callout boxes)
# ============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), gridspec_kw={"width_ratios": [1.15, 1.0]}, layout="constrained")

    methods = [
        ("CEGLI-Exact", "CEGLI-\nExact"),
        ("CEGLI-Dual", "CEGLI-\nDual"),
        ("Local-Greedy", "Local-\nGreedy"),
        ("W-Greedy", "W-\nGreedy"),
        ("MW-Greedy", "MW-\nGreedy"),
        ("Directed-MinCut", "MinCut*"),
        ("Deg-Greedy", "Deg-\nGreedy"),
    ]
    x = np.arange(len(methods))
    w = 0.35
    u_m, u_lo, u_hi, s_m, s_lo, s_hi = [], [], [], [], [], []
    for k, _ in methods:
        for mode, ms, los, his in [("unit", u_m, u_lo, u_hi), ("structural_disruption", s_m, s_lo, s_hi)]:
            d = SUM["E1_IAM_sealed_test"][mode]["methods"][k]
            m, ci = (0.0, [0.0, 0.0]) if k == "CEGLI-Exact" else (d["exact_cohort_mean_gap_pct"], d["exact_cohort_ci95"])
            ms.append(m); los.append(max(0.0, m - ci[0])); his.append(max(0.0, ci[1] - m))

    b1 = ax1.bar(x - w/2, u_m, width=w, color=C["exact"], edgecolor="none", label="Unit cost",
                 yerr=[u_lo, u_hi], capsize=2.2, error_kw={"elinewidth": 0.75, "ecolor": "#334155"})
    b2 = ax1.bar(x + w/2, s_m, width=w, color=C["dual"], edgecolor="none", label="Structural cost",
                 yerr=[s_lo, s_hi], capsize=2.2, error_kw={"elinewidth": 0.75, "ecolor": "#334155"})

    for i, (r1, r2) in enumerate(zip(b1, b2)):
        if u_m[i] > 0.1:
            ax1.text(r1.get_x() + r1.get_width()/2, u_m[i] + u_hi[i] + 3.2, f"{u_m[i]:.1f}",
                     ha="center", va="bottom", fontsize=6.5, color=C["exact"])
        if s_m[i] > 0.1:
            ax1.text(r2.get_x() + r2.get_width()/2, s_m[i] + s_hi[i] + 3.2, f"{s_m[i]:.1f}",
                     ha="center", va="bottom", fontsize=6.5, color=C["dual"])
    ax1.text(0.5, 5.5, "0.0% gap\n(98/98 OPT)", ha="center", va="bottom", fontsize=6.8, color=C["exact"], fontweight="bold")
    ax1.text(0.02, 0.76, "*MinCut raw output unsafe\n on 76/100 tasks before repair",
             transform=ax1.transAxes, fontsize=6.6, color="#475569", style="italic")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods])
    ax1.set_ylabel("Mean optimality gap vs. OPT (%)")
    ax1.set_ylim(0, 195)
    subtle_ygrid(ax1)
    ax1.legend(loc="upper left", ncol=2)
    panel_label(ax1, "a", "AWS IAM Exact-98 optimality gap (95% CI)", dx=-0.12)

    # Panel b: Runtime ECDF
    rows = read_csv(f"{RES}/e1_iam_structural_disruption_raw.csv")
    series = [
        ("CEGLI-Exact (98/100 OPT)", [float(r["exact_ms"]) for r in rows if r["exact_status"] == "OPTIMAL"], C["exact"], "-", 1.8),
        ("CEGLI-Dual (100/100 safe)", [float(r["dual_ms"]) for r in rows], C["dual"], "--", 1.8),
        ("MaxSAT RC2 (91/100; 7 unsafe)", [float(r["mono_maxsat_ms"]) for r in rows if r["mono_maxsat_status"] == "OPTIMAL"], C["maxsat"], "-.", 1.6),
        ("Mono-MILP (92/100; 5 unsafe)", [float(r["mono_milp_ms"]) for r in rows if r["mono_milp_status"] == "OPTIMAL"], C["mono"], ":", 1.8),
    ]
    for lbl, vals, col, ls, lw in series:
        sv = np.sort(vals)
        y = np.arange(1, len(sv) + 1)
        ax2.step(sv, y, where="post", label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax2.set_xscale("log")
    ax2.set_xlim(0.25, 24000)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Single-core runtime (ms, log scale)")
    ax2.set_ylabel("Verified safe tasks solved (%)")
    subtle_ygrid(ax2)
    ax2.legend(loc="lower right", fontsize=6.8)
    ax2.annotate("108.6× vs. MILP\n18.2× vs. MaxSAT", xy=(1.74, 50), xytext=(0.35, 76),
                 arrowprops=dict(arrowstyle="->", color=C["exact"], lw=0.85),
                 fontsize=6.9, color=C["exact"], fontweight="bold")
    panel_label(ax2, "b", "Runtime ECDF on sealed IAM (structural cost)", dx=-0.12)

    save_fig(fig, "fig2_e1_iam_comparison")


# ============================================================================
# FIG 3: E2 K8s Held-Out + Cross-Ecosystem Heuristic Inversion (Clean)
# ============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.65), gridspec_kw={"width_ratios": [1.22, 1.0]}, layout="constrained")

    order = [
        ("Rule-Only", "Rule-Only", C["rust"]),
        ("No-Scope-Down", "No-Scope-Down", C["stone"]),
        ("MW-Greedy", "MW-Greedy", C["slate_m"]),
        ("W-Greedy", "W-Greedy", C["slate_d"]),
        ("Binding-Only", "Binding-Only", C["slate_l"]),
        ("Local-Greedy", "Local-Greedy", C["slate_l"]),
        ("Directed-MinCut", "MinCut (100% unsafe*)", C["mono"]),
        ("Deg-Greedy", "Deg-Greedy", C["steel"]),
        ("CEGLI-Dual", "CEGLI-Dual (6.7 ms)", C["dual"]),
        ("CEGLI-Exact", "CEGLI-Exact (42.2 ms)", C["exact"]),
    ]
    y = np.arange(len(order))
    means, lo, hi, cols, lbls = [], [], [], [], []
    for k, lbl, col in order:
        d = SUM["E2_K8s_sealed_heldout"]["methods"][k]
        m, ci = d["mean_gap"], d["ci95"]
        means.append(m); lo.append(max(0.0, m - ci[0])); hi.append(max(0.0, ci[1] - m))
        cols.append(col); lbls.append(lbl)

    ax1.barh(y, means, color=cols, height=0.62, xerr=[lo, hi], capsize=2.0,
             error_kw={"elinewidth": 0.75, "ecolor": "#334155"})
    for idx, (m, h) in enumerate(zip(means, hi)):
        txt = "0.00% (51/51 OPT)" if m == 0.0 else f"{m:.2f}%"
        ax1.text(m + h + 3.5, idx, txt, va="center", ha="left", fontsize=6.8,
                 fontweight="bold" if m < 1.0 else "normal",
                 color=cols[idx] if m < 1.0 else C["ink"])

    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls)
    ax1.set_xlim(0, 260)
    ax1.set_xlabel("Mean optimality gap vs. OPT (%, 95% CI)")
    subtle_xgrid(ax1)
    panel_label(ax1, "a", "Sealed Kubernetes held-out clusters (n = 51)", dx=-0.28)

    # Panel b: Cross-ecosystem heuristic inversion
    pts = [
        ("CEGLI-Exact & Dual", 0.0, 0.0, C["exact"], "*", 150, (9.0, 7.5), False),
        ("Deg-Greedy", 100.02, 0.28, C["steel"], "D", 48, (54.0, 17.0), True),
        ("W-Greedy", 14.58, 123.95, C["slate_d"], "s", 44, (42.0, 134.0), True),
        ("MW-Greedy", 20.84, 126.46, C["slate_m"], "^", 48, (52.0, 118.0), True),
        ("Local-Greedy", 22.90, 112.64, C["slate_l"], "v", 48, (54.0, 102.0), True),
        ("Directed-MinCut", 24.13, 109.01, C["mono"], "o", 48, (46.0, 86.0), True),
    ]
    ax2.axhline(0, color="#CBD5E1", lw=0.65, zorder=1)
    ax2.axvline(0, color="#CBD5E1", lw=0.65, zorder=1)
    ax2.axvspan(10, 115, color="#FDF2F2", alpha=0.42, zorder=0)
    ax2.axhspan(15, 145, color="#F8FAFC", alpha=0.55, zorder=0)

    for name, gx, gy, col, mk, sz, tpos, use_arr in pts:
        ax2.scatter([gx], [gy], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.6)
        lbl = f"{name} ({gx:.1f}%, {gy:.1f}%)" if (gx > 0 or gy > 0) else "CEGLI-Exact & Dual\n(0.0%, 0.0%)"
        kw = dict(arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7)) if use_arr else {}
        ax2.annotate(lbl, xy=(gx, gy), xytext=tpos, textcoords="data",
                     fontsize=6.7, fontweight="bold" if gx == 0 else "normal",
                     color=col if gx == 0 else C["ink"], va="center", **kw)

    ax2.text(72, 54, "No single heuristic\ngeneralizes across\nboth cloud ecosystems",
             ha="center", va="center", fontsize=7.0, style="italic", color=C["mono"])
    ax2.set_xlim(-6, 114)
    ax2.set_ylim(-10, 145)
    ax2.set_xlabel("AWS IAM structural-cost gap (%)")
    ax2.set_ylabel("Kubernetes RBAC held-out gap (%)")
    panel_label(ax2, "b", "Cross-ecosystem heuristic inversion", dx=-0.15)

    save_fig(fig, "fig3_e2_k8s_heldout")


# ============================================================================
# FIG 4: E3 Ablation Ladder (Nature Sequential Intensity + Hero Accent)
# ============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25), layout="constrained")
    variants = [
        ("CEGLI-Basic", "Basic", "#B8C4D4"),
        ("CEGLI+Kernel", "+Kernel", "#8BA2BE"),
        ("CEGLI+Shrink", "+Shrink", "#567CA8"),
        ("CEGLI-Exact(Full)", "Exact\n(BFS)", C["exact"]),
        ("CEGLI+CostOracle", "+Dijkstra\n(Int)", C["maxsat"]),
        ("CEGLI-Dual", "CEGLI-\nDual", C["dual"]),
    ]
    panels = [
        ("a", "AWS IAM (unit cost)", SUM["E1_IAM_sealed_test"]["unit"]["ablation"]),
        ("b", "AWS IAM (structural cost)", SUM["E1_IAM_sealed_test"]["structural_disruption"]["ablation"]),
        ("c", "Kubernetes held-out (n = 51)", SUM["E2_K8s_sealed_heldout"]["ablation"]),
    ]
    x = np.arange(len(variants))
    w = 0.36
    for ax, (ltr, title, abl) in zip(axes, panels):
        meds = [abl[k]["med_ms"] for k, _, _ in variants]
        p95s = [abl[k]["p95_ms"] for k, _, _ in variants]
        cols = [col for _, _, col in variants]
        b1 = ax.bar(x - w/2, meds, width=w, color=cols, edgecolor="none", label="Median (p50)")
        b2 = ax.bar(x + w/2, p95s, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=0.75, label="Tail (p95)")
        ax.set_yscale("log")
        ax.set_ylim(0.8, max(p95s) * 2.8)
        for rect, v in zip(b1, meds):
            ax.text(rect.get_x() + rect.get_width()/2, v * 1.16, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.4, color=C["ink"])
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in variants], fontsize=6.9)
        subtle_ygrid(ax)
        panel_label(ax, ltr, title, dx=-0.12)

    axes[0].set_ylabel("Single-core runtime (ms, log scale)")
    # Shared legend proxies on panel a
    import matplotlib.patches as mpatches
    h1 = mpatches.Patch(facecolor=C["exact"], label="Median (p50)")
    h2 = mpatches.Patch(facecolor=C["exact"], alpha=0.38, edgecolor=C["exact"], lw=0.75, label="Tail (p95)")
    axes[0].legend(handles=[h1, h2], loc="upper right", fontsize=6.8)
    axes[2].annotate("Iters: 25 → 5\n(7.7× faster)", xy=(3.0, 74.0), xytext=(2.85, 225.0),
                     arrowprops=dict(arrowstyle="->", color=C["exact"], lw=0.85),
                     fontsize=6.8, color=C["exact"], fontweight="bold")

    save_fig(fig, "fig4_e3_ablation")


# ============================================================================
# FIG 5: E4 Enterprise Scaling — Runtime & Isolated OS Peak RSS (2x2 Grid)
# ============================================================================
def make_fig5():
    rows = read_csv(f"{RES}/e4_scaling_rss_raw.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.9), layout="constrained")
    suites = [("K8s-MultiTenant", "Kubernetes multi-tenant (1×–16×)"), ("IAM-MultiAccount", "AWS IAM multi-account (1×–16×)")]
    scales = [1, 2, 4, 8, 12, 16]

    for col_idx, (suite, stitle) in enumerate(suites):
        ax_lat, ax_rss = axes[0, col_idx], axes[1, col_idx]
        ctrls, ex_ms, du_ms, wg_ms, mo_x, mo_y, ex_r, du_r, mo_rx, mo_ry, blow_x = [], [], [], [], [], [], [], [], [], [], []
        for sc in scales:
            grp = [r for r in rows if r["suite"] == suite and int(r["scale"]) == sc]
            mc = float(np.median([float(r["n_controls"]) for r in grp]))
            ctrls.append(mc)
            ex_ms.append(float(np.median([float(r["exact_ms"]) for r in grp])))
            du_ms.append(float(np.median([float(r["dual_ms"]) for r in grp])))
            wg_ms.append(float(np.median([float(r["w_greedy_ms"]) for r in grp])))
            ex_r.append(float(np.median([float(r["exact_rss_peak_mb"]) for r in grp])))
            du_r.append(float(np.median([float(r["dual_rss_peak_mb"]) for r in grp])))
            vm = [float(r["mono_ms_valid"]) for r in grp if r["mono_ms_valid"] != ""]
            vr = [float(r["mono_rss_peak_mb"]) for r in grp if r["mono_rss_peak_mb"] != ""]
            if vm:
                mo_x.append(mc); mo_y.append(float(np.median(vm)))
                mo_rx.append(mc); mo_ry.append(float(np.median(vr)))
            else:
                blow_x.append(mc)

        ax_lat.plot(ctrls, ex_ms, marker="o", color=C["exact"], lw=1.8, ms=4.8, label="CEGLI-Exact (18/18 OPT)")
        ax_lat.plot(ctrls, du_ms, marker="s", color=C["dual"], lw=1.8, ms=4.5, ls="--",
                    label="CEGLI-Dual (0.00% gap)" if col_idx == 0 else "CEGLI-Dual (≤0.59% cert)")
        ax_lat.plot(ctrls, wg_ms, marker="^", color=C["slate_m"], lw=1.2, ms=4.2, ls=":", label="W-Greedy (suboptimal)")
        if mo_x:
            ax_lat.plot(mo_x, mo_y, marker="X", color=C["mono"], lw=1.7, ms=6.2, label="Monolithic-MILP (valid)")
        if blow_x:
            ax_lat.scatter(blow_x, [12000]*len(blow_x), marker="x", s=45, color=C["mono"], lw=1.5, label="Mono-MILP MEM_BLOWUP")
            ax_lat.text(np.mean(blow_x), 17500, "Mono-MILP: 0/3 MEM_BLOWUP", ha="center", va="bottom",
                        fontsize=6.8, color=C["mono"], fontweight="bold")
        ax_lat.set_yscale("log")
        ax_lat.set_ylim(2, 46000)
        ax_lat.set_xlabel("Controllable policy entities (|C|)")
        ax_lat.set_ylabel("Median single-core latency (ms)")
        subtle_ygrid(ax_lat)
        ax_lat.legend(loc="lower right", fontsize=6.7)
        panel_label(ax_lat, "a" if col_idx == 0 else "b", f"{stitle} — latency", dx=-0.12)

        base_rss = 129.0 if col_idx == 0 else 121.0
        ax_rss.plot(ctrls, ex_r, marker="o", color=C["exact"], lw=1.8, ms=4.8, label="CEGLI-Exact peak RSS")
        ax_rss.plot(ctrls, du_r, marker="s", color=C["dual"], lw=1.8, ms=4.5, ls="--", label="CEGLI-Dual peak RSS")
        if mo_rx:
            ax_rss.plot(mo_rx, mo_ry, marker="X", color=C["mono"], lw=1.7, ms=6.4, label="Monolithic-MILP peak RSS")
            for j_m, (mx, my) in enumerate(zip(mo_rx, mo_ry)):
                dx_m = (55 if (col_idx == 0 and j_m == 0) else 0)
                dy_m = (18 if (col_idx == 0 and j_m == 0) else (28 if col_idx == 0 else 18))
                ax_rss.text(mx + dx_m, my + dy_m, f"{my:.0f} MB", ha="center", va="bottom",
                            fontsize=6.8, color=C["mono"], fontweight="bold")
        ax_rss.axhline(base_rss, color="#94A3B8", lw=0.8, ls=":", label="Python / SciPy base RSS")
        ax_rss.set_ylim(85, 890 if col_idx == 0 else 420)
        ax_rss.set_xlabel("Controllable policy entities (|C|)")
        ax_rss.set_ylabel("Isolated OS peak RSS VmHWM (MB)")
        subtle_ygrid(ax_rss)
        ax_rss.legend(loc="upper right", fontsize=6.7)
        ax_rss.annotate(f"16× solver delta:\nExact +{ex_r[-1]-base_rss:.1f} MB\nDual +{du_r[-1]-base_rss:.1f} MB",
                        xy=(ctrls[-1], ex_r[-1] + 5), xytext=(ctrls[-1]*0.54, 420 if col_idx == 0 else 245),
                        arrowprops=dict(arrowstyle="->", color=C["exact"], lw=0.85),
                        fontsize=6.8, color=C["exact"], fontweight="bold")
        panel_label(ax_rss, "c" if col_idx == 0 else "d", f"{stitle} — OS peak RSS", dx=-0.12)

    save_fig(fig, "fig5_e4_scaling_latency_rss")


# ============================================================================
# FIG 6: E5 Dual-Ecosystem Weight Sensitivity & Certified Budget Pareto
# ============================================================================
def make_fig6():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.35), layout="constrained")
    sigmas = [0.10, 0.25, 0.50]

    k8s_s = SUM["E5a_weight_sensitivity"]
    for name, key, col, mk, ls in [
        ("CEGLI-Dual", "CEGLI-Dual", C["dual"], "o", "-"),
        ("Deg-Greedy", "Deg-Greedy", C["steel"], "D", "--"),
        ("MinCut", "MinCut", C["mono"], "^", "-."),
        ("W-Greedy", "W-Greedy", C["slate_d"], "s", ":"),
    ]:
        ys = [k8s_s[f"sigma_{s:.2f}"][key]["mean"] for s in sigmas]
        ax1.plot(sigmas, ys, marker=mk, color=col, lw=1.7, ms=4.8, ls=ls, label=name)
    ax1.set_xticks(sigmas); ax1.set_xticklabels(["0.10", "0.25", "0.50"])
    ax1.set_xlabel("Log-normal weight noise (σ)")
    ax1.set_ylabel("Mean optimality gap (%)")
    ax1.set_ylim(-5, 118)
    subtle_ygrid(ax1)
    ax1.legend(loc="upper right", fontsize=6.7)
    panel_label(ax1, "a", "Kubernetes weight perturbation", dx=-0.14)

    iam_s = SUP["E5a_iam_sensitivity"]
    for name, key, col, mk, ls in [
        ("CEGLI-Dual", "CEGLI-Dual_true_gap", C["dual"], "o", "-"),
        ("W-Greedy", "W-Greedy", C["slate_d"], "s", ":"),
        ("MinCut", "MinCut", C["mono"], "^", "-."),
        ("Deg-Greedy", "Deg-Greedy", C["steel"], "D", "--"),
    ]:
        ys = [iam_s[f"sigma_{s:.2f}"][key] for s in sigmas]
        ax2.plot(sigmas, ys, marker=mk, color=col, lw=1.7, ms=4.8, ls=ls, label=name)
    ax2.set_xticks(sigmas); ax2.set_xticklabels(["0.10", "0.25", "0.50"])
    ax2.set_xlabel("Log-normal weight noise (σ)")
    ax2.set_ylabel("Mean optimality gap (%)")
    ax2.set_ylim(-6, 158)
    subtle_ygrid(ax2)
    ax2.legend(loc="center right", fontsize=6.7)
    panel_label(ax2, "b", "AWS IAM weight perturbation", dx=-0.14)

    bdata = SUP["E5c_budget_certified"]["by_budget"]
    pcts = [0, 20, 40, 60, 80, 100]
    cb = [bdata[f"B_{p}pct"]["cegli_budget_pct"] for p in pcts]
    wg = [bdata[f"B_{p}pct"]["w_greedy_pct"] for p in pcts]
    ro = [bdata[f"B_{p}pct"]["rule_only_pct"] for p in pcts]

    ax3.plot(pcts, cb, marker="o", color=C["exact"], lw=2.0, ms=5.0, label="CEGLI-Budget (120/120 OPT)")
    ax3.plot(pcts, ro, marker="^", color=C["rust"], lw=1.5, ms=4.5, ls="--", label="Rule-Only prefix")
    ax3.plot(pcts, wg, marker="s", color=C["slate_d"], lw=1.5, ms=4.5, ls=":", label="W-Greedy prefix")
    ax3.fill_between(pcts, ro, cb, color=C["exact"], alpha=0.08)
    delta_pp = cb[-1] - ro[-1]
    ax3.annotate(f"+{delta_pp:.1f} pp at\n100% OPT budget", xy=(99, 98), xytext=(52, 48),
                 arrowprops=dict(arrowstyle="->", color=C["exact"], lw=0.9, connectionstyle="arc3,rad=-0.12"),
                 fontsize=6.9, color=C["exact"], fontweight="bold")
    ax3.set_xticks(pcts)
    ax3.set_xlabel("Hardening budget (% of OPT)")
    ax3.set_ylabel("Shielded untrusted subjects (%)")
    ax3.set_ylim(-4, 108)
    subtle_ygrid(ax3)
    ax3.legend(loc="upper left", fontsize=6.6)
    panel_label(ax3, "c", "Certified budgeted max-shielding", dx=-0.14)

    save_fig(fig, "fig6_e5_robustness_pareto")


# ============================================================================
# FIG 7: E5b Bounded-Horizon Safety Failures & Dense Residual Boundary
# ============================================================================
def make_fig7():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw={"width_ratios": [1.06, 1.0]}, layout="constrained")

    cases = [
        ("pt-93\n(|C|=37)", 4.0, 2.0, 2.0),
        ("pt-14\n(|C|=77)", 20.0, 18.0, 18.0),
        ("pt-49\n(|C|=88)", 26.0, 22.0, 22.0),
        ("pt-34\n(|C|=270)", 87.0, 84.0, 84.0),
        ("pt-78\n(|C|=627)", 23.0, np.nan, 15.0),
    ]
    x = np.arange(len(cases)); w = 0.27
    opt_v = [c[1] for c in cases]
    milp_v = [c[2] if not np.isnan(c[2]) else 0.0 for c in cases]
    sat_v = [c[3] for c in cases]

    ax1.bar(x - w, opt_v, width=w, color=C["exact"], label="CEGLI-Exact (safe OPT)")
    ax1.bar(x, milp_v, width=w, color=C["mono"], alpha=0.82, hatch="//", edgecolor="white", label="Mono-MILP H=6 (unsafe)")
    ax1.bar(x + w, sat_v, width=w, color=C["maxsat"], alpha=0.84, hatch="\\\\", edgecolor="white", label="MaxSAT RC2 H=6 (unsafe)")

    for i, (_, o, m, s) in enumerate(cases):
        ax1.text(i - w, o + 1.8, f"{o:.0f}", ha="center", va="bottom", fontsize=6.7, color=C["exact"], fontweight="bold")
        if np.isnan(m):
            ax1.text(i, 3.0, "MEM\nBLOW", ha="center", va="bottom", fontsize=6.0, color=C["mono"], fontweight="bold")
        else:
            ax1.text(i, m + 1.8, f"{m:.0f}", ha="center", va="bottom", fontsize=6.6, color=C["mono"])
        ax1.text(i + w, s + 1.8, f"{s:.0f}", ha="center", va="bottom", fontsize=6.6, color="#9A5B0C")

    ax1.set_xticks(x); ax1.set_xticklabels([c[0] for c in cases])
    ax1.set_ylabel("Remediation cost (structural)")
    ax1.set_ylim(0, 105)
    subtle_ygrid(ax1)
    ax1.legend(loc="upper left", fontsize=6.8)
    panel_label(ax1, "a", "Bounded-horizon (H = 6) silent safety failures", dx=-0.12)

    b_labels = ["Dual LB\n(valid lower)", "CEGLI-Dual\n(safe UB)", "MinCut\n(repaired)", "MW-Greedy", "W-Greedy"]
    pt36 = [58.0, 58.0, 95.0, 210.0, 115.0]
    pt43 = [93.0, 213.0, 150.0, 521.0, 945.0]
    xb = np.arange(len(b_labels)); wb = 0.35
    b1 = ax2.bar(xb - wb/2, pt36, width=wb, color=C["dual"], label="pt-36 (|C| = 1,230)")
    b2 = ax2.bar(xb + wb/2, pt43, width=wb, color=C["exact"], label="pt-43 (|C| = 4,223)")
    ax2.set_yscale("log"); ax2.set_ylim(22, 2200)
    for rect, v in zip(b1, pt36):
        ax2.text(rect.get_x() + rect.get_width()/2, v * 1.12, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6, color=C["dual"], fontweight="bold")
    for rect, v in zip(b2, pt43):
        ax2.text(rect.get_x() + rect.get_width()/2, v * 1.12, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6, color=C["exact"], fontweight="bold")

    ax2.annotate("Exact OPT certified\n(58 = 58)", xy=(0.82, 78), xytext=(0.05, 330),
                 arrowprops=dict(arrowstyle="->", color=C["dual"], lw=0.85),
                 fontsize=6.7, color=C["dual"], fontweight="bold")
    ax2.set_xticks(xb); ax2.set_xticklabels(b_labels, fontsize=7.0)
    ax2.set_ylabel("Unit remediation cost (log scale)")
    subtle_ygrid(ax2)
    ax2.legend(loc="upper left", fontsize=6.8)
    panel_label(ax2, "b", "Residual boundary on dense AWS IAM tasks", dx=-0.12)

    save_fig(fig, "fig7_horizon_unsafe_anatomy")


# ============================================================================
# FIG 8: K8s Mechanistic Action Composition & Per-Cluster Cost Savings
# ============================================================================
def make_fig8():
    import run_all_v2_final as rv
    from cmfh_core import solve_cegli_exact, solve_greedy_baseline
    heldout_parsed = rv.load_heldout_k8s_charts()
    clusters = rv.build_k8s_heldout_clusters_v2(heldout_parsed)

    method_counts = {m: Counter() for m in ("CEGLI-Exact", "Deg-Greedy", "W-Greedy", "Rule-Only")}
    for _, _, _, _, o in clusters:
        ex = solve_cegli_exact(o, True, False, True, True, time_limit=15.0)
        dg = solve_greedy_baseline(o, mode="deg_greedy", time_limit=10.0)
        wg = solve_greedy_baseline(o, mode="w_greedy", time_limit=10.0)
        ro = solve_greedy_baseline(o, mode="w_greedy", allowed_filter=lambda c: c[0] == "RULE", time_limit=10.0)
        for mname, sol in [("CEGLI-Exact", ex["solution"]), ("Deg-Greedy", dg["solution"]),
                           ("W-Greedy", wg["solution"]), ("Rule-Only", ro["solution"])]:
            for c in sol:
                method_counts[mname][c[0]] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.0, 1.15]}, layout="constrained")
    mnames = ["CEGLI-Exact", "Deg-Greedy", "W-Greedy", "Rule-Only"]
    type_keys = ["BIND_SCOPE", "SA_ISOLATE", "RULE", "BIND_REVOKE"]
    t_cols = {"BIND_SCOPE": C["exact"], "SA_ISOLATE": C["dual"], "RULE": C["maxsat"], "BIND_REVOKE": C["slate_l"]}
    t_lbls = {"BIND_SCOPE": "Binding scope-down", "SA_ISOLATE": "SA isolation", "RULE": "Rule revocation", "BIND_REVOKE": "Binding revocation"}

    xm = np.arange(len(mnames))
    bottoms = np.zeros(len(mnames))
    for tk in type_keys:
        vals = np.array([method_counts[mn][tk] / sum(method_counts[mn].values()) * 100.0 for mn in mnames])
        ax1.bar(xm, vals, bottom=bottoms, width=0.50, color=t_cols[tk], label=t_lbls[tk])
        for i, v in enumerate(vals):
            if v >= 9.0:
                ax1.text(i, bottoms[i] + v/2, f"{v:.0f}%", ha="center", va="center",
                         fontsize=7.0, color="white", fontweight="bold")
        bottoms += vals

    ax1.set_xticks(xm); ax1.set_xticklabels(mnames)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of selected controls (%)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6.8)
    panel_label(ax1, "a", "Remediation action composition (51 clusters)", dx=-0.14)

    e2 = read_csv(f"{RES}/e2_k8s_heldout_raw.csv")
    nc = np.array([int(r["n_controls"]) for r in e2])
    opt = np.array([float(r["opt_cost"]) for r in e2])
    wg_c = np.array([float(r["w_greedy_cost"]) for r in e2])
    mc_c = np.array([float(r["mincut_cost"]) for r in e2])
    ro_c = np.array([float(r["rule_only_cost"]) for r in e2])
    sav_ro = (ro_c - opt) / ro_c * 100.0
    sav_wg = (wg_c - opt) / wg_c * 100.0
    sav_mc = (mc_c - opt) / mc_c * 100.0

    ax2.scatter(nc, sav_ro, color=C["rust"], alpha=0.72, s=24, marker="^", label=f"vs. Rule-Only (mean {np.mean(sav_ro):.1f}%)")
    ax2.scatter(nc, sav_wg, color=C["slate_d"], alpha=0.76, s=24, marker="s", label=f"vs. W-Greedy (mean {np.mean(sav_wg):.1f}%)")
    ax2.scatter(nc, sav_mc, color=C["mono"], alpha=0.70, s=24, marker="o", label=f"vs. MinCut (mean {np.mean(sav_mc):.1f}%)")
    ax2.axhline(np.mean(sav_ro), color=C["rust"], ls=":", lw=0.85, alpha=0.7)
    ax2.axhline(np.mean(sav_wg), color=C["slate_d"], ls="--", lw=0.85, alpha=0.7)

    ax2.set_xlabel("Cluster controllable RBAC entities (|C|)")
    ax2.set_ylabel("Disruption cost saved by CEGLI (%)")
    ax2.set_ylim(22, 84)
    subtle_ygrid(ax2)
    ax2.legend(loc="lower right", fontsize=6.8)
    panel_label(ax2, "b", "Per-cluster cost savings across held-out scale", dx=-0.12)

    save_fig(fig, "fig8_k8s_control_composition")


if __name__ == "__main__":
    make_fig2(); make_fig3(); make_fig4(); make_fig5(); make_fig6(); make_fig7(); make_fig8()
    print("ALL 7 NATURE-STYLE QUANTITATIVE FIGURES GENERATED!")
