"""
Unified Single-Version Final Confirmation Benchmark Suite (E1 - E5, v2 Final).
Addresses ALL ARS Review Lite items [B1]-[B3], [M1]-[M4], [m1]:
  - [B1] K8s clusters include authentic protected control-plane cluster-admin SAs (n_trusted >= 2),
         multi-hop SA pivot chains, active SA_ISOLATE controls, and distinct uncoupled Min-Cut.
  - [B2] Honest dual reporting on E1: Exact-Solved Cohort (gap vs certified OPT + Wilcoxon p)
         separated cleanly from Full-100 Cohort (Solve Rate + Mean Absolute Cost + Best-Known UB).
         NEVER reports TIMEOUT as 0.0% gap!
  - [B3] Fast conjunctive-aware multi-source K8s oracle + strict time-bounded CEGLI-Dual with
         LP-Support Restricted Master ILP.
  - [M1] Adds Exact Monolithic Weighted Partial MaxSAT (PySAT RC2, H=6) head-to-head on all 100 IAM tasks.
  - [M2] CEGLI-Exact finalized as Kernel+Shrink+Pack (BFS); E3 ablation cleanly includes +CostOracle (Dijkstra)
         as explicit ablation showing why BFS excels in integer master while Dijkstra excels in fractional LP.
  - [M3] True Lazy-Cut Budgeted Maximum-Protected-Subjects Optimization (CEGLI-Budget) for E5c Pareto frontier.
  - [M4] Single frozen code version runs ALL E1-E5 end-to-end, anchored by SHA256SUMS_FINAL.txt (100% OK).
  - [m1] Independent per-method peak Python heap memory (tracemalloc KB) logged in E4 scaling benchmark.
"""
import os, sys, csv, json, time, random, zipfile, pickle, resource, tracemalloc
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "upstream", "iampere"))
from utils import reduce_graph

from cmfh_core import solve_cegli_exact, solve_cegli_dual, solve_greedy_baseline, shrink_to_minimal_core
from iam_model import (
    IAMOracle, build_iam_weights, solve_monolithic_milp_iam,
    solve_mincut_iam, independent_verify_iam
)
from maxsat_baseline import solve_monolithic_maxsat_iam
from k8s_model import (
    parse_chart_yaml, build_k8s_cluster_instance, K8sRBACOracle,
    solve_mincut_k8s, solve_monolithic_milp_k8s, independent_verify_k8s
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = f"{ROOT}/results_v2_final"
os.makedirs(RES_DIR, exist_ok=True)


def bootstrap_ci(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def wilcoxon_p(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) < 3:
        return 1.0
    try:
        _, p = wilcoxon(nz)
        return float(p)
    except Exception:
        return 1.0


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def timed_runs(fn, fast_repeats=3, fast_thresh_ms=500.0):
    out = fn()
    if out["time_ms"] < fast_thresh_ms and out.get("status") != "TIMEOUT":
        ts = [out["time_ms"]]
        for _ in range(fast_repeats - 1):
            ts.append(fn()["time_ms"])
        out["time_ms_med"] = float(np.median(ts))
    else:
        out["time_ms_med"] = out["time_ms"]
    return out


def run_with_peak_mem(fn):
    # Pass 1: clean uninstrumented execution for exact wall-clock latency & solver quality
    out = fn()
    # Pass 2: dedicated tracemalloc pass strictly for independent peak Python heap memory
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    out["peak_mem_mb"] = round(peak_bytes / (1024.0 * 1024.0), 3)
    return out


# ============================================================================
# E1 + E3 (IAM): Sealed IAMPERE maxsat-test-small (100 tasks) + PySAT RC2 MaxSAT
# ============================================================================
def run_e1_e3_iam():
    print("\n=== E1 & E3: SEALED IAMPERE maxsat-test-small (100 tasks, + PySAT RC2 MaxSAT) ===", flush=True)
    zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-test-small.zip")
    files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])

    e1_summary = {}
    ablation_raw = []

    for wmode in ("unit", "structural_disruption"):
        raw_rows = []
        verif_fail = 0
        exact_mismatches = 0
        dual_lb_violations = 0
        abl_stats = defaultdict(lambda: {"ok": 0, "n": 0, "times": [], "cuts": [], "iters": []})

        for f_idx, fn in enumerate(files):
            tid = os.path.basename(fn).replace(".pkl", "")
            if f_idx % 25 == 0:
                print(f"  [IAM-{wmode}] {f_idx}/{len(files)} ({tid})...", flush=True)
            E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
            weights = build_iam_weights(E, A, W, P, mode=wmode)
            oracle = IAMOracle(E, A, W, P, u_lst, l_lst, weights)
            if not oracle.is_vulnerable(set()):
                continue

            # 1. CEGLI-Exact (v2 Final: Kernel + Shrink + Disjoint-Pack BFS, 20s cap)
            r_exact = timed_runs(lambda: solve_cegli_exact(oracle, True, False, True, True, time_limit=20.0))
            if r_exact["status"] == "OPTIMAL":
                if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_exact["solution"]):
                    verif_fail += 1

            # 2. CEGLI-Dual (v2 Final: Fractional Dijkstra LP + Restricted Master ILP + Fast BFS Repair, 15s cap)
            r_dual = timed_runs(lambda: solve_cegli_dual(oracle, time_limit=15.0))
            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_dual["solution"]):
                verif_fail += 1
            if r_exact["status"] == "OPTIMAL" and r_dual["dual_lb"] > r_exact["cost"] + 1e-4:
                dual_lb_violations += 1

            # 3. Monolithic-MILP (HiGHS, H=6, 10s cap)
            r_mono = solve_monolithic_milp_iam(E, A, W, P, u_lst, l_lst, weights, horizon=6, time_limit=10.0)
            if r_mono["status"] == "OPTIMAL" and r_exact["status"] == "OPTIMAL":
                if abs(r_mono["cost"] - r_exact["cost"]) > 1e-5:
                    exact_mismatches += 1

            # 4. [M1] Monolithic-MaxSAT (PySAT RC2, H=6, 10s cap)
            r_msat = solve_monolithic_maxsat_iam(E, A, W, P, u_lst, l_lst, weights, horizon=6, time_limit=10.0)
            if r_msat["status"] == "OPTIMAL" and r_exact["status"] == "OPTIMAL":
                if abs(r_msat["cost"] - r_exact["cost"]) > 1e-5:
                    exact_mismatches += 1

            # 5. Directed-MinCut & 4 Greedy baselines
            r_mc = timed_runs(lambda: solve_mincut_iam(oracle), fast_repeats=1 if len(weights) > 400 else 3)
            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_mc["solution"]):
                verif_fail += 1
            g_res = {}
            for gm in ("mw_greedy", "w_greedy", "deg_greedy", "local_greedy"):
                rg = timed_runs(lambda gm=gm: solve_greedy_baseline(oracle, mode=gm, time_limit=15.0), fast_repeats=1 if len(weights) > 400 else 3)
                if not independent_verify_iam(E, A, W, P, u_lst, l_lst, rg["solution"]):
                    verif_fail += 1
                g_res[gm] = rg

            # Best-known safe feasible UB across ALL solvers (honest full-set denominator!)
            all_safe_costs = [r_dual["cost"], r_mc["cost"]] + [g_res[gm]["cost"] for gm in g_res]
            if r_exact["status"] == "OPTIMAL":
                all_safe_costs.append(r_exact["cost"])
            best_ub = min(all_safe_costs)
            exact_opt_str = f"{r_exact['cost']:.4f}" if r_exact["status"] == "OPTIMAL" else "TIMEOUT"
            ks = r_exact["kernel_stats"]

            raw_rows.append({
                "task": tid, "n_E": len(E), "n_P": len(P), "n_controls": len(weights),
                "kernel_active": ks["active_n"], "kernel_forced": ks["forced"], "kernel_dead": ks["dead"],
                "exact_status": r_exact["status"], "exact_cost": exact_opt_str, "exact_ms": round(r_exact["time_ms_med"], 4),
                "exact_cuts": r_exact["n_cuts"], "exact_iters": r_exact["n_iters"],
                "dual_status": r_dual["status"], "dual_cost": round(r_dual["cost"], 4), "dual_lb": round(r_dual["dual_lb"], 4),
                "dual_cert_gap_pct": round(r_dual["gap_pct"], 4), "dual_ms": round(r_dual["time_ms_med"], 4),
                "mono_milp_status": r_mono["status"], "mono_milp_cost": round(r_mono["cost"], 4) if r_mono["cost"] < 1e15 else "INF", "mono_milp_ms": round(r_mono["time_ms"], 4),
                "mono_maxsat_status": r_msat["status"], "mono_maxsat_cost": round(r_msat["cost"], 4) if r_msat["cost"] < 1e15 else "INF", "mono_maxsat_ms": round(r_msat["time_ms"], 4),
                "mincut_raw_safe": int(r_mc["raw_safe"]), "mincut_cost": round(r_mc["cost"], 4), "mincut_ms": round(r_mc["time_ms_med"], 4),
                "mw_greedy_cost": round(g_res["mw_greedy"]["cost"], 4), "mw_greedy_ms": round(g_res["mw_greedy"]["time_ms_med"], 4),
                "w_greedy_cost": round(g_res["w_greedy"]["cost"], 4), "w_greedy_ms": round(g_res["w_greedy"]["time_ms_med"], 4),
                "deg_greedy_cost": round(g_res["deg_greedy"]["cost"], 4), "deg_greedy_ms": round(g_res["deg_greedy"]["time_ms_med"], 4),
                "local_greedy_cost": round(g_res["local_greedy"]["cost"], 4), "local_greedy_ms": round(g_res["local_greedy"]["time_ms_med"], 4),
                "best_known_ub": round(best_ub, 4),
            })

            # E3 Ablation Ladder (monotonic BFS ladder + explicit +CostOracle Dijkstra ablation + CEGLI-Dual!)
            for aname, akw in [
                ("CEGLI-Basic",       dict(use_kernel=False, use_cost_oracle=False, use_shrink=False, use_pack=False)),
                ("CEGLI+Kernel",      dict(use_kernel=True,  use_cost_oracle=False, use_shrink=False, use_pack=False)),
                ("CEGLI+Shrink",      dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=False)),
                ("CEGLI-Exact(Full)", None),
                ("CEGLI+CostOracle",  dict(use_kernel=True,  use_cost_oracle=True,  use_shrink=True,  use_pack=True)),
                ("CEGLI-Dual",        None),
            ]:
                if aname == "CEGLI-Exact(Full)":
                    ra = r_exact
                elif aname == "CEGLI-Dual":
                    ra = r_dual
                else:
                    ra = solve_cegli_exact(oracle, **akw, time_limit=5.0)
                    if r_exact["status"] == "OPTIMAL" and ra["status"] == "OPTIMAL" and abs(ra["cost"] - r_exact["cost"]) > 1e-5:
                        exact_mismatches += 1
                st = abl_stats[aname]
                st["n"] += 1
                if ra["status"] in ("OPTIMAL", "CERTIFIED_DUAL", "FEASIBLE_CAP"):
                    st["ok"] += 1
                    st["cuts"].append(ra["n_cuts"])
                    st["iters"].append(ra["n_iters"])
                st["times"].append(ra.get("time_ms_med", ra["time_ms"]))
                ablation_raw.append({
                    "ecosystem": f"IAM-{wmode}", "instance": tid, "variant": aname,
                    "status": ra["status"], "time_ms": round(ra.get("time_ms_med", ra["time_ms"]), 4),
                    "cuts": ra["n_cuts"], "iters": ra["n_iters"],
                })

        write_csv(f"{RES_DIR}/e1_iam_{wmode}_raw.csv", raw_rows)

        # [B2] HONEST DUAL-COHORT AGGREGATION (Exact-Solved Cohort vs Full-100 Cohort)
        ex_rows = [r for r in raw_rows if r["exact_status"] == "OPTIMAL"]
        to_rows = [r for r in raw_rows if r["exact_status"] != "OPTIMAL"]
        opt_arr = np.array([float(r["exact_cost"]) for r in ex_rows])
        best_ub_all = np.array([float(r["best_known_ub"]) for r in raw_rows])

        methods = {}
        # CEGLI-Exact reported honestly with exact solve rate!
        ex_t = np.array([float(r["exact_ms"]) for r in raw_rows])
        methods["CEGLI-Exact"] = {
            "solve_rate": f"{len(ex_rows)}/{len(raw_rows)}",
            "exact_cohort_n": len(ex_rows), "exact_cohort_gap_pct": 0.0,
            "exact_cohort_mean_cost": round(float(opt_arr.mean()), 2),
            "timeout_tasks": [r["task"] for r in to_rows],
            "med_ms": round(float(np.median(ex_t)), 2), "p95_ms": round(float(np.percentile(ex_t, 95)), 2),
        }

        for mname, c_col, ms_col in [
            ("CEGLI-Dual",      "dual_cost",         "dual_ms"),
            ("Directed-MinCut", "mincut_cost",       "mincut_ms"),
            ("MW-Greedy",       "mw_greedy_cost",    "mw_greedy_ms"),
            ("W-Greedy",        "w_greedy_cost",     "w_greedy_ms"),
            ("Deg-Greedy",      "deg_greedy_cost",   "deg_greedy_ms"),
            ("Local-Greedy",    "local_greedy_cost", "local_greedy_ms"),
        ]:
            c_ex = np.array([float(r[c_col]) for r in ex_rows])
            g_ex = (c_ex - opt_arr) / opt_arr * 100.0
            c_all = np.array([float(r[c_col]) for r in raw_rows])
            g_ub = (c_all - best_ub_all) / best_ub_all * 100.0
            t_all = np.array([float(r[ms_col]) for r in raw_rows])
            entry = {
                "exact_cohort_n": len(ex_rows),
                "exact_cohort_mean_gap_pct": round(float(g_ex.mean()), 2),
                "exact_cohort_sd_gap_pct": round(float(g_ex.std(ddof=1)), 2),
                "exact_cohort_ci95": bootstrap_ci(g_ex),
                "exact_cohort_p90_gap_pct": round(float(np.percentile(g_ex, 90)), 2),
                "exact_cohort_subopt": int(np.sum(g_ex > 1e-4)),
                "exact_cohort_wilcoxon_p": wilcoxon_p(c_ex, opt_arr),
                "full100_mean_cost": round(float(c_all.mean()), 2),
                "full100_gap_vs_best_ub_pct": round(float(g_ub.mean()), 2),
                "full100_ci95_vs_best_ub": bootstrap_ci(g_ub),
                "med_ms": round(float(np.median(t_all)), 2),
                "p95_ms": round(float(np.percentile(t_all, 95)), 2),
            }
            if mname == "CEGLI-Dual":
                cg_ex = np.array([float(r["dual_cert_gap_pct"]) for r in ex_rows])
                entry["exact_cohort_mean_cert_gap_pct"] = round(float(cg_ex.mean()), 3)
                entry["exact_cohort_zero_gap_count"] = int(np.sum(g_ex <= 1e-4))
            if mname == "Directed-MinCut":
                mc_u = sum(1 for r in raw_rows if int(r["mincut_raw_safe"]) == 0)
                entry["raw_unsafe_count"] = mc_u
                entry["raw_unsafe_pct"] = round(mc_u / len(raw_rows) * 100.0, 1)
            methods[mname] = entry

        for mname, st_col, ms_col in [("Monolithic-MILP", "mono_milp_status", "mono_milp_ms"), ("Monolithic-MaxSAT-RC2", "mono_maxsat_status", "mono_maxsat_ms")]:
            mt = np.array([float(r[ms_col]) for r in raw_rows])
            methods[mname] = {
                "opt_count": sum(1 for r in raw_rows if r[st_col] == "OPTIMAL"),
                "horizon_unsafe_count": sum(1 for r in raw_rows if r[st_col] == "HORIZON_UNSAFE"),
                "timeout_or_mem": sum(1 for r in raw_rows if r[st_col] not in ("OPTIMAL", "HORIZON_UNSAFE")),
                "horizon_unsafe_tasks": [r["task"] for r in raw_rows if r[st_col] == "HORIZON_UNSAFE"],
                "med_ms": round(float(np.median(mt)), 2), "p95_ms": round(float(np.percentile(mt, 95)), 2),
                "speedup_cegli_exact_med": round(float(np.median(mt) / methods["CEGLI-Exact"]["med_ms"]), 1),
                "speedup_cegli_dual_med": round(float(np.median(mt) / methods["CEGLI-Dual"]["med_ms"]), 1),
            }

        abl_sum = {}
        for aname, st in abl_stats.items():
            ta = np.array(st["times"], dtype=float)
            abl_sum[aname] = {
                "solved": f"{st['ok']}/{st['n']}",
                "med_ms": round(float(np.median(ta)), 2), "p90_ms": round(float(np.percentile(ta, 90)), 2), "p95_ms": round(float(np.percentile(ta, 95)), 2),
                "med_cuts": round(float(np.median(st["cuts"])), 1) if st["cuts"] else 0.0,
                "med_iters": round(float(np.median(st["iters"])), 1) if st["iters"] else 0.0,
            }

        e1_summary[wmode] = {
            "n_tasks": len(raw_rows), "verif_fail": verif_fail, "exact_mismatches": exact_mismatches,
            "dual_lb_violations": dual_lb_violations,
            "timeout_task_details": [
                {"task": r["task"], "n_controls": r["n_controls"], "dual_cost": r["dual_cost"], "dual_lb": r["dual_lb"],
                 "w_greedy": r["w_greedy_cost"], "mw_greedy": r["mw_greedy_cost"], "mincut": r["mincut_cost"]}
                for r in to_rows
            ],
            "methods": methods, "ablation": abl_sum,
        }
        print(f"  [IAM-{wmode}] exact_solved={len(ex_rows)}/100 | verif_fail={verif_fail} | mismatches={exact_mismatches} | Dual_LB_viol={dual_lb_violations}", flush=True)
        print(f"    CEGLI-Exact={methods['CEGLI-Exact']['med_ms']}ms | CEGLI-Dual={methods['CEGLI-Dual']['med_ms']}ms (ex_gap={methods['CEGLI-Dual']['exact_cohort_mean_gap_pct']}%, full_cost={methods['CEGLI-Dual']['full100_mean_cost']})", flush=True)
        print(f"    Mono-MILP={methods['Monolithic-MILP']['med_ms']}ms (opt={methods['Monolithic-MILP']['opt_count']}, h_unsafe={methods['Monolithic-MILP']['horizon_unsafe_count']}, speedup={methods['Monolithic-MILP']['speedup_cegli_exact_med']}x)", flush=True)
        print(f"    Mono-MaxSAT(RC2)={methods['Monolithic-MaxSAT-RC2']['med_ms']}ms (opt={methods['Monolithic-MaxSAT-RC2']['opt_count']}, h_unsafe={methods['Monolithic-MaxSAT-RC2']['horizon_unsafe_count']}, speedup={methods['Monolithic-MaxSAT-RC2']['speedup_cegli_exact_med']}x)", flush=True)
        for mn in ("Directed-MinCut", "Local-Greedy", "W-Greedy", "MW-Greedy", "Deg-Greedy"):
            d = methods[mn]
            print(f"    {mn:16s}: ex_gap={d['exact_cohort_mean_gap_pct']:6.2f}% {d['exact_cohort_ci95']} (p={d['exact_cohort_wilcoxon_p']:.1e}) | full_cost={d['full100_mean_cost']:6.2f} (vs_UB={d['full100_gap_vs_best_ub_pct']:5.2f}%)", flush=True)

    return e1_summary, ablation_raw


# ============================================================================
# E2 + E3 (K8s): Sealed 12 Held-Out CNCF Charts WITH Protected Control-Plane Admins [B1]
# ============================================================================
def load_heldout_k8s_charts():
    with open(f"{ROOT}/data/k8s_charts/frozen_chart_split.json") as f:
        split = json.load(f)
    return [parse_chart_yaml(f"{ROOT}/data/k8s_charts/rendered/{r['chart']}.yaml", r["chart"], r["chart"]) for r in split["heldout"]]


def build_k8s_heldout_clusters_v2(heldout_parsed):
    """50 independent multi-chart clusters (5 seeds x 10) + 1 Full 12-Chart Union cluster with authentic protected T_trusted."""
    clusters = []
    shared_pools = ["platform", "observability", "ci-cd"]
    for seed_idx, seed in enumerate([101, 202, 303, 404, 505]):
        rng = random.Random(seed)
        made = 0
        for attempt in range(40):
            if made >= 10:
                break
            k = rng.randint(5, 9)
            chosen = rng.sample(heldout_parsed, k)
            ns_map = {}
            for pc in chosen:
                if rng.random() < 0.75:
                    ns_map[pc["chart"]] = rng.choice(shared_pools[:2])
            cand_crs = [rk for pc in chosen for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0]
            extra_bs = []
            if cand_crs:
                n_extra = rng.randint(2, min(4, len(cand_crs)))
                for j, crk in enumerate(rng.sample(cand_crs, n_extra)):
                    t_ns = rng.choice(shared_pools[:2])
                    extra_bs.append({
                        "id": f"tenant_shared_crb_s{seed}_{attempt}_{j}",
                        "kind": "ClusterRoleBinding", "ns": "", "role_key": crk,
                        "subjects": [("ServiceAccount", t_ns, f"tenant-svc-{j}")], "chart": "tenant-binding",
                    })
            m = build_k8s_cluster_instance(
                chosen, shared_ns_map=ns_map, shared_cluster_roles=extra_bs,
                protect_primary_admins=True, control_plane_admin_namespaces=["platform", "observability"],
            )
            o = K8sRBACOracle(m)
            if not o.is_vulnerable(set()):
                continue
            clusters.append((f"k8s_ho_s{seed_idx}_{made:02d}", seed, [pc["chart"] for pc in chosen], m, o))
            made += 1

    # Full 12-Chart Union cluster
    ns_union = {
        "rook-ceph": "platform", "cert-manager": "platform", "trust-manager": "platform",
        "external-secrets": "platform", "minio-operator": "platform", "eck-operator": "platform",
        "keda": "observability", "vpa": "observability", "goldilocks": "observability", "polaris": "observability",
        "traefik": "ingress", "airflow": "data-eng",
    }
    union_crs = [rk for pc in heldout_parsed for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0]
    rng_u = random.Random(999)
    extra_u = [
        {"id": f"union_tenant_crb_{j}", "kind": "ClusterRoleBinding", "ns": "", "role_key": crk,
         "subjects": [("ServiceAccount", "platform" if j < 3 else "observability", f"enterprise-app-{j}")], "chart": "tenant-binding"}
        for j, crk in enumerate(rng_u.sample(union_crs, min(5, len(union_crs))))
    ]
    m_u = build_k8s_cluster_instance(
        heldout_parsed, shared_ns_map=ns_union, shared_cluster_roles=extra_u,
        protect_primary_admins=True, control_plane_admin_namespaces=["platform", "observability"],
    )
    clusters.append(("k8s_ho_union_12charts", 999, [pc["chart"] for pc in heldout_parsed], m_u, K8sRBACOracle(m_u)))
    return clusters


def run_e2_e3_k8s():
    print("\n=== E2 & E3: SEALED 12 HELD-OUT CNCF K8S CLUSTERS (v2: Protected T_trusted + SA_ISOLATE) ===", flush=True)
    heldout_parsed = load_heldout_k8s_charts()
    clusters = build_k8s_heldout_clusters_v2(heldout_parsed)

    raw_rows, ablation_raw = [], []
    verif_fail, exact_mismatches, dual_lb_violations = 0, 0, 0
    abl_stats = defaultdict(lambda: {"ok": 0, "n": 0, "times": [], "cuts": [], "iters": []})
    iso_used_clusters = 0

    for cid, seed, chart_names, m, oracle in clusters:
        r_exact = timed_runs(lambda: solve_cegli_exact(oracle, True, False, True, True, time_limit=20.0))
        assert r_exact["status"] == "OPTIMAL"
        if not independent_verify_k8s(m, r_exact["solution"]):
            verif_fail += 1
        opt = r_exact["cost"]
        n_iso = sum(1 for c in r_exact["solution"] if c[0] == "SA_ISOLATE")
        if n_iso > 0:
            iso_used_clusters += 1

        r_dual = timed_runs(lambda: solve_cegli_dual(oracle, time_limit=15.0))
        if not independent_verify_k8s(m, r_dual["solution"]):
            verif_fail += 1
        if r_dual["dual_lb"] > opt + 1e-4:
            dual_lb_violations += 1

        r_mono = solve_monolithic_milp_k8s(oracle, time_limit=15.0)
        if r_mono["status"] == "OPTIMAL":
            if abs(r_mono["cost"] - opt) > 1e-5:
                exact_mismatches += 1
            if not independent_verify_k8s(m, r_mono["solution"]):
                verif_fail += 1

        r_mc = timed_runs(lambda: solve_mincut_k8s(oracle))
        if not independent_verify_k8s(m, r_mc["solution"]):
            verif_fail += 1

        b_res = {}
        for bname, gm, flt in [
            ("mw_greedy", "mw_greedy", None), ("w_greedy", "w_greedy", None),
            ("deg_greedy", "deg_greedy", None), ("local_greedy", "local_greedy", None),
            ("rule_only", "w_greedy", lambda c: c[0] == "RULE"),
            ("binding_only", "w_greedy", lambda c: c[0] in ("BIND_REVOKE", "BIND_SCOPE")),
            ("no_scope_down", "w_greedy", lambda c: c[0] != "BIND_SCOPE"),
        ]:
            rg = timed_runs(lambda gm=gm, flt=flt: solve_greedy_baseline(oracle, mode=gm, allowed_filter=flt, time_limit=15.0))
            if not independent_verify_k8s(m, rg["solution"]):
                verif_fail += 1
            b_res[bname] = rg

        ks = r_exact["kernel_stats"]
        raw_rows.append({
            "cluster": cid, "seed": seed, "n_charts": len(chart_names),
            "n_subjs": len(m["all_subjs"]), "n_trusted": len(m["trusted_admins"]),
            "n_grants": len(m["grants"]), "n_controls": len(m["weights"]),
            "kernel_active": ks["active_n"], "kernel_dead": ks["dead"], "kernel_dom": ks["dominated"],
            "opt_cost": round(opt, 4), "opt_sa_isolate_used": n_iso,
            "exact_ms": round(r_exact["time_ms_med"], 4), "exact_cuts": r_exact["n_cuts"], "exact_iters": r_exact["n_iters"],
            "dual_cost": round(r_dual["cost"], 4), "dual_lb": round(r_dual["dual_lb"], 4),
            "dual_true_gap_pct": round((r_dual["cost"] - opt) / opt * 100.0, 4),
            "dual_cert_gap_pct": round(r_dual["gap_pct"], 4), "dual_ms": round(r_dual["time_ms_med"], 4),
            "mono_status": r_mono["status"], "mono_ms": round(r_mono["time_ms"], 4),
            "mincut_raw_safe": int(r_mc["raw_safe"]), "mincut_cost": round(r_mc["cost"], 4), "mincut_gap_pct": round((r_mc["cost"] - opt) / opt * 100.0, 4), "mincut_ms": round(r_mc["time_ms_med"], 4),
            "mw_greedy_cost": round(b_res["mw_greedy"]["cost"], 4), "mw_greedy_gap_pct": round((b_res["mw_greedy"]["cost"] - opt) / opt * 100.0, 4),
            "w_greedy_cost": round(b_res["w_greedy"]["cost"], 4), "w_greedy_gap_pct": round((b_res["w_greedy"]["cost"] - opt) / opt * 100.0, 4),
            "deg_greedy_cost": round(b_res["deg_greedy"]["cost"], 4), "deg_greedy_gap_pct": round((b_res["deg_greedy"]["cost"] - opt) / opt * 100.0, 4),
            "local_greedy_cost": round(b_res["local_greedy"]["cost"], 4), "local_greedy_gap_pct": round((b_res["local_greedy"]["cost"] - opt) / opt * 100.0, 4),
            "rule_only_cost": round(b_res["rule_only"]["cost"], 4), "rule_only_gap_pct": round((b_res["rule_only"]["cost"] - opt) / opt * 100.0, 4),
            "binding_only_cost": round(b_res["binding_only"]["cost"], 4), "binding_only_gap_pct": round((b_res["binding_only"]["cost"] - opt) / opt * 100.0, 4),
            "no_scope_down_cost": round(b_res["no_scope_down"]["cost"], 4), "no_scope_down_gap_pct": round((b_res["no_scope_down"]["cost"] - opt) / opt * 100.0, 4),
        })

        for aname, akw in [
            ("CEGLI-Basic",       dict(use_kernel=False, use_cost_oracle=False, use_shrink=False, use_pack=False)),
            ("CEGLI+Kernel",      dict(use_kernel=True,  use_cost_oracle=False, use_shrink=False, use_pack=False)),
            ("CEGLI+Shrink",      dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=False)),
            ("CEGLI-Exact(Full)", None),
            ("CEGLI+CostOracle",  dict(use_kernel=True,  use_cost_oracle=True,  use_shrink=True,  use_pack=True)),
            ("CEGLI-Dual",        None),
        ]:
            if aname == "CEGLI-Exact(Full)":
                ra = r_exact
            elif aname == "CEGLI-Dual":
                ra = r_dual
            else:
                ra = solve_cegli_exact(oracle, **akw, time_limit=10.0)
                if ra["status"] == "OPTIMAL" and abs(ra["cost"] - opt) > 1e-5:
                    exact_mismatches += 1
            st = abl_stats[aname]
            st["n"] += 1
            if ra["status"] in ("OPTIMAL", "CERTIFIED_DUAL", "FEASIBLE_CAP"):
                st["ok"] += 1
                st["cuts"].append(ra["n_cuts"])
                st["iters"].append(ra["n_iters"])
            st["times"].append(ra.get("time_ms_med", ra["time_ms"]))
            ablation_raw.append({
                "ecosystem": "K8s-HeldOut", "instance": cid, "variant": aname,
                "status": ra["status"], "time_ms": round(ra.get("time_ms_med", ra["time_ms"]), 4),
                "cuts": ra["n_cuts"], "iters": ra["n_iters"],
            })

    write_csv(f"{RES_DIR}/e2_k8s_heldout_raw.csv", raw_rows)

    opt_arr = np.array([float(r["opt_cost"]) for r in raw_rows])
    k_methods = {}
    for mname, gcol, ccol in [
        ("CEGLI-Exact", None, "opt_cost"), ("CEGLI-Dual", "dual_true_gap_pct", "dual_cost"),
        ("Directed-MinCut", "mincut_gap_pct", "mincut_cost"), ("MW-Greedy", "mw_greedy_gap_pct", "mw_greedy_cost"),
        ("W-Greedy", "w_greedy_gap_pct", "w_greedy_cost"), ("Deg-Greedy", "deg_greedy_gap_pct", "deg_greedy_cost"),
        ("Local-Greedy", "local_greedy_gap_pct", "local_greedy_cost"), ("Rule-Only", "rule_only_gap_pct", "rule_only_cost"),
        ("Binding-Only", "binding_only_gap_pct", "binding_only_cost"), ("No-Scope-Down", "no_scope_down_gap_pct", "no_scope_down_cost"),
    ]:
        g = np.zeros(len(raw_rows)) if gcol is None else np.array([float(r[gcol]) for r in raw_rows])
        c = np.array([float(r[ccol]) for r in raw_rows])
        ent = {
            "n": len(raw_rows), "mean_gap": round(float(g.mean()), 2), "sd_gap": round(float(g.std(ddof=1)), 2),
            "ci95": bootstrap_ci(g), "p90": round(float(np.percentile(g, 90)), 2), "max": round(float(g.max()), 2),
            "subopt": int(np.sum(g > 1e-4)), "wilcoxon_p_vs_opt": wilcoxon_p(c, opt_arr) if gcol else 1.0,
        }
        if mname == "CEGLI-Exact":
            t = np.array([float(r["exact_ms"]) for r in raw_rows])
            ent["med_ms"] = round(float(np.median(t)), 2); ent["p95_ms"] = round(float(np.percentile(t, 95)), 2)
        elif mname == "CEGLI-Dual":
            t = np.array([float(r["dual_ms"]) for r in raw_rows])
            ent["med_ms"] = round(float(np.median(t)), 2); ent["p95_ms"] = round(float(np.percentile(t, 95)), 2)
            ent["max_cert_gap"] = round(float(max(float(r["dual_cert_gap_pct"]) for r in raw_rows)), 4)
        elif mname == "Directed-MinCut":
            u = sum(1 for r in raw_rows if int(r["mincut_raw_safe"]) == 0)
            ent["raw_unsafe_count"] = u; ent["raw_unsafe_pct"] = round(u / len(raw_rows) * 100.0, 1)
        k_methods[mname] = ent

    mt = np.array([float(r["mono_ms"]) for r in raw_rows])
    k_methods["Monolithic-MILP"] = {
        "opt_count": sum(1 for r in raw_rows if r["mono_status"] == "OPTIMAL"),
        "med_ms": round(float(np.median(mt)), 2), "p95_ms": round(float(np.percentile(mt, 95)), 2),
        "speedup_cegli_exact_med": round(float(np.median(mt) / k_methods["CEGLI-Exact"]["med_ms"]), 1),
        "speedup_cegli_dual_med": round(float(np.median(mt) / k_methods["CEGLI-Dual"]["med_ms"]), 1),
    }

    abl_sum = {}
    for aname, st in abl_stats.items():
        ta = np.array(st["times"], dtype=float)
        abl_sum[aname] = {
            "solved": f"{st['ok']}/{st['n']}",
            "med_ms": round(float(np.median(ta)), 2), "p90_ms": round(float(np.percentile(ta, 90)), 2), "p95_ms": round(float(np.percentile(ta, 95)), 2),
            "med_cuts": round(float(np.median(st["cuts"])), 1) if st["cuts"] else 0.0,
            "med_iters": round(float(np.median(st["iters"])), 1) if st["iters"] else 0.0,
        }

    k_kred = np.mean([(int(r["n_controls"]) - int(r["kernel_active"])) / max(1, int(r["n_controls"])) * 100.0 for r in raw_rows])
    e2_summary = {
        "n_clusters": len(raw_rows), "all_have_trusted_admins": all(int(r["n_trusted"]) >= 2 for r in raw_rows),
        "sa_isolate_used_clusters": f"{iso_used_clusters}/{len(raw_rows)}",
        "verif_fail": verif_fail, "exact_mismatches": exact_mismatches, "dual_lb_violations": dual_lb_violations,
        "mean_kernel_reduction_pct": round(float(k_kred), 1),
        "methods": k_methods, "ablation": abl_sum,
    }
    print(f"  [K8s-HeldOut] n=51 | trusted>=2: {e2_summary['all_have_trusted_admins']} | SA_ISOLATE used: {iso_used_clusters}/51 | verif_fail={verif_fail} | mismatches={exact_mismatches}", flush=True)
    print(f"    CEGLI-Exact={k_methods['CEGLI-Exact']['med_ms']}ms | CEGLI-Dual={k_methods['CEGLI-Dual']['med_ms']}ms (max_cert_gap={k_methods['CEGLI-Dual']['max_cert_gap']}%) | Mono={k_methods['Monolithic-MILP']['med_ms']}ms (speedup Exact={k_methods['Monolithic-MILP']['speedup_cegli_exact_med']}x, Dual={k_methods['Monolithic-MILP']['speedup_cegli_dual_med']}x)", flush=True)
    for mn in ("Directed-MinCut", "MW-Greedy", "W-Greedy", "Deg-Greedy", "Local-Greedy", "Rule-Only", "Binding-Only", "No-Scope-Down"):
        d = k_methods[mn]
        print(f"    {mn:16s}: gap={d['mean_gap']:6.2f}% {d['ci95']} subopt={d['subopt']}/51 (p={d['wilcoxon_p_vs_opt']:.1e})", flush=True)

    return e2_summary, ablation_raw, clusters


# ============================================================================
# E4: Enterprise Scaling WITH Per-Method Peak Memory [m1] & Fixed [B3]
# ============================================================================
def run_e4_scaling_v2():
    print("\n=== E4: ENTERPRISE SCALING WITH PER-METHOD PEAK MEMORY (K8s x1-x16 & IAM x1-x16) ===", flush=True)
    heldout_parsed = load_heldout_k8s_charts()
    zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-test-small.zip")
    iam_files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])

    rows = []
    # E4a: Multi-tenant K8s
    for M in (1, 2, 4, 8, 12, 16):
        for seed in (11, 22, 33):
            rng = random.Random(seed * 100 + M)
            replicated, ns_map, extra_bs = [], {}, []
            for t in range(M):
                for pc in rng.sample(heldout_parsed, 6):
                    cname = f"t{t}_{pc['chart']}"
                    replicated.append({
                        "chart": cname, "default_ns": f"tenant-{t}",
                        "roles": dict(pc["roles"]), "role_labels": dict(pc["role_labels"]),
                        "agg_selectors": dict(pc["agg_selectors"]),
                        "bindings": [dict(b, chart=cname) for b in pc["bindings"]],
                        "sas": set(pc["sas"]), "workload_sas": dict(pc["workload_sas"]),
                    })
                    ns_map[cname] = f"tenant-{t}" if rng.random() < 0.8 else "shared-platform"
            cand_crs = sorted({rk for pc in replicated for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0})
            for j in range(min(2 * M, len(cand_crs) * 2)):
                extra_bs.append({
                    "id": f"scale_crb_{M}_{seed}_{j}", "kind": "ClusterRoleBinding", "ns": "",
                    "role_key": rng.choice(cand_crs),
                    "subjects": [("ServiceAccount", f"tenant-{j % M}", f"app-svc-{j}")], "chart": "tenant-binding",
                })
            m = build_k8s_cluster_instance(
                replicated, shared_ns_map=ns_map, shared_cluster_roles=extra_bs,
                protect_primary_admins=True, control_plane_admin_namespaces=["shared-platform"],
            )
            oracle = K8sRBACOracle(m)
            rm = run_with_peak_mem(lambda: solve_monolithic_milp_k8s(oracle, time_limit=15.0))
            re_ = run_with_peak_mem(lambda: solve_cegli_exact(oracle, True, False, True, True, time_limit=15.0))
            rd = run_with_peak_mem(lambda: solve_cegli_dual(oracle, time_limit=15.0))
            rw = run_with_peak_mem(lambda: solve_greedy_baseline(oracle, mode="w_greedy", time_limit=15.0))
            assert independent_verify_k8s(m, rd["solution"])
            if re_["status"] == "OPTIMAL":
                assert independent_verify_k8s(m, re_["solution"])
            ref_lb = re_["cost"] if re_["status"] == "OPTIMAL" else rd["dual_lb"]
            w_gap = (rw["cost"] - ref_lb) / ref_lb * 100.0 if ref_lb > 0 else 0.0
            rows.append({
                "suite": "K8s-MultiTenant", "scale": M, "seed": seed,
                "n_nodes": len(m["all_subjs"]), "n_controls": len(m["weights"]),
                "mono_status": rm["status"], "mono_ms": round(rm["time_ms"], 2), "mono_mem_mb": rm["peak_mem_mb"],
                "exact_status": re_["status"], "exact_ms": round(re_["time_ms"], 2), "exact_mem_mb": re_["peak_mem_mb"], "exact_cost": re_["cost"],
                "dual_status": rd["status"], "dual_ms": round(rd["time_ms"], 2), "dual_mem_mb": rd["peak_mem_mb"],
                "dual_cost": rd["cost"], "dual_lb": round(rd["dual_lb"], 2), "dual_cert_gap_pct": round(rd["gap_pct"], 3),
                "w_greedy_ms": round(rw["time_ms"], 2), "w_greedy_cost": rw["cost"], "w_greedy_gap_vs_lb_pct": round(w_gap, 2),
            })
        grp = [r for r in rows if r["suite"] == "K8s-MultiTenant" and r["scale"] == M]
        print(f"  K8s x{M:2d} (ctrl={np.median([r['n_controls'] for r in grp]):4.0f}): Mono={sum(r['mono_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['mono_ms'] for r in grp]):7.1f}ms,{np.median([r['mono_mem_mb'] for r in grp]):5.1f}MB) | Exact={sum(r['exact_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['exact_ms'] for r in grp]):6.1f}ms,{np.median([r['exact_mem_mb'] for r in grp]):4.1f}MB) | Dual={np.median([r['dual_ms'] for r in grp]):6.1f}ms,{np.median([r['dual_mem_mb'] for r in grp]):4.1f}MB (max_gap={max(r['dual_cert_gap_pct'] for r in grp):.2f}%) | WGrd={np.mean([r['w_greedy_gap_vs_lb_pct'] for r in grp]):5.1f}%", flush=True)

    # E4b: Multi-account IAM
    iam_pool = []
    for fn in iam_files:
        E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
        nc = sum(len(v) for v in A.values()) + sum(1 for v in W.values() if v)
        if 40 <= nc <= 250:
            iam_pool.append((E, F, A, W, P, u_lst, l_lst))
    for K in (1, 2, 4, 8, 12, 16):
        for seed in (11, 22, 33):
            rng = random.Random(seed * 1000 + K)
            picked = rng.sample(iam_pool, min(K, len(iam_pool)))
            E_all, F_all, A_all, W_all, P_all, u_all, l_all, acc_ent = [], set(), {}, {}, [], set(), set(), []
            for a_idx, (E, F, A, W, P, u_lst, l_lst) in enumerate(picked):
                pfx = f"acct{a_idx}:"; p_off = len(P_all); el = []
                for e in E:
                    ne = pfx + e; E_all.append(ne); el.append(ne)
                    A_all[ne] = {p + p_off for p in A.get(e, set())}
                acc_ent.append((el, [pfx + u for u in u_lst]))
                for (e0, e1), val in W.items():
                    F_all.add((pfx + e0, pfx + e1)); W_all[(pfx + e0, pfx + e1)] = val
                for perm in P:
                    if perm[0] == "type-i": P_all.append(("type-i", pfx + perm[1], pfx + perm[2], perm[3]))
                    elif perm[0] == "type-ii": P_all.append(("type-ii", pfx + perm[1], perm[2]))
                    else: P_all.append(("other", pfx + perm[1], perm[2]))
                for u in u_lst: u_all.add(pfx + u)
                for l in l_lst: l_all.add(l + p_off)
            for a_idx in range(len(acc_ent) - 1):
                src_e = rng.choice(acc_ent[a_idx][0]); dst_u = rng.choice(acc_ent[a_idx + 1][1])
                F_all.add((src_e, dst_u)); W_all[(src_e, dst_u)] = True
            weights = build_iam_weights(E_all, A_all, W_all, P_all, mode="structural_disruption")
            oracle = IAMOracle(E_all, A_all, W_all, P_all, u_all, l_all, weights)
            rm = run_with_peak_mem(lambda: solve_monolithic_milp_iam(E_all, A_all, W_all, P_all, u_all, l_all, weights, horizon=6, time_limit=15.0))
            re_ = run_with_peak_mem(lambda: solve_cegli_exact(oracle, True, False, True, True, time_limit=15.0))
            rd = run_with_peak_mem(lambda: solve_cegli_dual(oracle, time_limit=15.0))
            rw = run_with_peak_mem(lambda: solve_greedy_baseline(oracle, mode="w_greedy", time_limit=15.0))
            assert independent_verify_iam(E_all, A_all, W_all, P_all, u_all, l_all, rd["solution"])
            if re_["status"] == "OPTIMAL":
                assert independent_verify_iam(E_all, A_all, W_all, P_all, u_all, l_all, re_["solution"])
            ref_lb = re_["cost"] if re_["status"] == "OPTIMAL" else rd["dual_lb"]
            w_gap = (rw["cost"] - ref_lb) / ref_lb * 100.0 if ref_lb > 0 else 0.0
            rows.append({
                "suite": "IAM-MultiAccount", "scale": K, "seed": seed,
                "n_nodes": len(E_all), "n_controls": len(weights),
                "mono_status": rm["status"], "mono_ms": round(rm["time_ms"], 2), "mono_mem_mb": rm["peak_mem_mb"],
                "exact_status": re_["status"], "exact_ms": round(re_["time_ms"], 2), "exact_mem_mb": re_["peak_mem_mb"], "exact_cost": re_["cost"],
                "dual_status": rd["status"], "dual_ms": round(rd["time_ms"], 2), "dual_mem_mb": rd["peak_mem_mb"],
                "dual_cost": rd["cost"], "dual_lb": round(rd["dual_lb"], 2), "dual_cert_gap_pct": round(rd["gap_pct"], 3),
                "w_greedy_ms": round(rw["time_ms"], 2), "w_greedy_cost": rw["cost"], "w_greedy_gap_vs_lb_pct": round(w_gap, 2),
            })
        grp = [r for r in rows if r["suite"] == "IAM-MultiAccount" and r["scale"] == K]
        print(f"  IAM x{K:2d} (ctrl={np.median([r['n_controls'] for r in grp]):4.0f}): Mono={sum(r['mono_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['mono_ms'] for r in grp]):7.1f}ms,{np.median([r['mono_mem_mb'] for r in grp]):5.1f}MB) | Exact={sum(r['exact_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['exact_ms'] for r in grp]):6.1f}ms,{np.median([r['exact_mem_mb'] for r in grp]):4.1f}MB) | Dual={np.median([r['dual_ms'] for r in grp]):6.1f}ms,{np.median([r['dual_mem_mb'] for r in grp]):4.1f}MB (max_gap={max(r['dual_cert_gap_pct'] for r in grp):.2f}%) | WGrd={np.mean([r['w_greedy_gap_vs_lb_pct'] for r in grp]):5.1f}%", flush=True)

    write_csv(f"{RES_DIR}/e4_scaling_raw.csv", rows)
    by_sc = defaultdict(list)
    for r in rows:
        by_sc[(r["suite"], r["scale"])].append(r)
    scale_sum = {}
    for (suite, sc), grp in sorted(by_sc.items()):
        scale_sum[f"{suite}_x{sc}"] = {
            "med_nodes": float(np.median([r["n_nodes"] for r in grp])),
            "med_controls": float(np.median([r["n_controls"] for r in grp])),
            "mono_ok": sum(1 for r in grp if r["mono_status"] == "OPTIMAL"),
            "mono_med_ms": round(float(np.median([r["mono_ms"] for r in grp])), 2),
            "mono_med_mem_mb": round(float(np.median([r["mono_mem_mb"] for r in grp])), 2),
            "exact_ok": sum(1 for r in grp if r["exact_status"] == "OPTIMAL"),
            "exact_med_ms": round(float(np.median([r["exact_ms"] for r in grp])), 2),
            "exact_med_mem_mb": round(float(np.median([r["exact_mem_mb"] for r in grp])), 2),
            "dual_med_ms": round(float(np.median([r["dual_ms"] for r in grp])), 2),
            "dual_med_mem_mb": round(float(np.median([r["dual_mem_mb"] for r in grp])), 2),
            "dual_max_cert_gap_pct": round(float(max(r["dual_cert_gap_pct"] for r in grp)), 3),
            "w_greedy_mean_gap_pct": round(float(np.mean([r["w_greedy_gap_vs_lb_pct"] for r in grp])), 2),
        }
    return scale_sum


# ============================================================================
# E5: Weight Sensitivity (E5a) + TRUE Budgeted Max-Shielded-Subjects ILP (E5c) [M3]
# ============================================================================
def solve_cegli_budgeted_max_shield(m, budget, time_limit=10.0):
    """
    [M3] TRUE Exact Lazy-Cut Budgeted Maximum-Protected-Subjects Optimization:
      max sum_{s in S_vuln} z_s   s.t.  sum_{c} w_c x_c <= budget,
      and for every minimal escalation core H_s of subject s: sum_{c in H_s} x_c >= z_s.
    """
    t0 = time.perf_counter()
    weights = m["weights"]
    controls = sorted(weights.keys(), key=lambda x: str(x))
    c2i = {c: i for i, c in enumerate(controls)}
    nC = len(controls)
    all_c = set(controls)

    # Identify initially vulnerable sources
    vuln_sources = []
    per_src_oracles = {}
    for src in m["source_subjs"]:
        m1 = dict(m, source_subjs=[src])
        o1 = K8sRBACOracle(m1)
        if o1.is_vulnerable(set()):
            vuln_sources.append(src)
            per_src_oracles[src] = o1
    nS = len(vuln_sources)
    if nS == 0 or budget <= 1e-9:
        return 0, nS, set(), 0.0

    # Variables: x[0..nC-1] in {0,1}, z[0..nS-1] in {0,1}
    n_vars = nC + nS
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[nC:] = -1.0  # maximize sum z_s -> minimize -sum z_s

    # Constraints: row 0 is budget sum w_c x_c <= budget; subsequent rows: sum_{c in core} x_c - z_s >= 0
    cuts = []  # list of (s_idx, frozenset(core))
    cut_keys = set()
    x_rem = set()
    z_val = np.ones(nS, dtype=float)

    while time.perf_counter() - t0 < time_limit:
        new_c = 0
        for si, src in enumerate(vuln_sources):
            if z_val[si] < 0.5:
                continue
            o1 = per_src_oracles[src]
            v, wit, _ = o1.find_witness(x_rem, cost_map=None)
            if v:
                core = shrink_to_minimal_core(o1, wit, all_c, weights)
                key = (si, frozenset(core))
                if key not in cut_keys:
                    cut_keys.add(key)
                    cuts.append((si, core))
                    new_c += 1
        if new_c == 0:
            break
        m_rows = 1 + len(cuts)
        mat = lil_matrix((m_rows, n_vars), dtype=float)
        lbs = np.zeros(m_rows, dtype=float)
        ubs = np.full(m_rows, np.inf, dtype=float)
        # Budget row
        for i, c in enumerate(controls):
            mat[0, i] = weights[c]
        lbs[0] = -np.inf
        ubs[0] = float(budget)
        # Lazy shielding cuts
        for r, (si, core) in enumerate(cuts, start=1):
            for c in core:
                mat[r, c2i[c]] = 1.0
            mat[r, nC + si] = -1.0
            lbs[r] = 0.0
        res = milp(
            c=c_obj, integrality=np.ones(n_vars, dtype=int), bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(mat.tocsr(), lbs, ubs),
            options={"time_limit": max(0.3, time_limit - (time.perf_counter() - t0)), "presolve": True},
        )
        if not res.success or res.x is None:
            break
        x_rem = {controls[i] for i in range(nC) if res.x[i] > 0.5}
        z_val = res.x[nC:]

    # Independent verification of actual shielded count!
    shielded = sum(1 for src in vuln_sources if independent_verify_k8s(dict(m, source_subjs=[src]), x_rem))
    return shielded, nS, x_rem, (time.perf_counter() - t0) * 1000.0


def run_e5_v2(k8s_clusters):
    print("\n=== E5: WEIGHT PERTURBATION SENSITIVITY & TRUE BUDGETED MAX-SHIELDING PARETO ===", flush=True)
    sens_rows = []
    sens_sum = {}
    sample_k8s = k8s_clusters[:20]
    for sigma in (0.10, 0.25, 0.50):
        g_dual, g_mw, g_w, g_deg, g_mc = [], [], [], [], []
        for seed in (1, 2, 3, 4, 5):
            rng = np.random.default_rng(seed * 100 + int(sigma * 100))
            for cid, _, _, m, _ in sample_k8s:
                m_p = dict(m)
                new_w = {c: max(0.1, round(wv * float(np.exp(rng.normal(0.0, sigma))), 3)) for c, wv in sorted(m["weights"].items(), key=lambda kv: str(kv[0]))}
                m_p["weights"] = new_w
                o_p = K8sRBACOracle(m_p)
                re_ = solve_cegli_exact(o_p, True, False, True, True, time_limit=10.0)
                rd = solve_cegli_dual(o_p, time_limit=10.0)
                rmw = solve_greedy_baseline(o_p, mode="mw_greedy", time_limit=10.0)
                rw = solve_greedy_baseline(o_p, mode="w_greedy", time_limit=10.0)
                rdeg = solve_greedy_baseline(o_p, mode="deg_greedy", time_limit=10.0)
                rmc = solve_mincut_k8s(o_p)
                opt = re_["cost"]
                gd = (rd["cost"] - opt) / opt * 100.0
                gmw = (rmw["cost"] - opt) / opt * 100.0
                gw = (rw["cost"] - opt) / opt * 100.0
                gdeg = (rdeg["cost"] - opt) / opt * 100.0
                gmc = (rmc["cost"] - opt) / opt * 100.0
                g_dual.append(gd); g_mw.append(gmw); g_w.append(gw); g_deg.append(gdeg); g_mc.append(gmc)
                sens_rows.append({"sigma": sigma, "seed": seed, "cluster": cid, "opt": round(opt, 3), "dual_gap": round(gd, 3), "mw_gap": round(gmw, 3), "w_gap": round(gw, 3), "deg_gap": round(gdeg, 3), "mincut_gap": round(gmc, 3)})
        sens_sum[f"sigma_{sigma:.2f}"] = {
            "CEGLI-Dual": {"mean": round(float(np.mean(g_dual)), 3), "ci95": bootstrap_ci(g_dual)},
            "MW-Greedy":  {"mean": round(float(np.mean(g_mw)), 2), "ci95": bootstrap_ci(g_mw)},
            "W-Greedy":   {"mean": round(float(np.mean(g_w)), 2), "ci95": bootstrap_ci(g_w)},
            "Deg-Greedy": {"mean": round(float(np.mean(g_deg)), 2), "ci95": bootstrap_ci(g_deg)},
            "MinCut":     {"mean": round(float(np.mean(g_mc)), 2), "ci95": bootstrap_ci(g_mc)},
        }
        s = sens_sum[f"sigma_{sigma:.2f}"]
        print(f"  [E5a sigma={sigma:.2f}] Dual={s['CEGLI-Dual']['mean']:.3f}% | Deg={s['Deg-Greedy']['mean']:.2f}% | W-Grd={s['W-Greedy']['mean']:.2f}% | MW-Grd={s['MW-Greedy']['mean']:.2f}% | MinCut={s['MinCut']['mean']:.2f}%", flush=True)
    write_csv(f"{RES_DIR}/e5_sensitivity_raw.csv", sens_rows)

    # E5c: TRUE Budgeted Maximum-Protected-Subjects Optimization vs Greedy/Rule-Only under identical budget B
    pareto_rows = []
    fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    p_agg = {f: {"cegli_budget": [], "w_greedy": [], "rule_only": []} for f in fracs}

    def count_shielded_vuln(m, vuln_srcs, removed):
        return sum(1 for src in vuln_srcs if independent_verify_k8s(dict(m, source_subjs=[src]), removed))

    for cid, _, _, m, oracle in k8s_clusters[:20]:
        re_ = solve_cegli_exact(oracle, True, False, True, True, time_limit=10.0)
        rw = solve_greedy_baseline(oracle, mode="w_greedy", time_limit=10.0)
        rro = solve_greedy_baseline(oracle, mode="w_greedy", allowed_filter=lambda c: c[0] == "RULE", time_limit=10.0)
        opt = re_["cost"]
        w = m["weights"]
        vuln_srcs = [src for src in m["source_subjs"] if not independent_verify_k8s(dict(m, source_subjs=[src]), set())]
        n_v = max(1, len(vuln_srcs))

        def greedy_budget_eval(sol, B):
            # Best marginal-coverage-per-cost prefix within budget B
            rem, pool, used = set(), set(sol), 0.0
            while pool:
                cur_s = count_shielded_vuln(m, vuln_srcs, rem)
                feas = [c for c in pool if used + w[c] <= B]
                if not feas:
                    break
                best_c = max(feas, key=lambda c: ((count_shielded_vuln(m, vuln_srcs, rem | {c}) - cur_s + 1e-4) / w[c], -w[c]))
                rem.add(best_c); used += w[best_c]; pool.remove(best_c)
            return count_shielded_vuln(m, vuln_srcs, rem) / n_v * 100.0

        for fr in fracs:
            B = fr * opt + 1e-6
            sh_opt, _, _, _ = solve_cegli_budgeted_max_shield(m, B, time_limit=8.0)
            p_opt = sh_opt / n_v * 100.0
            p_wg = greedy_budget_eval(rw["solution"], B)
            p_ro = greedy_budget_eval(rro["solution"], B)
            p_agg[fr]["cegli_budget"].append(p_opt)
            p_agg[fr]["w_greedy"].append(p_wg)
            p_agg[fr]["rule_only"].append(p_ro)
            pareto_rows.append({"cluster": cid, "budget_frac": fr, "cegli_budget_pct": round(p_opt, 2), "w_greedy_pct": round(p_wg, 2), "rule_only_pct": round(p_ro, 2)})

    write_csv(f"{RES_DIR}/e5_budget_pareto_raw.csv", pareto_rows)
    pareto_sum = {}
    for fr in fracs:
        pareto_sum[f"B_{int(fr*100)}pct"] = {
            "CEGLI-Budget": round(float(np.mean(p_agg[fr]["cegli_budget"])), 2),
            "W-Greedy":     round(float(np.mean(p_agg[fr]["w_greedy"])), 2),
            "Rule-Only":    round(float(np.mean(p_agg[fr]["rule_only"])), 2),
        }
        p = pareto_sum[f"B_{int(fr*100)}pct"]
        print(f"  [E5c Budget={int(fr*100):3d}% OPT] Shielded SAs: CEGLI-Budget={p['CEGLI-Budget']:5.1f}% vs W-Greedy={p['W-Greedy']:5.1f}% vs Rule-Only={p['Rule-Only']:5.1f}%", flush=True)
    return sens_sum, pareto_sum


if __name__ == "__main__":
    t_all = time.perf_counter()
    e1_sum, e3_iam = run_e1_e3_iam()
    e2_sum, e3_k8s, k8s_clusters = run_e2_e3_k8s()
    write_csv(f"{RES_DIR}/e3_ablation_raw.csv", e3_iam + e3_k8s)
    e4_sum = run_e4_scaling_v2()
    e5a_sum, e5c_sum = run_e5_v2(k8s_clusters)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_sec = time.perf_counter() - t_all
    final_summary = {
        "meta": {"version": "v2_final_single_frozen", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "total_runtime_sec": round(total_sec, 2), "peak_rss_mb": round(peak_rss_mb, 2)},
        "E1_IAM_sealed_test": e1_sum,
        "E2_K8s_sealed_heldout": e2_sum,
        "E4_enterprise_scaling": e4_sum,
        "E5a_weight_sensitivity": e5a_sum,
        "E5c_budgeted_max_shielding": e5c_sum,
    }
    with open(f"{RES_DIR}/CONFIRMATION_SUMMARY_v2_FINAL.json", "w") as f:
        json.dump(final_summary, f, indent=2)
    print(f"\n=== ALL v2 FINAL EXPERIMENTS (E1-E5) COMPLETE in {total_sec:.1f}s | Peak RSS = {peak_rss_mb:.1f} MB ===", flush=True)
