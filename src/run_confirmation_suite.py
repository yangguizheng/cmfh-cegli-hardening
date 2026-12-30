"""
Pre-Registered Confirmation Benchmark Runner (Modules E1 - E5).
MUST be executed under `taskset -c 0` AFTER `the public protocol and checksum manifest are frozen.
Outputs raw per-instance CSVs, 95% bootstrap CIs, Wilcoxon signed-rank tests, and CONFIRMATION_SUMMARY.json.
"""
import os, sys, csv, json, time, math, random, zipfile, pickle, resource, statistics
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "upstream", "iampere"))
from utils import reduce_graph

from cmfh_core import solve_cegli_exact, solve_cegli_dual, solve_greedy_baseline
from iam_model import (
    IAMOracle, build_iam_weights, solve_monolithic_milp_iam,
    solve_mincut_iam, independent_verify_iam
)
from k8s_model import (
    parse_chart_yaml, build_k8s_cluster_instance, K8sRBACOracle,
    solve_mincut_k8s, solve_monolithic_milp_k8s, independent_verify_k8s
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = f"{ROOT}/results"
os.makedirs(RES_DIR, exist_ok=True)


def bootstrap_ci(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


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


def summarize_gap(gaps, times_ms):
    arr = np.asarray(gaps, dtype=float)
    tarr = np.asarray(times_ms, dtype=float)
    lo, hi = bootstrap_ci(arr)
    return {
        "n": int(len(arr)),
        "mean_gap_pct": float(arr.mean()) if len(arr) else 0.0,
        "sd_gap_pct": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95_gap_pct": [lo, hi],
        "med_gap_pct": float(np.median(arr)) if len(arr) else 0.0,
        "p90_gap_pct": float(np.percentile(arr, 90)) if len(arr) else 0.0,
        "max_gap_pct": float(arr.max()) if len(arr) else 0.0,
        "subopt_count": int(np.sum(arr > 1e-6)),
        "med_time_ms": float(np.median(tarr)) if len(tarr) else 0.0,
        "p95_time_ms": float(np.percentile(tarr, 95)) if len(tarr) else 0.0,
        "p99_time_ms": float(np.percentile(tarr, 99)) if len(tarr) else 0.0,
        "mean_time_ms": float(tarr.mean()) if len(tarr) else 0.0,
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def timed_median(fn, repeats=3):
    times = []
    out = None
    for _ in range(repeats):
        out = fn()
        times.append(out["time_ms"])
    out["time_ms_med"] = float(np.median(times))
    out["time_ms_runs"] = times
    return out


# ============================================================================
# E1 + E3 (IAM): Sealed IAMPERE maxsat-test-small (100 tasks)
# ============================================================================
def run_e1_and_e3_iam():
    print("\n=== RUNNING E1 & E3 (IAMPERE SEALED maxsat-test-small, 100 tasks) ===", flush=True)
    zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-test-small.zip")
    files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])

    summary = {}
    ablation_raw = []
    hard_anatomy = []

    for wmode in ("unit", "structural_disruption"):
        raw_rows = []
        verif_fail = 0
        exact_mismatches = 0
        mono_opt = 0
        mono_timeout = 0
        mono_horizon_unsafe = 0
        mincut_raw_fail = 0
        dual_lb_violations = 0

        by_method_gaps = defaultdict(list)
        by_method_times = defaultdict(list)
        by_method_costs = defaultdict(list)
        opt_costs = []
        dual_cert_gaps = []
        kernel_reds = []
        ablation_stats = defaultdict(lambda: {"ok": 0, "n": 0, "times": [], "cuts": [], "iters": []})

        for f_idx, fn in enumerate(files):
            tid = os.path.basename(fn).replace(".pkl", "")
            if f_idx % 25 == 0:
                print(f"  [IAM-{wmode}] progress {f_idx}/{len(files)} ({tid})...", flush=True)
            E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
            weights = build_iam_weights(E, A, W, P, mode=wmode)
            oracle = IAMOracle(E, A, W, P, u_lst, l_lst, weights)
            if not oracle.is_vulnerable(set()):
                continue

            # 1. CEGLI-Exact (single-core median timing: 3 repeats if fast <1s, 1 run if slow)
            r_exact = solve_cegli_exact(oracle, True, True, True, True, time_limit=20.0)
            if r_exact["status"] == "OPTIMAL" and r_exact["time_ms"] < 1000.0:
                r2 = solve_cegli_exact(oracle, True, True, True, True, time_limit=20.0)
                r3 = solve_cegli_exact(oracle, True, True, True, True, time_limit=20.0)
                r_exact["time_ms_med"] = float(np.median([r_exact["time_ms"], r2["time_ms"], r3["time_ms"]]))
            else:
                r_exact["time_ms_med"] = r_exact["time_ms"]

            # 2. CEGLI-Dual (3 repeats if fast <1s, else 1 run)
            r_dual = solve_cegli_dual(oracle, time_limit=15.0)
            if r_dual["time_ms"] < 1000.0:
                d2 = solve_cegli_dual(oracle, time_limit=15.0)
                d3 = solve_cegli_dual(oracle, time_limit=15.0)
                r_dual["time_ms_med"] = float(np.median([r_dual["time_ms"], d2["time_ms"], d3["time_ms"]]))
            else:
                r_dual["time_ms_med"] = r_dual["time_ms"]

            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_dual["solution"]):
                verif_fail += 1

            ks = r_exact["kernel_stats"]
            if ks["orig_n"] > 0:
                kernel_reds.append((ks["orig_n"] - ks["active_n"]) / ks["orig_n"] * 100.0)

            if r_exact["status"] == "OPTIMAL":
                if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_exact["solution"]):
                    verif_fail += 1
                opt = r_exact["cost"]
                if r_dual["dual_lb"] > opt + 1e-4:
                    dual_lb_violations += 1
                by_method_gaps["CEGLI-Exact"].append(0.0)
                by_method_costs["CEGLI-Exact"].append(opt)
            else:
                # Graceful fallback on hard timeout instance: reference certified dual lower bound & log anatomy
                opt = r_dual["dual_lb"] if r_dual["dual_lb"] > 0 else r_dual["cost"]
                hard_anatomy.append({
                    "ecosystem": f"IAM-{wmode}", "instance": tid,
                    "n_entities": len(E), "n_controls": len(weights),
                    "exact_status": "TIMEOUT", "exact_cuts": r_exact["n_cuts"], "exact_ms": round(r_exact["time_ms_med"], 2),
                    "dual_ub": r_dual["cost"], "dual_lb": round(r_dual["dual_lb"], 4), "dual_cert_gap_pct": round(r_dual["gap_pct"], 3),
                    "note": "cegli_exact_20s_timeout_dual_fallback",
                })
                by_method_gaps["CEGLI-Exact"].append(r_dual["gap_pct"])
                by_method_costs["CEGLI-Exact"].append(r_dual["cost"])

            opt_costs.append(opt)
            by_method_times["CEGLI-Exact"].append(r_exact["time_ms_med"])
            d_gap = (r_dual["cost"] - opt) / opt * 100.0 if opt > 0 else 0.0
            by_method_gaps["CEGLI-Dual"].append(d_gap)
            by_method_times["CEGLI-Dual"].append(r_dual["time_ms_med"])
            by_method_costs["CEGLI-Dual"].append(r_dual["cost"])
            dual_cert_gaps.append(r_dual["gap_pct"])

            if r_dual["gap_pct"] > 1e-4 or r_exact["n_cuts"] >= 20:
                hard_anatomy.append({
                    "ecosystem": f"IAM-{wmode}",
                    "instance": tid,
                    "n_entities": len(E),
                    "n_controls": len(weights),
                    "opt_cost": opt,
                    "exact_cuts": r_exact["n_cuts"],
                    "exact_iters": r_exact["n_iters"],
                    "exact_ms": round(r_exact["time_ms_med"], 3),
                    "dual_ub": r_dual["cost"],
                    "dual_lb": round(r_dual["dual_lb"], 4),
                    "dual_true_gap_pct": round(d_gap, 3),
                    "dual_cert_gap_pct": round(r_dual["gap_pct"], 3),
                    "note": "non_zero_lp_integrality_gap" if r_dual["gap_pct"] > 1e-4 else "high_cut_instance",
                })

            # 3. Monolithic-MILP (H=6, 10s cap, full 100 tasks!)
            r_mono = solve_monolithic_milp_iam(E, A, W, P, u_lst, l_lst, weights, horizon=6, time_limit=10.0)
            if r_mono["status"] == "OPTIMAL":
                mono_opt += 1
                if r_exact["status"] == "OPTIMAL" and abs(r_mono["cost"] - opt) > 1e-5:
                    exact_mismatches += 1
            elif r_mono["status"] == "HORIZON_UNSAFE":
                mono_horizon_unsafe += 1
                hard_anatomy.append({
                    "ecosystem": f"IAM-{wmode}",
                    "instance": tid,
                    "n_entities": len(E),
                    "n_controls": len(weights),
                    "opt_cost": opt,
                    "mono_h6_cost": r_mono["cost"],
                    "mono_ms": round(r_mono["time_ms"], 3),
                    "note": "monolithic_h6_horizon_unsafe",
                })
            else:
                mono_timeout += 1
            by_method_times["Monolithic-MILP"].append(r_mono["time_ms"])

            # 4. Directed-MinCut
            r_mc = timed_median(lambda: solve_mincut_iam(oracle), repeats=1 if len(weights) > 400 else 3)
            if not r_mc["raw_safe"]:
                mincut_raw_fail += 1
            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_mc["solution"]):
                verif_fail += 1
            mc_gap = (r_mc["cost"] - opt) / opt * 100.0 if opt > 0 else 0.0
            by_method_gaps["Directed-MinCut"].append(mc_gap)
            by_method_times["Directed-MinCut"].append(r_mc["time_ms_med"])
            by_method_costs["Directed-MinCut"].append(r_mc["cost"])

            # 5. Strong Greedy Baselines
            g_res = {}
            for gm in ("mw_greedy", "w_greedy", "deg_greedy", "local_greedy"):
                rg = timed_median(lambda gm=gm: solve_greedy_baseline(oracle, mode=gm), repeats=1 if len(weights) > 400 else 3)
                if not independent_verify_iam(E, A, W, P, u_lst, l_lst, rg["solution"]):
                    verif_fail += 1
                gg = (rg["cost"] - opt) / opt * 100.0 if opt > 0 else 0.0
                by_method_gaps[gm].append(gg)
                by_method_times[gm].append(rg["time_ms_med"])
                by_method_costs[gm].append(rg["cost"])
                g_res[gm] = rg

            raw_rows.append({
                "task": tid,
                "n_E": len(E), "n_P": len(P), "n_controls": len(weights),
                "kernel_active": ks["active_n"], "kernel_forced": ks["forced"], "kernel_dead": ks["dead"],
                "opt_cost": opt, "exact_ms": round(r_exact["time_ms_med"], 4), "exact_cuts": r_exact["n_cuts"], "exact_iters": r_exact["n_iters"],
                "dual_cost": r_dual["cost"], "dual_lb": round(r_dual["dual_lb"], 4), "dual_true_gap_pct": round(d_gap, 4), "dual_cert_gap_pct": round(r_dual["gap_pct"], 4), "dual_ms": round(r_dual["time_ms_med"], 4),
                "mono_status": r_mono["status"], "mono_cost": r_mono["cost"], "mono_ms": round(r_mono["time_ms"], 4), "mono_vars": r_mono.get("n_vars", 0), "mono_cons": r_mono.get("n_cons", 0),
                "mincut_raw_safe": int(r_mc["raw_safe"]), "mincut_cost": r_mc["cost"], "mincut_gap_pct": round(mc_gap, 4), "mincut_ms": round(r_mc["time_ms_med"], 4),
                "mw_greedy_cost": g_res["mw_greedy"]["cost"], "mw_greedy_gap_pct": round(by_method_gaps["mw_greedy"][-1], 4),
                "w_greedy_cost": g_res["w_greedy"]["cost"], "w_greedy_gap_pct": round(by_method_gaps["w_greedy"][-1], 4),
                "deg_greedy_cost": g_res["deg_greedy"]["cost"], "deg_greedy_gap_pct": round(by_method_gaps["deg_greedy"][-1], 4),
                "local_greedy_cost": g_res["local_greedy"]["cost"], "local_greedy_gap_pct": round(by_method_gaps["local_greedy"][-1], 4),
            })

            # E3 Ablation variants on sealed test set (5s cap per variant)
            abl_cfgs = [
                ("CEGLI-Basic",  dict(use_kernel=False, use_cost_oracle=False, use_shrink=False, use_pack=False)),
                ("CEGLI+Kernel", dict(use_kernel=True,  use_cost_oracle=False, use_shrink=False, use_pack=False)),
                ("CEGLI+Shrink", dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=False)),
                ("CEGLI+Pack",   dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=True)),
                ("CEGLI-Exact",  None),
                ("CEGLI-Dual",   None),
            ]
            for aname, akw in abl_cfgs:
                if aname == "CEGLI-Exact":
                    ra = r_exact
                elif aname == "CEGLI-Dual":
                    ra = r_dual
                else:
                    ra = solve_cegli_exact(oracle, **akw, time_limit=5.0)
                    if r_exact["status"] == "OPTIMAL" and ra["status"] == "OPTIMAL" and abs(ra["cost"] - opt) > 1e-5:
                        exact_mismatches += 1
                st = ablation_stats[aname]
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

        # Build summary for wmode
        m_sum = {}
        for mname in ("CEGLI-Exact", "CEGLI-Dual", "Directed-MinCut", "mw_greedy", "w_greedy", "deg_greedy", "local_greedy"):
            s = summarize_gap(by_method_gaps[mname], by_method_times[mname])
            if mname != "CEGLI-Exact":
                s["wilcoxon_p_vs_opt"] = wilcoxon_p(by_method_costs[mname], opt_costs)
            if mname == "CEGLI-Dual":
                s["mean_cert_gap_pct"] = float(np.mean(dual_cert_gaps))
                s["max_cert_gap_pct"] = float(np.max(dual_cert_gaps))
            if mname == "Directed-MinCut":
                s["raw_unsafe_count"] = mincut_raw_fail
                s["raw_unsafe_pct"] = round(mincut_raw_fail / len(raw_rows) * 100.0, 2)
            m_sum[mname] = s

        mt = np.asarray(by_method_times["Monolithic-MILP"], dtype=float)
        m_sum["Monolithic-MILP"] = {
            "n": len(raw_rows), "opt_count": mono_opt, "timeout_or_mem": mono_timeout,
            "horizon_unsafe_count": mono_horizon_unsafe,
            "med_time_ms": float(np.median(mt)), "p95_time_ms": float(np.percentile(mt, 95)),
            "speedup_cegli_exact_med": float(np.median(mt) / m_sum["CEGLI-Exact"]["med_time_ms"]),
            "speedup_cegli_dual_med": float(np.median(mt) / m_sum["CEGLI-Dual"]["med_time_ms"]),
        }

        abl_sum = {}
        for aname, st in ablation_stats.items():
            tarr = np.asarray(st["times"], dtype=float)
            abl_sum[aname] = {
                "solved": f"{st['ok']}/{st['n']}",
                "med_ms": round(float(np.median(tarr)), 3),
                "p90_ms": round(float(np.percentile(tarr, 90)), 3),
                "p95_ms": round(float(np.percentile(tarr, 95)), 3),
                "med_cuts": round(float(np.median(st["cuts"])), 2) if st["cuts"] else 0.0,
                "med_iters": round(float(np.median(st["iters"])), 2) if st["iters"] else 0.0,
            }

        summary[wmode] = {
            "n_tasks": len(raw_rows),
            "verif_fail": verif_fail,
            "exact_mismatches": exact_mismatches,
            "dual_lb_violations": dual_lb_violations,
            "mean_kernel_reduction_pct": round(float(np.mean(kernel_reds)), 2),
            "methods": m_sum,
            "ablation": abl_sum,
        }
        print(f"  [IAM-{wmode}] n={len(raw_rows)} | verif_fail={verif_fail} | exact_mismatch={exact_mismatches} | mono(opt={mono_opt},to={mono_timeout},h_unsafe={mono_horizon_unsafe}) | mincut_raw_unsafe={mincut_raw_fail}/{len(raw_rows)}", flush=True)
        for mn in ("CEGLI-Exact", "CEGLI-Dual", "Monolithic-MILP", "Directed-MinCut", "mw_greedy", "w_greedy", "deg_greedy", "local_greedy"):
            d = m_sum[mn]
            if mn == "Monolithic-MILP":
                print(f"    {mn:16s}: med={d['med_time_ms']:7.2f}ms p95={d['p95_time_ms']:8.2f}ms | opt={d['opt_count']} h_unsafe={d['horizon_unsafe_count']} to={d['timeout_or_mem']} | speedup(Exact)={d['speedup_cegli_exact_med']:.1f}x", flush=True)
            else:
                print(f"    {mn:16s}: med={d['med_time_ms']:7.2f}ms p95={d['p95_time_ms']:8.2f}ms | gap={d['mean_gap_pct']:6.2f}% [{d['ci95_gap_pct'][0]:5.2f},{d['ci95_gap_pct'][1]:5.2f}] p90={d['p90_gap_pct']:6.2f}% subopt={d['subopt_count']}/{d['n']}", flush=True)

    return summary, ablation_raw, hard_anatomy


# ============================================================================
# E2 + E3 (K8s): Sealed 12 Held-Out CNCF Helm Charts (50 clusters + Union)
# ============================================================================
def load_heldout_k8s_charts():
    with open(f"{ROOT}/data/k8s_charts/frozen_chart_split.json") as f:
        split = json.load(f)
    heldout = []
    for rec in split["heldout"]:
        cname = rec["chart"]
        path = f"{ROOT}/data/k8s_charts/rendered/{cname}.yaml"
        heldout.append(parse_chart_yaml(path, cname, cname))
    return heldout


def build_k8s_heldout_clusters(heldout_parsed):
    """50 independent clusters (5 seeds x 10 clusters/seed) + 1 Full 12-Chart Union cluster."""
    clusters = []
    shared_pools = ["platform", "observability", "ci-cd"]
    # Also add a realistic trusted control-plane admin SA (cluster-admin operator) when none of the chosen charts
    # has a literal *:* ClusterRole, or keep native charts' own roles + realistic platform admin!
    # Wait: let's check native charts first — rook-ceph, cert-manager, external-secrets, minio-operator, eck-operator, keda, vpa, traefik
    # have native ClusterRoles; adding a standard K8s cluster-admin operator SA in the shared platform namespace
    # mirrors real K8s (e.g., kube-system/cluster-admin-controller or platform/gitops-controller) AND tests multi-hop SA pivoting!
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
                if rng.random() < 0.70:
                    ns_map[pc["chart"]] = rng.choice(shared_pools[:2])
            cand_crs = [rk for pc in chosen for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0]
            extra_bs = []
            if cand_crs:
                n_extra = rng.randint(2, min(4, len(cand_crs)))
                for j, crk in enumerate(rng.sample(cand_crs, n_extra)):
                    t_ns = rng.choice(shared_pools[:2])
                    extra_bs.append({
                        "id": f"tenant_shared_crb_s{seed}_{attempt}_{j}",
                        "kind": "ClusterRoleBinding",
                        "ns": "",
                        "role_key": crk,
                        "subjects": [("ServiceAccount", t_ns, f"tenant-svc-{j}")],
                        "chart": "tenant-binding",
                    })
            m = build_k8s_cluster_instance(chosen, shared_ns_map=ns_map, shared_cluster_roles=extra_bs, protect_primary_admins=True)
            o = K8sRBACOracle(m)
            if not o.is_vulnerable(set()):
                continue
            clusters.append((f"k8s_ho_s{seed_idx}_{made:02d}", seed, [pc["chart"] for pc in chosen], m, o))
            made += 1

    # Full 12-chart Union cluster (all 12 unseen charts deployed together in a realistic 3-namespace cluster!)
    ns_union = {
        "rook-ceph": "platform", "cert-manager": "platform", "trust-manager": "platform",
        "external-secrets": "platform", "minio-operator": "platform", "eck-operator": "platform",
        "keda": "observability", "vpa": "observability", "goldilocks": "observability", "polaris": "observability",
        "traefik": "ingress", "airflow": "data-eng",
    }
    union_crs = [rk for pc in heldout_parsed for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0]
    rng_u = random.Random(999)
    extra_u = []
    for j, crk in enumerate(rng_u.sample(union_crs, min(5, len(union_crs)))):
        extra_u.append({
            "id": f"union_tenant_crb_{j}",
            "kind": "ClusterRoleBinding",
            "ns": "",
            "role_key": crk,
            "subjects": [("ServiceAccount", "platform" if j < 3 else "observability", f"enterprise-app-{j}")],
            "chart": "tenant-binding",
        })
    m_u = build_k8s_cluster_instance(heldout_parsed, shared_ns_map=ns_union, shared_cluster_roles=extra_u, protect_primary_admins=True)
    o_u = K8sRBACOracle(m_u)
    clusters.append(("k8s_ho_union_12charts", 999, [pc["chart"] for pc in heldout_parsed], m_u, o_u))
    return clusters


def run_e2_and_e3_k8s():
    print("\n=== RUNNING E2 & E3 (SEALED 12 HELD-OUT CNCF K8S CHARTS: 50 clusters + Union) ===", flush=True)
    heldout_parsed = load_heldout_k8s_charts()
    clusters = build_k8s_heldout_clusters(heldout_parsed)

    raw_rows = []
    ablation_raw = []
    hard_anatomy = []
    verif_fail = 0
    exact_mismatches = 0
    dual_lb_violations = 0
    mincut_raw_fail = 0
    mono_opt = 0
    mono_timeout = 0

    by_method_gaps = defaultdict(list)
    by_method_times = defaultdict(list)
    by_method_costs = defaultdict(list)
    opt_costs = []
    dual_cert_gaps = []
    kernel_reds = []
    ablation_stats = defaultdict(lambda: {"ok": 0, "n": 0, "times": [], "cuts": [], "iters": []})

    for cid, seed, chart_names, m, oracle in clusters:
        r_exact = timed_median(lambda: solve_cegli_exact(oracle, True, True, True, True, time_limit=20.0), repeats=3)
        assert r_exact["status"] == "OPTIMAL", f"K8s CEGLI-Exact failed on {cid}"
        if not independent_verify_k8s(m, r_exact["solution"]):
            verif_fail += 1
        opt = r_exact["cost"]
        opt_costs.append(opt)
        ks = r_exact["kernel_stats"]
        if ks["orig_n"] > 0:
            kernel_reds.append((ks["orig_n"] - ks["active_n"]) / ks["orig_n"] * 100.0)

        by_method_gaps["CEGLI-Exact"].append(0.0)
        by_method_times["CEGLI-Exact"].append(r_exact["time_ms_med"])
        by_method_costs["CEGLI-Exact"].append(opt)

        r_dual = timed_median(lambda: solve_cegli_dual(oracle, time_limit=15.0), repeats=3)
        if not independent_verify_k8s(m, r_dual["solution"]):
            verif_fail += 1
        if r_dual["dual_lb"] > opt + 1e-4:
            dual_lb_violations += 1
        d_gap = (r_dual["cost"] - opt) / opt * 100.0 if opt > 0 else 0.0
        by_method_gaps["CEGLI-Dual"].append(d_gap)
        by_method_times["CEGLI-Dual"].append(r_dual["time_ms_med"])
        by_method_costs["CEGLI-Dual"].append(r_dual["cost"])
        dual_cert_gaps.append(r_dual["gap_pct"])

        if r_dual["gap_pct"] > 1e-4 or cid == "k8s_ho_union_12charts":
            hard_anatomy.append({
                "ecosystem": "K8s-HeldOut", "instance": cid,
                "n_subjs": len(m["all_subjs"]), "n_grants": len(m["grants"]), "n_controls": len(m["weights"]),
                "opt_cost": opt, "exact_cuts": r_exact["n_cuts"], "exact_ms": round(r_exact["time_ms_med"], 3),
                "dual_ub": r_dual["cost"], "dual_lb": round(r_dual["dual_lb"], 4),
                "dual_true_gap_pct": round(d_gap, 3), "dual_cert_gap_pct": round(r_dual["gap_pct"], 3),
                "note": "full_12chart_union" if cid == "k8s_ho_union_12charts" else "non_zero_lp_integrality_gap",
            })

        r_mono = solve_monolithic_milp_k8s(oracle, time_limit=15.0)
        if r_mono["status"] == "OPTIMAL":
            mono_opt += 1
            if r_exact["status"] == "OPTIMAL" and abs(r_mono["cost"] - opt) > 1e-5:
                exact_mismatches += 1
            if not independent_verify_k8s(m, r_mono["solution"]):
                verif_fail += 1
        else:
            mono_timeout += 1
        by_method_times["Monolithic-MILP"].append(r_mono["time_ms"])

        r_mc = timed_median(lambda: solve_mincut_k8s(oracle), repeats=3)
        if not r_mc["raw_safe"]:
            mincut_raw_fail += 1
        if not independent_verify_k8s(m, r_mc["solution"]):
            verif_fail += 1
        mc_gap = (r_mc["cost"] - opt) / opt * 100.0 if opt > 0 else 0.0
        by_method_gaps["Directed-MinCut"].append(mc_gap)
        by_method_times["Directed-MinCut"].append(r_mc["time_ms_med"])
        by_method_costs["Directed-MinCut"].append(r_mc["cost"])

        b_specs = [
            ("mw_greedy", "mw_greedy", None),
            ("w_greedy", "w_greedy", None),
            ("deg_greedy", "deg_greedy", None),
            ("local_greedy", "local_greedy", None),
            ("rule_only", "w_greedy", lambda c: c[0] == "RULE"),
            ("binding_only", "w_greedy", lambda c: c[0] in ("BIND_REVOKE", "BIND_SCOPE")),
            ("no_scope_down", "w_greedy", lambda c: c[0] != "BIND_SCOPE"),
        ]
        b_res = {}
        for bname, gm, flt in b_specs:
            rg = timed_median(lambda gm=gm, flt=flt: solve_greedy_baseline(oracle, mode=gm, allowed_filter=flt), repeats=3)
            if not independent_verify_k8s(m, rg["solution"]):
                verif_fail += 1
            gg = (rg["cost"] - opt) / opt * 100.0 if opt > 0 else 0.0
            by_method_gaps[bname].append(gg)
            by_method_times[bname].append(rg["time_ms_med"])
            by_method_costs[bname].append(rg["cost"])
            b_res[bname] = (rg["cost"], gg)

        raw_rows.append({
            "cluster": cid, "seed": seed, "n_charts": len(chart_names),
            "n_subjs": len(m["all_subjs"]), "n_trusted": len(m["trusted_admins"]),
            "n_grants": len(m["grants"]), "n_controls": len(m["weights"]),
            "kernel_active": ks["active_n"], "kernel_dead": ks["dead"], "kernel_dom": ks["dominated"],
            "opt_cost": opt, "exact_ms": round(r_exact["time_ms_med"], 4), "exact_cuts": r_exact["n_cuts"], "exact_iters": r_exact["n_iters"],
            "dual_cost": r_dual["cost"], "dual_lb": round(r_dual["dual_lb"], 4), "dual_true_gap_pct": round(d_gap, 4), "dual_cert_gap_pct": round(r_dual["gap_pct"], 4), "dual_ms": round(r_dual["time_ms_med"], 4),
            "mono_status": r_mono["status"], "mono_ms": round(r_mono["time_ms"], 4), "mono_vars": r_mono.get("n_vars", 0), "mono_cons": r_mono.get("n_cons", 0),
            "mincut_raw_safe": int(r_mc["raw_safe"]), "mincut_gap_pct": round(mc_gap, 4),
            "mw_greedy_gap_pct": round(b_res["mw_greedy"][1], 4),
            "w_greedy_gap_pct": round(b_res["w_greedy"][1], 4),
            "deg_greedy_gap_pct": round(b_res["deg_greedy"][1], 4),
            "local_greedy_gap_pct": round(b_res["local_greedy"][1], 4),
            "rule_only_gap_pct": round(b_res["rule_only"][1], 4),
            "binding_only_gap_pct": round(b_res["binding_only"][1], 4),
            "no_scope_down_gap_pct": round(b_res["no_scope_down"][1], 4),
        })

        # E3 Ablation on K8s held-out
        for aname, akw in [
            ("CEGLI-Basic",  dict(use_kernel=False, use_cost_oracle=False, use_shrink=False, use_pack=False)),
            ("CEGLI+Kernel", dict(use_kernel=True,  use_cost_oracle=False, use_shrink=False, use_pack=False)),
            ("CEGLI+Shrink", dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=False)),
            ("CEGLI+Pack",   dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=True)),
            ("CEGLI-Exact",  None),
            ("CEGLI-Dual",   None),
        ]:
            if aname == "CEGLI-Exact":
                ra = r_exact
            elif aname == "CEGLI-Dual":
                ra = r_dual
            else:
                ra = solve_cegli_exact(oracle, **akw, time_limit=10.0)
                if r_exact["status"] == "OPTIMAL" and ra["status"] == "OPTIMAL" and abs(ra["cost"] - opt) > 1e-5:
                    exact_mismatches += 1
            st = ablation_stats[aname]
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

    m_sum = {}
    for mname in ("CEGLI-Exact", "CEGLI-Dual", "Directed-MinCut", "mw_greedy", "w_greedy", "deg_greedy", "local_greedy", "rule_only", "binding_only", "no_scope_down"):
        s = summarize_gap(by_method_gaps[mname], by_method_times[mname])
        if mname != "CEGLI-Exact":
            s["wilcoxon_p_vs_opt"] = wilcoxon_p(by_method_costs[mname], opt_costs)
        if mname == "CEGLI-Dual":
            s["mean_cert_gap_pct"] = float(np.mean(dual_cert_gaps))
            s["max_cert_gap_pct"] = float(np.max(dual_cert_gaps))
        if mname == "Directed-MinCut":
            s["raw_unsafe_count"] = mincut_raw_fail
            s["raw_unsafe_pct"] = round(mincut_raw_fail / len(raw_rows) * 100.0, 2)
        m_sum[mname] = s

    mt = np.asarray(by_method_times["Monolithic-MILP"], dtype=float)
    m_sum["Monolithic-MILP"] = {
        "n": len(raw_rows), "opt_count": mono_opt, "timeout_or_mem": mono_timeout,
        "med_time_ms": float(np.median(mt)), "p95_time_ms": float(np.percentile(mt, 95)),
        "speedup_cegli_exact_med": float(np.median(mt) / m_sum["CEGLI-Exact"]["med_time_ms"]),
        "speedup_cegli_dual_med": float(np.median(mt) / m_sum["CEGLI-Dual"]["med_time_ms"]),
    }

    abl_sum = {}
    for aname, st in ablation_stats.items():
        tarr = np.asarray(st["times"], dtype=float)
        abl_sum[aname] = {
            "solved": f"{st['ok']}/{st['n']}",
            "med_ms": round(float(np.median(tarr)), 3),
            "p90_ms": round(float(np.percentile(tarr, 90)), 3),
            "p95_ms": round(float(np.percentile(tarr, 95)), 3),
            "med_cuts": round(float(np.median(st["cuts"])), 2) if st["cuts"] else 0.0,
            "med_iters": round(float(np.median(st["iters"])), 2) if st["iters"] else 0.0,
        }

    summary = {
        "n_clusters": len(raw_rows),
        "verif_fail": verif_fail,
        "exact_mismatches": exact_mismatches,
        "dual_lb_violations": dual_lb_violations,
        "mean_kernel_reduction_pct": round(float(np.mean(kernel_reds)), 2),
        "methods": m_sum,
        "ablation": abl_sum,
    }
    print(f"  [K8s-HeldOut] n={len(raw_rows)} | verif_fail={verif_fail} | exact_mismatch={exact_mismatches} | mono(opt={mono_opt},to={mono_timeout}) | mincut_raw_unsafe={mincut_raw_fail}/{len(raw_rows)}", flush=True)
    for mn in ("CEGLI-Exact", "CEGLI-Dual", "Monolithic-MILP", "Directed-MinCut", "mw_greedy", "w_greedy", "deg_greedy", "local_greedy", "rule_only", "binding_only", "no_scope_down"):
        d = m_sum[mn]
        if mn == "Monolithic-MILP":
            print(f"    {mn:16s}: med={d['med_time_ms']:7.2f}ms p95={d['p95_time_ms']:8.2f}ms | opt={d['opt_count']}/{d['n']} | speedup(Exact)={d['speedup_cegli_exact_med']:.1f}x, speedup(Dual)={d['speedup_cegli_dual_med']:.1f}x", flush=True)
        else:
            print(f"    {mn:16s}: med={d['med_time_ms']:7.2f}ms p95={d['p95_time_ms']:8.2f}ms | gap={d['mean_gap_pct']:6.2f}% [{d['ci95_gap_pct'][0]:5.2f},{d['ci95_gap_pct'][1]:5.2f}] subopt={d['subopt_count']}/{d['n']}", flush=True)

    return summary, ablation_raw, hard_anatomy, clusters


# ============================================================================
# E4: Large-Scale Enterprise Scaling Benchmark (K8s Multi-Tenant + Federated IAM)
# ============================================================================
def run_e4_scaling():
    print("\n=== RUNNING E4 (ENTERPRISE SCALING: Multi-Tenant K8s & Multi-Account IAM) ===", flush=True)
    heldout_parsed = load_heldout_k8s_charts()
    zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-test-small.zip")
    iam_files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])

    rows = []
    # E4a: Multi-tenant K8s clusters replicating real held-out charts across M tenant namespaces
    for M in (1, 2, 4, 8, 12, 16):
        for seed in (11, 22, 33):
            rng = random.Random(seed * 100 + M)
            replicated = []
            ns_map = {}
            extra_bs = []
            for t in range(M):
                sub = rng.sample(heldout_parsed, 6)
                for pc in sub:
                    cname = f"t{t}_{pc['chart']}"
                    cloned = {
                        "chart": cname,
                        "default_ns": f"tenant-{t}",
                        "roles": dict(pc["roles"]),
                        "role_labels": dict(pc["role_labels"]),
                        "agg_selectors": dict(pc["agg_selectors"]),
                        "bindings": [dict(b, chart=cname) for b in pc["bindings"]],
                        "sas": set(pc["sas"]),
                        "workload_sas": dict(pc["workload_sas"]),
                    }
                    replicated.append(cloned)
                    ns_map[cname] = f"tenant-{t}" if rng.random() < 0.8 else "shared-platform"
            # Shared cross-tenant ClusterRoleBindings
            cand_crs = list({rk for pc in replicated for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0})
            for j in range(min(2 * M, len(cand_crs) * 2)):
                crk = rng.choice(cand_crs)
                extra_bs.append({
                    "id": f"scale_crb_{M}_{seed}_{j}",
                    "kind": "ClusterRoleBinding",
                    "ns": "",
                    "role_key": crk,
                    "subjects": [("ServiceAccount", f"tenant-{j % M}", f"app-svc-{j}")],
                    "chart": "tenant-binding",
                })
            m = build_k8s_cluster_instance(replicated, shared_ns_map=ns_map, shared_cluster_roles=extra_bs, protect_primary_admins=True)
            oracle = K8sRBACOracle(m)
            if not oracle.is_vulnerable(set()):
                continue

            rm = solve_monolithic_milp_k8s(oracle, time_limit=15.0)
            re_ = solve_cegli_exact(oracle, True, True, True, True, time_limit=15.0)
            rd = solve_cegli_dual(oracle, time_limit=15.0)
            rw = solve_greedy_baseline(oracle, mode="w_greedy")

            assert independent_verify_k8s(m, rd["solution"])
            if re_["status"] == "OPTIMAL":
                assert independent_verify_k8s(m, re_["solution"])
            ref_lb = re_["cost"] if re_["status"] == "OPTIMAL" else rd["dual_lb"]
            w_gap = (rw["cost"] - ref_lb) / ref_lb * 100.0 if ref_lb > 0 else 0.0
            rows.append({
                "suite": "K8s-MultiTenant", "scale": M, "seed": seed,
                "n_nodes": len(m["all_subjs"]), "n_controls": len(m["weights"]),
                "mono_status": rm["status"], "mono_ms": round(rm["time_ms"], 2), "mono_vars": rm.get("n_vars", 0),
                "exact_status": re_["status"], "exact_ms": round(re_["time_ms"], 2), "exact_cuts": re_["n_cuts"], "exact_cost": re_["cost"],
                "dual_status": rd["status"], "dual_ms": round(rd["time_ms"], 2), "dual_cuts": rd["n_cuts"],
                "dual_cost": rd["cost"], "dual_lb": round(rd["dual_lb"], 2), "dual_cert_gap_pct": round(rd["gap_pct"], 3),
                "w_greedy_ms": round(rw["time_ms"], 2), "w_greedy_gap_vs_lb_pct": round(w_gap, 2),
            })

    # E4b: Multi-account federated AWS IAM scaling (stitch K sealed test-small organizations with cross-account trust bridges)
    iam_pool = []
    for fn in iam_files:
        E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
        if len(E) >= 12 and len(P) >= 30:
            iam_pool.append((E, F, A, W, P, u_lst, l_lst))
    for K in (1, 2, 4, 8, 12):
        for seed in (11, 22, 33):
            rng = random.Random(seed * 1000 + K)
            picked = rng.sample(iam_pool, min(K, len(iam_pool)))
            E_all, F_all, A_all, W_all, P_all, u_all, l_all = [], set(), {}, {}, [], set(), set()
            acc_entities = []
            for a_idx, (E, F, A, W, P, u_lst, l_lst) in enumerate(picked):
                pfx = f"acct{a_idx}:"
                p_off = len(P_all)
                ent_list = []
                for e in E:
                    ne = pfx + e
                    E_all.append(ne)
                    ent_list.append(ne)
                    A_all[ne] = {p + p_off for p in A.get(e, set())}
                acc_entities.append((ent_list, [pfx + u for u in u_lst]))
                for (e0, e1), val in W.items():
                    nf = (pfx + e0, pfx + e1)
                    F_all.add(nf)
                    W_all[nf] = val
                for perm in P:
                    if perm[0] == "type-i":
                        P_all.append(("type-i", pfx + perm[1], pfx + perm[2], perm[3]))
                    elif perm[0] == "type-ii":
                        P_all.append(("type-ii", pfx + perm[1], perm[2]))
                    else:
                        P_all.append(("other", pfx + perm[1], perm[2]))
                for u in u_lst:
                    u_all.add(pfx + u)
                for l in l_lst:
                    l_all.add(l + p_off)
            # Add cross-account trust bridge flows between consecutive accounts (realistic AWS Org cross-account AssumeRole!)
            for a_idx in range(len(acc_entities) - 1):
                src_e = rng.choice(acc_entities[a_idx][0])
                dst_u = rng.choice(acc_entities[a_idx + 1][1])
                F_all.add((src_e, dst_u))
                W_all[(src_e, dst_u)] = True

            weights = build_iam_weights(E_all, A_all, W_all, P_all, mode="structural_disruption")
            oracle = IAMOracle(E_all, A_all, W_all, P_all, u_all, l_all, weights)
            if not oracle.is_vulnerable(set()):
                continue
            rm = solve_monolithic_milp_iam(E_all, A_all, W_all, P_all, u_all, l_all, weights, horizon=6, time_limit=15.0)
            re_ = solve_cegli_exact(oracle, True, True, True, True, time_limit=15.0)
            rd = solve_cegli_dual(oracle, time_limit=15.0)
            rw = solve_greedy_baseline(oracle, mode="w_greedy")
            assert independent_verify_iam(E_all, A_all, W_all, P_all, u_all, l_all, rd["solution"])
            if re_["status"] == "OPTIMAL":
                assert independent_verify_iam(E_all, A_all, W_all, P_all, u_all, l_all, re_["solution"])
            ref_lb = re_["cost"] if re_["status"] == "OPTIMAL" else rd["dual_lb"]
            w_gap = (rw["cost"] - ref_lb) / ref_lb * 100.0 if ref_lb > 0 else 0.0
            rows.append({
                "suite": "IAM-MultiAccount", "scale": K, "seed": seed,
                "n_nodes": len(E_all), "n_controls": len(weights),
                "mono_status": rm["status"], "mono_ms": round(rm["time_ms"], 2), "mono_vars": rm.get("n_vars", 0),
                "exact_status": re_["status"], "exact_ms": round(re_["time_ms"], 2), "exact_cuts": re_["n_cuts"], "exact_cost": re_["cost"],
                "dual_status": rd["status"], "dual_ms": round(rd["time_ms"], 2), "dual_cuts": rd["n_cuts"],
                "dual_cost": rd["cost"], "dual_lb": round(rd["dual_lb"], 2), "dual_cert_gap_pct": round(rd["gap_pct"], 3),
                "w_greedy_ms": round(rw["time_ms"], 2), "w_greedy_gap_vs_lb_pct": round(w_gap, 2),
            })

    write_csv(f"{RES_DIR}/e4_scaling_raw.csv", rows)
    # Print compact summary per (suite, scale)
    by_sc = defaultdict(list)
    for r in rows:
        by_sc[(r["suite"], r["scale"])].append(r)
    scale_sum = {}
    for (suite, sc), grp in sorted(by_sc.items()):
        key = f"{suite}_x{sc}"
        scale_sum[key] = {
            "med_nodes": float(np.median([r["n_nodes"] for r in grp])),
            "med_controls": float(np.median([r["n_controls"] for r in grp])),
            "mono_ok": sum(1 for r in grp if r["mono_status"] == "OPTIMAL"),
            "mono_med_ms": round(float(np.median([r["mono_ms"] for r in grp])), 2),
            "exact_ok": sum(1 for r in grp if r["exact_status"] == "OPTIMAL"),
            "exact_med_ms": round(float(np.median([r["exact_ms"] for r in grp])), 2),
            "dual_med_ms": round(float(np.median([r["dual_ms"] for r in grp])), 2),
            "dual_max_cert_gap_pct": round(float(max(r["dual_cert_gap_pct"] for r in grp)), 3),
            "w_greedy_mean_gap_pct": round(float(np.mean([r["w_greedy_gap_vs_lb_pct"] for r in grp])), 2),
        }
        s = scale_sum[key]
        print(f"  {key:22s}: ctrl={s['med_controls']:6.0f} | Mono={s['mono_ok']}/3 ({s['mono_med_ms']:8.1f}ms) | Exact={s['exact_ok']}/3 ({s['exact_med_ms']:7.1f}ms) | Dual={s['dual_med_ms']:6.1f}ms (max_gap={s['dual_max_cert_gap_pct']:.2f}%) | W-Greedy gap={s['w_greedy_mean_gap_pct']:.1f}%", flush=True)
    return scale_sum


# ============================================================================
# E5: Weight Sensitivity (E5a) & Budgeted Partial Hardening Pareto (E5c)
# ============================================================================
def run_e5_sensitivity_and_budget(k8s_clusters):
    print("\n=== RUNNING E5 (WEIGHT SENSITIVITY & BUDGETED PARTIAL HARDENING PARETO) ===", flush=True)
    sens_rows = []
    # E5a: Multiplicative log-normal weight noise sigma in {0.1, 0.25, 0.5} x 5 seeds on first 20 held-out K8s clusters
    sample_k8s = k8s_clusters[:20]
    sens_sum = {}
    for sigma in (0.10, 0.25, 0.50):
        g_dual, g_mw, g_w, g_mc = [], [], [], []
        for s_idx, seed in enumerate([1, 2, 3, 4, 5]):
            rng = np.random.default_rng(seed * 100 + int(sigma * 100))
            for cid, _, _, m, _ in sample_k8s:
                m_p = dict(m)
                new_w = {}
                for c, wv in sorted(m["weights"].items(), key=lambda kv: str(kv[0])):
                    mult = float(np.exp(rng.normal(0.0, sigma)))
                    new_w[c] = max(0.1, round(wv * mult, 3))
                m_p["weights"] = new_w
                o_p = K8sRBACOracle(m_p)
                re_ = solve_cegli_exact(o_p, True, True, True, True, time_limit=10.0)
                rd = solve_cegli_dual(o_p, time_limit=10.0)
                rmw = solve_greedy_baseline(o_p, mode="mw_greedy")
                rw = solve_greedy_baseline(o_p, mode="w_greedy")
                rmc = solve_mincut_k8s(o_p)
                opt = re_["cost"]
                gd = (rd["cost"] - opt) / opt * 100.0
                gmw = (rmw["cost"] - opt) / opt * 100.0
                gw = (rw["cost"] - opt) / opt * 100.0
                gmc = (rmc["cost"] - opt) / opt * 100.0
                g_dual.append(gd); g_mw.append(gmw); g_w.append(gw); g_mc.append(gmc)
                sens_rows.append({"sigma": sigma, "seed": seed, "cluster": cid, "opt": round(opt, 3), "dual_gap": round(gd, 3), "mw_gap": round(gmw, 3), "w_gap": round(gw, 3), "mincut_gap": round(gmc, 3)})
        sens_sum[f"sigma_{sigma:.2f}"] = {
            "CEGLI-Dual": {"mean": round(float(np.mean(g_dual)), 3), "ci95": [round(x, 3) for x in bootstrap_ci(g_dual)]},
            "MW-Greedy":  {"mean": round(float(np.mean(g_mw)), 2), "ci95": [round(x, 2) for x in bootstrap_ci(g_mw)]},
            "W-Greedy":   {"mean": round(float(np.mean(g_w)), 2), "ci95": [round(x, 2) for x in bootstrap_ci(g_w)]},
            "MinCut":     {"mean": round(float(np.mean(g_mc)), 2), "ci95": [round(x, 2) for x in bootstrap_ci(g_mc)]},
        }
        print(f"  [E5a sigma={sigma:.2f}] Dual={sens_sum[f'sigma_{sigma:.2f}']['CEGLI-Dual']['mean']:.3f}% | MW-Greedy={sens_sum[f'sigma_{sigma:.2f}']['MW-Greedy']['mean']:.2f}% | MinCut={sens_sum[f'sigma_{sigma:.2f}']['MinCut']['mean']:.2f}%", flush=True)
    write_csv(f"{RES_DIR}/e5_sensitivity_raw.csv", sens_rows)

    # E5c: Budgeted Partial Hardening Pareto Frontier on held-out K8s clusters (fraction of vulnerable non-admin SAs protected vs budget % of OPT)
    # Compare prefix of CEGLI-Exact solution (ordered by max subjects-shielded per unit cost) vs greedy remediation order under budget B = frac * OPT!
    pareto_rows = []
    fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    pareto_agg = {f: {"cegli_shielded": [], "greedy_shielded": [], "rule_only_shielded": []} for f in fracs}

    def count_safe_sources(m, removed):
        # Count how many sources in source_subjs CANNOT escalate under `removed`
        safe_cnt = 0
        for src in m["source_subjs"]:
            m_one = dict(m, source_subjs=[src])
            if independent_verify_k8s(m_one, removed):
                safe_cnt += 1
        return safe_cnt, len(m["source_subjs"])

    for cid, _, _, m, oracle in k8s_clusters[:20]:
        re_ = solve_cegli_exact(oracle, True, True, True, True, time_limit=10.0)
        rw = solve_greedy_baseline(oracle, mode="w_greedy")
        rro = solve_greedy_baseline(oracle, mode="w_greedy", allowed_filter=lambda c: c[0] == "RULE")
        opt = re_["cost"]
        w = m["weights"]
        # Order each solution greedily by marginal subjects-shielded per weight for prefix budget execution
        def order_by_marginal(sol):
            rem = set()
            pool = set(sol)
            ordered = []
            while pool:
                cur_safe, _ = count_safe_sources(m, rem)
                best_c = max(pool, key=lambda c: ((count_safe_sources(m, rem | {c})[0] - cur_safe + 1e-4) / w[c], -w[c]))
                ordered.append(best_c)
                rem.add(best_c)
                pool.remove(best_c)
            return ordered

        ord_cegli = order_by_marginal(re_["solution"])
        ord_greedy = order_by_marginal(rw["solution"])
        ord_ro = order_by_marginal(rro["solution"])

        base_safe, total_s = count_safe_sources(m, set())
        init_vuln = max(1, total_s - base_safe)

        for fr in fracs:
            B = fr * opt + 1e-6
            def eval_budget(ordered):
                used = 0.0
                chosen = set()
                for c in ordered:
                    if used + w[c] <= B:
                        chosen.add(c)
                        used += w[c]
                s_cnt, _ = count_safe_sources(m, chosen)
                return (s_cnt - base_safe) / init_vuln * 100.0

            pc_ = eval_budget(ord_cegli)
            pg_ = eval_budget(ord_greedy)
            pr_ = eval_budget(ord_ro)
            pareto_agg[fr]["cegli_shielded"].append(pc_)
            pareto_agg[fr]["greedy_shielded"].append(pg_)
            pareto_agg[fr]["rule_only_shielded"].append(pr_)
            pareto_rows.append({"cluster": cid, "budget_frac_opt": fr, "cegli_pct": round(pc_, 2), "w_greedy_pct": round(pg_, 2), "rule_only_pct": round(pr_, 2)})

    write_csv(f"{RES_DIR}/e5_budget_pareto_raw.csv", pareto_rows)
    pareto_sum = {}
    for fr in fracs:
        pareto_sum[f"B_{int(fr*100)}pct"] = {
            "CEGLI-Exact": round(float(np.mean(pareto_agg[fr]["cegli_shielded"])), 2),
            "W-Greedy":    round(float(np.mean(pareto_agg[fr]["greedy_shielded"])), 2),
            "Rule-Only":   round(float(np.mean(pareto_agg[fr]["rule_only_shielded"])), 2),
        }
        p = pareto_sum[f"B_{int(fr*100)}pct"]
        print(f"  [E5c Budget={int(fr*100):3d}% OPT] Shielded vulnerable SAs: CEGLI={p['CEGLI-Exact']:5.1f}% vs W-Greedy={p['W-Greedy']:5.1f}% vs Rule-Only={p['Rule-Only']:5.1f}%", flush=True)

    return sens_sum, pareto_sum


if __name__ == "__main__":
    t_start = time.perf_counter()
    e1_sum, e3_iam_raw, hard_iam = run_e1_and_e3_iam()
    e2_sum, e3_k8s_raw, hard_k8s, k8s_clusters = run_e2_and_e3_k8s()
    write_csv(f"{RES_DIR}/e3_ablation_raw.csv", e3_iam_raw + e3_k8s_raw)
    e4_sum = run_e4_scaling()
    e5a_sum, e5c_sum = run_e5_sensitivity_and_budget(k8s_clusters)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_sec = time.perf_counter() - t_start

    full_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_sec": round(total_sec, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "E1_IAM_sealed_test": e1_sum,
        "E2_K8s_sealed_heldout": e2_sum,
        "E4_enterprise_scaling": e4_sum,
        "E5a_weight_sensitivity": e5a_sum,
        "E5b_hard_instance_anatomy": hard_iam + hard_k8s,
        "E5c_budgeted_pareto": e5c_sum,
    }
    with open(f"{RES_DIR}/CONFIRMATION_SUMMARY.json", "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\n=== ALL CONFIRMATION EXPERIMENTS (E1-E5) COMPLETE in {total_sec:.1f}s | Peak RSS = {peak_rss_mb:.1f} MB ===", flush=True)
