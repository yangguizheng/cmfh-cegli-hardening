"""
Complete E4 (Enterprise Scaling), E5 (Weight Sensitivity, Hard-Instance Anatomy & Budgeted Pareto),
and full statistical aggregation over all E1-E5 raw CSVs under `taskset -c 0`.
"""
import os, sys, csv, json, time, random, zipfile, pickle, resource
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "upstream", "iampere"))
from utils import reduce_graph

from cmfh_core import solve_cegli_exact, solve_cegli_dual, solve_greedy_baseline
from iam_model import (
    IAMOracle, build_iam_weights, solve_monolithic_milp_iam, independent_verify_iam
)
from k8s_model import (
    build_k8s_cluster_instance, K8sRBACOracle, solve_mincut_k8s,
    solve_monolithic_milp_k8s, independent_verify_k8s
)
from run_confirmation_suite import (
    load_heldout_k8s_charts, build_k8s_heldout_clusters,
    bootstrap_ci, wilcoxon_p, write_csv, run_e5_sensitivity_and_budget
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = f"{ROOT}/results"


def run_e4_clean():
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
            cand_crs = sorted({rk for pc in replicated for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0})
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
            rw = solve_greedy_baseline(oracle, mode="w_greedy", time_limit=15.0)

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
        grp = [r for r in rows if r["suite"] == "K8s-MultiTenant" and r["scale"] == M]
        print(f"  K8s-MultiTenant x{M:2d}: ctrl={np.median([r['n_controls'] for r in grp]):5.0f} nodes={np.median([r['n_nodes'] for r in grp]):4.0f} | Mono={sum(r['mono_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['mono_ms'] for r in grp]):7.1f}ms) | Exact={sum(r['exact_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['exact_ms'] for r in grp]):6.1f}ms) | Dual={np.median([r['dual_ms'] for r in grp]):6.1f}ms (max_gap={max(r['dual_cert_gap_pct'] for r in grp):.2f}%) | WGrd_gap={np.mean([r['w_greedy_gap_vs_lb_pct'] for r in grp]):.1f}%", flush=True)

    # E4b: Multi-account federated AWS IAM scaling (compose K sealed test accounts with 40<=|C|<=250 each + cross-account trust bridges)
    iam_pool = []
    for fn in iam_files:
        E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
        nc = sum(len(v) for v in A.values()) + sum(1 for v in W.values() if v)
        if 40 <= nc <= 250:
            iam_pool.append((E, F, A, W, P, u_lst, l_lst))
    print(f"  IAM scaling pool (40<=|C|<=250 from sealed test): {len(iam_pool)} accounts", flush=True)

    for K in (1, 2, 4, 8, 12, 16):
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
            rw = solve_greedy_baseline(oracle, mode="w_greedy", time_limit=15.0)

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
        grp = [r for r in rows if r["suite"] == "IAM-MultiAccount" and r["scale"] == K]
        print(f"  IAM-MultiAcct   x{K:2d}: ctrl={np.median([r['n_controls'] for r in grp]):5.0f} nodes={np.median([r['n_nodes'] for r in grp]):4.0f} | Mono={sum(r['mono_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['mono_ms'] for r in grp]):7.1f}ms) | Exact={sum(r['exact_status']=='OPTIMAL' for r in grp)}/3 ({np.median([r['exact_ms'] for r in grp]):6.1f}ms) | Dual={np.median([r['dual_ms'] for r in grp]):6.1f}ms (max_gap={max(r['dual_cert_gap_pct'] for r in grp):.2f}%) | WGrd_gap={np.mean([r['w_greedy_gap_vs_lb_pct'] for r in grp]):.1f}%", flush=True)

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
            "mono_status_counts": {st: sum(1 for r in grp if r["mono_status"] == st) for st in sorted(set(r["mono_status"] for r in grp))},
            "mono_med_ms": round(float(np.median([r["mono_ms"] for r in grp])), 2),
            "exact_ok": sum(1 for r in grp if r["exact_status"] == "OPTIMAL"),
            "exact_med_ms": round(float(np.median([r["exact_ms"] for r in grp])), 2),
            "dual_med_ms": round(float(np.median([r["dual_ms"] for r in grp])), 2),
            "dual_max_cert_gap_pct": round(float(max(r["dual_cert_gap_pct"] for r in grp)), 3),
            "dual_mean_cert_gap_pct": round(float(np.mean([r["dual_cert_gap_pct"] for r in grp])), 3),
            "w_greedy_mean_gap_pct": round(float(np.mean([r["w_greedy_gap_vs_lb_pct"] for r in grp])), 2),
        }
    return scale_sum


def aggregate_csv_summaries():
    def read_csv(p):
        with open(p) as f:
            return list(csv.DictReader(f))

    out = {}
    # E1 IAM unit & disruption
    for wmode in ("unit", "structural_disruption"):
        rows = read_csv(f"{RES_DIR}/e1_iam_{wmode}_raw.csv")
        opt = np.array([float(r["opt_cost"]) for r in rows])
        exact_ms = np.array([float(r["exact_ms"]) for r in rows])
        dual_ms = np.array([float(r["dual_ms"]) for r in rows])
        mono_ms = np.array([float(r["mono_ms"]) for r in rows])
        # Exact optimal solved count (not timed out -> opt == exact_cost; check dual_true_gap or cuts/ms)
        exact_solved = sum(1 for r in rows if float(r["exact_ms"]) < 19500.0)
        mono_opt = sum(1 for r in rows if r["mono_status"] == "OPTIMAL")
        mono_h_unsafe = sum(1 for r in rows if r["mono_status"] == "HORIZON_UNSAFE")
        mono_to = sum(1 for r in rows if r["mono_status"] not in ("OPTIMAL", "HORIZON_UNSAFE"))
        mc_unsafe = sum(1 for r in rows if int(r["mincut_raw_safe"]) == 0)

        methods = {}
        for key, gap_col, cost_col, ms_col in [
            ("CEGLI-Exact", None, "opt_cost", "exact_ms"),
            ("CEGLI-Dual", "dual_true_gap_pct", "dual_cost", "dual_ms"),
            ("Directed-MinCut", "mincut_gap_pct", "mincut_cost", "mincut_ms"),
            ("MW-Greedy", "mw_greedy_gap_pct", "mw_greedy_cost", None),
            ("W-Greedy", "w_greedy_gap_pct", "w_greedy_cost", None),
            ("Deg-Greedy", "deg_greedy_gap_pct", "deg_greedy_cost", None),
            ("Local-Greedy", "local_greedy_gap_pct", "local_greedy_cost", None),
        ]:
            # Compute over ALL 100 AND over the 98 exact-solved instances cleanly!
            gaps_all = np.zeros(len(rows)) if gap_col is None else np.array([float(r[gap_col]) for r in rows])
            exact_mask = np.array([float(r["exact_ms"]) < 19500.0 for r in rows])
            gaps_98 = gaps_all[exact_mask]
            costs_all = np.array([float(r[cost_col]) for r in rows])
            lo, hi = bootstrap_ci(gaps_all)
            lo98, hi98 = bootstrap_ci(gaps_98)
            entry = {
                "n_all": len(rows), "mean_gap_all": round(float(gaps_all.mean()), 2), "sd_gap_all": round(float(gaps_all.std(ddof=1)), 2),
                "ci95_all": [round(lo, 2), round(hi, 2)], "p90_all": round(float(np.percentile(gaps_all, 90)), 2), "max_all": round(float(gaps_all.max()), 2),
                "subopt_all": int(np.sum(gaps_all > 1e-4)),
                "n_exact_ref": int(exact_mask.sum()), "mean_gap_exact_ref": round(float(gaps_98.mean()), 2), "ci95_exact_ref": [round(lo98, 2), round(hi98, 2)],
                "wilcoxon_p_vs_opt": float(wilcoxon_p(costs_all[exact_mask], opt[exact_mask])) if key != "CEGLI-Exact" else 1.0,
            }
            if ms_col:
                t = np.array([float(r[ms_col]) for r in rows])
                entry["med_ms"] = round(float(np.median(t)), 2)
                entry["p95_ms"] = round(float(np.percentile(t, 95)), 2)
            if key == "CEGLI-Dual":
                cg = np.array([float(r["dual_cert_gap_pct"]) for r in rows])
                entry["mean_cert_gap_all"] = round(float(cg.mean()), 2)
                entry["mean_cert_gap_exact_ref"] = round(float(cg[exact_mask].mean()), 3)
                entry["zero_gap_count"] = int(np.sum(gaps_all <= 1e-4))
            if key == "Directed-MinCut":
                entry["raw_unsafe_count"] = mc_unsafe
                entry["raw_unsafe_pct"] = round(mc_unsafe / len(rows) * 100.0, 1)
            methods[key] = entry

        methods["Monolithic-MILP"] = {
            "opt_count": mono_opt, "horizon_unsafe_count": mono_h_unsafe, "timeout_or_mem": mono_to,
            "med_ms": round(float(np.median(mono_ms)), 2), "p95_ms": round(float(np.percentile(mono_ms, 95)), 2),
            "speedup_exact_med": round(float(np.median(mono_ms) / np.median(exact_ms)), 1),
            "speedup_dual_med": round(float(np.median(mono_ms) / np.median(dual_ms)), 1),
        }
        out[f"E1_IAM_{wmode}"] = {
            "exact_solved_20s": f"{exact_solved}/{len(rows)}",
            "horizon_unsafe_tasks": [r["task"] for r in rows if r["mono_status"] == "HORIZON_UNSAFE"],
            "timeout_exact_tasks": [{"task": r["task"], "n_controls": int(r["n_controls"]), "dual_ub": float(r["dual_cost"]), "dual_lb": float(r["dual_lb"]), "w_greedy": float(r["w_greedy_cost"]), "mw_greedy": float(r["mw_greedy_cost"])} for r in rows if float(r["exact_ms"]) >= 19500.0],
            "methods": methods,
        }

    # E2 K8s heldout
    krows = read_csv(f"{RES_DIR}/e2_k8s_heldout_raw.csv")
    k_opt = np.array([float(r["opt_cost"]) for r in krows])
    k_exact_ms = np.array([float(r["exact_ms"]) for r in krows])
    k_dual_ms = np.array([float(r["dual_ms"]) for r in krows])
    k_mono_ms = np.array([float(r["mono_ms"]) for r in krows])
    k_mc_unsafe = sum(1 for r in krows if int(r["mincut_raw_safe"]) == 0)
    k_kred = np.mean([(int(r["n_controls"]) - int(r["kernel_active"])) / max(1, int(r["n_controls"])) * 100.0 for r in krows])

    k_methods = {}
    for key, gap_col in [
        ("CEGLI-Exact", None), ("CEGLI-Dual", "dual_true_gap_pct"),
        ("Directed-MinCut", "mincut_gap_pct"), ("MW-Greedy", "mw_greedy_gap_pct"),
        ("W-Greedy", "w_greedy_gap_pct"), ("Deg-Greedy", "deg_greedy_gap_pct"),
        ("Local-Greedy", "local_greedy_gap_pct"), ("Rule-Only", "rule_only_gap_pct"),
        ("Binding-Only", "binding_only_gap_pct"), ("No-Scope-Down", "no_scope_down_gap_pct"),
    ]:
        g = np.zeros(len(krows)) if gap_col is None else np.array([float(r[gap_col]) for r in krows])
        lo, hi = bootstrap_ci(g)
        c_est = k_opt * (1.0 + g / 100.0)
        entry = {
            "n": len(krows), "mean_gap": round(float(g.mean()), 2), "sd_gap": round(float(g.std(ddof=1)), 2),
            "ci95": [round(lo, 2), round(hi, 2)], "p90": round(float(np.percentile(g, 90)), 2), "max": round(float(g.max()), 2),
            "subopt": int(np.sum(g > 1e-4)),
            "wilcoxon_p_vs_opt": float(wilcoxon_p(c_est, k_opt)) if key != "CEGLI-Exact" else 1.0,
        }
        if key == "CEGLI-Exact":
            entry["med_ms"] = round(float(np.median(k_exact_ms)), 2); entry["p95_ms"] = round(float(np.percentile(k_exact_ms, 95)), 2)
        elif key == "CEGLI-Dual":
            entry["med_ms"] = round(float(np.median(k_dual_ms)), 2); entry["p95_ms"] = round(float(np.percentile(k_dual_ms, 95)), 2)
            entry["max_cert_gap"] = round(float(max(float(r["dual_cert_gap_pct"]) for r in krows)), 4)
        elif key == "Directed-MinCut":
            entry["raw_unsafe_count"] = k_mc_unsafe; entry["raw_unsafe_pct"] = round(k_mc_unsafe / len(krows) * 100.0, 1)
        k_methods[key] = entry
    k_methods["Monolithic-MILP"] = {
        "opt_count": sum(1 for r in krows if r["mono_status"] == "OPTIMAL"),
        "med_ms": round(float(np.median(k_mono_ms)), 2), "p95_ms": round(float(np.percentile(k_mono_ms, 95)), 2),
        "speedup_exact_med": round(float(np.median(k_mono_ms) / np.median(k_exact_ms)), 1),
        "speedup_dual_med": round(float(np.median(k_mono_ms) / np.median(k_dual_ms)), 1),
    }
    out["E2_K8s_HeldOut"] = {"n_clusters": len(krows), "mean_kernel_reduction_pct": round(float(k_kred), 1), "methods": k_methods}

    # E3 Ablation summary
    arows = read_csv(f"{RES_DIR}/e3_ablation_raw.csv")
    e3_sum = defaultdict(dict)
    by_ev = defaultdict(list)
    for r in arows:
        by_ev[(r["ecosystem"], r["variant"])].append(r)
    for (eco, var), grp in sorted(by_ev.items()):
        t = np.array([float(r["time_ms"]) for r in grp])
        ok = [r for r in grp if r["status"] in ("OPTIMAL", "CERTIFIED_DUAL", "FEASIBLE_CAP")]
        e3_sum[eco][var] = {
            "solved": f"{len(ok)}/{len(grp)}",
            "med_ms": round(float(np.median(t)), 2),
            "p90_ms": round(float(np.percentile(t, 90)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2),
            "med_cuts": round(float(np.median([int(r["cuts"]) for r in ok])), 1) if ok else 0.0,
            "med_iters": round(float(np.median([int(r["iters"]) for r in ok])), 1) if ok else 0.0,
        }
    out["E3_Ablation"] = dict(e3_sum)
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    e4_sum = run_e4_clean()
    heldout_parsed = load_heldout_k8s_charts()
    k8s_clusters = build_k8s_heldout_clusters(heldout_parsed)
    e5a_sum, e5c_sum = run_e5_sensitivity_and_budget(k8s_clusters)
    agg = aggregate_csv_summaries()
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    agg["E4_Scaling"] = e4_sum
    agg["E5a_Weight_Sensitivity"] = e5a_sum
    agg["E5c_Budgeted_Pareto"] = e5c_sum
    agg["meta"] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "e4_e5_runtime_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    with open(f"{RES_DIR}/CONFIRMATION_SUMMARY.json", "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\n=== ALL E4 + E5 + FULL STATISTICAL SUMMARY COMPLETE in {time.perf_counter()-t0:.1f}s | Peak RSS = {peak_rss_mb:.1f} MB ===", flush=True)
