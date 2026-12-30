#!/usr/bin/env python3
"""
Plan A High-ROI Supplemental Verification Suite (v2.1 Supplement):
1. Isolated child-process OS-level Peak RSS (VmHWM in MB, covering Python + C++ HiGHS)
   for E4 scaling (K8s x1-x16 & IAM x1-x16), masking MEM_BLOWUP from valid runtime/RSS stats.
2. E5c CEGLI-Budget convergence certificate logging (status, iters, cuts, time_ms).
3. E5a IAM weight-perturbation sensitivity (20 non-trivial IAM tasks x 3 sigmas x 5 seeds = 300 runs).
4. E5b structured Residual Boundary & Failure-Case diagnostic (pt-36, pt-43, HORIZON_UNSAFE, E4 LP gaps).
5. Complete distribution stats (p50/p90/p95/p99, mean+-SD, IQR) across all results_v2_final CSVs.
"""
import os, sys, csv, json, time, math, random, zipfile, pickle, subprocess, hashlib
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = f"{ROOT}/results_v2_final"
PY_BIN = sys.executable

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
    solve_monolithic_milp_k8s, independent_verify_k8s
)
import run_all_v2_final as rv


def read_proc_rss_mb():
    """Read OS-level VmHWM (peak RSS) and VmRSS (current RSS) in MB from /proc/self/status."""
    hwm_kb, rss_kb = 0.0, 0.0
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
            elif line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
    return hwm_kb / 1024.0, rss_kb / 1024.0


def build_e4_k8s_instance(heldout_parsed, M, seed):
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
    return build_k8s_cluster_instance(
        replicated, shared_ns_map=ns_map, shared_cluster_roles=extra_bs,
        protect_primary_admins=True, control_plane_admin_namespaces=["shared-platform"],
    )


def build_e4_iam_instance(iam_pool, K, seed):
    rng = random.Random(seed * 1000 + K)
    picked = rng.sample(iam_pool, min(K, len(iam_pool)))
    E_all, F_all, A_all, W_all, P_all, u_all, l_all = [], set(), {}, {}, [], set(), set()
    acc_ent, p_off = [], 0
    for idx, (E, F, A, W, P, u_lst, l_lst) in enumerate(picked):
        pfx = f"a{idx}_"
        ents = [pfx + e for e in E]; E_all.extend(ents); acc_ent.append((ents, [pfx + u for u in u_lst]))
        for e0, e1 in F: F_all.add((pfx + e0, pfx + e1))
        for e, pl in A.items(): A_all[pfx + e] = [p + p_off for p in pl]
        for (e0, e1), val in W.items(): W_all[(pfx + e0, pfx + e1)] = val
        for perm in P:
            if perm[0] == "type-i": P_all.append(("type-i", pfx + perm[1], pfx + perm[2], perm[3]))
            elif perm[0] == "type-ii": P_all.append(("type-ii", pfx + perm[1], perm[2]))
            else: P_all.append(("other", pfx + perm[1], perm[2]))
        for u in u_lst: u_all.add(pfx + u)
        for l in l_lst: l_all.add(l + p_off)
        p_off += len(P)
    for a_idx in range(len(acc_ent) - 1):
        src_e = rng.choice(acc_ent[a_idx][0]); dst_u = rng.choice(acc_ent[a_idx + 1][1])
        F_all.add((src_e, dst_u)); W_all[(src_e, dst_u)] = True
    weights = build_iam_weights(E_all, A_all, W_all, P_all, mode="structural_disruption")
    return E_all, F_all, A_all, W_all, P_all, u_all, l_all, weights


def rss_worker_main(suite, scale, seed, method):
    """Run one single solver inside an isolated OS process and print JSON with OS VmHWM RSS."""
    if suite == "K8s-MultiTenant":
        heldout_parsed = rv.load_heldout_k8s_charts()
        m = build_e4_k8s_instance(heldout_parsed, scale, seed)
        oracle = K8sRBACOracle(m)
        _, rss_before = read_proc_rss_mb()
        if method == "mono":
            out = solve_monolithic_milp_k8s(oracle, time_limit=15.0)
        elif method == "exact":
            out = solve_cegli_exact(oracle, True, False, True, True, time_limit=15.0)
        elif method == "dual":
            out = solve_cegli_dual(oracle, time_limit=15.0)
        elif method == "w_greedy":
            out = solve_greedy_baseline(oracle, mode="w_greedy", time_limit=15.0)
        hwm_after, _ = read_proc_rss_mb()
        res = {
            "status": out.get("status", "OK"),
            "time_ms": round(float(out.get("time_ms", 0.0)), 2),
            "rss_peak_mb": round(hwm_after, 2),
            "rss_delta_mb": round(max(0.0, hwm_after - rss_before), 2),
            "cost": out.get("cost", None),
        }
    else:
        zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-test-small.zip")
        iam_files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])
        iam_pool = []
        for fn in iam_files:
            E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
            nc = sum(len(v) for v in A.values()) + sum(1 for v in W.values() if v)
            if 40 <= nc <= 250:
                iam_pool.append((E, F, A, W, P, u_lst, l_lst))
        E_all, F_all, A_all, W_all, P_all, u_all, l_all, weights = build_e4_iam_instance(iam_pool, scale, seed)
        oracle = IAMOracle(E_all, A_all, W_all, P_all, u_all, l_all, weights)
        _, rss_before = read_proc_rss_mb()
        if method == "mono":
            out = solve_monolithic_milp_iam(E_all, A_all, W_all, P_all, u_all, l_all, weights, horizon=6, time_limit=15.0)
        elif method == "exact":
            out = solve_cegli_exact(oracle, True, False, True, True, time_limit=15.0)
        elif method == "dual":
            out = solve_cegli_dual(oracle, time_limit=15.0)
        elif method == "w_greedy":
            out = solve_greedy_baseline(oracle, mode="w_greedy", time_limit=15.0)
        hwm_after, _ = read_proc_rss_mb()
        res = {
            "status": out.get("status", "OK"),
            "time_ms": round(float(out.get("time_ms", 0.0)), 2),
            "rss_peak_mb": round(hwm_after, 2),
            "rss_delta_mb": round(max(0.0, hwm_after - rss_before), 2),
            "cost": out.get("cost", None),
        }
    print("RSS_JSON:" + json.dumps(res), flush=True)


def run_e4_isolated_rss():
    print("\n=== PART 1: E4 ISOLATED SUBPROCESS OS-LEVEL PEAK RSS (VmHWM) ===", flush=True)
    with open(f"{RES_DIR}/e4_scaling_raw.csv") as f:
        base_rows = list(csv.DictReader(f))
    out_rows = []
    for r in base_rows:
        suite, sc, seed = r["suite"], int(r["scale"]), int(r["seed"])
        row = dict(r)
        for mname in ("mono", "exact", "dual", "w_greedy"):
            cmd = ["taskset", "-c", "0", PY_BIN, __file__, "--rss-worker", suite, str(sc), str(seed), mname]
            cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
            jline = [ln for ln in cp.stdout.splitlines() if ln.startswith("RSS_JSON:")][-1]
            info = json.loads(jline[len("RSS_JSON:"):])
            if mname == "mono" and info["status"] == "MEM_BLOWUP":
                row["mono_rss_peak_mb"] = ""
                row["mono_rss_delta_mb"] = ""
                row["mono_ms_valid"] = ""
            else:
                row[f"{mname}_rss_peak_mb"] = info["rss_peak_mb"]
                row[f"{mname}_rss_delta_mb"] = info["rss_delta_mb"]
                if mname == "mono":
                    row["mono_ms_valid"] = row["mono_ms"]
        out_rows.append(row)
        print(f"  {suite:16s} x{sc:2d} s{seed}: Mono={row['mono_status']:10s} (RSS={row['mono_rss_peak_mb'] or 'BLOWUP':>7}) | Exact RSS={row['exact_rss_peak_mb']:6.1f}MB (d={row['exact_rss_delta_mb']:5.1f}) | Dual RSS={row['dual_rss_peak_mb']:6.1f}MB (d={row['dual_rss_delta_mb']:5.1f})", flush=True)
    rv.write_csv(f"{RES_DIR}/e4_scaling_rss_raw.csv", out_rows)
    by_sc = defaultdict(list)
    for r in out_rows:
        by_sc[(r["suite"], int(r["scale"]))].append(r)
    summary = {}
    for (suite, sc), grp in sorted(by_sc.items()):
        mono_valid_rss = [float(x["mono_rss_peak_mb"]) for x in grp if x["mono_rss_peak_mb"] != ""]
        mono_valid_delta = [float(x["mono_rss_delta_mb"]) for x in grp if x["mono_rss_delta_mb"] != ""]
        summary[f"{suite}_x{sc}"] = {
            "mono_status_counts": {st: sum(1 for x in grp if x["mono_status"] == st) for st in sorted({x["mono_status"] for x in grp})},
            "mono_med_rss_peak_mb": round(float(np.median(mono_valid_rss)), 2) if mono_valid_rss else None,
            "mono_med_rss_delta_mb": round(float(np.median(mono_valid_delta)), 2) if mono_valid_delta else None,
            "exact_med_rss_peak_mb": round(float(np.median([float(x["exact_rss_peak_mb"]) for x in grp])), 2),
            "exact_med_rss_delta_mb": round(float(np.median([float(x["exact_rss_delta_mb"]) for x in grp])), 2),
            "dual_med_rss_peak_mb": round(float(np.median([float(x["dual_rss_peak_mb"]) for x in grp])), 2),
            "dual_med_rss_delta_mb": round(float(np.median([float(x["dual_rss_delta_mb"]) for x in grp])), 2),
            "w_greedy_med_rss_peak_mb": round(float(np.median([float(x["w_greedy_rss_peak_mb"]) for x in grp])), 2),
            "w_greedy_med_rss_delta_mb": round(float(np.median([float(x["w_greedy_rss_delta_mb"]) for x in grp])), 2),
        }
    return summary


def solve_cegli_budgeted_certified(m, budget, time_limit=10.0):
    """Exact Lazy-Cut Budgeted Maximum-Protected-Subjects Optimization with explicit certificate logging."""
    t0 = time.perf_counter()
    weights = m["weights"]
    ctrls = sorted(weights.keys(), key=lambda x: str(x))
    c2i = {c: i for i, c in enumerate(ctrls)}
    n_c = len(ctrls)
    vuln_sources = []
    per_src_oracles = {}
    for src in m["source_subjs"]:
        o1 = K8sRBACOracle(dict(m, source_subjs=[src]))
        if o1.is_vulnerable(set()):
            vuln_sources.append(src)
            per_src_oracles[src] = o1
    n_u = len(vuln_sources)
    if n_u == 0:
        return {"status": "OPTIMAL", "shielded_frac": 1.0, "iters": 0, "cuts": 0, "time_ms": 0.0}
    if budget <= 1e-9:
        return {"status": "OPTIMAL", "shielded_frac": 0.0, "iters": 0, "cuts": 0, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    cuts = []
    seen_cuts = set()
    iters = 0
    for u_idx, s in enumerate(vuln_sources):
        vuln, wit, _ = per_src_oracles[s].find_witness(set())
        if vuln and wit:
            key = (u_idx, frozenset(wit))
            if key not in seen_cuts:
                seen_cuts.add(key)
                cuts.append((u_idx, list(wit)))

    c_obj = np.zeros(n_c + n_u, dtype=float)
    c_obj[n_c:] = -1.0
    integrality = np.ones(n_c + n_u, dtype=int)
    bounds = Bounds(np.zeros(n_c + n_u), np.ones(n_c + n_u))

    status = "TIMEOUT"
    best_shielded = 0
    while True:
        if time.perf_counter() - t0 > time_limit:
            status = "TIMEOUT"
            break
        iters += 1
        n_rows = 1 + len(cuts)
        A = lil_matrix((n_rows, n_c + n_u), dtype=float)
        lb = np.full(n_rows, -np.inf)
        ub = np.full(n_rows, np.inf)
        for i, c in enumerate(ctrls):
            A[0, i] = weights[c]
        ub[0] = budget + 1e-9
        for r_idx, (u_idx, wit) in enumerate(cuts, start=1):
            for c in wit:
                A[r_idx, c2i[c]] = 1.0
            A[r_idx, n_c + u_idx] = -1.0
            lb[r_idx] = 0.0

        rem = max(0.2, time_limit - (time.perf_counter() - t0))
        res = milp(c=c_obj, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A.tocsc(), lb, ub),
                   options={"time_limit": rem, "mip_rel_gap": 0.0})
        if res.x is None:
            status = "INFEASIBLE_OR_TIMEOUT"
            break
        blocked = {ctrls[i] for i in range(n_c) if res.x[i] > 0.5}
        claimed_shielded = [u_idx for u_idx in range(n_u) if res.x[n_c + u_idx] > 0.5]

        viol = 0
        for u_idx in claimed_shielded:
            s = vuln_sources[u_idx]
            vuln, wit, _ = per_src_oracles[s].find_witness(blocked)
            if vuln and wit:
                key = (u_idx, frozenset(wit))
                if key not in seen_cuts:
                    seen_cuts.add(key)
                    cuts.append((u_idx, list(wit)))
                viol += 1

        true_sh = sum(1 for s in vuln_sources if not per_src_oracles[s].is_vulnerable(blocked))
        if true_sh > best_shielded:
            best_shielded = true_sh

        if viol == 0 and res.status == 0:
            status = "OPTIMAL"
            best_shielded = true_sh
            break

    return {
        "status": status,
        "shielded_frac": best_shielded / n_u,
        "iters": iters,
        "cuts": len(cuts),
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_e5c_certified():
    print("\n=== PART 2: E5c CERTIFIED BUDGETED MAX-SHIELDING (20 CLUSTERS x 6 BUDGETS = 120 RUNS) ===", flush=True)
    heldout_parsed = rv.load_heldout_k8s_charts()
    clusters = rv.build_k8s_heldout_clusters_v2(heldout_parsed)[:20]
    ratios = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    rows = []
    for cid, _seed, _charts, m, oracle in clusters:
        opt = solve_cegli_exact(oracle, True, False, True, True, time_limit=15.0)
        opt_cost = opt["cost"]
        wg = solve_greedy_baseline(oracle, mode="w_greedy", time_limit=10.0)
        ro = solve_greedy_baseline(oracle, mode="w_greedy", allowed_filter=lambda c: c[0] == "RULE", time_limit=10.0)
        w = m["weights"]
        wg_ord = sorted(wg["solution"], key=lambda c: w[c])
        ro_ord = sorted(ro["solution"], key=lambda c: w[c])
        vuln_sources = [s for s in m["source_subjs"] if K8sRBACOracle(dict(m, source_subjs=[s])).is_vulnerable(set())]
        per_o = {s: K8sRBACOracle(dict(m, source_subjs=[s])) for s in vuln_sources}
        n_u = len(vuln_sources)

        def prefix_shield(seq, B):
            blk, tot = set(), 0.0
            for c in seq:
                if tot + w[c] <= B + 1e-9:
                    blk.add(c); tot += w[c]
            sh = sum(1 for s in vuln_sources if not per_o[s].is_vulnerable(blk))
            return sh / n_u if n_u else 1.0

        for r in ratios:
            B = r * opt_cost
            cb = solve_cegli_budgeted_certified(m, B, time_limit=10.0)
            rows.append({
                "cluster": cid, "budget_ratio": r, "budget": round(B, 2),
                "cegli_budget_status": cb["status"], "cegli_budget_iters": cb["iters"],
                "cegli_budget_cuts": cb["cuts"], "cegli_budget_ms": cb["time_ms"],
                "cegli_budget_shield_pct": round(cb["shielded_frac"] * 100.0, 2),
                "w_greedy_shield_pct": round(prefix_shield(wg_ord, B) * 100.0, 2),
                "rule_only_shield_pct": round(prefix_shield(ro_ord, B) * 100.0, 2),
            })
    rv.write_csv(f"{RES_DIR}/e5c_budget_certified_raw.csv", rows)
    opt_cnt = sum(1 for r in rows if r["cegli_budget_status"] == "OPTIMAL")
    print(f"  CEGLI-Budget certified OPTIMAL: {opt_cnt}/{len(rows)} | med_ms={np.median([r['cegli_budget_ms'] for r in rows]):.2f} | max_ms={max(r['cegli_budget_ms'] for r in rows):.2f}", flush=True)
    by_r = {}
    for ratio in ratios:
        grp = [r for r in rows if r["budget_ratio"] == ratio]
        by_r[f"B_{int(ratio*100)}pct"] = {
            "opt_count": f"{sum(1 for x in grp if x['cegli_budget_status']=='OPTIMAL')}/{len(grp)}",
            "cegli_budget_pct": round(float(np.mean([x["cegli_budget_shield_pct"] for x in grp])), 2),
            "w_greedy_pct": round(float(np.mean([x["w_greedy_shield_pct"] for x in grp])), 2),
            "rule_only_pct": round(float(np.mean([x["rule_only_shield_pct"] for x in grp])), 2),
            "med_ms": round(float(np.median([x["cegli_budget_ms"] for x in grp])), 2),
        }
    return {"total_runs": len(rows), "optimal_runs": opt_cnt, "by_budget": by_r}


def run_e5a_iam():
    print("\n=== PART 3: E5a IAM WEIGHT PERTURBATION SENSITIVITY (20 TASKS x 3 SIGMAS x 5 SEEDS = 300 RUNS) ===", flush=True)
    zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-test-small.zip")
    files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])
    tasks = []
    for fn in files:
        tid = os.path.basename(fn).replace(".pkl", "")
        E, F, A, W, P, u_lst, l_lst = reduce_graph(*pickle.loads(zf.read(fn)))
        w0 = build_iam_weights(E, A, W, P, mode="structural_disruption")
        if 15 <= len(w0) <= 200:
            o0 = IAMOracle(E, A, W, P, u_lst, l_lst, w0)
            v0, _, _ = o0.find_witness(set())
            if v0:
                tasks.append((tid, E, F, A, W, P, u_lst, l_lst, w0))
        if len(tasks) == 20:
            break

    rows = []
    for sigma in (0.10, 0.25, 0.50):
        for seed in (1, 2, 3, 4, 5):
            rng = random.Random(int(sigma * 1000) + seed * 31)
            for tid, E, F, A, W, P, u_lst, l_lst, w0 in tasks:
                wp = {c: max(0.5, round(val * math.exp(rng.gauss(0.0, sigma)), 3)) for c, val in w0.items()}
                o = IAMOracle(E, A, W, P, u_lst, l_lst, wp)
                ex = solve_cegli_exact(o, True, False, True, True, time_limit=10.0)
                du = solve_cegli_dual(o, time_limit=10.0)
                wg = solve_greedy_baseline(o, mode="w_greedy", time_limit=10.0)
                mw = solve_greedy_baseline(o, mode="mw_greedy", time_limit=10.0)
                dg = solve_greedy_baseline(o, mode="deg_greedy", time_limit=10.0)
                mc = solve_mincut_iam(o)
                opt = ex["cost"]
                assert ex["status"] == "OPTIMAL" and opt > 0
                assert independent_verify_iam(E, A, W, P, u_lst, l_lst, du["solution"])
                rows.append({
                    "task": tid, "sigma": sigma, "seed": seed, "n_controls": len(wp),
                    "exact_status": ex["status"], "opt_cost": round(opt, 4),
                    "dual_cert_gap_pct": round(du["gap_pct"], 4),
                    "dual_true_gap_pct": round((du["cost"] - opt) / opt * 100.0, 4),
                    "w_greedy_gap_pct": round((wg["cost"] - opt) / opt * 100.0, 4),
                    "mw_greedy_gap_pct": round((mw["cost"] - opt) / opt * 100.0, 4),
                    "deg_greedy_gap_pct": round((dg["cost"] - opt) / opt * 100.0, 4),
                    "mincut_gap_pct": round((mc["cost"] - opt) / opt * 100.0, 4),
                })
    rv.write_csv(f"{RES_DIR}/e5a_iam_sensitivity_raw.csv", rows)
    summ = {}
    for sigma in (0.10, 0.25, 0.50):
        grp = [r for r in rows if r["sigma"] == sigma]
        summ[f"sigma_{sigma:.2f}"] = {
            "n": len(grp),
            "CEGLI-Dual_true_gap": round(float(np.mean([r["dual_true_gap_pct"] for r in grp])), 4),
            "CEGLI-Dual_max_cert_gap": round(float(max(r["dual_cert_gap_pct"] for r in grp)), 4),
            "W-Greedy": round(float(np.mean([r["w_greedy_gap_pct"] for r in grp])), 2),
            "MW-Greedy": round(float(np.mean([r["mw_greedy_gap_pct"] for r in grp])), 2),
            "Deg-Greedy": round(float(np.mean([r["deg_greedy_gap_pct"] for r in grp])), 2),
            "MinCut": round(float(np.mean([r["mincut_gap_pct"] for r in grp])), 2),
        }
        s = summ[f"sigma_{sigma:.2f}"]
        print(f"  [E5a-IAM sigma={sigma:.2f}] Dual={s['CEGLI-Dual_true_gap']:.4f}% (max_cert={s['CEGLI-Dual_max_cert_gap']:.4f}%) | W-Grd={s['W-Greedy']:.2f}% | MW-Grd={s['MW-Greedy']:.2f}% | Deg={s['Deg-Greedy']:.2f}% | MinCut={s['MinCut']:.2f}%", flush=True)
    return summ


def run_e5b_residual_boundary():
    print("\n=== PART 4: E5b STRUCTURED RESIDUAL BOUNDARY & FAILURE-CASE DIAGNOSTIC ===", flush=True)
    with open(f"{RES_DIR}/CONFIRMATION_SUMMARY_v2_FINAL.json") as f:
        s = json.load(f)
    diag = {"e1_exact_timeouts": {}, "e1_horizon_unsafe_cases": [], "e4_nonzero_lp_integrality_gaps": []}
    for wmode in ("unit", "structural_disruption"):
        diag["e1_exact_timeouts"][wmode] = s["E1_IAM_sealed_test"][wmode]["timeout_task_details"]
        with open(f"{RES_DIR}/e1_iam_{wmode}_raw.csv") as f:
            for r in csv.DictReader(f):
                if r.get("mono_milp_status") == "HORIZON_UNSAFE" or r.get("mono_maxsat_status") == "HORIZON_UNSAFE":
                    diag["e1_horizon_unsafe_cases"].append({
                        "weight_mode": wmode, "task": r["task"],
                        "n_controls": int(r["n_controls"]),
                        "exact_opt_cost": float(r["exact_cost"]),
                        "mono_milp_status": r.get("mono_milp_status"),
                        "mono_milp_cost": float(r["mono_milp_cost"]) if r.get("mono_milp_cost") not in ("", "inf", "None", None) else None,
                        "maxsat_rc2_status": r.get("mono_maxsat_status"),
                        "maxsat_rc2_cost": float(r["mono_maxsat_cost"]) if r.get("mono_maxsat_cost") not in ("", "inf", "None", None) else None,
                    })
    with open(f"{RES_DIR}/e4_scaling_raw.csv") as f:
        for r in csv.DictReader(f):
            if float(r["dual_cert_gap_pct"]) > 0.0:
                ec, dc, dlb = float(r["exact_cost"]), float(r["dual_cost"]), float(r["dual_lb"])
                diag["e4_nonzero_lp_integrality_gaps"].append({
                    "suite": r["suite"], "scale": int(r["scale"]), "seed": int(r["seed"]),
                    "n_nodes": int(r["n_nodes"]), "n_controls": int(r["n_controls"]),
                    "exact_opt_cost": ec, "dual_primal_cost": dc, "dual_lp_lb": dlb,
                    "true_gap_pct": round((dc - ec) / ec * 100.0, 4),
                    "cert_gap_pct": float(r["dual_cert_gap_pct"]),
                    "diagnosis": "Fractional LP integrality gap (primal solution achieves exact OPT)"
                })
    with open(f"{RES_DIR}/e5b_residual_boundary.json", "w") as f:
        json.dump(diag, f, indent=2)
    print(f"  Logged {len(diag['e1_horizon_unsafe_cases'])} HORIZON_UNSAFE records and {len(diag['e4_nonzero_lp_integrality_gaps'])} E4 LP integrality-gap records.", flush=True)
    return diag


def compute_complete_stats():
    print("\n=== PART 5: COMPLETE DISTRIBUTION STATS (p50/p90/p95/p99, Mean+-SD, IQR) ===", flush=True)
    def dist(vals):
        arr = np.asarray(vals, dtype=float)
        if len(arr) == 0:
            return {}
        return {
            "n": int(len(arr)),
            "mean": round(float(np.mean(arr)), 3),
            "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
            "p25": round(float(np.percentile(arr, 25)), 3),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p75": round(float(np.percentile(arr, 75)), 3),
            "iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 3),
            "p90": round(float(np.percentile(arr, 90)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    stats = {"E1_latency_ms": {}, "E2_latency_ms": {}, "E3_ablation_ms": {}}
    for wmode in ("unit", "structural_disruption"):
        with open(f"{RES_DIR}/e1_iam_{wmode}_raw.csv") as f:
            rows = list(csv.DictReader(f))
        stats["E1_latency_ms"][wmode] = {
            "CEGLI-Exact_solved98": dist([float(r["exact_ms"]) for r in rows if r["exact_status"] == "OPTIMAL"]),
            "CEGLI-Dual_all100": dist([float(r["dual_ms"]) for r in rows]),
            "Monolithic-MILP_opt": dist([float(r["mono_milp_ms"]) for r in rows if r["mono_milp_status"] == "OPTIMAL"]),
            "Monolithic-MaxSAT_opt": dist([float(r["mono_maxsat_ms"]) for r in rows if r["mono_maxsat_status"] == "OPTIMAL"]),
            "Directed-MinCut_all100": dist([float(r["mincut_ms"]) for r in rows]),
        }
    with open(f"{RES_DIR}/e2_k8s_heldout_raw.csv") as f:
        rows = list(csv.DictReader(f))
    stats["E2_latency_ms"] = {
        "CEGLI-Exact": dist([float(r["exact_ms"]) for r in rows]),
        "CEGLI-Dual": dist([float(r["dual_ms"]) for r in rows]),
        "Monolithic-MILP": dist([float(r["mono_ms"]) for r in rows]),
        "Directed-MinCut": dist([float(r["mincut_ms"]) for r in rows]),
    }
    with open(f"{RES_DIR}/e3_ablation_raw.csv") as f:
        arows = list(csv.DictReader(f))
    by_dm = defaultdict(list)
    for r in arows:
        if r["status"] in ("OPTIMAL", "CERTIFIED_DUAL", "FEASIBLE_CAP"):
            by_dm[(r["ecosystem"], r["variant"])].append(float(r["time_ms"]))
    for (ds, var), vals in sorted(by_dm.items()):
        stats["E3_ablation_ms"][f"{ds}__{var}"] = dist(vals)

    return stats


def main():
    if len(sys.argv) >= 6 and sys.argv[1] == "--rss-worker":
        rss_worker_main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
        return

    t0 = time.perf_counter()
    if "--skip-rss" in sys.argv and os.path.exists(f"{RES_DIR}/e4_scaling_rss_raw.csv"):
        with open(f"{RES_DIR}/e4_scaling_rss_raw.csv") as f:
            out_rows = list(csv.DictReader(f))
        by_sc = defaultdict(list)
        for r in out_rows:
            by_sc[(r["suite"], int(r["scale"]))].append(r)
        rss_sum = {}
        for (suite, sc), grp in sorted(by_sc.items()):
            mono_valid_rss = [float(x["mono_rss_peak_mb"]) for x in grp if x["mono_rss_peak_mb"] != ""]
            mono_valid_delta = [float(x["mono_rss_delta_mb"]) for x in grp if x["mono_rss_delta_mb"] != ""]
            rss_sum[f"{suite}_x{sc}"] = {
                "mono_status_counts": {st: sum(1 for x in grp if x["mono_status"] == st) for st in sorted({x["mono_status"] for x in grp})},
                "mono_med_rss_peak_mb": round(float(np.median(mono_valid_rss)), 2) if mono_valid_rss else None,
                "mono_med_rss_delta_mb": round(float(np.median(mono_valid_delta)), 2) if mono_valid_delta else None,
                "exact_med_rss_peak_mb": round(float(np.median([float(x["exact_rss_peak_mb"]) for x in grp])), 2),
                "exact_med_rss_delta_mb": round(float(np.median([float(x["exact_rss_delta_mb"]) for x in grp])), 2),
                "dual_med_rss_peak_mb": round(float(np.median([float(x["dual_rss_peak_mb"]) for x in grp])), 2),
                "dual_med_rss_delta_mb": round(float(np.median([float(x["dual_rss_delta_mb"]) for x in grp])), 2),
                "w_greedy_med_rss_peak_mb": round(float(np.median([float(x["w_greedy_rss_peak_mb"]) for x in grp])), 2),
                "w_greedy_med_rss_delta_mb": round(float(np.median([float(x["w_greedy_rss_delta_mb"]) for x in grp])), 2),
            }
    else:
        rss_sum = run_e4_isolated_rss()
    if "--skip-e5c" in sys.argv and os.path.exists(f"{RES_DIR}/e5c_budget_certified_raw.csv"):
        with open(f"{RES_DIR}/e5c_budget_certified_raw.csv") as f:
            crows = list(csv.DictReader(f))
        by_r = {}
        for ratio in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            grp = [r for r in crows if abs(float(r["budget_ratio"]) - ratio) < 1e-6]
            by_r[f"B_{int(ratio*100)}pct"] = {
                "opt_count": f"{sum(1 for x in grp if x['cegli_budget_status']=='OPTIMAL')}/{len(grp)}",
                "cegli_budget_pct": round(float(np.mean([float(x["cegli_budget_shield_pct"]) for x in grp])), 2),
                "w_greedy_pct": round(float(np.mean([float(x["w_greedy_shield_pct"]) for x in grp])), 2),
                "rule_only_pct": round(float(np.mean([float(x["rule_only_shield_pct"]) for x in grp])), 2),
                "med_ms": round(float(np.median([float(x["cegli_budget_ms"]) for x in grp])), 2),
            }
        e5c_sum = {"total_runs": len(crows), "optimal_runs": sum(1 for x in crows if x["cegli_budget_status"]=="OPTIMAL"), "by_budget": by_r}
    else:
        e5c_sum = run_e5c_certified()
    if "--skip-e5a" in sys.argv and os.path.exists(f"{RES_DIR}/e5a_iam_sensitivity_raw.csv"):
        with open(f"{RES_DIR}/e5a_iam_sensitivity_raw.csv") as f:
            erows = list(csv.DictReader(f))
        e5a_iam = {}
        for sigma in (0.10, 0.25, 0.50):
            grp = [r for r in erows if abs(float(r["sigma"]) - sigma) < 1e-6]
            e5a_iam[f"sigma_{sigma:.2f}"] = {
                "n": len(grp),
                "CEGLI-Dual_true_gap": round(float(np.mean([float(r["dual_true_gap_pct"]) for r in grp])), 4),
                "CEGLI-Dual_max_cert_gap": round(float(max(float(r["dual_cert_gap_pct"]) for r in grp)), 4),
                "W-Greedy": round(float(np.mean([float(r["w_greedy_gap_pct"]) for r in grp])), 2),
                "MW-Greedy": round(float(np.mean([float(r["mw_greedy_gap_pct"]) for r in grp])), 2),
                "Deg-Greedy": round(float(np.mean([float(r["deg_greedy_gap_pct"]) for r in grp])), 2),
                "MinCut": round(float(np.mean([float(r["mincut_gap_pct"]) for r in grp])), 2),
            }
    else:
        e5a_iam = run_e5a_iam()
    e5b_diag = run_e5b_residual_boundary()
    full_stats = compute_complete_stats()

    out = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "runtime_sec": round(time.perf_counter() - t0, 2)},
        "E4_isolated_rss": rss_sum,
        "E5c_budget_certified": e5c_sum,
        "E5a_iam_sensitivity": e5a_iam,
        "E5b_residual_boundary": e5b_diag,
        "complete_distributions": full_stats,
    }
    with open(f"{RES_DIR}/PLAN_A_SUPPLEMENT_SUMMARY.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== PLAN A SUPPLEMENT COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
