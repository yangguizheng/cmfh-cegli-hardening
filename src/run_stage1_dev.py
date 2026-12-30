"""
Stage-1 DEV-ONLY Verification & Mechanism Ablation Suite.
STRICT DISCIPLINE:
  - IAMPERE: uses ONLY maxsat-train-small (100 tasks). maxsat-test-small remains 100% SEALED.
  - K8s RBAC: partitions real CNCF charts strictly 50/50 into DEV_CHARTS vs HELDOUT_CHARTS.
    Only DEV_CHARTS are used in Stage-1; HELDOUT_CHARTS remain 100% SEALED.
"""
import os, sys, glob, json, time, zipfile, pickle, hashlib, random, statistics
from collections import defaultdict
import numpy as np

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
CHART_DIR = f"{ROOT}/data/k8s_charts/rendered"


def audit_and_split_charts():
    files = sorted(glob.glob(f"{CHART_DIR}/*.yaml"))
    valid = []
    for f in files:
        cname = os.path.basename(f).replace(".yaml", "")
        with open(f, "rb") as fp:
            h = hashlib.sha256(fp.read()).hexdigest()[:16]
        pc = parse_chart_yaml(f, cname, cname)
        if len(pc["roles"]) == 0 or len(pc["bindings"]) == 0:
            continue
        m = build_k8s_cluster_instance([pc], protect_primary_admins=False)
        o = K8sRBACOracle(m)
        has_esc = o.is_vulnerable(set())
        valid.append({
            "chart": cname,
            "path": f,
            "sha256_16": h,
            "size_kb": os.path.getsize(f) // 1024,
            "n_roles": len(pc["roles"]),
            "n_bindings": len(pc["bindings"]),
            "n_sas": len(pc["sas"]),
            "n_grants": len(m["grants"]),
            "has_self_esc": has_esc,
            "parsed": pc,
        })
    # Deterministic stratified 50/50 split by (has_self_esc, n_grants)
    esc_charts = sorted([x for x in valid if x["has_self_esc"]], key=lambda x: (-x["n_grants"], x["chart"]))
    non_charts = sorted([x for x in valid if not x["has_self_esc"]], key=lambda x: (-x["n_grants"], x["chart"]))
    dev, heldout = [], []
    for lst in (esc_charts, non_charts):
        for i, item in enumerate(lst):
            if i % 2 == 0:
                dev.append(item)
            else:
                heldout.append(item)
    return dev, heldout


def build_k8s_dev_clusters(dev_items, n_clusters=25, seed=20261229):
    """
    Build realistic multi-tenant K8s clusters from DEV charts ONLY.
    Includes:
      - Multi-chart shared platform/ops namespaces
      - Shared ClusterRole bindings (simulating enterprise tenant SAs bound to common ClusterRoles)
      - Explicit Protected Control-Plane Admins T_trusted vs Non-Admin Workload Subjects S
    """
    rng = random.Random(seed)
    parsed_list = [x["parsed"] for x in dev_items]
    clusters = []
    shared_pools = ["platform", "observability", "ci-cd"]

    # Ensure at least one chart with wildcard/admin SA or high-priv operator is in cluster
    for idx in range(n_clusters * 2):
        if len(clusters) >= n_clusters:
            break
        k = rng.randint(4, min(7, len(parsed_list)))
        chosen = rng.sample(parsed_list, k)
        ns_map = {}
        for pc in chosen:
            if rng.random() < 0.70:
                ns_map[pc["chart"]] = rng.choice(shared_pools[:2])

        # Also add 1-2 realistic shared ClusterRoleBindings (tenant SAs sharing existing ClusterRoles)
        # ONLY referencing real ClusterRoles already present in `chosen`!
        cand_crs = [rk for pc in chosen for rk in pc["roles"].keys() if rk[0] == "ClusterRole" and len(pc["roles"][rk]) > 0]
        extra_bs = []
        if cand_crs:
            n_extra = rng.randint(1, min(3, len(cand_crs)))
            for j, crk in enumerate(rng.sample(cand_crs, n_extra)):
                t_ns = rng.choice(shared_pools[:2])
                extra_bs.append({
                    "id": f"tenant_shared_crb_{idx}_{j}",
                    "kind": "ClusterRoleBinding",
                    "ns": "",
                    "role_key": crk,
                    "subjects": [("ServiceAccount", t_ns, f"tenant-app-{j}")],
                    "chart": "tenant-binding",
                })

        m = build_k8s_cluster_instance(chosen, shared_ns_map=ns_map, shared_cluster_roles=extra_bs, protect_primary_admins=True)
        o = K8sRBACOracle(m)
        if not o.is_vulnerable(set()):
            continue
        clusters.append((f"k8s_dev_{len(clusters):02d}", [pc["chart"] for pc in chosen], m, o))
    return clusters


def run_iam_dev_audit():
    print("\n================ STAGE 1 DEV: IAMPERE maxsat-train-small (100 tasks) ================", flush=True)
    zf = zipfile.ZipFile(f"{ROOT}/data/iampere/tasks/maxsat-train-small.zip")
    files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])

    for wmode in ("unit", "structural_disruption"):
        print(f"\n--- IAMPERE TRAIN-SMALL | weight_mode={wmode} ---", flush=True)
        ablations = {
            "CEGLI-Basic":  dict(use_kernel=False, use_cost_oracle=False, use_shrink=False, use_pack=False),
            "CEGLI+Kernel": dict(use_kernel=True,  use_cost_oracle=False, use_shrink=False, use_pack=False),
            "CEGLI+Shrink": dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=False),
            "CEGLI+Pack":   dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=True),
            "CEGLI-Exact":  dict(use_kernel=True,  use_cost_oracle=True,  use_shrink=True,  use_pack=True),
        }
        res_store = defaultdict(list)
        exact_mismatches = 0
        mono_checked = 0
        mono_timeouts = 0
        mono_unsafe_horizon = 0
        mincut_raw_fail = 0
        verif_fail = 0

        for idx, fn in enumerate(files):
            E, F, A, W, P, u_lst, l_lst = pickle.loads(zf.read(fn))
            E, F, A, W, P, u_lst, l_lst = reduce_graph(E, F, A, W, P, u_lst, l_lst)
            weights = build_iam_weights(E, A, W, P, mode=wmode)
            oracle = IAMOracle(E, A, W, P, u_lst, l_lst, weights)
            if not oracle.is_vulnerable(set()):
                continue

            # Run Full CEGLI-Exact first
            r_full = solve_cegli_exact(oracle, **ablations["CEGLI-Exact"], time_limit=20.0)
            assert r_full["status"] == "OPTIMAL"
            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_full["solution"]):
                verif_fail += 1
            opt_cost = r_full["cost"]
            res_store["CEGLI-Exact"].append(r_full)

            # Run ablations (cap at 5s on dev so slow Basic doesn't stall)
            for name, kw in ablations.items():
                if name == "CEGLI-Exact":
                    continue
                r = solve_cegli_exact(oracle, **kw, time_limit=5.0)
                if r["status"] == "OPTIMAL":
                    if abs(r["cost"] - opt_cost) > 1e-5:
                        exact_mismatches += 1
                    if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r["solution"]):
                        verif_fail += 1
                res_store[name].append(r)

            # CEGLI-Dual
            r_dual = solve_cegli_dual(oracle, time_limit=10.0)
            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, r_dual["solution"]):
                verif_fail += 1
            # Verify dual LB <= opt_cost + eps!
            assert r_dual["dual_lb"] <= opt_cost + 1e-4, f"Dual LB violation: {r_dual['dual_lb']} > {opt_cost} on {fn}"
            r_dual["true_gap_pct"] = (r_dual["cost"] - opt_cost) / opt_cost * 100.0 if opt_cost > 0 else 0.0
            res_store["CEGLI-Dual"].append(r_dual)

            # Monolithic MILP (run on first 30 tasks of dev to benchmark speedup & cross-check exactness)
            if idx < 30:
                rm = solve_monolithic_milp_iam(E, A, W, P, u_lst, l_lst, weights, horizon=6, time_limit=10.0)
                if rm["status"] == "OPTIMAL":
                    mono_checked += 1
                    if abs(rm["cost"] - opt_cost) > 1e-5:
                        exact_mismatches += 1
                elif rm["status"] == "HORIZON_UNSAFE":
                    mono_unsafe_horizon += 1
                else:
                    mono_timeouts += 1
                res_store["Monolithic-MILP(30)"].append(rm)

            # Directed Min-Cut baseline
            rmc = solve_mincut_iam(oracle)
            if not rmc["raw_safe"]:
                mincut_raw_fail += 1
            if not independent_verify_iam(E, A, W, P, u_lst, l_lst, rmc["solution"]):
                verif_fail += 1
            rmc["true_gap_pct"] = (rmc["cost"] - opt_cost) / opt_cost * 100.0 if opt_cost > 0 else 0.0
            res_store["Directed-MinCut"].append(rmc)

            # Greedy baselines
            for gm in ("mw_greedy", "w_greedy", "deg_greedy", "local_greedy"):
                rg = solve_greedy_baseline(oracle, mode=gm)
                if not independent_verify_iam(E, A, W, P, u_lst, l_lst, rg["solution"]):
                    verif_fail += 1
                rg["true_gap_pct"] = (rg["cost"] - opt_cost) / opt_cost * 100.0 if opt_cost > 0 else 0.0
                res_store[gm].append(rg)

        print(f"  Verification failures: {verif_fail} | Exact mismatches vs Mono/Ablations: {exact_mismatches}", flush=True)
        print(f"  Monolithic MILP (30 tasks): opt={mono_checked}, timeout/mem={mono_timeouts}, horizon_unsafe={mono_unsafe_horizon}", flush=True)
        print(f"  Directed-MinCut raw unsafe rate: {mincut_raw_fail}/{len(res_store['Directed-MinCut'])} ({mincut_raw_fail/len(res_store['Directed-MinCut'])*100:.1f}%)", flush=True)
        for name, lst in res_store.items():
            ok_lst = [r for r in lst if r["status"] in ("OPTIMAL", "CERTIFIED_DUAL", "FEASIBLE_CAP", "FEASIBLE")]
            t_med = statistics.median([r["time_ms"] for r in lst])
            t_p90 = np.percentile([r["time_ms"] for r in lst], 90)
            cuts_s = f"cuts={statistics.median([r['n_cuts'] for r in ok_lst]):.1f}" if ok_lst and "n_cuts" in ok_lst[0] else ""
            gap_s = ""
            if ok_lst and "true_gap_pct" in ok_lst[0]:
                gs = [r["true_gap_pct"] for r in ok_lst]
                gap_s = f"true_gap={statistics.mean(gs):6.2f}% (p90={np.percentile(gs,90):5.2f}%, max={max(gs):6.2f}%)"
                if "gap_pct" in ok_lst[0]:
                    cg = [r["gap_pct"] for r in ok_lst]
                    gap_s += f" | cert_gap={statistics.mean(cg):5.2f}%"
            print(f"  {name:20s}: ok={len(ok_lst):3d}/{len(lst):3d} | med={t_med:7.2f}ms p90={t_p90:8.2f}ms | {cuts_s:10s} {gap_s}", flush=True)


def run_k8s_dev_audit(dev_items):
    print("\n================ STAGE 1 DEV: REAL CNCF K8S RBAC CLUSTERS (DEV CHARTS ONLY) ================", flush=True)
    clusters = build_k8s_dev_clusters(dev_items, n_clusters=25, seed=20261229)
    print(f"Built {len(clusters)} vulnerable multi-chart K8s dev clusters (protected trusted_admins=True)", flush=True)
    if not clusters:
        print("WARNING: 0 clusters vulnerable!")
        return

    ablations = {
        "CEGLI-Basic":  dict(use_kernel=False, use_cost_oracle=False, use_shrink=False, use_pack=False),
        "CEGLI+Kernel": dict(use_kernel=True,  use_cost_oracle=False, use_shrink=False, use_pack=False),
        "CEGLI+Shrink": dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=False),
        "CEGLI+Pack":   dict(use_kernel=True,  use_cost_oracle=False, use_shrink=True,  use_pack=True),
        "CEGLI-Exact":  dict(use_kernel=True,  use_cost_oracle=True,  use_shrink=True,  use_pack=True),
    }
    res_store = defaultdict(list)
    verif_fail = 0
    exact_mismatches = 0
    mincut_raw_fail = 0
    k_red_pcts = []

    for cid, charts, m, oracle in clusters:
        r_full = solve_cegli_exact(oracle, **ablations["CEGLI-Exact"], time_limit=20.0)
        assert r_full["status"] == "OPTIMAL"
        if not independent_verify_k8s(m, r_full["solution"]):
            verif_fail += 1
        opt_cost = r_full["cost"]
        ks = r_full["kernel_stats"]
        if ks["orig_n"] > 0:
            k_red_pcts.append((ks["orig_n"] - ks["active_n"]) / ks["orig_n"] * 100.0)
        res_store["CEGLI-Exact"].append(r_full)

        for name, kw in ablations.items():
            if name == "CEGLI-Exact":
                continue
            r = solve_cegli_exact(oracle, **kw, time_limit=10.0)
            if r["status"] == "OPTIMAL":
                if abs(r["cost"] - opt_cost) > 1e-5:
                    exact_mismatches += 1
                if not independent_verify_k8s(m, r["solution"]):
                    verif_fail += 1
            res_store[name].append(r)

        r_dual = solve_cegli_dual(oracle, time_limit=10.0)
        if not independent_verify_k8s(m, r_dual["solution"]):
            verif_fail += 1
        assert r_dual["dual_lb"] <= opt_cost + 1e-4, f"K8s Dual LB violation: {r_dual['dual_lb']} > {opt_cost} on {cid}"
        r_dual["true_gap_pct"] = (r_dual["cost"] - opt_cost) / opt_cost * 100.0 if opt_cost > 0 else 0.0
        res_store["CEGLI-Dual"].append(r_dual)

        # Monolithic K8s MILP
        rm = solve_monolithic_milp_k8s(oracle, time_limit=15.0)
        if rm["status"] == "OPTIMAL":
            if abs(rm["cost"] - opt_cost) > 1e-5:
                exact_mismatches += 1
            if not independent_verify_k8s(m, rm["solution"]):
                verif_fail += 1
        res_store["Monolithic-MILP"].append(rm)

        # Directed Min-Cut
        rmc = solve_mincut_k8s(oracle)
        if not rmc["raw_safe"]:
            mincut_raw_fail += 1
        if not independent_verify_k8s(m, rmc["solution"]):
            verif_fail += 1
        rmc["true_gap_pct"] = (rmc["cost"] - opt_cost) / opt_cost * 100.0 if opt_cost > 0 else 0.0
        res_store["Directed-MinCut"].append(rmc)

        # Greedy & Single-Action baselines
        for bname, gm, flt in [
            ("mw_greedy", "mw_greedy", None),
            ("w_greedy", "w_greedy", None),
            ("deg_greedy", "deg_greedy", None),
            ("local_greedy", "local_greedy", None),
            ("rule_only", "w_greedy", lambda c: c[0] == "RULE"),
            ("binding_only", "w_greedy", lambda c: c[0] in ("BIND_REVOKE", "BIND_SCOPE")),
            ("no_scope_down", "w_greedy", lambda c: c[0] != "BIND_SCOPE"),
        ]:
            rg = solve_greedy_baseline(oracle, mode=gm, allowed_filter=flt)
            if not independent_verify_k8s(m, rg["solution"]):
                verif_fail += 1
            rg["true_gap_pct"] = (rg["cost"] - opt_cost) / opt_cost * 100.0 if opt_cost > 0 else 0.0
            res_store[bname].append(rg)

    print(f"  Verification failures: {verif_fail} | Exact mismatches vs Mono/Ablations: {exact_mismatches}", flush=True)
    print(f"  Kernelization control reduction: mean={statistics.mean(k_red_pcts):.1f}%, med={statistics.median(k_red_pcts):.1f}%", flush=True)
    print(f"  Directed-MinCut raw unsafe rate: {mincut_raw_fail}/{len(clusters)} ({mincut_raw_fail/len(clusters)*100:.1f}%)", flush=True)
    for name, lst in res_store.items():
        ok_lst = [r for r in lst if r["status"] in ("OPTIMAL", "CERTIFIED_DUAL", "FEASIBLE_CAP", "FEASIBLE")]
        t_med = statistics.median([r["time_ms"] for r in lst])
        t_p90 = np.percentile([r["time_ms"] for r in lst], 90)
        cuts_s = f"cuts={statistics.median([r['n_cuts'] for r in ok_lst]):.1f}" if ok_lst and "n_cuts" in ok_lst[0] else ""
        gap_s = ""
        if ok_lst and "true_gap_pct" in ok_lst[0]:
            gs = [r["true_gap_pct"] for r in ok_lst]
            gap_s = f"true_gap={statistics.mean(gs):6.2f}% (p90={np.percentile(gs,90):5.2f}%, max={max(gs):6.2f}%)"
            if "gap_pct" in ok_lst[0]:
                cg = [r["gap_pct"] for r in ok_lst]
                gap_s += f" | cert_gap={statistics.mean(cg):5.2f}%"
        print(f"  {name:20s}: ok={len(ok_lst):3d}/{len(lst):3d} | med={t_med:7.2f}ms p90={t_p90:8.2f}ms | {cuts_s:10s} {gap_s}", flush=True)


if __name__ == "__main__":
    dev_items, heldout_items = audit_and_split_charts()
    print(f"Total valid CNCF charts with RBAC: {len(dev_items) + len(heldout_items)} -> DEV={len(dev_items)}, HELD-OUT(SEALED)={len(heldout_items)}", flush=True)
    print("  DEV charts     :", [x["chart"] for x in dev_items], flush=True)
    print("  HELD-OUT charts:", [x["chart"] for x in heldout_items], flush=True)
    # Save manifest split metadata (without touching held-out data in solver!)
    split_meta = {
        "dev_charts": [{k: v for k, v in x.items() if k != "parsed"} for x in dev_items],
        "heldout_charts": [{k: v for k, v in x.items() if k != "parsed"} for x in heldout_items],
    }
    with open(f"{ROOT}/data/k8s_charts/chart_split_audit.json", "w") as f:
        json.dump(split_meta, f, indent=2)
    run_k8s_dev_audit(dev_items)
    run_iam_dev_audit()
