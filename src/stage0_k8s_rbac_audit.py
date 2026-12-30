import os, glob, yaml, time, random, statistics
from collections import defaultdict
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

WORKLOAD_KINDS = {"Pod", "Deployment", "StatefulSet", "DaemonSet", "ReplicaSet", "Job", "CronJob", "ReplicationController"}

CREATE_WORKLOAD_RES = {
    ("", "pods"), ("", "replicationcontrollers"),
    ("apps", "deployments"), ("apps", "daemonsets"), ("apps", "statefulsets"), ("apps", "replicasets"),
    ("batch", "jobs"), ("batch", "cronjobs"),
}
MODIFY_TEMPLATE_RES = {
    ("", "replicationcontrollers"),
    ("apps", "deployments"), ("apps", "daemonsets"), ("apps", "statefulsets"), ("apps", "replicasets"),
    ("batch", "cronjobs"),
}
MODIFY_POD_RES = {("", "pods"), ("", "pods/ephemeralcontainers")}
EXEC_POD_RES = {("", "pods/exec"), ("", "pods/attach")}
WEBHOOK_RES = {
    ("admissionregistration.k8s.io", "mutatingwebhookconfigurations"),
    ("admissionregistration.k8s.io", "validatingwebhookconfigurations"),
}

def matches_rule(rule, group, res, verb):
    groups = rule.get("apiGroups") or []
    resources = rule.get("resources") or []
    verbs = rule.get("verbs") or []
    g_ok = ("*" in groups) or (group in groups)
    r_ok = ("*" in resources) or (res in resources) or (res.split("/")[0] + "/*" in resources)
    v_ok = ("*" in verbs) or (verb in verbs)
    return g_ok and r_ok and v_ok

def is_wildcard_admin_rule(rule):
    groups = rule.get("apiGroups") or []
    resources = rule.get("resources") or []
    verbs = rule.get("verbs") or []
    return ("*" in groups) and ("*" in resources) and ("*" in verbs) and not rule.get("resourceNames")

def extract_sa_from_workload(doc, default_ns):
    kind = doc.get("kind")
    meta = doc.get("metadata") or {}
    ns = meta.get("namespace") or default_ns
    spec = doc.get("spec") or {}
    if kind == "Pod":
        pod_spec = spec
    elif kind == "CronJob":
        pod_spec = (((spec.get("jobTemplate") or {}).get("spec") or {}).get("template") or {}).get("spec") or {}
    else:
        pod_spec = ((spec.get("template") or {}).get("spec") or {})
    sa = pod_spec.get("serviceAccountName") or pod_spec.get("serviceAccount") or "default"
    return (ns, sa)

def parse_chart_yaml(path, chart_name, default_ns):
    docs = []
    with open(path, "r", errors="ignore") as f:
        for d in yaml.safe_load_all(f):
            if isinstance(d, dict) and d.get("kind"):
                docs.append(d)
    roles = {}
    bindings = []
    sas = set()
    workload_sas = defaultdict(int)

    for d in docs:
        kind = d.get("kind")
        meta = d.get("metadata") or {}
        name = meta.get("name") or ""
        ns = meta.get("namespace") or default_ns
        if kind == "ServiceAccount" and name:
            sas.add((ns, name))
        elif kind in WORKLOAD_KINDS:
            sa_pair = extract_sa_from_workload(d, default_ns)
            sas.add(sa_pair)
            workload_sas[sa_pair] += 1
        elif kind == "Role" and name:
            roles[("Role", ns, name)] = d.get("rules") or []
        elif kind == "ClusterRole" and name:
            roles[("ClusterRole", "", name)] = d.get("rules") or []
        elif kind in ("RoleBinding", "ClusterRoleBinding") and name:
            rref = d.get("roleRef") or {}
            rkind = rref.get("kind") or "ClusterRole"
            rname = rref.get("name") or ""
            rkey = ("ClusterRole", "", rname) if rkind == "ClusterRole" else ("Role", ns, rname)
            subjs = []
            for s in (d.get("subjects") or []):
                sk = s.get("kind") or "ServiceAccount"
                sn = s.get("name") or ""
                sns = s.get("namespace") or (ns if kind == "RoleBinding" else default_ns)
                if sn:
                    subjs.append((sk, sns, sn))
                    if sk == "ServiceAccount":
                        sas.add((sns, sn))
            bindings.append({
                "kind": kind,
                "ns": "" if kind == "ClusterRoleBinding" else ns,
                "name": name,
                "role_key": rkey,
                "subjects": subjs,
                "chart": chart_name,
            })
    return {
        "chart": chart_name,
        "default_ns": default_ns,
        "roles": roles,
        "bindings": bindings,
        "sas": sas,
        "workload_sas": dict(workload_sas),
    }

def build_cluster_model(parsed_charts, shared_ns_map=None):
    roles = {}
    bindings = []
    sas = set()
    workload_sas = defaultdict(int)
    for pc in parsed_charts:
        c = pc["chart"]
        ns_override = (shared_ns_map or {}).get(c)
        def remap(ns):
            if not ns:
                return ""
            return ns_override if ns_override else ns
        for (rk, rns, rname), rrules in pc["roles"].items():
            key = (rk, remap(rns) if rk == "Role" else "", f"{c}::{rname}" if rk == "Role" else rname)
            if key in roles:
                roles[key] = roles[key] + rrules
            else:
                roles[key] = list(rrules)
        for b in pc["bindings"]:
            rk, rns, rname = b["role_key"]
            new_rkey = (rk, remap(rns) if rk == "Role" else "", f"{c}::{rname}" if rk == "Role" else rname)
            new_subjs = [(sk, remap(sns), sn) for (sk, sns, sn) in b["subjects"]]
            bindings.append({
                "id": f"{c}:{b['kind']}:{remap(b['ns'])}:{b['name']}",
                "kind": b["kind"],
                "ns": "" if b["kind"] == "ClusterRoleBinding" else remap(b["ns"]),
                "role_key": new_rkey,
                "subjects": new_subjs,
                "chart": c,
            })
        for (sns, sn) in pc["sas"]:
            sas.add((remap(sns), sn))
        for (sns, sn), cnt in pc["workload_sas"].items():
            workload_sas[(remap(sns), sn)] += cnt

    role_subjects = defaultdict(set)
    for b in bindings:
        rk = b["role_key"]
        if rk not in roles:
            continue
        for s in b["subjects"]:
            role_subjects[rk].add(s)

    grants = []
    controls_weight = {}

    def add_grant(subj, b, rk, ridx, rule, cap, scope):
        c_rule = ("RULE", rk, ridx, cap)
        c_rev = ("BIND_REVOKE", b["id"], subj)
        c_scp = ("BIND_SCOPE", b["id"], subj) if b["kind"] == "ClusterRoleBinding" else None

        n_shared = max(1, len(role_subjects[rk]))
        wl_impact = sum(workload_sas.get((s[1], s[2]), 1) for s in role_subjects[rk])
        rule_breadth = len(rule.get("resources") or []) + len(rule.get("verbs") or [])
        w_rule = float(2.0 * n_shared + 1.5 * wl_impact + (3.0 if "*" in (rule.get("resources") or []) else 0.5 * min(rule_breadth, 6)))
        controls_weight[c_rule] = min(controls_weight.get(c_rule, 1e9), w_rule)

        n_rules_in_role = max(1, len(roles.get(rk, [])))
        s_wl = max(1, workload_sas.get((subj[1], subj[2]), 1))
        w_rev = float(4.0 * s_wl + 1.5 * n_rules_in_role)
        controls_weight[c_rev] = min(controls_weight.get(c_rev, 1e9), w_rev)

        if c_scp is not None:
            w_scp = float(2.0 * s_wl + 0.5 * n_rules_in_role)
            controls_weight[c_scp] = min(controls_weight.get(c_scp, 1e9), w_scp)

        grants.append({
            "subj": subj, "scope": scope, "cap": cap,
            "c_rule": c_rule, "c_rev": c_rev, "c_scp": c_scp,
            "subj_ns": subj[1],
        })

    for b in bindings:
        rk = b["role_key"]
        if rk not in roles:
            continue
        scope = b["ns"]
        for ridx, rule in enumerate(roles[rk]):
            named = bool(rule.get("resourceNames"))
            caps = set()
            if is_wildcard_admin_rule(rule) and scope == "":
                caps.add("ADMIN_WILDCARD")
            if scope == "" and not named:
                for v in ("get", "create", "update", "patch", "delete"):
                    if matches_rule(rule, "", "nodes/proxy", v):
                        caps.add("ADMIN_NODEPROXY")
                        break
                for grp, res in WEBHOOK_RES:
                    for v in ("create", "update", "patch"):
                        if matches_rule(rule, grp, res, v):
                            caps.add("ADMIN_WEBHOOK")
                for res in ("users", "groups"):
                    if matches_rule(rule, "", res, "impersonate"):
                        caps.add("ADMIN_IMPERSONATE_UG")
                for v in ("get", "list", "watch"):
                    if matches_rule(rule, "", "secrets", v):
                        caps.add("ADMIN_SECRETS_CLUSTER")
                if matches_rule(rule, "rbac.authorization.k8s.io", "clusterroles", "bind") or matches_rule(rule, "rbac.authorization.k8s.io", "clusterroles", "escalate"):
                    caps.add("RBAC_BIND_CR")
                for v in ("create", "update", "patch"):
                    if matches_rule(rule, "rbac.authorization.k8s.io", "clusterrolebindings", v):
                        caps.add("RBAC_CREATE_CRB")
                if matches_rule(rule, "certificates.k8s.io", "certificatesigningrequests", "create"):
                    caps.add("CSR_CREATE")
                if matches_rule(rule, "certificates.k8s.io", "certificatesigningrequests/approval", "update") or matches_rule(rule, "certificates.k8s.io", "certificatesigningrequests/approval", "patch"):
                    caps.add("CSR_APPROVE")

            if not named:
                if any(matches_rule(rule, g, r, "create") for (g, r) in CREATE_WORKLOAD_RES):
                    caps.add("PIVOT_CREATE_WORKLOAD")
                if any(matches_rule(rule, g, r, v) for (g, r) in MODIFY_TEMPLATE_RES for v in ("update", "patch")):
                    caps.add("PIVOT_MOD_TEMPLATE")
                if any(matches_rule(rule, g, r, v) for (g, r) in MODIFY_POD_RES for v in ("update", "patch")):
                    caps.add("PIVOT_MOD_POD")
                if any(matches_rule(rule, g, r, "create") for (g, r) in EXEC_POD_RES):
                    caps.add("PIVOT_EXEC_POD")
                if matches_rule(rule, "", "serviceaccounts/token", "create"):
                    caps.add("PIVOT_TOKEN")
                if matches_rule(rule, "", "serviceaccounts", "impersonate"):
                    caps.add("PIVOT_IMPERSONATE_SA")
                if any(matches_rule(rule, "", "secrets", v) for v in ("get", "list", "watch")):
                    caps.add("PIVOT_READ_SECRETS")

            for subj in b["subjects"]:
                for cap in caps:
                    add_grant(subj, b, rk, ridx, rule, cap, scope)

    all_subjs = set(s for b in bindings for s in b["subjects"]) | {("ServiceAccount", ns, sn) for (ns, sn) in sas}
    return {
        "roles": roles,
        "bindings": bindings,
        "sas": sas,
        "workload_sas": dict(workload_sas),
        "grants": grants,
        "weights": controls_weight,
        "all_subjs": all_subjs,
    }

def check_k8s_escalation(model, source_subjs, removed_controls):
    ns_to_sas = defaultdict(list)
    ns_to_wlsas = defaultdict(list)
    for (ns, sn) in model["sas"]:
        s = ("ServiceAccount", ns, sn)
        ns_to_sas[ns].append(s)
        if model["workload_sas"].get((ns, sn), 0) > 0:
            ns_to_wlsas[ns].append(s)
    all_sa_list = [("ServiceAccount", ns, sn) for (ns, sn) in model["sas"]]
    all_wlsa_list = [("ServiceAccount", ns, sn) for (ns, sn) in model["sas"] if model["workload_sas"].get((ns, sn), 0) > 0]

    subj_grants = defaultdict(list)
    for g in model["grants"]:
        if g["c_rule"] in removed_controls or g["c_rev"] in removed_controls:
            continue
        eff_scope = g["scope"]
        ctrl_deps = [g["c_rule"], g["c_rev"]]
        if g["c_scp"] is not None:
            if g["c_scp"] in removed_controls:
                eff_scope = g["subj_ns"]
            else:
                ctrl_deps.append(g["c_scp"])
        subj_grants[g["subj"]].append((g["cap"], eff_scope, frozenset(ctrl_deps)))

    DIRECT_ADMIN_CAPS = {"ADMIN_WILDCARD", "ADMIN_NODEPROXY", "ADMIN_WEBHOOK", "ADMIN_IMPERSONATE_UG", "ADMIN_SECRETS_CLUSTER"}

    for src in source_subjs:
        prov_subj = {src: frozenset()}
        prov_flag = {}
        queue = [src]
        while queue:
            cur = queue.pop(0)
            cur_prov = prov_subj[cur]
            for cap, eff_scope, deps in subj_grants.get(cur, ()):
                new_prov = cur_prov | deps
                if eff_scope == "" and cap in DIRECT_ADMIN_CAPS:
                    return True, set(new_prov), (src, cur, cap)
                if eff_scope == "" and cap in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"):
                    if cap not in prov_flag or len(new_prov) < len(prov_flag[cap]):
                        prov_flag[cap] = new_prov
                    if "RBAC_BIND_CR" in prov_flag and "RBAC_CREATE_CRB" in prov_flag:
                        return True, set(prov_flag["RBAC_BIND_CR"] | prov_flag["RBAC_CREATE_CRB"]), (src, cur, "CONJ_RBAC_BIND")
                    if "CSR_CREATE" in prov_flag and "CSR_APPROVE" in prov_flag:
                        return True, set(prov_flag["CSR_CREATE"] | prov_flag["CSR_APPROVE"]), (src, cur, "CONJ_CSR")
                targets = ()
                if cap in ("PIVOT_CREATE_WORKLOAD", "PIVOT_MOD_TEMPLATE", "PIVOT_TOKEN", "PIVOT_IMPERSONATE_SA", "PIVOT_READ_SECRETS"):
                    targets = all_sa_list if eff_scope == "" else ns_to_sas.get(eff_scope, ())
                elif cap in ("PIVOT_MOD_POD", "PIVOT_EXEC_POD"):
                    targets = all_wlsa_list if eff_scope == "" else ns_to_wlsas.get(eff_scope, ())
                for tgt in targets:
                    if tgt not in prov_subj:
                        prov_subj[tgt] = new_prov
                        queue.append(tgt)
    return False, set(), None

def minimize_k8s_witness(model, source_subjs, witness):
    all_c = set(model["weights"].keys())
    core = set(witness)
    outside = all_c - core
    for c in list(core):
        v, _, _ = check_k8s_escalation(model, source_subjs, outside | {c})
        if v:
            core.remove(c)
            outside.add(c)
    return core

def solve_k8s_exact_cegli(model, source_subjs):
    t0 = time.perf_counter()
    weights = model["weights"]
    controls = sorted(weights.keys())
    c2i = {c: i for i, c in enumerate(controls)}
    n = len(controls)
    w_vec = np.array([weights[c] for c in controls], dtype=float)
    cuts = []
    cut_set = set()
    removed = set()
    iters = 0
    while True:
        iters += 1
        new_cuts = 0
        tmp = set(removed)
        while True:
            v, wit, _ = check_k8s_escalation(model, source_subjs, tmp)
            if not v:
                break
            core = minimize_k8s_witness(model, source_subjs, wit)
            key = frozenset(core)
            if key not in cut_set:
                cut_set.add(key)
                cuts.append(core)
                new_cuts += 1
            tmp.update(core)
            if new_cuts >= 12:
                break
        if new_cuts == 0:
            return sum(weights[c] for c in removed), removed, len(cuts), iters, (time.perf_counter() - t0) * 1000.0
        m = len(cuts)
        A_mat = np.zeros((m, n), dtype=float)
        for r, core in enumerate(cuts):
            for c in core:
                A_mat[r, c2i[c]] = 1.0
        res = milp(c=w_vec, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=LinearConstraint(A_mat, np.ones(m), np.full(m, np.inf)))
        assert res.success
        removed = {controls[i] for i in range(n) if res.x[i] > 0.5}

def solve_k8s_greedy(model, source_subjs, mode="min_weight"):
    weights = model["weights"]
    removed = set()
    while True:
        v, wit, _ = check_k8s_escalation(model, source_subjs, removed)
        if not v:
            break
        core = minimize_k8s_witness(model, source_subjs, wit)
        if mode == "min_weight":
            pick = min(core, key=lambda c: (weights[c], c))
        elif mode == "multi_witness_freq":
            freq = defaultdict(int)
            tmp = set(removed)
            for _ in range(15):
                v2, w2, _ = check_k8s_escalation(model, source_subjs, tmp)
                if not v2:
                    break
                c2 = minimize_k8s_witness(model, source_subjs, w2)
                for x in c2:
                    freq[x] += 1
                tmp.update(c2)
            pick = max(freq.keys(), key=lambda c: (freq[c] / weights[c], -weights[c]))
        elif mode == "rule_only":
            cands = [c for c in core if c[0] == "RULE"] or list(core)
            pick = min(cands, key=lambda c: (weights[c], c))
        elif mode == "binding_only":
            cands = [c for c in core if c[0] in ("BIND_REVOKE", "BIND_SCOPE")] or list(core)
            pick = min(cands, key=lambda c: (weights[c], c))
        elif mode == "no_scope_down":
            cands = [c for c in core if c[0] != "BIND_SCOPE"] or list(core)
            pick = min(cands, key=lambda c: (weights[c], c))
        removed.add(pick)
    for c in sorted(list(removed), key=lambda x: -weights[x]):
        v, _, _ = check_k8s_escalation(model, source_subjs, removed - {c})
        if not v:
            removed.remove(c)
    return sum(weights[c] for c in removed), removed

if __name__ == "__main__":
    yaml_files = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "k8s_charts", "rendered", "*.yaml")))
    parsed = []
    print(f"Found {len(yaml_files)} rendered Helm charts:")
    for yf in yaml_files:
        cname = os.path.basename(yf).replace(".yaml", "")
        pc = parse_chart_yaml(yf, cname, cname)
        m = build_cluster_model([pc])
        v, wit, desc = check_k8s_escalation(m, sorted(m["all_subjs"]), set())
        print(f"  {cname:25s}: roles={len(pc['roles']):2d} bindings={len(pc['bindings']):2d} sas={len(pc['sas']):2d} grants={len(m['grants']):3d} esc={v} {desc[2] if desc else ''}")
        if len(pc["bindings"]) > 0:
            parsed.append(pc)

    rng = random.Random(20261229)
    shared_pools = ["platform", "observability", "ci-cd", "kube-system"]
    gaps = defaultdict(list)
    times, cuts_l = [], []
    n_inst = 0
    for idx in range(25):
        k = rng.randint(4, min(8, len(parsed)))
        chosen = rng.sample(parsed, k)
        ns_map = {}
        for pc in chosen:
            if rng.random() < 0.65:
                ns_map[pc["chart"]] = rng.choice(shared_pools[:2])
        m = build_cluster_model(chosen, ns_map)
        sources = sorted(m["all_subjs"])
        v, _, _ = check_k8s_escalation(m, sources, set())
        if not v:
            continue
        n_inst += 1
        opt_val, opt_sol, n_cuts, n_it, dt = solve_k8s_exact_cegli(m, sources)
        times.append(dt)
        cuts_l.append(n_cuts)
        for mode in ("min_weight", "multi_witness_freq", "rule_only", "binding_only", "no_scope_down"):
            gv, _ = solve_k8s_greedy(m, sources, mode=mode)
            gap = (gv - opt_val) / opt_val * 100.0 if opt_val > 0 else 0.0
            gaps[mode].append(gap)
    print(f"\n=== REAL CNCF MULTI-CHART K8S CLUSTERS (n={n_inst}) ===")
    if n_inst > 0:
        print(f"  CEGLI Exact: med_time={statistics.median(times):.2f} ms, max_time={max(times):.2f} ms, med_cuts={statistics.median(cuts_l):.1f}")
        for mode, gl in gaps.items():
            nz = sum(1 for x in gl if x > 1e-6)
            print(f"  Baseline[{mode:18s}]: mean_gap={statistics.mean(gl):6.2f}%, p90_gap={np.percentile(gl,90):6.2f}%, max_gap={max(gl):6.2f}%, subopt={nz}/{len(gl)}")
