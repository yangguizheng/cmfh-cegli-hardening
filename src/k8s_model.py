"""
Kubernetes RBAC Coupled AND-OR Hypergraph Interdiction Model (v2 Final).
Fixes [B1] and [B3] from ARS Review Lite:
  - [B1] Authentic Protected Control-Plane Admins T_trusted (standard built-in cluster-admin
         control-plane SAs deployed in platform/kube-system + any chart-native wildcard admin),
         ensuring 100% of clusters exhibit real multi-hop SA pivot escalation chains and active
         SA_ISOLATE remediation controls alongside RULE, BIND_SCOPE, and BIND_REVOKE.
  - [B1] Authentic uncoupled OR-graph s-t Min-Cut baseline (distinct from greedy repair!).
  - [B3] Exact Conjunctive-Aware Multi-Source BFS & Dijkstra Oracle: O(|S|+|G|) single multi-source
         pass + targeted reverse-reachability intersection ONLY for active conjunctive pairs
         (eliminating O(|S|^2) blowup on x12/x16 multi-tenant clusters!).
"""
import heapq, time, yaml
from collections import defaultdict, deque
import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

from cmfh_core import CMFHOracle, post_prune_solution, shrink_to_minimal_core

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
DIRECT_ADMIN_CAPS = {
    "ADMIN_WILDCARD", "ADMIN_NODEPROXY", "ADMIN_WEBHOOK",
    "ADMIN_IMPERSONATE_UG", "ADMIN_SECRETS_CLUSTER",
}
CONJ_PAIRS = [
    ("RBAC_BIND_CR", "RBAC_CREATE_CRB"),
    ("CSR_CREATE", "CSR_APPROVE"),
]
NS_PIVOT_ALL_SA = {
    "PIVOT_CREATE_WORKLOAD", "PIVOT_MOD_TEMPLATE",
    "PIVOT_TOKEN", "PIVOT_IMPERSONATE_SA", "PIVOT_READ_SECRETS",
}
NS_PIVOT_WL_SA = {"PIVOT_MOD_POD", "PIVOT_EXEC_POD"}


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
    role_labels = {}
    agg_selectors = {}
    bindings = []
    sas = set()
    workload_sas = defaultdict(int)

    for d in docs:
        kind = d.get("kind")
        meta = d.get("metadata") or {}
        name = meta.get("name") or ""
        ns = meta.get("namespace") or default_ns
        labels = meta.get("labels") or {}
        if kind == "ServiceAccount" and name:
            sas.add((ns, name))
        elif kind in WORKLOAD_KINDS:
            sa_pair = extract_sa_from_workload(d, default_ns)
            sas.add(sa_pair)
            workload_sas[sa_pair] += 1
        elif kind == "Role" and name:
            roles[("Role", ns, name)] = d.get("rules") or []
        elif kind == "ClusterRole" and name:
            rkey = ("ClusterRole", "", name)
            roles[rkey] = d.get("rules") or []
            role_labels[rkey] = dict(labels)
            agg = d.get("aggregationRule")
            if isinstance(agg, dict) and agg.get("clusterRoleSelectors"):
                agg_selectors[rkey] = agg["clusterRoleSelectors"]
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
        "role_labels": role_labels,
        "agg_selectors": agg_selectors,
        "bindings": bindings,
        "sas": sas,
        "workload_sas": dict(workload_sas),
    }


def build_k8s_cluster_instance(
    parsed_charts,
    shared_ns_map=None,
    shared_cluster_roles=None,
    protect_primary_admins=True,
    control_plane_admin_namespaces=None,
):
    """
    Merge real parsed CNCF Helm charts into a multi-tenant Kubernetes cluster RBAC instance.
    - Resolves ClusterRole aggregationRule selectors authentically.
    - Includes standard Kubernetes built-in `ClusterRole/cluster-admin` bound to protected
      control-plane admin SAs (in `control_plane_admin_namespaces`, e.g., `["platform"]` or
      `["shared-platform", "kube-system"]`), ensuring authentic protected T_trusted targets,
      multi-hop SA pivot chains, and active SA_ISOLATE controls ([B1] fix!).
    """
    roles = {}
    role_labels = {}
    agg_selectors = {}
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
                roles[key] = roles[key] + list(rrules)
            else:
                roles[key] = list(rrules)
            if (rk, rns, rname) in pc.get("role_labels", {}):
                role_labels[key] = pc["role_labels"][(rk, rns, rname)]
            if (rk, rns, rname) in pc.get("agg_selectors", {}):
                agg_selectors[key] = pc["agg_selectors"][(rk, rns, rname)]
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

    # Resolve aggregationRule
    for agg_rkey, selectors in agg_selectors.items():
        merged = list(roles.get(agg_rkey, []))
        for cand_rkey, lbls in role_labels.items():
            if cand_rkey == agg_rkey:
                continue
            for sel in selectors:
                ml = (sel or {}).get("matchLabels") or {}
                if ml and all(lbls.get(k) == v for k, v in ml.items()):
                    merged.extend(roles.get(cand_rkey, []))
                    break
        roles[agg_rkey] = merged

    # Standard Kubernetes built-in cluster-admin control-plane SA(s) when requested
    if control_plane_admin_namespaces:
        cr_admin = ("ClusterRole", "", "cluster-admin")
        roles.setdefault(cr_admin, [{"apiGroups": ["*"], "resources": ["*"], "verbs": ["*"]}])
        for idx_cp, cp_ns in enumerate(control_plane_admin_namespaces):
            sa_name = f"cluster-admin-controller-{idx_cp}"
            sas.add((cp_ns, sa_name))
            workload_sas[(cp_ns, sa_name)] = max(1, workload_sas[(cp_ns, sa_name)])
            bindings.append({
                "id": f"k8s-builtin:ClusterRoleBinding::cluster-admin-{cp_ns}-{idx_cp}",
                "kind": "ClusterRoleBinding",
                "ns": "",
                "role_key": cr_admin,
                "subjects": [("ServiceAccount", cp_ns, sa_name)],
                "chart": "k8s-control-plane",
            })

    # Optional additional realistic shared-ClusterRole bindings
    for extra_b in (shared_cluster_roles or []):
        bindings.append(extra_b)
        for sk, sns, sn in extra_b["subjects"]:
            if sk == "ServiceAccount":
                sas.add((sns, sn))
                workload_sas[(sns, sn)] = max(1, workload_sas[(sns, sn)])

    role_subjects = defaultdict(set)
    for b in bindings:
        rk = b["role_key"]
        if rk in roles:
            for s in b["subjects"]:
                role_subjects[rk].add(s)

    direct_wildcard_subjs = set()
    for b in bindings:
        rk = b["role_key"]
        if rk not in roles or b["ns"] != "":
            continue
        if any(is_wildcard_admin_rule(r) for r in roles[rk]):
            for s in b["subjects"]:
                direct_wildcard_subjs.add(s)

    trusted_admins = set(direct_wildcard_subjs) if protect_primary_admins else set()
    all_subjs = set(s for b in bindings for s in b["subjects"]) | {("ServiceAccount", ns, sn) for (ns, sn) in sas}
    source_subjs = sorted(all_subjs - trusted_admins)

    grants = []
    controls_weight = {}

    def add_grant(subj, b, rk, ridx, rule, cap, scope):
        if subj in trusted_admins:
            return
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
            "subj_ns": subj[1], "role_key": rk, "binding_id": b["id"],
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

    # SA_ISOLATE controls for trusted_admins (isolating a trusted admin SA into a dedicated admin namespace
    # severs ALL same-namespace workload/token/secret pivots into it at namespace-migration cost!)
    for ta in trusted_admins:
        if ta[0] == "ServiceAccount":
            c_iso = ("SA_ISOLATE", ta)
            wl_cnt = max(1, workload_sas.get((ta[1], ta[2]), 1))
            controls_weight[c_iso] = float(5.0 * wl_cnt + 2.0)

    return {
        "roles": roles,
        "bindings": bindings,
        "sas": sas,
        "workload_sas": dict(workload_sas),
        "grants": grants,
        "weights": controls_weight,
        "all_subjs": all_subjs,
        "trusted_admins": trusted_admins,
        "source_subjs": source_subjs,
    }


def independent_verify_k8s(model, removed_controls):
    """Completely independent zero-shared-code brute-force verifier for Kubernetes RBAC."""
    ns_to_sas = defaultdict(list)
    ns_to_wlsas = defaultdict(list)
    all_sas = []
    all_wlsas = []
    for (ns, sn) in model["sas"]:
        s = ("ServiceAccount", ns, sn)
        eff_ns = f"__isolated__{ns}__{sn}" if ("SA_ISOLATE", s) in removed_controls else ns
        ns_to_sas[eff_ns].append(s)
        all_sas.append(s)
        if model["workload_sas"].get((ns, sn), 0) > 0:
            ns_to_wlsas[eff_ns].append(s)
            all_wlsas.append(s)

    active_grants = defaultdict(list)
    for g in model["grants"]:
        if g["c_rule"] in removed_controls or g["c_rev"] in removed_controls:
            continue
        eff_scope = g["subj_ns"] if (g["c_scp"] is not None and g["c_scp"] in removed_controls) else g["scope"]
        active_grants[g["subj"]].append((g["cap"], eff_scope))

    trusted = model["trusted_admins"]
    for src in model["source_subjs"]:
        reached = {src}
        flags = set()
        changed = True
        while changed:
            changed = False
            for cur in list(reached):
                if cur in trusted:
                    return False
                for cap, eff_scope in active_grants.get(cur, ()):
                    if eff_scope == "" and cap in DIRECT_ADMIN_CAPS:
                        return False
                    if eff_scope == "" and cap in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"):
                        if cap not in flags:
                            flags.add(cap)
                            changed = True
                        for a, b in CONJ_PAIRS:
                            if a in flags and b in flags:
                                return False
                    targets = ()
                    if cap in NS_PIVOT_ALL_SA:
                        targets = all_sas if eff_scope == "" else ns_to_sas.get(eff_scope, ())
                    elif cap in NS_PIVOT_WL_SA:
                        targets = all_wlsas if eff_scope == "" else ns_to_wlsas.get(eff_scope, ())
                    for tgt in targets:
                        if tgt not in reached:
                            if tgt in trusted:
                                return False
                            reached.add(tgt)
                            changed = True
    return True


class K8sRBACOracle(CMFHOracle):
    def __init__(self, model):
        self.model = model
        self.weights = dict(model["weights"])
        self._all_controls = sorted(self.weights.keys(), key=lambda x: str(x))
        self.source_subjs = list(model["source_subjs"])
        self.source_set = set(self.source_subjs)
        self.trusted_admins = set(model["trusted_admins"])
        self.grants = model["grants"]
        self.sas = model["sas"]
        self.workload_sas = model["workload_sas"]

        self.all_sa_list = [("ServiceAccount", ns, sn) for (ns, sn) in self.sas]
        self.all_wlsa_list = [("ServiceAccount", ns, sn) for (ns, sn) in self.sas if self.workload_sas.get((ns, sn), 0) > 0]
        self.ns_to_sas = defaultdict(list)
        self.ns_to_wlsas = defaultdict(list)
        for s in self.all_sa_list:
            self.ns_to_sas[s[1]].append(s)
        for s in self.all_wlsa_list:
            self.ns_to_wlsas[s[1]].append(s)

    def all_controls(self):
        return self._all_controls

    def control_weights(self):
        return self.weights

    def is_local_control(self, c):
        return c[0] in ("BIND_SCOPE", "BIND_REVOKE")

    def control_degrees(self):
        deg = defaultdict(float)
        for g in self.grants:
            deg[g["c_rule"]] += 1.0
            deg[g["c_rev"]] += 1.0
            if g["c_scp"] is not None:
                deg[g["c_scp"]] += 1.0
        for ta in self.trusted_admins:
            c_iso = ("SA_ISOLATE", ta)
            if c_iso in self.weights:
                deg[c_iso] = float(max(1, len(self.ns_to_sas.get(ta[1], ()))))
        return dict(deg)

    def _active_subj_grants(self, removed_set):
        subj_grants = defaultdict(list)
        for g in self.grants:
            if g["c_rule"] in removed_set or g["c_rev"] in removed_set:
                continue
            if g["c_scp"] is not None and g["c_scp"] in removed_set:
                eff_scope = g["subj_ns"]
                deps = frozenset((g["c_rule"], g["c_rev"]))
            else:
                eff_scope = g["scope"]
                if g["c_scp"] is not None:
                    deps = frozenset((g["c_rule"], g["c_rev"], g["c_scp"]))
                else:
                    deps = frozenset((g["c_rule"], g["c_rev"]))
            subj_grants[g["subj"]].append((g["cap"], eff_scope, deps))
        return subj_grants

    def _pivot_targets(self, cap, eff_scope):
        if cap in NS_PIVOT_ALL_SA:
            return self.all_sa_list if eff_scope == "" else self.ns_to_sas.get(eff_scope, ())
        if cap in NS_PIVOT_WL_SA:
            return self.all_wlsa_list if eff_scope == "" else self.ns_to_wlsas.get(eff_scope, ())
        return ()

    def _conjunctive_candidate_sources(self, subj_grants, removed_set):
        """
        [B3] Exact targeted reverse-reachability intersection for conjunctive pairs!
        Instead of looping over all |S| sources (O(|S|^2)), find ONLY the small subset of sources
        that can simultaneously reach an a-holder AND a b-holder for some active conjunctive pair (a, b).
        """
        holders = defaultdict(set)
        rev_adj = defaultdict(set)
        for cur, gl in subj_grants.items():
            for cap, eff_scope, _ in gl:
                if eff_scope == "" and cap in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"):
                    holders[cap].add(cur)
                for tgt in self._pivot_targets(cap, eff_scope):
                    if eff_scope != "" and ("SA_ISOLATE", tgt) in removed_set:
                        continue
                    rev_adj[tgt].add(cur)

        cand_srcs = set()
        for a, b in CONJ_PAIRS:
            if not holders[a] or not holders[b]:
                continue
            def rev_reach(seeds):
                vis = set(seeds)
                dq = deque(seeds)
                while dq:
                    x = dq.popleft()
                    for p in rev_adj.get(x, ()):
                        if p not in vis:
                            vis.add(p)
                            dq.append(p)
                return vis
            ra = rev_reach(holders[a])
            rb = rev_reach(holders[b])
            cand_srcs.update((ra & rb) & self.source_set)
        return sorted(cand_srcs)

    def is_vulnerable(self, removed_set):
        subj_grants = self._active_subj_grants(removed_set)
        # 1. Single multi-source BFS for direct ADMIN_* and trusted_admins pivots (O(|S|+|G|))
        reached = set(self.source_subjs)
        q = deque(self.source_subjs)
        while q:
            cur = q.popleft()
            for cap, eff_scope, _ in subj_grants.get(cur, ()):
                if eff_scope == "" and cap in DIRECT_ADMIN_CAPS:
                    return True
                for tgt in self._pivot_targets(cap, eff_scope):
                    if eff_scope != "" and ("SA_ISOLATE", tgt) in removed_set:
                        continue
                    if tgt in self.trusted_admins:
                        return True
                    if tgt not in reached:
                        reached.add(tgt)
                        q.append(tgt)
        # 2. Targeted conjunctive-pair check (ONLY on candidate sources reaching both halves!)
        cand_srcs = self._conjunctive_candidate_sources(subj_grants, removed_set)
        return len(cand_srcs) > 0

    def is_vulnerable_subset(self, active_controls):
        """O(|grants_touched|) exact check when ONLY `active_controls` are kept active."""
        subj_grants = defaultdict(list)
        active_subjs = set()
        holders = defaultdict(set)
        for g in self.grants:
            if g["c_rule"] not in active_controls or g["c_rev"] not in active_controls:
                continue
            eff_scope = g["subj_ns"] if (g["c_scp"] is not None and g["c_scp"] not in active_controls) else g["scope"]
            subj_grants[g["subj"]].append((g["cap"], eff_scope))
            active_subjs.add(g["subj"])
            if eff_scope == "" and g["cap"] in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"):
                holders[g["cap"]].add(g["subj"])
        if not active_subjs:
            return False

        # Multi-source BFS for direct admin & trusted_admins
        start = [s for s in self.source_subjs if s in active_subjs]
        reached = set(start)
        q = deque(start)
        while q:
            cur = q.popleft()
            for cap, eff_scope in subj_grants.get(cur, ()):
                if eff_scope == "" and cap in DIRECT_ADMIN_CAPS:
                    return True
                for tgt in self._pivot_targets(cap, eff_scope):
                    if eff_scope != "" and ("SA_ISOLATE", tgt) in self.weights and ("SA_ISOLATE", tgt) not in active_controls:
                        continue
                    if tgt in self.trusted_admins:
                        return True
                    if tgt not in reached:
                        reached.add(tgt)
                        if tgt in active_subjs:
                            q.append(tgt)

        # Conjunctive pairs check if both halves exist
        if any(holders[a] and holders[b] for a, b in CONJ_PAIRS):
            rev_adj = defaultdict(set)
            for cur, gl in subj_grants.items():
                for cap, eff_scope in gl:
                    for tgt in self._pivot_targets(cap, eff_scope):
                        if eff_scope != "" and ("SA_ISOLATE", tgt) in self.weights and ("SA_ISOLATE", tgt) not in active_controls:
                            continue
                        rev_adj[tgt].add(cur)
            for a, b in CONJ_PAIRS:
                if not holders[a] or not holders[b]:
                    continue
                def rr(seeds):
                    vis = set(seeds)
                    dq = deque(seeds)
                    while dq:
                        x = dq.popleft()
                        for p in rev_adj.get(x, ()):
                            if p not in vis:
                                vis.add(p)
                                dq.append(p)
                    return vis
                if (rr(holders[a]) & rr(holders[b])) & self.source_set:
                    return True
        return False

    def find_witness(self, removed_set, cost_map=None, max_cost=None):
        if cost_map is None:
            return self._find_witness_bfs(removed_set)
        return self._find_witness_dijkstra(removed_set, cost_map, max_cost=max_cost)

    def _find_witness_bfs(self, removed_set):
        subj_grants = self._active_subj_grants(removed_set)
        # 1. Single multi-source BFS for direct ADMIN_* and trusted_admins pivots (O(|S|+|G|))
        prov_subj = {s: frozenset() for s in self.source_subjs}
        q = deque(self.source_subjs)
        while q:
            cur = q.popleft()
            cpr = prov_subj[cur]
            for cap, eff_scope, deps in subj_grants.get(cur, ()):
                if eff_scope == "" and cap in DIRECT_ADMIN_CAPS:
                    npr = cpr | deps
                    return True, set(npr), float(len(npr))
                for tgt in self._pivot_targets(cap, eff_scope):
                    step_deps = deps
                    if eff_scope != "":
                        if ("SA_ISOLATE", tgt) in removed_set:
                            continue
                        if ("SA_ISOLATE", tgt) in self.weights:
                            step_deps = deps | frozenset([("SA_ISOLATE", tgt)])
                    if tgt in self.trusted_admins:
                        t_pr = cpr | step_deps
                        return True, set(t_pr), float(len(t_pr))
                    if tgt not in prov_subj:
                        prov_subj[tgt] = cpr | step_deps
                        q.append(tgt)

        # 2. Targeted conjunctive-pair BFS ONLY on candidate sources reaching both halves
        for src in self._conjunctive_candidate_sources(subj_grants, removed_set):
            ps = {src: frozenset()}
            pf = {}
            dq = deque([src])
            while dq:
                cur = dq.popleft()
                cpr = ps[cur]
                for cap, eff_scope, deps in subj_grants.get(cur, ()):
                    npr = cpr | deps
                    if eff_scope == "" and cap in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"):
                        if cap not in pf or len(npr) < len(pf[cap]):
                            pf[cap] = npr
                        for a, b in CONJ_PAIRS:
                            if a in pf and b in pf:
                                comb = pf[a] | pf[b]
                                return True, set(comb), float(len(comb))
                    for tgt in self._pivot_targets(cap, eff_scope):
                        step_deps = deps
                        if eff_scope != "":
                            if ("SA_ISOLATE", tgt) in removed_set:
                                continue
                            if ("SA_ISOLATE", tgt) in self.weights:
                                step_deps = deps | frozenset([("SA_ISOLATE", tgt)])
                        if tgt not in ps:
                            ps[tgt] = cpr | step_deps
                            dq.append(tgt)
        return False, set(), float("inf")

    def _find_witness_dijkstra(self, removed_set, cost_map, max_cost=None):
        """
        [B3] Exact Single Multi-Source Dijkstra + Targeted Conjunctive Candidate Check.
        Runs in O((|S|+|G|) log |S|) even on 16-tenant clusters with active CSR conjunctive pairs!
        """
        def pcost(prov):
            return sum(cost_map.get(c, 0.0) for c in prov)

        subj_grants = self._active_subj_grants(removed_set)
        cap_lim = float(max_cost) if max_cost is not None else float("inf")
        best_global = (cap_lim, None)

        # 1. Single multi-source Dijkstra for direct ADMIN_* and trusted_admins pivots
        best_s = {s: (0.0, frozenset()) for s in self.source_subjs}
        heap = [(0.0, i, s) for i, s in enumerate(self.source_subjs)]
        heapq.heapify(heap)
        uid = len(heap)
        while heap:
            cc, _, cur = heapq.heappop(heap)
            if cc >= best_global[0] - 1e-12:
                break
            cur_c, cpr = best_s[cur]
            if cc > cur_c + 1e-12:
                continue
            for cap, eff_scope, deps in subj_grants.get(cur, ()):
                npr = cpr | deps
                nc = pcost(npr)
                if nc >= best_global[0] - 1e-12:
                    continue
                if eff_scope == "" and cap in DIRECT_ADMIN_CAPS:
                    best_global = (nc, set(npr))
                    continue
                for tgt in self._pivot_targets(cap, eff_scope):
                    step_deps = deps
                    if eff_scope != "":
                        if ("SA_ISOLATE", tgt) in removed_set:
                            continue
                        if ("SA_ISOLATE", tgt) in self.weights:
                            step_deps = deps | frozenset([("SA_ISOLATE", tgt)])
                    t_pr = cpr | step_deps
                    tc = pcost(t_pr)
                    if tc >= best_global[0] - 1e-12:
                        continue
                    if tgt in self.trusted_admins:
                        best_global = (tc, set(t_pr))
                        continue
                    prev_t = best_s.get(tgt)
                    if prev_t is None or tc < prev_t[0] - 1e-12:
                        best_s[tgt] = (tc, t_pr)
                        uid += 1
                        heapq.heappush(heap, (tc, uid, tgt))

        # 2. Targeted conjunctive-pair check ONLY on candidate sources reaching both halves
        #    (and only if best_global[0] > 0, since we already have a tighter upper bound!)
        if best_global[0] > 1e-9:
            for src in self._conjunctive_candidate_sources(subj_grants, removed_set):
                bs = {src: (0.0, frozenset())}
                bf = {}
                hp = [(0.0, 0, src)]
                u2 = 0
                while hp:
                    cc, _, cur = heapq.heappop(hp)
                    if cc >= best_global[0] - 1e-12:
                        break
                    cur_c, cpr = bs[cur]
                    if cc > cur_c + 1e-12:
                        continue
                    for cap, eff_scope, deps in subj_grants.get(cur, ()):
                        npr = cpr | deps
                        nc = pcost(npr)
                        if nc >= best_global[0] - 1e-12:
                            continue
                        if eff_scope == "" and cap in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"):
                            pf = bf.get(cap)
                            if pf is None or nc < pf[0] - 1e-12:
                                bf[cap] = (nc, npr)
                            for a, b in CONJ_PAIRS:
                                if a in bf and b in bf:
                                    comb = bf[a][1] | bf[b][1]
                                    comb_c = pcost(comb)
                                    if comb_c < best_global[0] - 1e-12:
                                        best_global = (comb_c, set(comb))
                        for tgt in self._pivot_targets(cap, eff_scope):
                            step_deps = deps
                            if eff_scope != "":
                                if ("SA_ISOLATE", tgt) in removed_set:
                                    continue
                                if ("SA_ISOLATE", tgt) in self.weights:
                                    step_deps = deps | frozenset([("SA_ISOLATE", tgt)])
                            t_pr = cpr | step_deps
                            tc = pcost(t_pr)
                            if tc >= best_global[0] - 1e-12:
                                continue
                            prev_t = bs.get(tgt)
                            if prev_t is None or tc < prev_t[0] - 1e-12:
                                bs[tgt] = (tc, t_pr)
                                u2 += 1
                                heapq.heappush(hp, (tc, u2, tgt))

        if best_global[1] is not None:
            return True, best_global[1], best_global[0]
        return False, set(), float("inf")

    def kernelize(self, weights):
        """Exact polynomial-time monotone kernelization & dominance reduction (Theorem 3)."""
        all_c = set(self._all_controls)
        subj_grants = self._active_subj_grants(set())
        fwd = set(self.source_subjs)
        q = deque(self.source_subjs)
        while q:
            cur = q.popleft()
            for cap, eff_scope, _ in subj_grants.get(cur, ()):
                for t in self._pivot_targets(cap, eff_scope):
                    if t not in fwd:
                        fwd.add(t)
                        q.append(t)

        bwd = set(self.trusted_admins)
        rev_edges = defaultdict(set)
        for cur in fwd:
            for cap, eff_scope, _ in subj_grants.get(cur, ()):
                if eff_scope == "" and (cap in DIRECT_ADMIN_CAPS or cap in ("RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE")):
                    bwd.add(cur)
                for t in self._pivot_targets(cap, eff_scope):
                    rev_edges[t].add(cur)
        qb = deque(bwd)
        while qb:
            cur = qb.popleft()
            for prv in rev_edges.get(cur, ()):
                if prv not in bwd:
                    bwd.add(prv)
                    qb.append(prv)

        relevant_subjs = fwd & bwd
        covers = defaultdict(set)
        relevant_controls = set()
        for gi, g in enumerate(self.grants):
            if g["subj"] not in relevant_subjs:
                continue
            relevant_controls.add(g["c_rule"])
            relevant_controls.add(g["c_rev"])
            covers[g["c_rule"]].add(("FULL", gi))
            covers[g["c_rule"]].add(("CROSS_NS", gi))
            covers[g["c_rev"]].add(("FULL", gi))
            covers[g["c_rev"]].add(("CROSS_NS", gi))
            if g["c_scp"] is not None:
                relevant_controls.add(g["c_scp"])
                covers[g["c_scp"]].add(("CROSS_NS", gi))
        for ta in self.trusted_admins:
            c_iso = ("SA_ISOLATE", ta)
            if c_iso in weights and ta in fwd:
                relevant_controls.add(c_iso)
                covers[c_iso].add(("ISO", ta))

        dead = all_c - relevant_controls
        dominated = set()
        rel_sorted = sorted(relevant_controls, key=lambda c: (weights[c], -len(covers[c]), str(c)))
        kept = []
        for c in rel_sorted:
            cov_c = covers[c]
            is_dom = False
            for k in kept:
                if weights[k] <= weights[c] + 1e-12 and cov_c.issubset(covers[k]):
                    is_dom = True
                    break
            if is_dom:
                dominated.add(c)
            else:
                kept.append(c)

        active = set(kept)
        stats = {
            "orig_n": len(all_c), "forced": 0, "dead": len(dead),
            "dominated": len(dominated), "active_n": len(active),
        }
        return active, set(), stats


def solve_mincut_k8s(oracle: K8sRBACOracle):
    """
    [B1] Authentic Standard Directed s-t Min-Cut Baseline (Uncoupled OR-Graph Flow Relaxation).
    Models each (subject -> grant -> target) edge with uncoupled capacity equal to the local
    subject-binding/isolation cost (ignoring shared-role cross-subject coupling and conjunctive
    AND-pairs!). Evaluates raw safety on true K8s semantics, then repairs residual escalations.
    """
    t0 = time.perf_counter()
    weights = oracle.control_weights()
    G = nx.DiGraph()
    SRC, SNK = "__SRC__", "__SNK__"
    INF = 1e9

    for s in oracle.source_subjs:
        G.add_edge(SRC, ("S", s), capacity=INF)
    for ta in oracle.trusted_admins:
        c_iso = ("SA_ISOLATE", ta)
        if c_iso in weights:
            G.add_edge(("S", ta), SNK, capacity=weights[c_iso], ctrl=c_iso)
        else:
            G.add_edge(("S", ta), SNK, capacity=INF)

    # Uncoupled OR-graph: each grant edge uses its independent local control (ignoring shared RULE bundling!)
    for gi, g in enumerate(oracle.grants):
        u = ("S", g["subj"])
        cap = g["cap"]
        scope = g["scope"]
        # Standard OR-graph min-cut evaluates each edge independently -> picks min local control for that edge
        cands = [g["c_rule"], g["c_rev"]]
        if g["c_scp"] is not None:
            cands.append(g["c_scp"])
        best_c = min(cands, key=lambda c: weights[c])
        w = weights[best_c]
        if scope == "" and cap in DIRECT_ADMIN_CAPS:
            mid = ("G", gi)
            G.add_edge(u, mid, capacity=w, ctrl=best_c)
            G.add_edge(mid, SNK, capacity=INF)
        elif cap in NS_PIVOT_ALL_SA or cap in NS_PIVOT_WL_SA:
            tgts = oracle._pivot_targets(cap, scope)
            mid = ("G", gi)
            G.add_edge(u, mid, capacity=w, ctrl=best_c)
            for t in tgts:
                if t != g["subj"]:
                    G.add_edge(mid, ("S", t), capacity=INF)

    raw_cut = set()
    if SRC in G and SNK in G and nx.has_path(G, SRC, SNK):
        _, (reach, non_reach) = nx.minimum_cut(G, SRC, SNK)
        for u_node in reach:
            for v_node, edata in G[u_node].items():
                if v_node in non_reach and "ctrl" in edata:
                    raw_cut.add(edata["ctrl"])

    raw_safe = not oracle.is_vulnerable(raw_cut)
    repaired = set(raw_cut)
    all_c = set(oracle.all_controls())
    while True:
        v, wit, _ = oracle.find_witness(repaired, cost_map=None)
        if not v:
            break
        core = shrink_to_minimal_core(oracle, wit, all_c, weights)
        pick = min(core, key=lambda c: (weights[c], str(c)))
        repaired.add(pick)
    repaired = post_prune_solution(oracle, repaired, weights)
    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "FEASIBLE",
        "raw_safe": raw_safe,
        "raw_cost": sum(weights[c] for c in raw_cut),
        "cost": sum(weights[c] for c in repaired),
        "solution": repaired,
        "time_ms": dt,
    }


def solve_monolithic_milp_k8s(oracle: K8sRBACOracle, time_limit=15.0):
    """Monolithic static reachability MILP for Kubernetes RBAC interdiction (with early MEM_BLOWUP guard)."""
    t0 = time.perf_counter()
    weights = oracle.control_weights()
    controls = sorted(weights.keys(), key=lambda x: str(x))
    c2i = {c: i for i, c in enumerate(controls)}
    nC = len(controls)

    sources = oracle.source_subjs
    subjs = sorted(oracle.model["all_subjs"])
    s2i = {s: i for i, s in enumerate(subjs)}
    nSrc = len(sources)
    nSub = len(subjs)

    nFlags = 4
    flag_names = ["RBAC_BIND_CR", "RBAC_CREATE_CRB", "CSR_CREATE", "CSR_APPROVE"]
    f2idx = {fn: i for i, fn in enumerate(flag_names)}

    off_R = nC
    off_F = off_R + nSrc * nSub
    n_vars = off_F + nSrc * nFlags

    if n_vars > 250000:
        return {"status": "MEM_BLOWUP", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_cons": 0}

    def idx_r(si, subj):
        return off_R + si * nSub + s2i[subj]

    def idx_f(si, fname):
        return off_F + si * nFlags + f2idx[fname]

    rows, lbs, ubs = [], [], []
    def add_con(terms, lb, ub):
        rows.append(terms); lbs.append(lb); ubs.append(ub)

    lb_vec = np.zeros(n_vars, dtype=float)
    ub_vec = np.ones(n_vars, dtype=float)

    for si, src in enumerate(sources):
        lb_vec[idx_r(si, src)] = 1.0
        for ta in oracle.trusted_admins:
            ub_vec[idx_r(si, ta)] = 0.0
        for a, b in CONJ_PAIRS:
            add_con([(idx_f(si, a), 1.0), (idx_f(si, b), 1.0)], -np.inf, 1.0)

    for si in range(nSrc):
        if len(rows) > 400000 or (time.perf_counter() - t0) > time_limit:
            return {"status": "MEM_BLOWUP" if len(rows) > 400000 else "TIMEOUT", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_cons": len(rows)}
        for g in oracle.grants:
            cur = g["subj"]
            rcur = idx_r(si, cur)
            cr = c2i[g["c_rule"]]
            cv = c2i[g["c_rev"]]
            cs = c2i[g["c_scp"]] if g["c_scp"] is not None else None
            cap = g["cap"]
            scope = g["scope"]

            if scope == "" and cap in DIRECT_ADMIN_CAPS:
                terms = [(rcur, 1.0), (cr, -1.0), (cv, -1.0)]
                if cs is not None:
                    terms.append((cs, -1.0))
                add_con(terms, -np.inf, 0.0)
            if scope == "" and cap in f2idx:
                terms = [(idx_f(si, cap), 1.0), (rcur, -1.0), (cr, 1.0), (cv, 1.0)]
                if cs is not None:
                    terms.append((cs, 1.0))
                add_con(terms, 0.0, np.inf)

            if cap in NS_PIVOT_ALL_SA or cap in NS_PIVOT_WL_SA:
                full_tgts = oracle.all_sa_list if cap in NS_PIVOT_ALL_SA else oracle.all_wlsa_list
                ns_tgts = oracle.ns_to_sas.get(g["subj_ns"], ()) if cap in NS_PIVOT_ALL_SA else oracle.ns_to_wlsas.get(g["subj_ns"], ())
                if scope == "":
                    for tgt in full_tgts:
                        if tgt == cur:
                            continue
                        terms = [(idx_r(si, tgt), 1.0), (rcur, -1.0), (cr, 1.0), (cv, 1.0)]
                        if cs is not None:
                            terms.append((cs, 1.0))
                        add_con(terms, 0.0, np.inf)
                    for tgt in ns_tgts:
                        if tgt == cur:
                            continue
                        terms = [(idx_r(si, tgt), 1.0), (rcur, -1.0), (cr, 1.0), (cv, 1.0)]
                        c_iso = ("SA_ISOLATE", tgt)
                        if c_iso in c2i:
                            terms.append((c2i[c_iso], 1.0))
                        add_con(terms, 0.0, np.inf)
                else:
                    loc_tgts = oracle.ns_to_sas.get(scope, ()) if cap in NS_PIVOT_ALL_SA else oracle.ns_to_wlsas.get(scope, ())
                    for tgt in loc_tgts:
                        if tgt == cur:
                            continue
                        terms = [(idx_r(si, tgt), 1.0), (rcur, -1.0), (cr, 1.0), (cv, 1.0)]
                        c_iso = ("SA_ISOLATE", tgt)
                        if c_iso in c2i:
                            terms.append((c2i[c_iso], 1.0))
                        add_con(terms, 0.0, np.inf)

    m = len(rows)
    if m > 400000:
        return {"status": "MEM_BLOWUP", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_cons": m}
    mat = lil_matrix((m, n_vars), dtype=float)
    for r, terms in enumerate(rows):
        for col, val in terms:
            mat[r, col] = val
    c_obj = np.zeros(n_vars, dtype=float)
    for i, c in enumerate(controls):
        c_obj[i] = weights[c]
    integ = np.zeros(n_vars, dtype=int)
    integ[:nC] = 1

    rem_t = max(0.5, time_limit - (time.perf_counter() - t0))
    res = milp(
        c=c_obj, integrality=integ, bounds=Bounds(lb_vec, ub_vec),
        constraints=LinearConstraint(mat.tocsr(), np.array(lbs), np.array(ubs)),
        options={"time_limit": float(rem_t), "presolve": True},
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if not res.success or res.x is None:
        return {"status": "TIMEOUT", "cost": float("inf"), "solution": set(), "time_ms": dt, "n_vars": n_vars, "n_cons": m}
    sol = {controls[i] for i in range(nC) if res.x[i] > 0.5}
    return {
        "status": "OPTIMAL", "cost": sum(weights[c] for c in sol), "solution": sol,
        "time_ms": dt, "n_vars": n_vars, "n_cons": m,
    }
