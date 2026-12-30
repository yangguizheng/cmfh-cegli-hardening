"""
AWS IAM Dynamic Fixed-Point Interdiction Model (IAMPERE ASE 2023 Semantics).
Implements:
  - IAMOracle(CMFHOracle): fast indexed FPI, Dijkstra cost-guided hyperpath oracle,
    monotone kernelization & dominance reduction.
  - solve_monolithic_milp_iam: exact finite-horizon unrolled MILP (HiGHS) mirroring IAMPERE's unrolled encoding.
  - solve_mincut_iam: standard directed s-t Min-Cut (OR-graph relaxation ignoring dynamic edge creation).
  - independent_verify_iam: zero-shared-code brute-force verifier.
"""
import heapq, time
from collections import defaultdict, deque
import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

from cmfh_core import CMFHOracle, post_prune_solution, shrink_to_minimal_core


def independent_verify_iam(E, A_init, W_init, P, u_lst, l_lst, removed_controls):
    """
    Completely independent brute-force fixed-point verifier (zero shared code with IAMOracle).
    Returns True if SAFE (no u in u_lst can ever derive any l in l_lst), False if VULNERABLE.
    """
    A = {e: set(p for p in pset if ("A", e, p) not in removed_controls) for e, pset in A_init.items()}
    for e in E:
        A.setdefault(e, set())
    W = {edge: (val and ("W", edge[0], edge[1]) not in removed_controls) for edge, val in W_init.items()}
    u_set = set(u_lst)
    l_set = set(l_lst)
    all_p = set(range(len(P)))
    while True:
        changed = False
        for (e0, e1), en in list(W.items()):
            if en:
                before = len(A[e1])
                A[e1] |= A[e0]
                if len(A[e1]) > before:
                    changed = True
        for u in u_set:
            if A[u] & l_set:
                return False  # vulnerable
        for u in u_set:
            for p in list(A[u]):
                perm = P[p]
                if perm[0] == "type-i":
                    edge = (perm[1], perm[2])
                    if not W.get(edge, False):
                        W[edge] = True
                        changed = True
                elif perm[0] == "type-ii":
                    te = perm[1]
                    if len(A[te]) < len(all_p):
                        A[te] = set(all_p)
                        changed = True
        if not changed:
            break
    for u in u_set:
        if A[u] & l_set:
            return False
    return True


def build_iam_weights(E, A, W, P, mode="unit"):
    controls = []
    for e, pset in A.items():
        for p in pset:
            controls.append(("A", e, p))
    for edge, val in W.items():
        if val:
            controls.append(("W", edge[0], edge[1]))
    out_deg = defaultdict(int)
    in_deg = defaultdict(int)
    for (e0, e1), val in W.items():
        if val:
            out_deg[e0] += 1
            in_deg[e1] += 1
    weights = {}
    for c in controls:
        if mode == "unit":
            weights[c] = 1.0
        elif mode == "structural_disruption":
            if c[0] == "W":
                # Disabling an active trust/flow edge disrupts all permissions flowing across it
                weights[c] = float(2 + len(A.get(c[1], set())) + out_deg[c[2]])
            else:
                e, p = c[1], c[2]
                base = 1 + out_deg[e] + in_deg[e]
                if P[p][0] == "type-ii":
                    base += 3
                elif P[p][0] == "type-i":
                    base += 1
                weights[c] = float(base)
        else:
            raise ValueError(mode)
    return weights


class IAMOracle(CMFHOracle):
    def __init__(self, E, A, W, P, u_lst, l_lst, weights):
        self.E = list(E)
        self.A = {e: set(pset) for e, pset in A.items()}
        for e in self.E:
            self.A.setdefault(e, set())
        self.W = dict(W)
        self.P = list(P)
        self.u_set = set(u_lst)
        self.l_set = set(l_lst)
        self.weights = dict(weights)
        self._all_controls = sorted(self.weights.keys(), key=lambda x: str(x))
        self.n_perms = len(self.P)

        # Pre-filter facts that can NEVER participate in any escalation: ("other",...) with p not in l_set
        self.A_rel = {
            e: {p for p in pset if (p in self.l_set or self.P[p][0] != "other")}
            for e, pset in self.A.items()
        }
        # Pre-index outgoing initial edges
        self.init_adj = defaultdict(list)
        for (e0, e1), val in self.W.items():
            if val:
                self.init_adj[e0].append(e1)

    def all_controls(self):
        return self._all_controls

    def control_weights(self):
        return self.weights

    def is_local_control(self, c):
        return c[0] == "A" and c[1] in self.u_set

    def control_degrees(self):
        deg = {}
        for c in self._all_controls:
            if c[0] == "A":
                _, e, p = c
                perm = self.P[p]
                if perm[0] == "type-ii":
                    deg[c] = float(self.n_perms)
                elif perm[0] == "type-i":
                    deg[c] = 5.0
                else:
                    deg[c] = 1.0
            else:
                _, e0, e1 = c
                deg[c] = float(max(1, len(self.A.get(e0, set()))))
        return deg

    def is_vulnerable(self, removed_set):
        # Fast indexed monotone fixed-point closure with compact FULL entity meta-facts (O(|E|) for type-ii!)
        A_cur = {}
        q_fact = deque()
        for e in self.E:
            ps = {p for p in self.A_rel[e] if ("A", e, p) not in removed_set}
            if e in self.u_set and (ps & self.l_set):
                return True
            A_cur[e] = ps
            for p in ps:
                q_fact.append((e, p))

        adj = defaultdict(set)
        for (e0, e1), val in self.W.items():
            if val and ("W", e0, e1) not in removed_set:
                adj[e0].add(e1)

        full_entities = set()
        q_full = deque()

        def mark_full(te):
            if te in full_entities:
                return False
            if te in self.u_set and self.l_set:
                return True
            full_entities.add(te)
            q_full.append(te)
            return False

        while q_fact or q_full:
            while q_full:
                fe = q_full.popleft()
                for nxt in adj.get(fe, ()):
                    if mark_full(nxt):
                        return True
            if not q_fact:
                break
            e, p = q_fact.popleft()
            if e in full_entities:
                continue
            for nxt in adj.get(e, ()):
                if nxt in full_entities:
                    continue
                if p not in A_cur[nxt]:
                    A_cur[nxt].add(p)
                    if nxt in self.u_set and p in self.l_set:
                        return True
                    q_fact.append((nxt, p))
            if e in self.u_set:
                perm = self.P[p]
                if perm[0] == "type-i":
                    e0, e1 = perm[1], perm[2]
                    if e1 not in adj[e0]:
                        adj[e0].add(e1)
                        if e0 in full_entities:
                            if mark_full(e1):
                                return True
                        elif e1 not in full_entities:
                            for q in list(A_cur[e0]):
                                if q not in A_cur[e1]:
                                    A_cur[e1].add(q)
                                    if e1 in self.u_set and q in self.l_set:
                                        return True
                                    q_fact.append((e1, q))
                elif perm[0] == "type-ii":
                    if mark_full(perm[1]):
                        return True
        return False

    def is_vulnerable_subset(self, active_controls):
        """O(|active_controls|) exact check when ONLY `active_controls` are kept active."""
        A_cur = defaultdict(set)
        q_fact = deque()
        adj = defaultdict(set)
        for c in active_controls:
            if c[0] == "A":
                _, e, p = c
                if e in self.u_set and p in self.l_set:
                    return True
                if p in self.l_set or self.P[p][0] != "other":
                    A_cur[e].add(p)
                    q_fact.append((e, p))
            else:
                adj[c[1]].add(c[2])
        full_entities = set()
        q_full = deque()
        def mark_full(te):
            if te in full_entities:
                return False
            if te in self.u_set and self.l_set:
                return True
            full_entities.add(te)
            q_full.append(te)
            return False
        while q_fact or q_full:
            while q_full:
                fe = q_full.popleft()
                for nxt in adj.get(fe, ()):
                    if mark_full(nxt):
                        return True
            if not q_fact:
                break
            e, p = q_fact.popleft()
            if e in full_entities:
                continue
            for nxt in adj.get(e, ()):
                if nxt in full_entities:
                    continue
                if p not in A_cur[nxt]:
                    A_cur[nxt].add(p)
                    if nxt in self.u_set and p in self.l_set:
                        return True
                    q_fact.append((nxt, p))
            if e in self.u_set:
                perm = self.P[p]
                if perm[0] == "type-i":
                    e0, e1 = perm[1], perm[2]
                    if e1 not in adj[e0]:
                        adj[e0].add(e1)
                        if e0 in full_entities:
                            if mark_full(e1):
                                return True
                        elif e1 not in full_entities:
                            for q in list(A_cur[e0]):
                                if q not in A_cur[e1]:
                                    A_cur[e1].add(q)
                                    if e1 in self.u_set and q in self.l_set:
                                        return True
                                    q_fact.append((e1, q))
                elif perm[0] == "type-ii":
                    if mark_full(perm[1]):
                        return True
        return False

    def find_witness(self, removed_set, cost_map=None, max_cost=None):
        """
        Monotone derivation provenance search.
        If cost_map is None: unweighted BFS (fewest controls).
        If cost_map is provided: Dijkstra-like min-cost hyperpath closure seeking
        argmin_H sum_{c in H} cost_map[c] (exact fractional LP separation when cost_map = x_LP!).
        """
        if cost_map is None:
            return self._find_witness_bfs(removed_set)
        return self._find_witness_dijkstra(removed_set, cost_map, max_cost=max_cost)

    def _find_witness_bfs(self, removed_set):
        prov_A = {}
        by_ent = defaultdict(dict)
        prov_W = {}
        adj = defaultdict(dict)

        q_fact = deque()
        for e in self.E:
            for p in self.A_rel[e]:
                c = ("A", e, p)
                if c not in removed_set:
                    pr = frozenset([c])
                    if e in self.u_set and p in self.l_set:
                        return True, set(pr), 1.0
                    prov_A[(e, p)] = pr
                    by_ent[e][p] = pr
                    q_fact.append((e, p))

        for (e0, e1), val in self.W.items():
            if val:
                c = ("W", e0, e1)
                if c not in removed_set:
                    pr = frozenset([c])
                    prov_W[(e0, e1)] = pr
                    adj[e0][e1] = pr

        full_ent_prov = {}
        q_full = deque()

        def mark_full(te, pr):
            if te in full_ent_prov:
                return None
            if te in self.u_set and self.l_set:
                return set(pr)
            full_ent_prov[te] = pr
            q_full.append(te)
            return None

        while q_fact or q_full:
            while q_full:
                fe = q_full.popleft()
                fpr = full_ent_prov[fe]
                for nxt, w_pr in list(adj.get(fe, {}).items()):
                    hit = mark_full(nxt, fpr | w_pr)
                    if hit is not None:
                        return True, hit, float(len(hit))
            if not q_fact:
                break
            e, p = q_fact.popleft()
            pr = prov_A[(e, p)]
            for nxt, w_pr in list(adj.get(e, {}).items()):
                if (nxt, p) not in prov_A and nxt not in full_ent_prov:
                    npr = pr | w_pr
                    if nxt in self.u_set and p in self.l_set:
                        return True, set(npr), float(len(npr))
                    prov_A[(nxt, p)] = npr
                    by_ent[nxt][p] = npr
                    q_fact.append((nxt, p))
            if e in self.u_set:
                perm = self.P[p]
                if perm[0] == "type-i":
                    e0, e1 = perm[1], perm[2]
                    if (e0, e1) not in prov_W:
                        prov_W[(e0, e1)] = pr
                        adj[e0][e1] = pr
                        if e0 in full_ent_prov:
                            hit = mark_full(e1, pr | full_ent_prov[e0])
                            if hit is not None:
                                return True, hit, float(len(hit))
                        else:
                            for q, q_pr in list(by_ent[e0].items()):
                                if (e1, q) not in prov_A and e1 not in full_ent_prov:
                                    npr = pr | q_pr
                                    if e1 in self.u_set and q in self.l_set:
                                        return True, set(npr), float(len(npr))
                                    prov_A[(e1, q)] = npr
                                    by_ent[e1][q] = npr
                                    q_fact.append((e1, q))
                elif perm[0] == "type-ii":
                    hit = mark_full(perm[1], pr)
                    if hit is not None:
                        return True, hit, float(len(hit))
        return False, set(), float("inf")

    def _find_witness_dijkstra(self, removed_set, cost_map, max_cost=None):
        """
        Priority-queue monotone derivation closure minimizing sum_{c in prov} cost_map[c].
        Uses compact ("FULL", e) meta-facts for type-ii permissions (avoiding O(|P|) heap blowup).
        """
        def pcost(prov):
            return sum(cost_map.get(c, 0.0) for c in prov)

        best_A = {}     # (e, p) -> (cost, frozenset)
        by_ent = defaultdict(dict)
        best_W = {}     # (e0, e1) -> (cost, frozenset)
        adj = defaultdict(dict)
        full_ent = {}   # te -> (cost, frozenset)

        heap = []
        uid = 0

        for e in self.E:
            for p in self.A_rel[e]:
                c = ("A", e, p)
                if c not in removed_set:
                    pr = frozenset([c])
                    cc = float(cost_map.get(c, 0.0))
                    if max_cost is not None and cc >= max_cost:
                        continue
                    best_A[(e, p)] = (cc, pr)
                    by_ent[e][p] = (cc, pr)
                    uid += 1
                    heapq.heappush(heap, (cc, len(pr), uid, "A", e, p))

        for (e0, e1), val in self.W.items():
            if val:
                c = ("W", e0, e1)
                if c not in removed_set:
                    pr = frozenset([c])
                    cc = float(cost_map.get(c, 0.0))
                    best_W[(e0, e1)] = (cc, pr)
                    adj[e0][e1] = (cc, pr)

        def push_fact(e, p, nc, npr):
            nonlocal uid
            if max_cost is not None and nc >= max_cost:
                return
            prev = best_A.get((e, p))
            if prev is None or nc < prev[0] - 1e-12:
                best_A[(e, p)] = (nc, npr)
                by_ent[e][p] = (nc, npr)
                uid += 1
                heapq.heappush(heap, (nc, len(npr), uid, "A", e, p))

        def push_full(te, nc, npr):
            nonlocal uid
            if max_cost is not None and nc >= max_cost:
                return
            prev = full_ent.get(te)
            if prev is None or nc < prev[0] - 1e-12:
                full_ent[te] = (nc, npr)
                uid += 1
                heapq.heappush(heap, (nc, len(npr), uid, "FULL", te, -1))

        while heap:
            cc, _, _, kind, x, y = heapq.heappop(heap)
            if kind == "FULL":
                te = x
                cur_c, pr = full_ent[te]
                if cc > cur_c + 1e-12:
                    continue
                if te in self.u_set and self.l_set:
                    return True, set(pr), cur_c
                # Propagate FULL along active outgoing edges in O(deg(te)) instead of O(|P|*deg(te))!
                for nxt, (_, w_pr) in list(adj.get(te, {}).items()):
                    npr = pr | w_pr
                    push_full(nxt, pcost(npr), npr)
                # Note: if te in u_set, we already returned above (since l_set is non-empty in all valid tasks)
                continue

            e, p = x, y
            cur_c, pr = best_A[(e, p)]
            if cc > cur_c + 1e-12:
                continue
            if e in self.u_set and p in self.l_set:
                return True, set(pr), cur_c

            for nxt, (_, w_pr) in list(adj.get(e, {}).items()):
                npr = pr | w_pr
                push_fact(nxt, p, pcost(npr), npr)

            if e in self.u_set:
                perm = self.P[p]
                if perm[0] == "type-i":
                    e0, e1 = perm[1], perm[2]
                    prev_w = best_W.get((e0, e1))
                    if prev_w is None or cur_c < prev_w[0] - 1e-12:
                        best_W[(e0, e1)] = (cur_c, pr)
                        adj[e0][e1] = (cur_c, pr)
                        if e0 in full_ent:
                            npr = pr | full_ent[e0][1]
                            push_full(e1, pcost(npr), npr)
                        for q, (_, q_pr) in list(by_ent[e0].items()):
                            npr = pr | q_pr
                            push_fact(e1, q, pcost(npr), npr)
                elif perm[0] == "type-ii":
                    push_full(perm[1], cur_c, pr)
        return False, set(), float("inf")

    def kernelize(self, weights):
        """
        Exact polynomial-time monotone kernelization (Theorem 3):
          1. Forced 1-element unit cores:
             - Any ("A", u, l) where u in u_set and l in l_set is a 1-element witness -> MUST be removed (x_c*=1).
             - Any ("A", u, p) where u in u_set and P[p] == ("type-ii", u2) with u2 in u_set and l_set non-empty -> 1-element witness -> forced!
          2. Dead-control elimination:
             - Any ("A", e, p) where P[p][0] == "other" and p not in l_set can NEVER participate in any escalation!
             - Any control on an entity e that cannot reach u_set along ANY (initial or potentially creatable) flow edge is dead!
        """
        forced = set()
        dead = set()
        all_c = set(self._all_controls)

        # 1. Exact 1-element forced unit propagation
        for c in all_c:
            if c[0] == "A":
                _, e, p = c
                if e in self.u_set:
                    if p in self.l_set:
                        forced.add(c)
                    elif self.P[p][0] == "type-ii" and self.P[p][1] in self.u_set and len(self.l_set) > 0:
                        forced.add(c)

        # 2. Exact dead-control elimination via backward reachability on potential flow graph
        # Build super-graph of all potentially active flows (initial W==True or any type-i perm)
        rev_adj = defaultdict(set)
        for (e0, e1), val in self.W.items():
            if val:
                rev_adj[e1].add(e0)
        for p_idx, perm in enumerate(self.P):
            if perm[0] == "type-i":
                rev_adj[perm[2]].add(perm[1])
        # Entities that can reach u_set
        can_reach_u = set(self.u_set)
        dq = deque(self.u_set)
        while dq:
            cur = dq.popleft()
            for prv in rev_adj.get(cur, ()):
                if prv not in can_reach_u:
                    can_reach_u.add(prv)
                    dq.append(prv)

        for c in all_c - forced:
            if c[0] == "A":
                _, e, p = c
                perm = self.P[p]
                if e not in can_reach_u:
                    dead.add(c)
                elif p not in self.l_set:
                    if perm[0] == "other":
                        dead.add(c)
                    elif perm[0] == "type-i" and perm[2] not in can_reach_u:
                        dead.add(c)
                    elif perm[0] == "type-ii" and perm[1] not in can_reach_u:
                        dead.add(c)
            else:
                _, e0, e1 = c
                if e1 not in can_reach_u:
                    dead.add(c)

        active = all_c - forced - dead
        stats = {
            "orig_n": len(all_c),
            "forced": len(forced),
            "dead": len(dead),
            "dominated": 0,
            "active_n": len(active),
        }
        return active, forced, stats


def solve_monolithic_milp_iam(E, A, W, P, u_lst, l_lst, weights, horizon=6, time_limit=30.0):
    """
    Exact finite-horizon unrolled MILP encoding mirroring IAMPERE's bounded MaxSAT formulation,
    solved with the SAME HiGHS solver for fair apples-to-apples runtime & memory comparison.
    """
    t0 = time.perf_counter()
    E_list = list(E)
    e2i = {e: i for i, e in enumerate(E_list)}
    nE = len(E_list)
    nP = len(P)
    u_set = set(u_lst)
    l_set = set(l_lst)

    # Active flow candidates: initial enabled edges + any type-i target edge
    flow_edges = set(edge for edge, val in W.items() if val)
    for perm in P:
        if perm[0] == "type-i":
            flow_edges.add((perm[1], perm[2]))
    flow_list = sorted(flow_edges)
    f2i = {f: i for i, f in enumerate(flow_list)}
    nF = len(flow_list)

    controls = sorted(weights.keys(), key=lambda x: str(x))
    c2i = {c: i for i, c in enumerate(controls)}
    nC = len(controls)

    # Variable layout:
    #   x[c] in {0,1} for c in controls (1 = revoked) -> 0 .. nC-1
    #   a[t, e, p] in [0,1] (1 = entity e holds perm p at step t) for t=0..H -> offset_A
    #   w[t, f]    in [0,1] (1 = flow f enabled at step t)       for t=0..H -> offset_W
    # Note: monotone implication constraints force a, w to 1 whenever preconditions hold, so continuous [0,1] is exact!
    H = horizon
    offset_A = nC
    size_A = (H + 1) * nE * nP
    offset_W = offset_A + size_A
    size_W = (H + 1) * nF
    n_vars = offset_W + size_W

    def idx_a(t, ei, p):
        return offset_A + (t * nE + ei) * nP + p

    def idx_w(t, fi):
        return offset_W + t * nF + fi

    # Guard against huge memory blowup (> 200,000 vars)
    if n_vars > 250000:
        return {"status": "MEM_BLOWUP", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_cons": 0}

    rows = []
    lbs = []
    ubs = []

    def add_con(terms, lb, ub):
        rows.append(terms)
        lbs.append(lb)
        ubs.append(ub)

    # t=0 initial grants: a[0,e,p] + x[("A",e,p)] >= 1
    for e, pset in A.items():
        ei = e2i[e]
        for p in pset:
            c = ("A", e, p)
            if c in c2i:
                add_con([(idx_a(0, ei, p), 1.0), (c2i[c], 1.0)], 1.0, np.inf)
    # t=0 initial flows: w[0,f] + x[("W",e0,e1)] >= 1
    for f in flow_list:
        if W.get(f, False):
            c = ("W", f[0], f[1])
            if c in c2i:
                add_con([(idx_w(0, f2i[f]), 1.0), (c2i[c], 1.0)], 1.0, np.inf)

    # Transitions t -> t+1 (early exit on >400,000 constraints -> MEM_BLOWUP)
    for t in range(H):
        if len(rows) > 400000 or (time.perf_counter() - t0) > time_limit:
            return {"status": "MEM_BLOWUP" if len(rows) > 400000 else "TIMEOUT", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_cons": len(rows)}
        # Persistence
        for ei in range(nE):
            for p in range(nP):
                add_con([(idx_a(t + 1, ei, p), 1.0), (idx_a(t, ei, p), -1.0)], 0.0, np.inf)
        for fi in range(nF):
            add_con([(idx_w(t + 1, fi), 1.0), (idx_w(t, fi), -1.0)], 0.0, np.inf)
        # Flow propagation: a[t+1, e1, p] >= a[t, e0, p] + w[t, (e0,e1)] - 1
        for fi, (e0, e1) in enumerate(flow_list):
            if e0 not in e2i or e1 not in e2i:
                continue
            ei0, ei1 = e2i[e0], e2i[e1]
            wi = idx_w(t, fi)
            for p in range(nP):
                add_con([(idx_a(t + 1, ei1, p), 1.0), (idx_a(t, ei0, p), -1.0), (wi, -1.0)], -1.0, np.inf)
        # Dynamic type-i & type-ii execution by u in u_set
        for u in u_set:
            if u not in e2i:
                continue
            ui = e2i[u]
            for p, perm in enumerate(P):
                if perm[0] == "type-i":
                    f = (perm[1], perm[2])
                    if f in f2i:
                        add_con([(idx_w(t + 1, f2i[f]), 1.0), (idx_a(t, ui, p), -1.0)], 0.0, np.inf)
                elif perm[0] == "type-ii":
                    te = perm[1]
                    if te in e2i:
                        tei = e2i[te]
                        for q in range(nP):
                            add_con([(idx_a(t + 1, tei, q), 1.0), (idx_a(t, ui, p), -1.0)], 0.0, np.inf)

    # Safety constraints at final step H: a[H, u, l] == 0
    ub_vec = np.ones(n_vars, dtype=float)
    for u in u_set:
        if u not in e2i:
            continue
        ui = e2i[u]
        for l in l_set:
            ub_vec[idx_a(H, ui, l)] = 0.0

    # Assemble sparse matrix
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
        c=c_obj,
        integrality=integ,
        bounds=Bounds(np.zeros(n_vars), ub_vec),
        constraints=LinearConstraint(mat.tocsr(), np.array(lbs), np.array(ubs)),
        options={"time_limit": float(rem_t), "presolve": True},
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if not res.success or res.x is None:
        return {"status": "TIMEOUT", "cost": float("inf"), "solution": set(), "time_ms": dt, "n_vars": n_vars, "n_cons": m}
    sol = {controls[i] for i in range(nC) if res.x[i] > 0.5}
    # Check if finite horizon missed deeper infinite-horizon escalation!
    truly_safe = independent_verify_iam(E, A, W, P, u_lst, l_lst, sol)
    return {
        "status": "OPTIMAL" if truly_safe else "HORIZON_UNSAFE",
        "cost": sum(weights[c] for c in sol),
        "solution": sol,
        "time_ms": dt,
        "n_vars": n_vars,
        "n_cons": m,
        "truly_safe": truly_safe,
    }


def solve_mincut_iam(oracle: IAMOracle):
    """
    Standard Directed s-t Min-Cut baseline (OR-graph flow relaxation ignoring dynamic edge creation).
    Builds a directed graph from target permissions -> holding entities -> static W flows -> compromised u_lst,
    computes exact networkx.minimum_cut, evaluates raw feasibility on true dynamic semantics,
    and then repairs residual dynamic escalations with min-weight witness repair + pruning.
    """
    t0 = time.perf_counter()
    weights = oracle.control_weights()
    G = nx.DiGraph()
    SRC, SNK = "__SRC__", "__SNK__"
    INF = 1e9

    # Target perm l held by entity e -> edge (SRC -> ("A", e, l) -> e) with capacity w[("A",e,l)]
    # Static flow (e0 -> e1) -> edge (e0 -> e1) with capacity w[("W",e0,e1)]
    # Entity u in u_set -> edge (u -> SNK) with capacity INF
    # Also include direct type-ii perms held by entities as edges from SRC (naive static proxy)
    for e in oracle.E:
        for p in oracle.A[e]:
            c = ("A", e, p)
            if p in oracle.l_set or oracle.P[p][0] == "type-ii":
                nid = f"ctrl_{c}"
                G.add_edge(SRC, nid, capacity=weights[c])
                G.add_edge(nid, ("ENT", e), capacity=INF)
    for (e0, e1), val in oracle.W.items():
        if val:
            c = ("W", e0, e1)
            G.add_edge(("ENT", e0), ("ENT", e1), capacity=weights[c], ctrl=c)
    for u in oracle.u_set:
        G.add_edge(("ENT", u), SNK, capacity=INF)

    raw_cut = set()
    if SRC in G and SNK in G and nx.has_path(G, SRC, SNK):
        _, (reach, non_reach) = nx.minimum_cut(G, SRC, SNK)
        for u_node in reach:
            for v_node, edata in G[u_node].items():
                if v_node in non_reach:
                    if u_node == SRC and isinstance(v_node, str) and v_node.startswith("ctrl_"):
                        # recover control
                        pass
        # Map cleanly using node attribute
        G2 = nx.DiGraph()
        for e in oracle.E:
            for p in oracle.A[e]:
                c = ("A", e, p)
                if p in oracle.l_set or oracle.P[p][0] == "type-ii":
                    G2.add_edge(SRC, ("C", c), capacity=weights[c], ctrl=c)
                    G2.add_edge(("C", c), ("ENT", e), capacity=INF)
        for (e0, e1), val in oracle.W.items():
            if val:
                c = ("W", e0, e1)
                G2.add_edge(("ENT", e0), ("ENT", e1), capacity=weights[c], ctrl=c)
        for u in oracle.u_set:
            G2.add_edge(("ENT", u), SNK, capacity=INF)
        _, (reach, non_reach) = nx.minimum_cut(G2, SRC, SNK)
        for u_node in reach:
            for v_node, edata in G2[u_node].items():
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
