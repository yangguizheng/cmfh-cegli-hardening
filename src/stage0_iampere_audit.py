import zipfile, pickle, time, copy, statistics
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "upstream", "iampere"))
from utils import reduce_graph

def fpi_with_witness(E, A_init, W_init, P, u_lst, l_lst, removed_controls):
    """
    Exact monotone fixed-point closure with provenance tracing.
    Controls are:
      ("A", e, p_idx) -> initial permission grant p_idx in A_init[e]
      ("W", e0, e1)   -> initial enabled flow edge W_init[(e0, e1)] == True
    Returns (is_vulnerable, witness_controls_set, target_info)
    """
    # prov_A[(e, p)] = frozenset of controls proving entity e acquires perm p
    prov_A = {}
    for e, pset in A_init.items():
        for p in pset:
            c = ("A", e, p)
            if c not in removed_controls:
                prov_A[(e, p)] = frozenset([c])
                if e in u_lst and p in l_lst:
                    return True, set(prov_A[(e, p)]), (e, p)

    # prov_W[(e0, e1)] = frozenset of controls proving flow (e0, e1) is enabled
    prov_W = {}
    for (e0, e1), val in W_init.items():
        if val:
            c = ("W", e0, e1)
            if c not in removed_controls:
                prov_W[(e0, e1)] = frozenset([c])

    # Monotone fixed point: shortest/smallest provenance propagation (BFS-like)
    all_p_indices = range(len(P))
    changed = True
    while changed:
        changed = False
        # 1. Propagate permissions along enabled flows (e0 -> e1)
        # Note: in IAMPERE fixed_point_iteration: if W[(e0, e1)]: A[e1] |= A[e0]
        for (e0, e1), w_prov in list(prov_W.items()):
            # find all perms currently in e0
            e0_items = [(p, pr) for (ent, p), pr in prov_A.items() if ent == e0]
            for p, p_prov in e0_items:
                if (e1, p) not in prov_A:
                    new_pr = w_prov | p_prov
                    prov_A[(e1, p)] = new_pr
                    changed = True
                    if e1 in u_lst and p in l_lst:
                        return True, set(new_pr), (e1, p)

        # 2. Execute available permissions held by compromised users u in u_lst
        # In IAMPERE fpi_verify: for u in u_lst, for p in A[u], execute(u, p)
        u_items = [(u, p, pr) for (u, p), pr in list(prov_A.items()) if u in u_lst]
        for u, p, p_prov in u_items:
            perm = P[p]
            if perm[0] == "type-i":
                edge = (perm[1], perm[2])
                if edge not in prov_W:
                    prov_W[edge] = p_prov
                    changed = True
            elif perm[0] == "type-ii":
                target_e = perm[1]
                for q in all_p_indices:
                    if (target_e, q) not in prov_A:
                        prov_A[(target_e, q)] = p_prov
                        changed = True
                        if target_e in u_lst and q in l_lst:
                            return True, set(p_prov), (target_e, q)
    return False, set(), None

def is_vulnerable_fast(A_init, W_init, P, u_lst, l_lst, removed_controls):
    A = {e: set(p for p in pset if ("A", e, p) not in removed_controls) for e, pset in A_init.items()}
    W = {edge: (val and ("W", edge[0], edge[1]) not in removed_controls) for edge, val in W_init.items()}
    u_set = set(u_lst)
    l_set = set(l_lst)
    all_p = set(range(len(P)))
    for u in u_set:
        if A.get(u, set()) & l_set:
            return True
    while True:
        changed = False
        # flow propagation
        while True:
            fchg = False
            for (e0, e1), en in W.items():
                if en:
                    diff = A[e0] - A[e1]
                    if diff:
                        A[e1].update(diff)
                        fchg = True
                        changed = True
            if not fchg:
                break
        for u in u_set:
            if A.get(u, set()) & l_set:
                return True
        # execute
        echg = False
        for u in u_set:
            for p in list(A.get(u, set())):
                perm = P[p]
                if perm[0] == "type-i":
                    edge = (perm[1], perm[2])
                    if not W.get(edge, False):
                        W[edge] = True
                        echg = True
                        changed = True
                elif perm[0] == "type-ii":
                    te = perm[1]
                    if len(A[te]) < len(all_p):
                        A[te] = set(all_p)
                        echg = True
                        changed = True
        if not changed:
            break
    return False

def minimize_witness(A_init, W_init, P, u_lst, l_lst, witness, all_controls):
    """Exact minimal irreducible conflict core (1-minimal justification hyperpath)."""
    # Restrict to ONLY witness controls; try dropping each one
    core = set(witness)
    outside = all_controls - core
    for c in list(core):
        if is_vulnerable_fast(A_init, W_init, P, u_lst, l_lst, outside | {c}):
            core.remove(c)
            outside.add(c)
    return core

def solve_exact_cegli(E, A_init, W_init, P, u_lst, l_lst, weights):
    t0 = time.perf_counter()
    controls = sorted(weights.keys())
    c2i = {c: i for i, c in enumerate(controls)}
    all_controls = set(controls)
    n = len(controls)
    w_vec = np.array([weights[c] for c in controls], dtype=float)
    cuts = []
    cut_set = set()
    removed = set()
    iters = 0
    while True:
        iters += 1
        # Extract multiple disjoint witnesses per iteration to tighten LP fast
        new_cuts = 0
        temp_removed = set(removed)
        while True:
            vuln, wit, _ = fpi_with_witness(E, A_init, W_init, P, u_lst, l_lst, temp_removed)
            if not vuln:
                break
            core = minimize_witness(A_init, W_init, P, u_lst, l_lst, wit, all_controls)
            key = frozenset(core)
            if key not in cut_set:
                cut_set.add(key)
                cuts.append(core)
                new_cuts += 1
            # block all controls in core to search for disjoint witness
            temp_removed.update(core)
            if new_cuts >= 10:
                break
        if new_cuts == 0:
            # Verify removed is truly safe
            assert not is_vulnerable_fast(A_init, W_init, P, u_lst, l_lst, removed)
            dt = time.perf_counter() - t0
            return sum(weights[c] for c in removed), removed, len(cuts), iters, dt

        # Solve Master ILP with HiGHS
        m = len(cuts)
        A_mat = np.zeros((m, n), dtype=float)
        for r, core in enumerate(cuts):
            for c in core:
                A_mat[r, c2i[c]] = 1.0
        res = milp(
            c=w_vec,
            integrality=np.ones(n),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A_mat, np.ones(m), np.full(m, np.inf)),
        )
        assert res.success
        removed = {controls[i] for i in range(n) if res.x[i] > 0.5}

def solve_greedy_witness(E, A_init, W_init, P, u_lst, l_lst, weights, mode="min_weight_in_witness"):
    """Strong greedy baselines: iteratively find witness and pick best control."""
    all_controls = set(weights.keys())
    removed = set()
    # precompute simple structural degree for each control
    # for ("A", e, p): out-degree proxy = number of entities/flows involving e
    deg = {}
    for c in all_controls:
        if c[0] == "A":
            _, e, p = c
            perm = P[p]
            d = 1
            if perm[0] == "type-ii": d = len(P)
            elif perm[0] == "type-i": d = 5
            deg[c] = d
        else:
            _, e0, e1 = c
            deg[c] = max(1, len(A_init.get(e0, set())))
    while True:
        vuln, wit, _ = fpi_with_witness(E, A_init, W_init, P, u_lst, l_lst, removed)
        if not vuln:
            break
        core = minimize_witness(A_init, W_init, P, u_lst, l_lst, wit, all_controls)
        if mode == "min_weight":
            pick = min(core, key=lambda c: (weights[c], c))
        elif mode == "degree_ratio":
            pick = max(core, key=lambda c: (deg[c] / weights[c], -weights[c]))
        elif mode == "multi_witness_freq":
            # collect up to 10 disjoint witnesses + pick highest freq/weight
            freq = {}
            tmp = set(removed)
            for _ in range(15):
                v2, w2, _ = fpi_with_witness(E, A_init, W_init, P, u_lst, l_lst, tmp)
                if not v2: break
                c2 = minimize_witness(A_init, W_init, P, u_lst, l_lst, w2, all_controls)
                for x in c2: freq[x] = freq.get(x, 0) + 1
                tmp.update(c2)
            pick = max(freq.keys(), key=lambda c: (freq[c] / weights[c], -weights[c]))
        elif mode == "first_hop":
            # naive: always revoke a control directly on u_lst if present
            pick = min(core, key=lambda c: (0 if (c[0]=="A" and c[1] in u_lst) else 1, weights[c]))
        removed.add(pick)
    # post-prune redundant controls in greedy (fair strong baseline!)
    for c in sorted(list(removed), key=lambda x: -weights[x]):
        if not is_vulnerable_fast(A_init, W_init, P, u_lst, l_lst, removed - {c}):
            removed.remove(c)
    return sum(weights[c] for c in removed), removed

zf = zipfile.ZipFile(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "iampere", "tasks", "maxsat-train-small.zip"))
files = sorted([n for n in zf.namelist() if n.endswith(".pkl")])

for weight_mode in ["unit", "structural_disruption"]:
    gaps = {m: [] for m in ["min_weight", "degree_ratio", "multi_witness_freq", "first_hop"]}
    times, cuts_list, opt_sizes = [], [], []
    n_vuln = 0
    for fn in files:
        E, F, A, W, P, u_lst, l_lst = pickle.loads(zf.read(fn))
        E, F, A, W, P, u_lst, l_lst = reduce_graph(E, F, A, W, P, u_lst, l_lst)
        controls = []
        for e, pset in A.items():
            for p in pset:
                controls.append(("A", e, p))
        for edge, val in W.items():
            if val:
                controls.append(("W", edge[0], edge[1]))
        if not is_vulnerable_fast(A, W, P, u_lst, l_lst, set()):
            continue
        n_vuln += 1
        # Weight definitions:
        # unit: all 1.0 (exact IAMPERE objective)
        # structural_disruption: edge W removal disrupts ALL perms flowing across it (weight = 1 + |A[e0]|);
        #   role/service permission removal weighted by entity degree/fanout in W + perm scope
        weights = {}
        out_deg = {e: sum(1 for (x, y), v in W.items() if v and x == e) for e in E}
        in_deg = {e: sum(1 for (x, y), v in W.items() if v and y == e) for e in E}
        for c in controls:
            if weight_mode == "unit":
                weights[c] = 1.0
            else:
                if c[0] == "W":
                    weights[c] = float(2 + len(A.get(c[1], set())) + out_deg.get(c[2], 0))
                else:
                    e, p = c[1], c[2]
                    base = 1 + out_deg.get(e, 0) + in_deg.get(e, 0)
                    if P[p][0] == "type-ii":
                        base += 3
                    weights[c] = float(base)
        opt_val, opt_sol, n_cuts, n_it, dt = solve_exact_cegli(E, A, W, P, u_lst, l_lst, weights)
        times.append(dt * 1000.0)
        cuts_list.append(n_cuts)
        opt_sizes.append(opt_val)
        for m in gaps:
            g_val, _ = solve_greedy_witness(E, A, W, P, u_lst, l_lst, weights, mode=m)
            gap = (g_val - opt_val) / opt_val * 100.0 if opt_val > 0 else 0.0
            gaps[m].append(gap)
    print(f"=== IAMPERE TRAIN-SMALL ({n_vuln}/{len(files)} vuln) | weight_mode={weight_mode} ===")
    print(f"  CEGLI Exact: med_time={statistics.median(times):.2f} ms, max_time={max(times):.2f} ms, med_cuts={statistics.median(cuts_list):.1f}, max_cuts={max(cuts_list)}, med_opt={statistics.median(opt_sizes):.1f}")
    for m, gl in gaps.items():
        nz = sum(1 for x in gl if x > 1e-6)
        print(f"  Greedy[{m:18s}]: mean_gap={statistics.mean(gl):6.2f}%, p90_gap={np.percentile(gl,90):6.2f}%, max_gap={max(gl):6.2f}%, subopt_rate={nz}/{len(gl)} ({nz/len(gl)*100:.1f}%)")
