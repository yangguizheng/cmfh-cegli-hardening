"""
[M1] Exact Monolithic Weighted Partial MaxSAT Baseline (PySAT RC2, H=6).
Directly encodes IAMPERE's bounded-step fixed-point repair problem as a Weighted CNF
and solves it with the C++ RC2 core-guided MaxSAT solver under identical single-core
and wall-clock limits (with signal-based timeout guard for fair benchmarking).
"""
import signal, time
from pysat.formula import WCNF
from pysat.examples.rc2 import RC2

from iam_model import independent_verify_iam


class _TimeoutErr(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _TimeoutErr()


def solve_monolithic_maxsat_iam(E, A, W, P, u_lst, l_lst, weights, horizon=6, time_limit=10.0, max_clauses=500000):
    """
    Faithful bounded-step Weighted Partial MaxSAT encoding of IAMPERE (ASE 2023):
      - Variables (1-indexed):
          x_c = 1 iff control c is REVOKED (soft clause [-x_c] with weight = int(round(w_c)))
          a[t, e, p] = 1 iff entity e holds perm p at step t
          w[t, f]    = 1 iff flow edge f is enabled at step t
      - Hard clauses enforce monotone fixed-point closure up to step H and safety ~a[H, u, l].
    """
    t0 = time.perf_counter()
    E_list = list(E)
    e2i = {e: i for i, e in enumerate(E_list)}
    nE = len(E_list)
    nP = len(P)
    u_set = set(u_lst)
    l_set = set(l_lst)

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

    H = horizon
    off_A = nC
    off_W = off_A + (H + 1) * nE * nP
    n_vars = off_W + (H + 1) * nF
    if n_vars > 250000:
        return {"status": "MEM_BLOWUP", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_clauses": 0}

    def vx(ci): return ci + 1
    def va(t, ei, p): return off_A + (t * nE + ei) * nP + p + 1
    def vw(t, fi): return off_W + t * nF + fi + 1

    wcnf = WCNF()
    n_cl = 0

    # Soft clauses: prefer NOT revoking control c ([-vx(i)], weight = int(round(w_c)))
    for i, c in enumerate(controls):
        w_int = max(1, int(round(weights[c])))
        wcnf.append([-vx(i)], weight=w_int)

    # t=0 initial grants & flows: (~x_c -> a[0,e,p]) === (x_c | a[0,e,p])
    for e, pset in A.items():
        ei = e2i[e]
        for p in pset:
            c = ("A", e, p)
            if c in c2i:
                wcnf.append([vx(c2i[c]), va(0, ei, p)])
                n_cl += 1
    for f in flow_list:
        if W.get(f, False):
            c = ("W", f[0], f[1])
            if c in c2i:
                wcnf.append([vx(c2i[c]), vw(0, f2i[f])])
                n_cl += 1

    # Transitions t -> t+1
    for t in range(H):
        if n_cl > max_clauses or (time.perf_counter() - t0) > time_limit:
            return {"status": "MEM_BLOWUP" if n_cl > max_clauses else "TIMEOUT", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_clauses": n_cl}
        for ei in range(nE):
            for p in range(nP):
                wcnf.append([-va(t, ei, p), va(t + 1, ei, p)])
                n_cl += 1
        for fi in range(nF):
            wcnf.append([-vw(t, fi), vw(t + 1, fi)])
            n_cl += 1
        for fi, (e0, e1) in enumerate(flow_list):
            if e0 not in e2i or e1 not in e2i:
                continue
            ei0, ei1 = e2i[e0], e2i[e1]
            wf = vw(t, fi)
            for p in range(nP):
                wcnf.append([-va(t, ei0, p), -wf, va(t + 1, ei1, p)])
                n_cl += 1
        for u in u_set:
            if u not in e2i:
                continue
            ui = e2i[u]
            for p, perm in enumerate(P):
                if perm[0] == "type-i":
                    f = (perm[1], perm[2])
                    if f in f2i:
                        wcnf.append([-va(t, ui, p), vw(t + 1, f2i[f])])
                        n_cl += 1
                elif perm[0] == "type-ii":
                    te = perm[1]
                    if te in e2i:
                        tei = e2i[te]
                        for q in range(nP):
                            wcnf.append([-va(t, ui, p), va(t + 1, tei, q)])
                            n_cl += 1
        if n_cl > max_clauses:
            return {"status": "MEM_BLOWUP", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_clauses": n_cl}

    # Safety at step H: ~a[H, u, l]
    for u in u_set:
        if u not in e2i:
            continue
        ui = e2i[u]
        for l in l_set:
            wcnf.append([-va(H, ui, l)])
            n_cl += 1

    rem_sec = max(1, int(round(time_limit - (time.perf_counter() - t0))))
    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(rem_sec)
    try:
        with RC2(wcnf) as rc2:
            model = rc2.compute()
        signal.alarm(0)
    except _TimeoutErr:
        signal.alarm(0)
        return {"status": "TIMEOUT", "cost": float("inf"), "solution": set(), "time_ms": (time.perf_counter() - t0) * 1000.0, "n_vars": n_vars, "n_clauses": n_cl}
    finally:
        signal.signal(signal.SIGALRM, prev_handler)

    dt = (time.perf_counter() - t0) * 1000.0
    if model is None:
        return {"status": "UNSAT", "cost": float("inf"), "solution": set(), "time_ms": dt, "n_vars": n_vars, "n_clauses": n_cl}

    pos_set = {lit for lit in model if lit > 0}
    sol = {controls[i] for i in range(nC) if vx(i) in pos_set}
    truly_safe = independent_verify_iam(E, A, W, P, u_lst, l_lst, sol)
    return {
        "status": "OPTIMAL" if truly_safe else "HORIZON_UNSAFE",
        "cost": sum(weights[c] for c in sol),
        "solution": sol,
        "time_ms": dt,
        "n_vars": n_vars,
        "n_clauses": n_cl,
        "truly_safe": truly_safe,
    }
