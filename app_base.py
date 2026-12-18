"""Application: group-specific schedules under the budget of the 2016 USPSTF recommendation.

Evaluates all 2^18 subsets of the biennial grid 40-74 for each group, solves (PBOM) exactly at the
budget of biennial screening 50-74 for everyone, and computes the population efficient frontier.
"""
import json
import sys
import time
import numpy as np

import model2 as M
from mckp import pareto, upper_hull, exact_mckp, greedy_lp

GRID = list(range(40, 75, 2))
GRID3 = list(range(40, 74, 3))


def mask_of(ages, grid=GRID):
    return sum(1 << grid.index(a) for a in ages)


def ages_of(mask, grid=GRID):
    return [a for k, a in enumerate(grid) if (mask >> k) & 1]


def load_groups(calib_file="calibration.json"):
    C = json.load(open(calib_file))
    return [M.Group(g, C[g]["calib"]) for g in M.GROUPS]


def evaluate_groups(groups, grid=GRID):
    return np.array([M.evaluate_all(g, grid) for g in groups])  # (4, 2^K, n_out)


def entrant_shares(res, pop_shares=M.SHARES):
    """Shares among entrants implied by population shares and baseline life expectancies."""
    e0 = res[:, 0, M.O["lifetime"]]
    b = pop_shares / e0
    return b / b.sum()


def solve(res, w, budget, grid=GRID):
    C = [res[g, :, M.O["lcost"]] for g in range(4)]
    B = [res[g, :, M.O["benefit"]] for g in range(4)]
    val, cost, sel = exact_mckp(C, B, w, budget)
    gr = greedy_lp(C, B, w, budget)
    return dict(P=-val, cost=cost, sel=[int(j) for j in sel], greedy_P=-gr["value"], lp_P=-gr["lp"],
                rho=gr["lam"], intervals=gr["intervals"], greedy_sel=gr["sel"],
                split=(gr["split"][1] if gr["split"] else None))


if __name__ == "__main__":
    groups = load_groups()
    t0 = time.perf_counter()
    if "--reuse" in sys.argv:
        res = np.load("res_base.npy"); t_eval = float("nan")
    else:
        res = evaluate_groups(groups)
        np.save("res_base.npy", res)
    t_eval = time.perf_counter() - t0 if "--reuse" not in sys.argv else t_eval
    w = entrant_shares(res)
    PY0 = w @ res[:, 0, M.O["lifetime"]]          # person-years per entrant at baseline
    print("entrant shares", np.round(w, 4), "person-years per entrant", round(PY0, 3))
    full = (1 << len(GRID)) - 1
    m50 = mask_of(list(range(50, 75, 2)))
    base = res[:, 0, :]
    g16 = res[:, m50, :]
    g24 = res[:, full, :]
    B16 = w @ g16[:, M.O["lcost"]]
    B24 = w @ g24[:, M.O["lcost"]]
    B0 = w @ base[:, M.O["lcost"]]
    P0, P16, P24 = (-(w @ x[:, M.O["benefit"]]) for x in (base, g16, g24))
    t1 = time.perf_counter()
    sol = solve(res, w, B16)
    t_solve = time.perf_counter() - t1
    print(f"evaluation {t_eval:.1f}s, solve {t_solve:.2f}s")
    print(f"Budgets per entrant (lifetime): none {B0:.1f}, b50-74 {B16:.1f}, b40-74 {B24:.1f}; per person-year: {B0/PY0:.3f}, {B16/PY0:.3f}, {B24/PY0:.3f}")
    print(f"P(cancer death): none {P0*100:.4f}%, b50-74 {P16*100:.4f}%, b40-74 {P24*100:.4f}%, optimum@B16 {sol['P']*100:.4f}%")
    print(f"  reductions vs none: b50-74 {(1-P16/P0)*100:.2f}%, opt {(1-sol['P']/P0)*100:.2f}%, b40-74 {(1-P24/P0)*100:.2f}%")
    print(f"  extra deaths averted per 100k entrants (opt vs b50-74): {(P16-sol['P'])*1e5:.1f}; share of b40-74 gain captured: {(P16-sol['P'])/(P16-P24)*100:.1f}%")
    print(f"  greedy {sol['greedy_P']*100:.5f}% LP {sol['lp_P']*100:.5f}% rho* {sol['rho']:.3e}")
    for k, g in enumerate(M.GROUPS):
        j = sol["sel"][k]
        r = res[k, j]
        print(f"  {g:9s} ages={ages_of(j)} n={len(ages_of(j))} lcost={r[M.O['lcost']]:.0f} (b50-74 {g16[k,M.O['lcost']]:.0f}, none {base[k,M.O['lcost']]:.0f}) "
              f"P={-r[M.O['benefit']]*100:.3f}% (b50-74 {-g16[k,M.O['benefit']]*100:.3f}%, none {-base[k,M.O['benefit']]*100:.3f}%) "
              f"interval [{sol['intervals'][k][0]:.2e},{sol['intervals'][k][1]:.2e}] greedy same {sol['greedy_sel'][k]==j}")
    # minimum budget achieving the b50-74 mortality
    C = [res[g, :, M.O["lcost"]] for g in range(4)]
    Bn = [res[g, :, M.O["benefit"]] for g in range(4)]
    lo, hi = B0, B16
    for _ in range(40):
        mid = (lo + hi) / 2
        v, _, _ = exact_mckp(C, Bn, w, mid)
        if -v <= P16:
            hi = mid
        else:
            lo = mid
    print(f"  min budget achieving b50-74 mortality: {hi:.3f} ({(1-(hi-B0)/(B16-B0))*100:.1f}% less incremental spending; {(1-hi/B16)*100:.2f}% less total)")
    # efficient frontier
    budgets = np.linspace(B0 * (1 + 1e-9), B24, 41)
    front = []
    for b in budgets:
        v, c, s = exact_mckp(C, Bn, w, b)
        gr = greedy_lp(C, Bn, w, b)
        front.append((float(b), float(-v), float(-gr["lp"]), [len(ages_of(j)) for j in s]))
    # common policy optimum at B16
    cw = w @ res[:, :, M.O["lcost"]]
    bw = w @ res[:, :, M.O["benefit"]]
    ok = np.where(cw <= B16 + 1e-12)[0]
    jc = ok[np.argmax(bw[ok])]
    print(f"  best common policy at B16: {ages_of(jc)} P={-bw[jc]*100:.4f}% cost {cw[jc]:.3f}")
    # Pareto / hull sizes
    print("  efficient policies per group:", [len(pareto(C[g], Bn[g])) for g in range(4)],
          "hull:", [len(upper_hull(C[g], Bn[g])) for g in range(4)])
    out = dict(w=w.tolist(), PY0=PY0, B0=B0, B16=B16, B24=B24, P0=P0, P16=P16, P24=P24, sol=sol, t_eval=t_eval, t_solve=t_solve,
               frontier=front, common=dict(ages=ages_of(jc), P=float(-bw[jc]), cost=float(cw[jc])),
               min_budget_P16=hi,
               per_group=dict(base=base.tolist(), g16=g16.tolist(), g24=g24.tolist(),
                              opt=[res[k, sol["sel"][k]].tolist() for k in range(4)]))
    json.dump(out, open("app_base.json", "w"), indent=1, default=float)
