"""One-way sensitivity analysis for the recalibrated application (budget of biennial 50-74 for all).

Usage: python3 sens2.py <part> <n_parts>   (scenarios are split across processes)
"""
import copy
import json
import sys
import numpy as np

import model2 as M
from mckp import exact_mckp, greedy_lp
from app_base import GRID, mask_of, ages_of, load_groups, evaluate_groups, entrant_shares

M50 = mask_of(list(range(50, 75, 2)))
FULL = (1 << len(GRID)) - 1


def duffy_ci(which, side):
    """Override one Duffy rate (0: pre->pre+, 1: pre->clin-, 2: pre+->clin+) at its CI bound in all bands."""
    d = {}
    for b in (40, 50, 60):
        r = list(M.DUFFY[b])
        r[which] = M.DUFFY_CI[b][which][0 if side == "low" else 1]
        d[b] = tuple(r)
    return d


def scenarios():
    S = [("Base case", {}, {})]
    S += [("Budget x0.9", {}, dict(budget=0.9)), ("Budget x1.1", {}, dict(budget=1.1))]
    S += [("Black share x0.5", {}, dict(black=0.5)), ("Black share x2", {}, dict(black=2.0)),
          ("Equal population shares", {}, dict(equal=True))]
    S += [("Sensitivity 0.75", dict(sens=(0.75, 0.75)), {}), ("Sensitivity 0.95", dict(sens=(0.95, 0.95)), {}),
          ("Specificity 0.85", dict(spec=0.85), {}), ("Specificity 0.93", dict(spec=0.93), {})]
    S += [("Screening cost x0.5", dict(c_test=M.C_TEST * 0.5), {}), ("Screening cost x1.5", dict(c_test=M.C_TEST * 1.5), {}),
          ("False-positive cost x0.5", dict(fp_mult=0.5), {}), ("False-positive cost x1.5", dict(fp_mult=1.5), {}),
          ("Initial treatment cost x0.5", dict(init_mult=0.5), {}), ("Initial treatment cost x1.5", dict(init_mult=1.5), {}),
          ("Terminal-care cost x0.5", dict(term_mult=0.5), {}), ("Terminal-care cost x1.5", dict(term_mult=1.5), {})]
    names = ["Progression u1->u2", "Symptomatic detection u1->t1", "Symptomatic detection u2->t2"]
    for k in range(3):
        for side in ("low", "high"):
            S.append((f"{names[k]}, 95% CI {side}", dict(duffy_override=duffy_ci(k, side)), {}))
    S += [("Post-diagnosis death rates x0.8", dict(surv_extra=0.8), {}), ("Post-diagnosis death rates x1.2", dict(surv_extra=1.2), {}),
          ("Onset rates x0.9", dict(onset_mult=0.9), {}), ("Onset rates x1.1", dict(onset_mult=1.1), {}),
          ("Common female life table", dict(life_table="Total"), {})]
    return S


def run(name, gmods, opts, base_cache):
    groups = load_groups()
    for g in groups:
        for k, v in gmods.items():
            setattr(g, k, copy.deepcopy(v))
    res = base_cache if not gmods else evaluate_groups(groups)
    pop = M.SHARES.copy()
    if "black" in opts:
        b = pop[1] * opts["black"]
        pop = pop * (1 - b) / (1 - pop[1]); pop[1] = b
    if opts.get("equal"):
        pop = np.full(4, 0.25)
    w = entrant_shares(res, pop)
    C = [res[g, :, M.O["lcost"]] for g in range(4)]
    Bn = [res[g, :, M.O["benefit"]] for g in range(4)]
    B16 = w @ res[:, M50, M.O["lcost"]] * opts.get("budget", 1.0)
    P0 = -(w @ res[:, 0, M.O["benefit"]])
    P16 = -(w @ res[:, M50, M.O["benefit"]])
    v, c, sel = exact_mckp(C, Bn, w, B16)
    gr = greedy_lp(C, Bn, w, B16)
    # equity-constrained: no group worse than under biennial 50-74
    Ce, Be = [], []
    for g in range(4):
        ok = Bn[g] >= Bn[g][M50] - 1e-15
        Ce.append(np.where(ok, C[g], 1e18)); Be.append(np.where(ok, Bn[g], -1.0))
    ve, _, _ = exact_mckp(Ce, Be, w, B16)
    cw = w @ res[:, :, M.O["lcost"]]
    bw = w @ res[:, :, M.O["benefit"]]
    okc = np.where(cw <= B16 + 1e-9)[0]
    vc = bw[okc].max()
    if not np.isfinite(ve):
        ve = np.nan
    return dict(name=name, P0=P0, P16=P16, Pstar=-v, Peq=-ve, Pcommon=-vc, B16=B16,
                extra_per100k=(P16 + v) * 1e5, extra_eq=(P16 + ve) * 1e5, extra_common=(P16 + vc) * 1e5,
                screens=[len(ages_of(j)) for j in sel], rho=gr["lam"],
                cost_per_death=(1 / gr["lam"] if gr["lam"] > 0 else None),
                gap_greedy=(v - gr["value"]) / (-v), gap_lp=(gr["lp"] - v) / (-v))


if __name__ == "__main__":
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    base_cache = np.load("res_base.npy")
    S = scenarios()
    out = []
    for k, (name, gm, op) in enumerate(S):
        if k % nparts != part:
            continue
        r = run(name, gm, op, base_cache)
        out.append(r)
        print(f"{name:42s} P0={r['P0']*100:.3f} P16={r['P16']*100:.3f} P*={r['Pstar']*100:.3f} extra={r['extra_per100k']:.1f} "
              f"eq={r['extra_eq']:.1f} common={r['extra_common']:.1f} screens={r['screens']} cpd={r['cost_per_death']} "
              f"gapG={r['gap_greedy']*100:.3f}% gapLP={r['gap_lp']*100:.3f}%", flush=True)
    json.dump(out, open(f"sens2_part{part}.json", "w"), indent=1, default=float)
