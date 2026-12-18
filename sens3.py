"""Scenarios in which the model is recalibrated (Table 10 of the manuscript).

Each scenario modifies inputs, recalibrates every group to the same targets (optionally adding the CISNET
mortality reduction of biennial screening 40-74 as a target), re-evaluates all 2^18 policies of every group,
resets the budget to the cost of biennial screening 50-74 for all women, and re-solves (PBOM) exactly, with
and without the no-group-worse-off requirement, and over common schedules.

Usage: python3 sens3.py <part> <n_parts>
"""
import copy
import json
import sys
import numpy as np
from scipy.optimize import least_squares

import model2 as M
import calibrate as CAL
from mckp import exact_mckp, greedy_lp
from app_base import GRID, mask_of, ages_of, evaluate_groups, entrant_shares

M50 = mask_of(list(range(50, 75, 2)))
ORIG = dict(STAGE=copy.deepcopy(M.STAGE), SURV5=copy.deepcopy(M.SURV5), SURV_SOURCE=copy.deepcopy(M.SURV_SOURCE),
            LT=copy.deepcopy(M.LT), UPTAKE=copy.deepcopy(M.UPTAKE), AA_MORT=copy.deepcopy(M.AA_MORT),
            AA_INC=copy.deepcopy(M.AA_INC), DUFFY=copy.deepcopy(M.DUFFY), SENS=M.SENS)
ORIG_INC = {g: M.incidence_targets(g) for g in M.GROUPS}
ORIG_RED = {s: {g: M.CISNET_RED[s][1 if g == "Black" else 0] for g in M.GROUPS} for s in ("b50-74", "b40-74")}


def reset():
    for k, v in ORIG.items():
        setattr(M, k, copy.deepcopy(v))
    M.incidence_targets = lambda g: ORIG_INC[g].copy()
    CAL.red_target = lambda g, strategy="b50-74": ORIG_RED[strategy][g]


def blend(a):
    """Replace group-specific inputs and targets by (1-a)*own + a*population-weighted average."""
    s = M.SHARES / M.SHARES.sum()
    G = M.GROUPS

    def mix(vals):
        avg = sum(si * np.asarray(v, float) for si, v in zip(s, vals))
        return [(1 - a) * np.asarray(v, float) + a * avg for v in vals]

    st = mix([M.STAGE[g] for g in G])
    M.STAGE = {g: tuple(st[k]) for k, g in enumerate(G)}
    sv = mix([[M.SURV5[M.SURV_SOURCE[g]][x] for x in "LRD"] for g in G])
    for k, g in enumerate(G):
        M.SURV5["mix_" + g] = dict(zip("LRD", sv[k]))
        M.SURV_SOURCE[g] = "mix_" + g
    lt = mix([np.log(np.array(M.LT[g], float)) for g in G])     # average of log-survival
    M.LT = dict(M.LT)
    for k, g in enumerate(G):
        M.LT[g] = list(np.exp(lt[k]))
    up = mix([M.UPTAKE[g] for g in G])
    M.UPTAKE = {g: float(up[k]) for k, g in enumerate(G)}
    mo = mix([M.AA_MORT[g] for g in G])
    M.AA_MORT = {g: float(mo[k]) for k, g in enumerate(G)}
    inc = mix([ORIG_INC[g] for g in G])
    INC = {g: inc[k] for k, g in enumerate(G)}
    M.incidence_targets = lambda g: INC[g].copy()
    red = {st_: dict(zip(G, mix([ORIG_RED[st_][g] for g in G]))) for st_ in ("b50-74", "b40-74")}
    CAL.red_target = lambda g, strategy="b50-74": float(red[strategy][g])


def calibrate_group(g, extra40=False):
    def res(x):
        r = CAL.residuals(x, g)
        if extra40:
            r = np.concatenate([r, [(CAL.reduction(g, CAL.unpack(x), "b40-74") - CAL.red_target(g, "b40-74")) * CAL.W_RED]])
        return r
    x0 = np.concatenate([np.log(1e-5 * np.array([2, 15, 100, 220, 300, 450, 470, 350])), [0.0, -0.5, -0.5]])
    sol = least_squares(res, x0, method="trf", x_scale="jac", max_nfev=400)
    calib = CAL.unpack(sol.x)
    inc, loc, mort, inc_aa, _, _ = CAL.summaries(g, calib)
    t = M.incidence_targets(g)
    diag = dict(cost=float(sol.cost), loc=float(loc), loc_t=float(M.localized_share_target(g)),
                mort=float(mort), mort_t=float(M.AA_MORT[g]),
                red50=float(CAL.reduction(g, calib)), red50_t=float(CAL.red_target(g)),
                red40=float(CAL.reduction(g, calib, "b40-74")), red40_t=float(CAL.red_target(g, "b40-74")),
                max_inc_err=float(np.max(np.abs(inc[1:] / t[1:] - 1))),
                inc_err=[float(x) for x in (inc / t - 1)])
    return calib, diag


def solve_all(res):
    w = entrant_shares(res)
    C = [res[g, :, M.O["lcost"]] for g in range(4)]
    Bn = [res[g, :, M.O["benefit"]] for g in range(4)]
    B16 = w @ res[:, M50, M.O["lcost"]]
    P0 = -(w @ res[:, 0, M.O["benefit"]])
    P16 = -(w @ res[:, M50, M.O["benefit"]])
    v, c, sel = exact_mckp(C, Bn, w, B16)
    gr = greedy_lp(C, Bn, w, B16)
    Ce, Be = [], []
    for g in range(4):
        ok = Bn[g] >= Bn[g][M50] - 1e-15
        Ce.append(np.where(ok, C[g], 1e18)); Be.append(np.where(ok, Bn[g], -1.0))
    ve, _, _ = exact_mckp(Ce, Be, w, B16)
    cw = w @ res[:, :, M.O["lcost"]]
    bw = w @ res[:, :, M.O["benefit"]]
    okc = np.where(cw <= B16 + 1e-9)[0]
    vc = bw[okc].max()
    return dict(P0=P0, P16=P16, Pstar=-v, extra=(P16 + v) * 1e5, extra_eq=(P16 + ve) * 1e5,
                extra_common=(P16 + vc) * 1e5, start=[ages_of(j)[0] for j in sel],
                screens=[len(ages_of(j)) for j in sel], ages=[ages_of(j) for j in sel],
                cost_per_death=1 / gr["lam"], gap_greedy=(v - gr["value"]) / (-v), gap_lp=(gr["lp"] - v) / (-v))


SCEN = [
    ("Also calibrated to CISNET reduction, biennial 40-74", lambda: None, True),
    ("Screening uptake x0.7", lambda: setattr(M, "UPTAKE", {g: u * 0.7 for g, u in ORIG["UPTAKE"].items()}), False),
    ("Screening uptake x1.2", lambda: setattr(M, "UPTAKE", {g: u * 1.2 for g, u in ORIG["UPTAKE"].items()}), False),
    ("Sensitivity 0.75", lambda: setattr(M, "SENS", 0.75), False),
    ("Sensitivity 0.95", lambda: setattr(M, "SENS", 0.95), False),
    ("u1->u2, lower 95% limit", lambda: setattr(M, "DUFFY", {b: (M.DUFFY_CI[b][0][0],) + ORIG["DUFFY"][b][1:] for b in ORIG["DUFFY"]}), False),
    ("u1->u2, upper 95% limit", lambda: setattr(M, "DUFFY", {b: (M.DUFFY_CI[b][0][1],) + ORIG["DUFFY"][b][1:] for b in ORIG["DUFFY"]}), False),
    ("Differences between groups halved", lambda: blend(0.5), False),
    ("No differences between groups", lambda: blend(1.0), False),
]

if __name__ == "__main__":
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    out = []
    for k, (name, mod, extra40) in enumerate(SCEN):
        if k % nparts != part:
            continue
        reset()
        mod()
        calibs, diags = {}, {}
        for g in M.GROUPS:
            calibs[g], diags[g] = calibrate_group(g, extra40)
        groups = [M.Group(g, calibs[g]) for g in M.GROUPS]
        res = evaluate_groups(groups)
        r = solve_all(res)
        r.update(name=name, calib=calibs, diag=diags)
        out.append(r)
        print(f"{name:52s} P0={r['P0']*100:.3f} P16={r['P16']*100:.3f} P*={r['Pstar']*100:.3f} extra={r['extra']:.1f} "
              f"eq={r['extra_eq']:.1f} common={r['extra_common']:.1f} start={r['start']} screens={r['screens']} "
              f"cpd={r['cost_per_death']:.0f} gapG={r['gap_greedy']*100:.3f}%", flush=True)
        for g in M.GROUPS:
            d = diags[g]
            print(f"    {g:9s} cost={d['cost']:.4f} loc {d['loc']:.3f}/{d['loc_t']:.3f} mort {d['mort']:.2f}/{d['mort_t']:.2f} "
                  f"red50 {d['red50']:.3f}/{d['red50_t']:.3f} red40 {d['red40']:.3f}/{d['red40_t']:.3f} maxinc {d['max_inc_err']*100:.1f}%", flush=True)
        json.dump(out, open(f"sens3_part{part}.json", "w"), indent=1, default=float)
