"""Calibrate onset (age profile), progression multiplier and post-diagnosis hazard multiplier per group.

Targets (under the 2013-2017 status quo, see model2.UPTAKE):
  - age-specific incidence 25-29 ... 85+ (SEER CSR Table 4.11, scaled by group)
  - share of staged cases diagnosed at a localized stage
  - age-adjusted breast cancer mortality (SEER CSR Table 4.18)
"""
import json
import sys
import numpy as np
from scipy.optimize import least_squares

import model2 as M

W_STAGE = 1.0 / 0.005     # stage share: 0.5 percentage point ~ one unit of residual
W_MORT = 5.0              # mortality: 20% error ~ one unit


W_RED = 1.0 / 0.005       # mortality reduction: 0.5 percentage point ~ one unit


def unpack(x):
    return dict(log_knots=list(x[:8]), m_prog=float(np.exp(x[8])),
                m_surv1=float(np.exp(x[9])), m_surv2=float(np.exp(x[10])))


def reduction(g, calib, strategy="b50-74"):
    grp = M.Group(g, calib)
    p0 = -M.evaluate(grp, [])[M.O["benefit"]]
    p1 = -M.evaluate(grp, M.STRATEGIES[strategy])[M.O["benefit"]]
    return 1 - p1 / p0


def red_target(g, strategy="b50-74"):
    return M.CISNET_RED[strategy][1 if g == "Black" else 0]


def summaries(g, calib):
    grp = M.Group(g, calib)
    o, tr = M.status_quo_trace(grp)
    inc = M.group_rates(tr, 1) + M.group_rates(tr, 2)
    loc = o[M.O["inc1"]] / (o[M.O["inc1"]] + o[M.O["inc2"]])
    mort = M.age_adjusted(tr, 3)
    inc_aa = M.age_adjusted(tr, [1, 2])
    return inc, loc, mort, inc_aa, o, tr


def residuals(x, g):
    inc, loc, mort, _, _, _ = summaries(g, unpack(x))
    t = M.incidence_targets(g)
    r_inc = np.log(inc[1:] / t[1:])
    r_loc = (loc - M.localized_share_target(g)) * W_STAGE
    r_mort = np.log(mort / M.AA_MORT[g]) * W_MORT
    r_red = (reduction(g, unpack(x)) - red_target(g)) * W_RED
    return np.concatenate([r_inc, [r_loc, r_mort, r_red]])


def calibrate(g):
    t = M.incidence_targets(g)
    x0 = np.concatenate([np.log(1e-5 * np.array([2, 15, 100, 220, 300, 450, 470, 350])), [0.0, -0.5, -0.5]])
    sol = least_squares(residuals, x0, args=(g,), method="trf", x_scale="jac", max_nfev=400)
    calib = unpack(sol.x)
    inc, loc, mort, inc_aa, o, tr = summaries(g, calib)
    report = dict(group=g, cost=float(sol.cost), calib=calib,
                  inc_model=list(np.round(inc, 1)), inc_target=list(np.round(t, 1)),
                  loc_model=float(loc), loc_target=float(M.localized_share_target(g)),
                  mort_model_aa=float(mort), mort_target_aa=M.AA_MORT[g],
                  inc_model_aa=float(inc_aa), inc_target_aa=M.AA_INC[g],
                red_model=float(reduction(g, calib)), red_target=float(red_target(g)))
    return report


if __name__ == "__main__":
    out = {}
    for g in (sys.argv[1:] or M.GROUPS):
        r = calibrate(g)
        out[g] = r
        print(g, "cost=%.4f" % r["cost"], "m_prog=%.3f m_surv1=%.3f m_surv2=%.3f" % (r["calib"]["m_prog"], r["calib"]["m_surv1"], r["calib"]["m_surv2"]),
              "reduction b50-74 %.3f (target %.3f)" % (r["red_model"], r["red_target"]))
        print("   incidence model :", r["inc_model"])
        print("   incidence target:", r["inc_target"])
        print("   localized %.3f (target %.3f); AA mortality %.2f (target %.2f); AA incidence %.1f (target %.1f)" % (
            r["loc_model"], r["loc_target"], r["mort_model_aa"], r["mort_target_aa"], r["inc_model_aa"], r["inc_target_aa"]))
    json.dump(out, open("calibration.json", "w"), indent=1)
