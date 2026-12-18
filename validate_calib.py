"""Out-of-sample checks of the calibrated model (quantities not used as targets)."""
import json
import numpy as np
import model2 as M

C = json.load(open("calibration.json"))
rows = {}
for g in M.GROUPS:
    grp = M.Group(g, C[g]["calib"])
    o0, t0 = M.evaluate(grp, [], trace=True)
    osq, tsq = M.status_quo_trace(grp)
    # first screen at age 50 in an unscreened cohort
    o50, t50 = M.evaluate(grp, [50.0], trace=True)
    i50 = int(round(50 / M.DT))
    cdr_first = t50[i50, 4] / t50[i50, 5] * 1000
    # subsequent biennial screens 52-74 under biennial 50-74 (full adherence)
    ob, tb = M.evaluate(grp, M.STATUS_QUO_AGES, trace=True)
    idx = [int(round(a / M.DT)) for a in M.STATUS_QUO_AGES[1:]]
    cdr_sub = tb[idx, 4].sum() / tb[idx, 5].sum() * 1000
    idx_all = [int(round(a / M.DT)) for a in M.STATUS_QUO_AGES]
    cdr_all = tb[idx_all, 4].sum() / tb[idx_all, 5].sum() * 1000
    # interval cancers within 2 years after a negative screen are not tracked separately; report
    # program sensitivity proxy = screen-detected / (screen-detected + symptomatic) during ages 50-75
    m = (M.AGES >= 50) & (M.AGES < 76)
    clin = (tb[m, 1] + tb[m, 2]).sum() - tb[m, 4].sum()
    prog_sens = tb[m, 4].sum() / (tb[m, 4].sum() + clin)
    # lifetime probabilities and median age at diagnosis (status quo)
    pdx = osq[M.O["inc1"]] + osq[M.O["inc2"]]
    pdeath = -osq[M.O["benefit"]]
    inc = tsq[:, 1] + tsq[:, 2]
    cum = np.cumsum(inc) / inc.sum()
    median_age = M.AGES[np.searchsorted(cum, 0.5)]
    # overdiagnosis proxy for biennial 50-74 (full adherence): extra lifetime diagnoses / screen-detected
    od = ((ob[M.O["inc1"]] + ob[M.O["inc2"]]) - (o0[M.O["inc1"]] + o0[M.O["inc2"]])) / (ob[M.O["scr1"]] + ob[M.O["scr2"]])
    # mean preclinical sojourn at ages 50-59 (Duffy rates with calibrated progression multiplier)
    r12 = M.DUFFY[50][0] * C[g]["calib"]["m_prog"]
    mst = 1 / (r12 + M.DUFFY[50][1]) + r12 / (r12 + M.DUFFY[50][1]) / M.DUFFY[50][2]
    rows[g] = dict(cdr_first=cdr_first, cdr_sub=cdr_sub, cdr_all=cdr_all, prog_sens=prog_sens,
                   pdx_sq=pdx, pdeath_sq=pdeath, pdx_none=o0[M.O["inc1"]] + o0[M.O["inc2"]],
                   pdeath_none=-o0[M.O["benefit"]], median_age=median_age, overdx=od, mst_50s=mst,
                   ET_none=o0[M.O["lifetime"]], cost_none=o0[M.O["cost"]])
    print(f"{g:9s} CDR first@50={cdr_first:.1f}/1000 subsequent={cdr_sub:.1f} all={cdr_all:.1f}; program sens={prog_sens:.2f}; "
          f"P(dx) SQ={pdx*100:.1f}% none={rows[g]['pdx_none']*100:.1f}%; P(death) SQ={pdeath*100:.2f}% none={rows[g]['pdeath_none']*100:.2f}%; "
          f"median age dx={median_age:.1f}; overdx(b50-74)={od*100:.1f}%; MST 50s={mst:.2f}y; E(T)={o0[M.O['lifetime']]:.2f}")
json.dump(rows, open("validation.json", "w"), indent=1)
