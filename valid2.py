"""Validation against CISNET (reductions of other strategies, mammograms) and censoring shares at age 100."""
import json
import numpy as np
import model2 as M

C = json.load(open("calibration.json"))
out = {}
for g in M.GROUPS:
    grp = M.Group(g, C[g]["calib"])
    o0, t0 = M.evaluate(grp, [], trace=True)
    p0 = -o0[M.O["benefit"]]
    r = {}
    for s in ("b50-74", "b40-74", "a40-74"):
        o = M.evaluate(grp, M.STRATEGIES[s])
        r["red_" + s] = 1 - (-o[M.O["benefit"]]) / p0
    o = M.evaluate(grp, M.STRATEGIES["b40-74"])
    # per 1,000 women alive at age 40, as reported by CISNET (life-table survival to 40)
    l40 = M.LT[g][M.LT_AGES.index(40)] / 1e5
    r["tests_b40_74_per1000"] = o[M.O["tests"]] * 1000 / l40
    # share alive at age 100 (administrative censoring)
    r["alive100_none"] = float(t0[-1, 0])
    o1, t1 = M.evaluate(grp, M.STRATEGIES["b50-74"], trace=True)
    r["alive100_b50"] = float(t1[-1, 0])
    out[g] = r
    print(g, {k: round(v, 4) for k, v in r.items()})
json.dump(out, open("validation2.json", "w"), indent=1)
