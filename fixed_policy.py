"""Robustness of the base-case allocation without re-optimization.

For every one-way scenario (Table 9) and every recalibrated scenario (Table 10), the optimal allocation of the
base case and the base-case allocation in which no group is worse off are kept fixed and evaluated under the
scenario's inputs, together with no screening and the 2016 recommendation (biennial 50-74 for all women).
Reports the extra deaths averted per 100,000 women relative to the recommendation, the cost relative to the
recommendation under the same inputs, and whether any group is worse off than under the recommendation.

Writes fixed_policy.json.
"""
import copy
import json
import numpy as np
import model2 as M
import sens2
from app_base import GRID, ages_of, load_groups, entrant_shares

A = json.load(open("app_base.json"))
E = json.load(open("app_extra.json"))
B50 = list(range(50, 75, 2))
OPT = [ages_of(j) for j in A["sol"]["sel"]]
EQ = [ages_of(j) for j in E["equity"]["sel"]]


def small_res(groups):
    """res-like array (4 groups, 4 policies: none, b50-74, optimal, no-worse, n_out)."""
    return np.array([[M.evaluate(g, p) for p in ([], B50, OPT[k], EQ[k])] for k, g in enumerate(groups)])


def summarize(res, pop):
    w = entrant_shares(res, pop)
    b = res[:, :, M.O["benefit"]]
    c = res[:, :, M.O["lcost"]]
    P16 = -(w @ b[:, 1])
    C16 = w @ c[:, 1]
    out = dict(P16=P16)
    for j, name in ((2, "opt"), (3, "eq")):
        out[name + "_extra"] = (P16 + w @ b[:, j]) * 1e5
        out[name + "_cost"] = (w @ c[:, j]) / C16 - 1
        harm = (b[:, 1] - b[:, j]) * 1e5           # increase in group mortality vs recommendation, per 100,000
        out[name + "_worse_groups"] = [M.GROUPS[k] for k in range(4) if harm[k] > 1e-9]
        out[name + "_max_harm"] = float(harm.max())
    return out


def main():
    out = {"oneway": {}, "recal": {}}
    s2 = {r["name"]: r for r in json.load(open("sens2_all.json"))}
    for name, gmods, opts in sens2.scenarios():
        if name.startswith("Budget"):
            continue
        groups = load_groups()
        for g in groups:
            for k, v in gmods.items():
                setattr(g, k, copy.deepcopy(v))
        pop = M.SHARES.copy()
        if "black" in opts:
            bsh = pop[1] * opts["black"]
            pop = pop * (1 - bsh) / (1 - pop[1]); pop[1] = bsh
        if opts.get("equal"):
            pop = np.full(4, 0.25)
        r = summarize(small_res(groups), pop)
        r["reopt_extra"] = s2[name]["extra_per100k"]
        out["oneway"][name] = r
        print(f"{name:42s} fixed opt {r['opt_extra']:6.1f} (cost {r['opt_cost']*100:+.2f}%) re-opt {r['reopt_extra']:6.1f} | "
              f"fixed no-worse {r['eq_extra']:6.1f} (cost {r['eq_cost']*100:+.2f}%) worse: {r['eq_worse_groups']} {r['eq_max_harm']:.1f}",
              flush=True)

    import sens3
    s3 = json.load(open("sens3_all.json"))
    s3 = {r["name"]: r for r in s3}
    for name, mod, extra40 in sens3.SCEN:
        sens3.reset()
        mod()
        calibs = s3[name]["calib"]
        if isinstance(calibs, str):
            calibs = eval(calibs, {"np": np, "array": np.array, "float64": float})
        groups = [M.Group(g, calibs[g]) for g in M.GROUPS]
        r = summarize(small_res(groups), M.SHARES)
        r["reopt_extra"] = s3[name]["extra"]
        out["recal"][name] = r
        print(f"{name:52s} fixed opt {r['opt_extra']:6.1f} (cost {r['opt_cost']*100:+.2f}%) re-opt {r['reopt_extra']:6.1f} | "
              f"fixed no-worse {r['eq_extra']:6.1f} (cost {r['eq_cost']*100:+.2f}%) worse: {r['eq_worse_groups']} {r['eq_max_harm']:.1f}",
              flush=True)
    sens3.reset()
    json.dump(out, open("fixed_policy.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
