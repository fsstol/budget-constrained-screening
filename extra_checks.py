"""Additional checks requested in the final internal review (R2).

1. Population-level model values for the benchmarks of Table 3 (benchmarks refer to all U.S. women).
2. Outcomes omitted by stopping the model at age 100: state masses at 100 under no screening, the
   2016 recommendation, the optimal allocation and the no-group-worse-off allocation, a bound on the
   difference in omitted breast cancer deaths between policies, and an estimate of the omitted deaths
   obtained by continuing the model beyond 100 with constant rates.
3. Greedy and LP gaps of the base case and the one-way scenarios in deaths per 100,000 women.

Writes extra_checks.json.
"""
import json
import numpy as np
import model2 as M
from app_base import GRID, mask_of, ages_of, load_groups

A = json.load(open("app_base.json"))
E = json.load(open("app_extra.json"))
w = np.array(A["w"])
groups = load_groups()
B50 = list(range(50, 75, 2))
POL = {"none": [[]] * 4, "b50-74": [B50] * 4,
       "optimal": [ages_of(j) for j in A["sol"]["sel"]],
       "no_worse": [ages_of(j) for j in E["equity"]["sel"]]}


def recursion(grp, ages):
    """Python replica of the C recursion (libc2/model2.c); returns the probability of breast cancer death
    before 100 and the masses (per entrant) of H, U1, U2, T1, T2 alive at the end of the age grid."""
    a = grp.arrays()
    sh, P, S = a["sh"], a["probs"], a["surv"]
    st = set(int(round(x / M.DT)) for x in ages)
    s1, s2 = a["sens"]
    H, U1, U2, T1, T2 = 1.0, 0.0, 0.0, 0.0, 0.0
    death = 0.0
    for i in range(1, M.N):
        p = P[i - 1]
        b1 = s1 if i in st else 0.0
        b2 = s2 if i in st else 0.0
        d1, d2 = U1 * b1, U2 * b2
        U1r, U2r = U1 - d1, U2 - d2
        f1, f2, g12 = U1r * p[2], U2r * p[4], U1r * p[1]
        dc1, dc2 = T1 * p[6], T2 * p[8]
        death += (dc1 + dc2) * S[i]
        nH = sh[i]
        nU1 = (sh[i - 1] - sh[i]) + U1r * p[0]
        nU2 = g12 + U2r * p[3]
        nT1 = d1 + f1 + T1 * p[5]
        nT2 = d2 + f2 + T2 * p[7]
        H, U1, U2, T1, T2 = nH, nU1, nU2, nT1, nT2
    s = S[M.N - 1]
    return death, dict(H=H * s, U1=U1 * s, U2=U2 * s, T1=T1 * s, T2=T2 * s)


def post100_probs(grp, mu):
    """Probability of eventual breast cancer death for a woman in each state at age 100, continuing with
    constant rates: onset at its age-90 level, Duffy rates of the oldest band, post-diagnosis hazards,
    and other-cause hazard mu."""
    h_on = M.onset_hazard(grp.log_knots)[-1] * grp.onset_mult
    r12, r1c, r2c = M.duffy_rates(60, grp.duffy_mult)
    r12 *= grp.m_prog
    h1, h2 = M.post_dx_hazards(grp.name, grp.surv_extra)
    h1 *= grp.m_surv1
    h2 *= grp.m_surv2
    qT1, qT2 = h1 / (h1 + mu), h2 / (h2 + mu)
    qU2 = r2c / (r2c + mu) * qT2
    qU1 = (r1c * qT1 + r12 * qU2) / (r12 + r1c + mu)
    qH = h_on / (h_on + mu) * qU1
    return dict(H=qH, U1=qU1, U2=qU2, T1=qT1, T2=qT2)


def main():
    out = {}
    # ---------------- 1. population-level benchmarks
    V = json.load(open("validation.json"))
    V2 = json.load(open("validation2.json"))
    agg = {}
    cdr_num = cdr_den = 0.0
    for k, (g, grp) in enumerate(zip(M.GROUPS, groups)):
        ob, tb = M.evaluate(grp, M.STATUS_QUO_AGES, trace=True)
        idx = [int(round(x / M.DT)) for x in M.STATUS_QUO_AGES]
        cdr_num += w[k] * tb[idx, 4].sum()
        cdr_den += w[k] * tb[idx, 5].sum()
    agg["cdr_b50_74"] = cdr_num / cdr_den * 1000
    for s in ("b40-74", "a40-74", "b50-74"):
        num = den = 0.0
        for k, grp in enumerate(groups):
            num += w[k] * -M.evaluate(grp, M.STRATEGIES[s])[M.O["benefit"]]
            den += w[k] * -M.evaluate(grp, [])[M.O["benefit"]]
        agg["red_" + s] = 1 - num / den
    tests = sum(w[k] * M.evaluate(grp, M.STRATEGIES["b40-74"])[M.O["tests"]] for k, grp in enumerate(groups))
    l40 = sum(w[k] * M.LT[g][M.LT_AGES.index(40)] / 1e5 for k, g in enumerate(M.GROUPS))
    agg["tests_b40_74_per1000"] = tests * 1000 / l40
    agg["pdx_sq"] = sum(w[k] * V[g]["pdx_sq"] for k, g in enumerate(M.GROUPS))
    agg["pdeath_sq"] = sum(w[k] * V[g]["pdeath_sq"] for k, g in enumerate(M.GROUPS))
    out["aggregate"] = agg
    print("Population-level model values:", {k: round(v, 4) for k, v in agg.items()})

    # ---------------- 2. outcomes after age 100
    i95 = M.LT_AGES.index(95)
    cens = {}
    for k, (g, grp) in enumerate(zip(M.GROUPS, groups)):
        lt = M.LT[grp.life_table]
        mu = -np.log(lt[i95 + 1] / lt[i95]) / 5.0          # other-cause hazard at 95-100 (lower than at 100+)
        q = post100_probs(grp, mu)
        cens[g] = dict(mu=mu, q=q)
        for name, pols in POL.items():
            death, mass = recursion(grp, pols[k])
            c_out = M.evaluate(grp, pols[k])
            assert abs(death + c_out[M.O["benefit"]]) < 1e-12, (g, name, death, c_out[M.O["benefit"]])
            omitted = sum(mass[s] * q[s] for s in mass)
            cens[g][name] = dict(mass=mass, alive=sum(mass.values()), cancer=mass["U1"] + mass["U2"] + mass["T1"] + mass["T2"],
                                 omitted_deaths=omitted, death_before_100=death)
    pop = {}
    for name in POL:
        pop[name] = dict(
            alive=sum(w[k] * cens[g][name]["alive"] for k, g in enumerate(M.GROUPS)),
            cancer=sum(w[k] * cens[g][name]["cancer"] for k, g in enumerate(M.GROUPS)),
            omitted=sum(w[k] * cens[g][name]["omitted_deaths"] for k, g in enumerate(M.GROUPS)),
            death=sum(w[k] * cens[g][name]["death_before_100"] for k, g in enumerate(M.GROUPS)))
    # rigorous bound on the difference in omitted deaths: H mass is policy-independent and q <= 1
    def bound(a, b):
        return sum(w[k] * sum(abs(cens[g][a]["mass"][s] - cens[g][b]["mass"][s]) for s in ("U1", "U2", "T1", "T2"))
                   for k, g in enumerate(M.GROUPS))
    cmp = {}
    for a, b in (("optimal", "b50-74"), ("no_worse", "b50-74"), ("b50-74", "none")):
        d_before = (pop[b]["death"] - pop[a]["death"]) * 1e5
        d_omit = (pop[a]["omitted"] - pop[b]["omitted"]) * 1e5
        cmp[f"{a}_vs_{b}"] = dict(averted_before_100=d_before, extra_omitted_after_100=d_omit,
                                  averted_lifetime=d_before - d_omit, bound_abs_diff_omitted=bound(a, b) * 1e5)
    out["censoring"] = dict(groups=cens, population=pop, comparisons=cmp)
    for k_, v in cmp.items():
        print(k_, {kk: round(vv, 2) for kk, vv in v.items()})
    for name in POL:
        print(name, {kk: round(vv * 1e5, 1) for kk, vv in pop[name].items()}, "per 100,000")

    # ---------------- 3. greedy and LP gaps in deaths per 100,000
    rows = json.load(open("sens2_all.json"))
    gaps = {r["name"]: dict(greedy=r["gap_greedy"] * r["Pstar"] * 1e5, lp=r["gap_lp"] * r["Pstar"] * 1e5,
                            gain=r["extra_per100k"]) for r in rows}
    out["gaps_oneway"] = gaps
    fixed = [v for k, v in gaps.items() if not k.startswith("Budget")]
    print("one-way (fixed budget): greedy gap max %.1f, LP gap max %.2f per 100,000" %
          (max(v["greedy"] for v in fixed), max(v["lp"] for v in fixed)))
    rows3 = json.load(open("sens3_all.json"))
    out["gaps_recal"] = {r["name"]: dict(greedy=r["gap_greedy"] * r["Pstar"] * 1e5, lp=r["gap_lp"] * r["Pstar"] * 1e5,
                                         gain=r["extra"]) for r in rows3}
    for k_, v in out["gaps_recal"].items():
        print("  recal", k_, {kk: round(vv, 2) for kk, vv in v.items()})
    json.dump(out, open("extra_checks.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
