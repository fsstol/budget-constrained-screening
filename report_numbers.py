"""Print every number reported in Section 5 from the JSON outputs (run in code2 or code2_old)."""
import json, os, sys
import numpy as np
import model2 as M
from app_base import ages_of

O = M.O
A = json.load(open("app_base.json"))
C = json.load(open("calibration.json"))
V = json.load(open("validation.json"))
V2 = json.load(open("validation2.json")) if os.path.exists("validation2.json") else None
w = np.array(A["w"]); G = M.GROUPS
pg = {k: np.array(v) for k, v in A["per_group"].items()}
P0, P16, P24, B0, B16, B24, PY0 = (A[k] for k in ("P0", "P16", "P24", "B0", "B16", "B24", "PY0"))
sol = A["sol"]; Pst = sol["P"]
print("== Table results")
print("w", np.round(w, 3), "E(T)", [round(x, 1) for x in pg["base"][:, O["lifetime"]]], round(PY0, 1))
for k in ("base", "g16", "g24"):
    lc = pg[k][:, O["lcost"]]; P = -pg[k][:, O["benefit"]]
    print(k, "lcost", [f"{x:,.0f}" for x in lc], f"{w@lc:,.0f}", "P%", [f"{x*100:.3f}" for x in P], f"{w@P*100:.3f}")
print(f"B0 {B0:,.0f} B16 {B16:,.0f} per woman-year {B16/PY0:.1f}; P0 {P0*100:.3f} P16 {P16*100:.3f} P24 {P24*100:.3f}; b40 extra cost {(B24/B16-1)*100:.1f}%")
print("== Optimum")
ex = (P16 - Pst) * 1e5
print(f"P* {Pst*100:.3f} extra {ex:.1f} pct of rec {ex/((P0-P16)*1e5)*100:.1f}% share of b40 gain {(P16-Pst)/(P16-P24)*100:.0f}%")
mb = A["min_budget_P16"]
print(f"min budget: incremental saving {(1-(mb-B0)/(B16-B0))*100:.1f}% total {(1-mb/B16)*100:.1f}%")
print(f"common ages {A['common']['ages']} extra {(P16-A['common']['P'])*1e5:.1f}")
lc = [r[O["lcost"]] for r in A["per_group"]["opt"]]; P = [-r[O["benefit"]] for r in A["per_group"]["opt"]]
for k, g in enumerate(G):
    j = sol["sel"][k]
    print(f"  {g:9s} ages {ages_of(j)} n={len(ages_of(j))} lcost {lc[k]:,.0f} P {P[k]*100:.3f} change {(P[k]+pg['g16'][k,O['benefit']])*1e5:+.0f}")
print(f"  overall lcost {w@np.array(lc):,.0f} P {w@np.array(P)*100:.3f} change {-ex:.0f}")
print("== Equimarginal")
print("greedy screens", [len(ages_of(j)) for j in sol["greedy_sel"]], "opt screens", [len(ages_of(j)) for j in sol["sel"]],
      "same", [a == b for a, b in zip(sol["greedy_sel"], sol["sel"])])
print("intervals x1e6", [[round(a*1e6, 2), round(b*1e6, 2)] for a, b in sol["intervals"]], "rho* x1e6", round(sol["rho"]*1e6, 2),
      "1/rho", round(1/sol["rho"]), "split", sol["split"])
print(f"opt {Pst*100:.4f} greedy {sol['greedy_P']*100:.4f} LP {sol['lp_P']*100:.4f}; gap greedy {(sol['greedy_P']-Pst)/Pst*100:.3f}% "
      f"gap LP {(Pst-sol['lp_P'])/Pst*100:.3f}% bound greedy-LP {(sol['greedy_P']-sol['lp_P'])/sol['lp_P']*100:.3f}%")
print("== Calibration")
for g in G:
    c = C[g]
    print(f"{g:9s} incAA {c['inc_target_aa']:.1f}/{c['inc_model_aa']:.1f} mort {c['mort_target_aa']:.1f}/{c['mort_model_aa']:.1f} "
          f"loc {c['loc_target']*100:.1f}/{c['loc_model']*100:.1f} red {c['red_target']*100:.1f}/{c['red_model']*100:.1f}")
    err = np.array(c["inc_model"]) / np.array(c["inc_target"]) - 1
    print("   inc err % by band (25-29..85+):", np.round(err[1:] * 100, 0), "max<70:", round(np.max(np.abs(err[1:10]))*100, 1),
          "max70+:", round(np.max(np.abs(err[10:]))*100, 1), "incAA err %", round((c['inc_model_aa']/c['inc_target_aa']-1)*100, 2))
    k = np.exp(c["calib"]["log_knots"]) * 1e5
    h1, h2 = M.post_dx_hazards(g)
    cb = c["calib"]
    print("   knots", [round(x, 1) for x in k], f"m_prog {cb['m_prog']:.2f} m_s1 {cb['m_surv1']:.2f} m_s2 {cb['m_surv2']:.2f} "
          f"h1 {h1:.4f}/{h1*cb['m_surv1']:.4f} h2 {h2:.3f}/{h2*cb['m_surv2']:.3f}")
print("== Validation")
for g in G:
    v = V[g]
    s = f"{g:9s} CDR {v['cdr_all']:.1f} pdx {v['pdx_sq']*100:.1f} pdeath {v['pdeath_sq']*100:.2f} overdx {v['overdx']*100:.1f}"
    if V2:
        v2 = V2[g]
        s += f" red40 {v2['red_b40-74']*100:.1f} redA40 {v2['red_a40-74']*100:.1f} tests {v2['tests_b40_74_per1000']:,.0f} alive100 {v2['alive100_none']*100:.1f}/{v2['alive100_b50']*100:.1f}"
    print(s)
if os.path.exists("app_extra.json"):
    E = json.load(open("app_extra.json"))
    print("== app_extra keys", list(E.keys()))
    print(json.dumps(E, default=float)[:3000])
