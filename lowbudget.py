"""Low-budget comparison for the Discussion (settings without organized screening)."""
import json, sys
import numpy as np
import model2 as M
from mckp import exact_mckp, greedy_lp
from app_base import mask_of, entrant_shares, ages_of

res = np.load("res_base.npy")
w = entrant_shares(res)
M50 = mask_of(list(range(50, 75, 2)))
C = [res[g, :, M.O["lcost"]] for g in range(4)]
Bn = [res[g, :, M.O["benefit"]] for g in range(4)]
B0 = w @ res[:, 0, M.O["lcost"]]; B16 = w @ res[:, M50, M.O["lcost"]]
P0 = -(w @ res[:, 0, M.O["benefit"]]); P16 = -(w @ res[:, M50, M.O["benefit"]])
cw = w @ res[:, :, M.O["lcost"]]; bw = w @ res[:, :, M.O["benefit"]]
out = {}
for f in (0.25, 0.5, 1.0):
    B = B0 + f * (B16 - B0)
    v, c, sel = exact_mckp(C, Bn, w, B)
    gr = greedy_lp(C, Bn, w, B)
    ok = np.where(cw <= B + 1e-9)[0]
    j = ok[np.argmax(bw[ok])]
    r = dict(budget=B, opt_averted=(P0 + v) * 1e5, uniform_fraction_averted=f * (P0 - P16) * 1e5,
             common_averted=(P0 + bw[j]) * 1e5, common_ages=ages_of(int(j)), cost_per_death=1 / gr["lam"],
             screens=[len(ages_of(int(s))) for s in sel])
    out[str(f)] = r
    print(f, {k: (round(x, 1) if isinstance(x, float) else x) for k, x in r.items()})
json.dump(out, open("lowbudget.json", "w"), indent=1, default=float)
