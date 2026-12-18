"""Robustness to policy-space restrictions, equity-constrained variant, and figures."""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.stats import gaussian_kde

import model2 as M
from mckp import exact_mckp, greedy_lp, pareto
from app_base import GRID, GRID3, mask_of, ages_of, load_groups, evaluate_groups, entrant_shares

A = json.load(open("app_base.json"))
res = np.load("res_base.npy")
w = np.array(A["w"])
M50 = mask_of(list(range(50, 75, 2)))
FULL = (1 << len(GRID)) - 1
B16 = A["B16"]
C = [res[g, :, M.O["lcost"]] for g in range(4)]
Bn = [res[g, :, M.O["benefit"]] for g in range(4)]
out = {}

# Equity-constrained allocation: every group at least as well off as under biennial 50-74
Ce, Be = [], []
for g in range(4):
    ok = Bn[g] >= Bn[g][M50] - 1e-15
    Ce.append(np.where(ok, C[g], 1e18)); Be.append(np.where(ok, Bn[g], -1.0))
ve, ce, se = exact_mckp(Ce, Be, w, B16)
out["equity"] = dict(P=-ve, cost=ce, sel=[int(j) for j in se], ages=[ages_of(j) for j in se],
                     Pg=[-res[g, se[g], M.O["benefit"]] for g in range(4)])
print("Equity-constrained: P=%.4f%%, extra deaths averted per 100k vs b50-74: %.1f" % (-ve * 100, (A["P16"] + ve) * 1e5))
for g in range(4):
    print("   %-9s %s P=%.3f%% (b50-74 %.3f%%)" % (M.GROUPS[g], ages_of(se[g]), -res[g, se[g], 1] * 100, -res[g, M50, 1] * 100))

# Common policy at B16
cw = w @ res[:, :, M.O["lcost"]]
bw = w @ res[:, :, M.O["benefit"]]
okc = np.where(cw <= B16 + 1e-9)[0]
jc = okc[np.argmax(bw[okc])]
out["common"] = dict(ages=ages_of(jc), P=-bw[jc], Pg=[-res[g, jc, 1] for g in range(4)], cost=cw[jc])
print("Common: %s P=%.4f%% extra=%.1f" % (ages_of(jc), -bw[jc] * 100, (A["P16"] + bw[jc]) * 1e5))

# 3-year grid (40, 43, ..., 73)
groups = load_groups()
res3 = evaluate_groups(groups, GRID3)
np.save("res_grid3.npy", res3)
C3 = [res3[g, :, M.O["lcost"]] for g in range(4)]
B3 = [res3[g, :, M.O["benefit"]] for g in range(4)]
v3, c3, s3 = exact_mckp(C3, B3, w, B16)
g3 = greedy_lp(C3, B3, w, B16)
out["grid3"] = dict(P=-v3, ages=[ages_of(j, GRID3) for j in s3], greedy=-g3["value"], lp=-g3["lp"], rho=g3["lam"],
                    intervals=g3["intervals"])
print("3-year grid: P=%.4f%% extra=%.1f greedy gap %.3f%% rho %.3e" % (-v3 * 100, (A["P16"] + v3) * 1e5,
      (v3 - g3["value"]) / (-v3) * 100, g3["lam"]))
print("   intervals:", [(round(a * 1e6, 2), round(b * 1e6, 2)) for a, b in g3["intervals"]])
for g in range(4):
    print("   %-9s %s" % (M.GROUPS[g], ages_of(s3[g], GRID3)))
json.dump(out, open("app_extra.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------ figures
sol = A["sol"]
colors = ["green", "blue", "crimson", "purple"]
cmaps = ["Greens", "Blues", "Reds", "Purples"]
for g in range(4):
    plt.figure(figsize=(6.4, 4.8))
    x = C[g]; y = -Bn[g]
    data = np.vstack([x, y])
    kde = gaussian_kde(data[:, ::7], bw_method=0.1)
    dx, dy = x.max() - x.min(), y.max() - y.min()
    xi, yi = np.mgrid[x.min() - 0.05 * dx:x.max() + 0.05 * dx:200j, y.min() - 0.05 * dy:y.max() + 0.05 * dy:200j]
    zi = kde(np.vstack([xi.ravel(), yi.ravel()]))
    plt.pcolormesh(xi, yi, zi.reshape(xi.shape), cmap=cmaps[g], shading="auto")
    p = pareto(C[g], Bn[g])
    plt.step(x[p], y[p], "o-k", markersize=1, linewidth=0.5, where="post", label="Efficient policies", zorder=1)
    plt.scatter([x[0]], [y[0]], c=colors[g], s=48, marker="x", label="No screening", zorder=2)
    plt.scatter([x[M50]], [y[M50]], c=colors[g], s=48, marker="D", label="Biennial 50-74", zorder=3)
    plt.scatter([x[FULL]], [y[FULL]], c=colors[g], s=48, marker="s", label="Biennial 40-74", zorder=3)
    j = sol["sel"][g]
    plt.scatter([x[j]], [y[j]], c=colors[g], s=110, marker="*", label="Optimal allocation", zorder=4)
    plt.title(M.GROUPS[g])
    plt.xlabel("Lifetime cost per woman (2012 US\\$)")
    plt.ylabel("Probability of dying from breast cancer")
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"fig_group_{g}.pdf", bbox_inches="tight")
    plt.close()

# population frontier
fr = A["frontier"]
b = np.array([f[0] for f in fr]); pz = np.array([f[1] for f in fr]); pl = np.array([f[2] for f in fr])
plt.figure(figsize=(6.4, 4.4))
plt.step(b, pz * 100, where="post", color="k", lw=1.2, label="Optimal allocation (exact)")
plt.plot(b, pl * 100, "--", color="gray", lw=1, label="LP relaxation (fractional)")
pts = [("No screening", A["B0"], A["P0"], "x"), ("Biennial 50-74, all groups", B16, A["P16"], "D"),
       ("Biennial 40-74, all groups", A["B24"], A["P24"], "s"),
       ("Best common schedule", out["common"]["cost"], out["common"]["P"], "^"),
       ("Optimal allocation at the 50-74 budget", B16, sol["P"], "*")]
for lab, xx, yy, mk in pts:
    plt.scatter([xx], [yy * 100], marker=mk, s=70 if mk != "*" else 140, label=lab, zorder=3)
plt.xlabel("Lifetime spending per woman (2012 US\\$)")
plt.ylabel("Probability of dying from breast cancer (%)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig_frontier.pdf", bbox_inches="tight")
plt.close()

# calibration figure: age-specific incidence under the status quo vs SEER (common axis) and relative error
Cb = json.load(open("calibration.json"))
col = {"White": "#2a78d6", "Black": "#eb6834", "Hispanic": "#1baf7a", "Other": "#eda100"}
mk = {"White": "o", "Black": "s", "Hispanic": "^", "Other": "D"}
off = {"White": 14, "Black": -12, "Other": 12, "Hispanic": -12}
mid = np.array([(lo + min(hi, 90)) / 2 for lo, hi in M.AGE_GROUPS])
with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for g in M.GROUPS:
        t = np.array(Cb[g]["inc_target"]); m = np.array(Cb[g]["inc_model"])
        a1.plot(mid, m, "-", color=col[g], lw=1.6, zorder=2)
        a1.plot(mid, t, mk[g], color=col[g], ms=4.5, mec="white", mew=0.6, ls="none", zorder=3, label=g)
        a1.text(mid[-1] + 1.2, m[-1] + off[g], g, color="#333333", va="center", fontsize=8)
        a2.plot(mid[1:], 100 * (m[1:] / t[1:] - 1), "-", marker=mk[g], color=col[g], lw=1.2, ms=3.5, label=g)
    a1.set_xlabel("Age"); a1.set_ylabel("Incidence per 100,000 women")
    a1.set_xlim(20, 97); a1.grid(axis="y", color="#e6e6e6", lw=0.6); a1.set_axisbelow(True)
    a1.set_title("Markers: SEER 2013-2017 (target); lines: model", fontsize=8.5, color="#444444")
    a2.axhspan(-5, 5, color="#efefef", zorder=0)
    a2.axhline(0, color="#999999", lw=0.8)
    a2.set_xlabel("Age"); a2.set_ylabel("Model vs. target (%)")
    a2.set_ylim(-12, 12); a2.grid(axis="y", color="#e6e6e6", lw=0.6)
    a2.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower left")
    a2.set_title("Relative error (shaded: within 5%)", fontsize=8.5, color="#444444")
    plt.tight_layout()
    plt.savefig("fig_calibration.pdf", bbox_inches="tight")
    plt.close()
print("figures written")
