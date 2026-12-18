"""Write the LaTeX rows of the sensitivity tables (Tables 9 and 10) from sens2/sens3 outputs."""
import json
import math

NAMES = {
    "Base case": "Base case",
    "Budget x0.9": r"Budget $\times 0.9$", "Budget x1.1": r"Budget $\times 1.1$",
    "Black share x0.5": r"Black share $\times 0.5$ (6.3\%)", "Black share x2": r"Black share $\times 2$ (25.2\%)",
    "Equal population shares": "Equal population shares",
    "Sensitivity 0.75": "Sensitivity 0.75", "Sensitivity 0.95": "Sensitivity 0.95",
    "Specificity 0.85": "Specificity 0.85", "Specificity 0.93": "Specificity 0.93",
    "Screening cost x0.5": r"Screening cost $\times 0.5$", "Screening cost x1.5": r"Screening cost $\times 1.5$",
    "False-positive cost x0.5": r"False-positive cost $\times 0.5$", "False-positive cost x1.5": r"False-positive cost $\times 1.5$",
    "Initial treatment cost x0.5": r"Initial treatment cost $\times 0.5$", "Initial treatment cost x1.5": r"Initial treatment cost $\times 1.5$",
    "Terminal-care cost x0.5": r"Terminal-care cost $\times 0.5$", "Terminal-care cost x1.5": r"Terminal-care cost $\times 1.5$",
    "Progression u1->u2, 95% CI low": r"$u_1\to u_2$, lower 95\% limit", "Progression u1->u2, 95% CI high": r"$u_1\to u_2$, upper 95\% limit",
    "Symptomatic detection u1->t1, 95% CI low": r"$u_1\to t_1$, lower 95\% limit", "Symptomatic detection u1->t1, 95% CI high": r"$u_1\to t_1$, upper 95\% limit",
    "Symptomatic detection u2->t2, 95% CI low": r"$u_2\to t_2$, lower 95\% limit", "Symptomatic detection u2->t2, 95% CI high": r"$u_2\to t_2$, upper 95\% limit",
    "Post-diagnosis death rates x0.8": r"Post-diagnosis death rates $\times 0.8$", "Post-diagnosis death rates x1.2": r"Post-diagnosis death rates $\times 1.2$",
    "Onset rates x0.9": r"Onset rates $\times 0.9$", "Onset rates x1.1": r"Onset rates $\times 1.1$",
    "Common female life table": "Common female life table",
    "Also calibrated to CISNET reduction, biennial 40-74": r"CISNET 40--74 reduction as extra target",
    "Screening uptake x0.7": r"Screening uptake $\times 0.7$", "Screening uptake x1.2": r"Screening uptake $\times 1.2$",
    "u1->u2, lower 95% limit": r"$u_1\to u_2$, lower 95\% limit", "u1->u2, upper 95% limit": r"$u_1\to u_2$, upper 95\% limit",
    "Differences between groups halved": "Differences between groups halved",
    "No differences between groups": "No differences between groups",
}
ORDER1 = [["Base case"], ["Budget x0.9", "Budget x1.1"],
          ["Black share x0.5", "Black share x2", "Equal population shares"],
          ["Sensitivity 0.75", "Sensitivity 0.95", "Specificity 0.85", "Specificity 0.93"],
          ["Screening cost x0.5", "Screening cost x1.5", "False-positive cost x0.5", "False-positive cost x1.5",
           "Initial treatment cost x0.5", "Initial treatment cost x1.5", "Terminal-care cost x0.5", "Terminal-care cost x1.5"],
          ["Progression u1->u2, 95% CI low", "Progression u1->u2, 95% CI high",
           "Symptomatic detection u1->t1, 95% CI low", "Symptomatic detection u1->t1, 95% CI high",
           "Symptomatic detection u2->t2, 95% CI low", "Symptomatic detection u2->t2, 95% CI high"],
          ["Post-diagnosis death rates x0.8", "Post-diagnosis death rates x1.2", "Onset rates x0.9", "Onset rates x1.1",
           "Common female life table"]]
ORDER2 = [["Base case"], ["Also calibrated to CISNET reduction, biennial 40-74"],
          ["Screening uptake x0.7", "Screening uptake x1.2", "Sensitivity 0.75", "Sensitivity 0.95",
           "u1->u2, lower 95% limit", "u1->u2, upper 95% limit"],
          ["Differences between groups halved", "No differences between groups"]]


def f1(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n.f."
    return f"$-${-x:.1f}" if x < 0 else f"{x:.1f}"


NAMES2 = {"Also calibrated to CISNET reduction, biennial 40-74": r"CISNET 40--74 as extra target",
          "Screening uptake x0.7": r"Uptake $\times 0.7$", "Screening uptake x1.2": r"Uptake $\times 1.2$",
          "u1->u2, lower 95% limit": r"$u_1\to u_2$, lower limit", "u1->u2, upper 95% limit": r"$u_1\to u_2$, upper limit",
          "Differences between groups halved": "Group differences halved",
          "No differences between groups": "No group differences"}


def main():
    F = json.load(open("fixed_policy.json"))
    s2 = {r["name"]: r for r in json.load(open("sens2_all.json"))}
    blocks = []
    for blk in ORDER1:
        rows = []
        for n in blk:
            r = s2[n]
            fx = "--" if n.startswith("Budget") else f1(F["oneway"][n]["opt_extra"])
            rows.append(f"{NAMES[n]} & {r['P16']*100:.3f} & {r['Pstar']*100:.3f} & "
                        f"{f1(r['extra_per100k'])} & {f1(r['extra_eq'])} & {f1(r['extra_common'])} & {fx} & "
                        f"{'/'.join(str(x) for x in r['screens'])} & {r['cost_per_death']/1000:.0f} \\\\")
        blocks.append("\n".join(rows))
    open("sens_rows.tex", "w").write("\n\\midrule\n".join(blocks) + "\n")

    s3 = {r["name"]: r for r in json.load(open("sens3_all.json"))}
    b = s2["Base case"]
    A = json.load(open("app_base.json"))
    grid = list(range(40, 75, 2))
    start = [[a for k, a in enumerate(grid) if (j >> k) & 1][0] for j in A["sol"]["sel"]]
    s3["Base case"] = dict(P0=b["P0"], P16=b["P16"], Pstar=b["Pstar"], extra=b["extra_per100k"], extra_eq=b["extra_eq"],
                           extra_common=b["extra_common"], start=start, screens=b["screens"], cost_per_death=b["cost_per_death"])
    blocks = []
    for blk in ORDER2:
        rows = []
        for n in blk:
            r = s3[n]
            name = NAMES2.get(n, NAMES[n]) + (r" (Table~\ref{tab:sensitivity})" if n == "Base case" else "")
            fx = r["extra"] if n == "Base case" else F["recal"][n]["opt_extra"]
            rows.append(f"{name} & {r['P16']*100:.3f} & {r['Pstar']*100:.3f} & "
                        f"{f1(r['extra'])} & {f1(r['extra_eq'])} & {f1(r['extra_common'])} & {f1(fx)} & "
                        f"{'/'.join(str(x) for x in r['start'])} & {'/'.join(str(x) for x in r['screens'])} & "
                        f"{r['cost_per_death']/1000:.0f} \\\\")
        blocks.append("\n".join(rows))
    open("sens2_rows.tex", "w").write("\n\\midrule\n".join(blocks) + "\n")
    print(open("sens_rows.tex").read())
    print(open("sens2_rows.tex").read())


if __name__ == "__main__":
    main()
