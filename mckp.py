"""Exact MCKP (pairwise merging of efficient frontiers) and greedy LP algorithm (Algorithm 1)."""
import numpy as np

# # Optimisation
# --------------------------------------------------------------------------------------

def pareto(costs, benefits):
    """Indices of non-dominated policies (min cost, max benefit), sorted by cost."""
    order = np.lexsort((-benefits, costs))
    keep, best = [], -np.inf
    for j in order:
        if benefits[j] > best + 1e-15:
            keep.append(j)
            best = benefits[j]
    return np.array(keep, dtype=int)


def upper_hull(costs, benefits):
    """Indices (subset of Pareto set) on the upper concave envelope, sorted by cost."""
    p = pareto(costs, benefits)
    hull = []
    for j in p:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # remove b if it lies on or below segment a-j
            s_ab = (benefits[b] - benefits[a]) / (costs[b] - costs[a])
            s_bj = (benefits[j] - benefits[b]) / (costs[j] - costs[b])
            if s_ab <= s_bj:
                hull.pop()
            else:
                break
        hull.append(j)
    return np.array(hull)


def exact_mckp(C, Bn, w, budget):
    """Exact MCKP by pairwise Pareto merging.

    C, Bn: lists (one per group) of per-person cost / benefit arrays over all policies.
    Objective: max sum_i w_i b_i  s.t. sum_i w_i c_i <= budget.
    Returns (value, cost, chosen indices)."""
    fronts = []
    for c, b, wi in zip(C, Bn, w):
        p = pareto(c, b)
        fronts.append((wi * c[p], wi * b[p], [(int(j),) for j in p]))

    def merge(f1, f2):
        c1, b1, l1 = f1
        c2, b2, l2 = f2
        cc = (c1[:, None] + c2[None, :]).ravel()
        bb = (b1[:, None] + b2[None, :]).ravel()
        ok = cc <= budget + 1e-12
        cc, bb = cc[ok], bb[ok]
        ii = np.nonzero(ok.ravel())[0]
        p = pareto(cc, bb)
        n2 = len(c2)
        labels = [l1[ii[k] // n2] + l2[ii[k] % n2] for k in p]
        return cc[p], bb[p], labels

    f = fronts[0]
    for g in fronts[1:]:
        f = merge(f, g)
        if len(f[0]) == 0:
            return -np.inf, np.nan, None      # infeasible
    k = int(np.argmax(f[1]))
    return f[1][k], f[0][k], list(f[2][k])


def greedy_lp(C, Bn, w, budget):
    """Greedy LP relaxation of the MCKP (Sinha-Zoltners / Pisinger).

    Uses the upper concave envelope of each group.  Returns dict with greedy integer
    solution, LP value, split slope lambda, and per-group supergradient intervals."""
    hulls = [upper_hull(c, b) for c, b in zip(C, Bn)]
    sel = [0] * len(C)  # position on hull
    cost = sum(wi * c[h[0]] for wi, c, h in zip(w, C, hulls))
    val = sum(wi * b[h[0]] for wi, b, h in zip(w, Bn, hulls))
    if cost > budget:
        return None
    incs = []
    for g, (c, b, h) in enumerate(zip(C, Bn, hulls)):
        for k in range(1, len(h)):
            dc = c[h[k]] - c[h[k - 1]]
            db = b[h[k]] - b[h[k - 1]]
            incs.append((db / dc, g, k, w[g] * dc, w[g] * db))
    incs.sort(key=lambda x: -x[0])  # NON-INCREASING efficiency
    split = None
    for slope, g, k, wdc, wdb in incs:
        if cost + wdc <= budget + 1e-12:
            cost += wdc
            val += wdb
            sel[g] = k
        else:
            split = (slope, g, k, wdc, wdb)
            break
    if split is None:
        lam, lp = 0.0, val
    else:
        lam = split[0]
        lp = val + lam * (budget - cost)
    # supergradient interval of each group's envelope at the selected point
    intervals = []
    for g, (c, b, h) in enumerate(zip(C, Bn, hulls)):
        k = sel[g]
        left = (b[h[k]] - b[h[k - 1]]) / (c[h[k]] - c[h[k - 1]]) if k > 0 else np.inf
        right = (b[h[k + 1]] - b[h[k]]) / (c[h[k + 1]] - c[h[k]]) if k + 1 < len(h) else 0.0
        intervals.append((right, left))
    return dict(value=val, cost=cost, lp=lp, lam=lam, split=split,
                sel=[int(h[k]) for h, k in zip(hulls, sel)], intervals=intervals,
                hull_sizes=[len(h) for h in hulls],
                delta=(split[3] if split else 0.0))
