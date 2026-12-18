"""Computational benchmark (Table 4): Monte Carlo simulation vs flooding (Python and C), White group, no screening.

Run when the machine is otherwise idle; timings are wall-clock on one core.
"""
import json
import sys
import time
import numpy as np

import model2 as M

calib = json.load(open("calibration.json"))["White"]["calib"]
N_SIM = 100_000
rows = {}


def set_resolution(dt):
    M.DT = dt
    M.N = int(round(100 / dt))
    M.AGES = np.arange(M.N) * dt


def flood_python(a, screen_steps=()):
    """Pure-Python forward recursion (same as the C code)."""
    sh, P, surv = a["sh"], a["probs"], a["surv"]
    H, U1, U2, T1, T2 = 1.0, 0.0, 0.0, 0.0, 0.0
    death = ly = cost = 0.0
    dt = M.DT
    screens = set(screen_steps)
    s1, s2 = a["sens"]
    for i in range(1, M.N):
        p = P[i - 1]
        s = surv[i]
        a1, b1, a2, b2 = (1 - s1, s1, 1 - s2, s2) if i in screens else (1.0, 0.0, 1.0, 0.0)
        if i in screens:
            cost += ((H + U1 + U2) * a["c_test"] + H * (1 - a["spec"]) * a["cfp"][i]) * s
        d1, d2 = U1 * b1, U2 * b2
        U1r, U2r = U1 * a1, U2 * a2
        f1, f2 = U1r * p[2], U2r * p[4]
        dc1, dc2 = T1 * p[6], T2 * p[8]
        cost += ((d1 + f1) * a["c_dx1"] + (d2 + f2) * a["c_dx2"] + dc1 * a["c_term1"] + dc2 * a["c_term2"]) * s
        death += (dc1 + dc2) * s
        ly += (H + U1 + U2 + T1 + T2) * dt * s
        H, U1, U2, T1, T2 = sh[i], (sh[i - 1] - sh[i]) + U1r * p[0], U1r * p[1] + U2r * p[3], d1 + f1 + T1 * p[5], d2 + f2 + T2 * p[7]
    return cost / ly, death, ly


def simulate(a, n, rng):
    """Monte Carlo simulation of n independent lifetimes on the same discretized model (no screening)."""
    sh, P, surv = a["sh"], a["probs"], a["surv"]
    state = np.zeros(n, dtype=np.int8)          # 0 H, 1 U1, 2 U2, 3 T1, 4 T2, 5 Dc, 6 Do
    life = np.zeros(n)
    cost = np.zeros(n)
    for i in range(1, M.N):
        alive = state < 5
        life[alive] += M.DT
        u = rng.random(n)
        p = P[i - 1]
        # other-cause death during the step (conditional on survival to i-1)
        q_o = 1.0 - surv[i] / surv[i - 1]
        die_o = alive & (u < q_o)
        v = rng.random(n)
        new = state.copy()
        h = (state == 0) & ~die_o
        new[h & (v < 1.0 - sh[i] / sh[i - 1])] = 1
        m = (state == 1) & ~die_o
        new[m & (v < p[1])] = 2
        to_t1 = m & (v >= p[1]) & (v < p[1] + p[2]); new[to_t1] = 3
        m = (state == 2) & ~die_o
        to_t2 = m & (v < p[4]); new[to_t2] = 4
        m = (state == 3) & ~die_o
        dc1 = m & (v < p[6]); new[dc1] = 5
        m = (state == 4) & ~die_o
        dc2 = m & (v < p[8]); new[dc2] = 5
        new[die_o] = 6
        cost[to_t1] += a["c_dx1"]; cost[to_t2] += a["c_dx2"]
        cost[dc1] += a["c_term1"]; cost[dc2] += a["c_term2"]
        state = new
        if not (state < 5).any():
            break
    return cost.sum() / life.sum(), (state == 5).mean(), life.mean()


if __name__ == "__main__":
    lib_ok = True
    for dt in [float(x) for x in sys.argv[1:]] or [1.0, 0.1, 0.01]:
        set_resolution(dt)
        g = M.Group("White", calib)
        a = g.arrays()
        rng = np.random.default_rng(0)
        t0 = time.perf_counter(); sc, sp, sl = simulate(a, N_SIM, rng); t_sim = time.perf_counter() - t0
        t0 = time.perf_counter(); fc, fp_, fl = flood_python(a); t_py = time.perf_counter() - t0
        reps = 200 if dt < 0.05 else 2000
        t0 = time.perf_counter()
        for _ in range(reps):
            o = M.evaluate(g, [])
        t_c = (time.perf_counter() - t0) / reps
        # exclude the array set-up (done once per group in practice): time the evaluation loop only
        st = np.ascontiguousarray(np.array([-1], dtype=np.int64)); out = np.zeros(len(M.OUT))
        M._setup(g)
        t0 = time.perf_counter()
        for _ in range(reps):
            M._lib.eval_policy(st, out, None)
        t_c_eval = (time.perf_counter() - t0) / reps
        rows[str(dt)] = dict(sim_time=t_sim, sim_cost=sc, sim_obj=sp, sim_life=sl, py_time=t_py, py_cost=fc,
                             py_obj=fp_, c_time=t_c_eval, c_time_with_setup=t_c, c_cost=out[0], c_obj=-out[1],
                             c_life=out[2], se_obj=float(np.sqrt(sp * (1 - sp) / N_SIM)))
        print(f"dt={dt}: sim {t_sim:.2f}s cost {sc:.3f} P {sp*100:.3f}% (SE {rows[str(dt)]['se_obj']*100:.3f}) life {sl:.2f} | "
              f"py flood {t_py*1e3:.2f}ms cost {fc:.3f} P {fp_*100:.3f}% | C {t_c_eval*1e3:.4f}ms cost {out[0]:.3f} P {-out[1]*100:.3f}% life {out[2]:.2f}",
              flush=True)
    json.dump(rows, open("bench.json", "w"), indent=1)
