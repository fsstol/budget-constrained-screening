"""Recalibrated breast cancer case study (R2 revision): inputs, evaluator wrapper and calibration.

All inputs are documented in INPUTS below with their sources. Costs are 2012 US dollars.
"""
import ctypes
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.01
N = 10000                      # age steps: ages 0, 0.01, ..., 99.99
AGES = np.arange(N) * DT
GROUPS = ["White", "Black", "Hispanic", "Other"]
SHARES = np.array([0.593, 0.126, 0.189, 0.092])     # 2021 U.S. Census Bureau estimates (as in R1)

# ----------------------------------------------------------------------------------------------
# Sourced inputs
# ----------------------------------------------------------------------------------------------
# Natural history after onset: Duffy, Day, Tabar, Chen, Smith (1997) JNCI Monographs 22:93-97,
# five-state Markov model (Swedish Two-County trial), Table 3, rates per year by age band.
DUFFY = {  # age band lower bounds -> (pre- -> pre+, pre- -> clin-, pre+ -> clin+)
    40: (0.35, 0.26, 2.11),
    50: (0.23, 0.18, 0.85),
    60: (0.15, 0.20, 0.61),
}
DUFFY_CI = {  # 95% confidence intervals, same order
    40: ((0.22, 0.55), (0.16, 0.42), (1.09, 4.08)),
    50: ((0.15, 0.35), (0.11, 0.29), (0.54, 1.33)),
    60: ((0.10, 0.23), (0.13, 0.30), (0.41, 0.91)),
}

# Screening mammography performance: Lehman et al. (2017) Radiology 283(1):49-58 (BCSC).
SENS = 0.869
SPEC = 0.889

# Costs (2012 USD): Stout et al. (2014) JNCI 106(6):dju092, Table 1 (CMS fee schedule; Yabroff et al. 2008).
C_TEST = 139.89                        # digital screening mammogram
FP_IMAGING = 134.80                    # every false positive
FP_INVASIVE_SHARE = 0.106              # share of false positives with invasive procedures
FP_INVASIVE = {40: 890.20, 50: 1290.68, 65: 1297.67, 75: 1374.69}
DX_WORKUP = 2053.74                    # diagnostic work-up of a cancer (true positive, ages 50-64)
INITIAL = {"L": 13055.0, "R": 24682.0, "D": 38119.0}     # first 12 months after diagnosis
TERMINAL = {"L": 35335.0, "R": 41825.0, "D": 58665.0}    # last 12 months of life

# 5-year relative survival by stage, SEER Cancer Statistics Review 1975-2017, Table 4.13 (2010-2016).
SURV5 = {
    "White": {"L": 99.2, "R": 86.8, "D": 29.4},
    "Black": {"L": 96.1, "R": 77.7, "D": 19.4},
    "All": {"L": 98.9, "R": 85.7, "D": 28.1},
}
# Stage distribution (% localized, regional, distant): SEER CSR Table 4.13 (White, Black, 2010-2016);
# Giaquinto et al. (2024) CA Cancer J Clin 74:477-495 (Hispanic, Asian American/Pacific Islander, 2017-2021).
STAGE = {
    "White": (64, 29, 6), "Black": (55, 35, 9), "Hispanic": (60, 31, 6), "Other": (65, 27, 5),
}
SURV_SOURCE = {"White": "White", "Black": "Black", "Hispanic": "All", "Other": "All"}

# Female life tables 2019 by race and Hispanic origin: Arias & Xu (2022) NVSR 70(19), Table B, l(x).
LT_AGES = [0, 10, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
LT = {
    "White":    [100000, 99496, 99300, 98710, 97557, 96731, 95539, 93794, 91215, 87624, 82837, 75669, 65000, 49736, 30472, 12484, 2727],
    "Black":    [100000, 98770, 98489, 97673, 96085, 94834, 93107, 90585, 86925, 81780, 75243, 66928, 55927, 41774, 25844, 11784, 3433],
    "Hispanic": [100000, 99429, 99255, 98831, 98155, 97644, 96835, 95668, 93886, 91184, 87458, 81806, 73225, 59976, 41313, 20618, 6113],
    "Other":    [100000, 99590, 99481, 99269, 98946, 98676, 98227, 97525, 96547, 94997, 92404, 88265, 81423, 69597, 50601, 26519, 7862],
    "Total":    [100000, 99358, 99157, 98594, 97532, 96748, 95612, 93921, 91391, 87802, 82990, 75903, 65404, 50324, 31124, 13035, 2976],
}

# Status quo used for calibration: biennial screening 50-74 with uptake from White et al. (2017)
# MMWR 66(8):201-206 (women 50-74 with a mammogram in the past 2 years, 2015).
UPTAKE = {"White": 0.718, "Black": 0.743, "Hispanic": 0.721, "Other": 0.661}
STATUS_QUO_AGES = list(range(50, 75, 2))

# Calibration targets (2013-2017): SEER CSR 1975-2017, Table 4.11 (age-specific incidence, all races,
# Whites, Blacks), Table 4.18 (age-adjusted incidence and mortality by race/ethnicity).
AGE_GROUPS = [(20, 25), (25, 30), (30, 35), (35, 40), (40, 45), (45, 50), (50, 55), (55, 60), (60, 65),
              (65, 70), (70, 75), (75, 80), (80, 85), (85, 100)]
INC_ALL = [1.6, 10.0, 29.4, 64.4, 130.7, 197.1, 236.4, 269.0, 342.3, 426.5, 470.2, 458.9, 413.5, 326.1]
INC_WHITE = [1.6, 9.9, 28.9, 63.5, 131.0, 199.1, 238.5, 271.2, 349.5, 441.3, 489.5, 480.8, 433.3, 335.3]
INC_BLACK = [2.0, 11.4, 32.5, 71.0, 126.1, 181.8, 232.1, 276.6, 334.1, 402.1, 428.1, 439.6, 393.4, 338.1]
AA_INC = {"All": 128.5, "Whites": 131.3, "White": 137.3, "Black": 124.8, "Hispanic": 99.1, "Other": 102.9}
AA_MORT = {"White": 20.3, "Black": 27.6, "Hispanic": 14.0, "Other": 11.4}

# Model benchmark: CISNET median results, Trentham-Dietz et al. (2024) JAMA, doi:10.1001/jama.2023.24766
# (100% adherence, cohort followed from age 40). Relative breast cancer mortality reduction vs no screening.
CISNET_RED = {  # strategy -> (all women, Black women)
    "b50-74": (0.254, 1 - 30.0 / 39.3),
    "b40-74": (0.300, 1 - 28.8 / 39.3),
    "a40-74": (0.370, 1 - 26.0 / 39.3),
}
STRATEGIES = {"b50-74": list(range(50, 75, 2)), "b40-74": list(range(40, 75, 2)), "a40-74": list(range(40, 75))}


def incidence_targets(g):
    if g == "White":
        return np.array(INC_WHITE) * AA_INC["White"] / AA_INC["Whites"]
    if g == "Black":
        return np.array(INC_BLACK)
    return np.array(INC_ALL) * AA_INC[g] / AA_INC["All"]


def localized_share_target(g):
    L, R, D = STAGE[g]
    return L / (L + R + D)


# 2000 U.S. standard population, 19 age groups (per million).
STD = np.array([13818, 55317, 72533, 73032, 72169, 66478, 64529, 71044, 80762, 81851,
                72118, 62716, 48454, 38793, 34264, 31773, 26999, 17842, 15508], dtype=float)
STD_EDGES = [0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 101]


# ----------------------------------------------------------------------------------------------
# Construction of per-age arrays
# ----------------------------------------------------------------------------------------------
def life_table_survival(g):
    la, lx = np.array(LT_AGES, float), np.log(np.array(LT[g], float) / 1e5)
    return np.ascontiguousarray(np.exp(np.interp(AGES, la, lx)))


KNOTS = np.array([20, 30, 40, 50, 60, 70, 80, 90], float)


def onset_hazard(log_knots):
    """Piecewise log-linear onset hazard; decays below age 20, constant above 90."""
    lh = np.interp(AGES, KNOTS, log_knots)
    young = AGES < KNOTS[0]
    lh[young] = log_knots[0] - 0.5 * (KNOTS[0] - AGES[young])
    return np.exp(lh)


def duffy_rates(age, mult=(1.0, 1.0, 1.0)):
    band = 40 if age < 50 else (50 if age < 60 else 60)
    r = DUFFY[band]
    return r[0] * mult[0], r[1] * mult[1], r[2] * mult[2]


def post_dx_hazards(g, surv_mult=1.0, surv5=None):
    s = surv5 if surv5 is not None else SURV5[SURV_SOURCE[g]]
    L, R, D = STAGE[g]
    s_late = (R * s["R"] + D * s["D"]) / (R + D) / 100.0
    h1 = -np.log(s["L"] / 100.0) / 5.0
    h2 = -np.log(s_late) / 5.0
    return h1 * surv_mult, h2 * surv_mult


def stage_weighted_costs(g, init_mult=1.0, term_mult=1.0, workup=DX_WORKUP):
    L, R, D = STAGE[g]
    w = np.array([R, D], float) / (R + D)
    c1 = INITIAL["L"] * init_mult + workup
    c2 = (w[0] * INITIAL["R"] + w[1] * INITIAL["D"]) * init_mult + workup
    t1 = TERMINAL["L"] * term_mult
    t2 = (w[0] * TERMINAL["R"] + w[1] * TERMINAL["D"]) * term_mult
    return c1, c2, t1, t2


def fp_cost_array(mult=1.0):
    key = np.where(AGES < 50, 40, np.where(AGES < 65, 50, np.where(AGES < 75, 65, 75)))
    inv = np.vectorize(FP_INVASIVE.get)(key)
    return (FP_IMAGING + FP_INVASIVE_SHARE * inv) * mult


class Group:
    """All inputs for one risk group; attributes can be overridden for sensitivity analysis."""

    def __init__(self, g, calib):
        self.name = g
        self.log_knots = np.array(calib["log_knots"], float)
        self.m_prog = calib["m_prog"]
        self.m_surv1 = calib.get("m_surv1", calib.get("m_surv"))
        self.m_surv2 = calib.get("m_surv2", calib.get("m_surv"))
        self.duffy_mult = [1.0, 1.0, 1.0]       # multipliers on (pre->pre+, pre->clin-, pre+->clin+)
        self.duffy_override = None              # optional dict band -> rates
        self.sens = (SENS, SENS)
        self.spec = SPEC
        self.c_test = C_TEST
        self.fp_mult = 1.0
        self.init_mult = 1.0
        self.term_mult = 1.0
        self.onset_mult = 1.0
        self.surv_extra = 1.0
        self.life_table = g

    def arrays(self):
        h_on = onset_hazard(self.log_knots) * self.onset_mult
        sh = np.exp(-np.concatenate([[0.0], np.cumsum(h_on[:-1] * DT)]))
        h1, h2 = post_dx_hazards(self.name, self.surv_extra)
        h1 *= self.m_surv1
        h2 *= self.m_surv2
        band = np.where(AGES < 50, 40, np.where(AGES < 60, 50, 60))
        rates = np.empty((N, 3))
        for b in (40, 50, 60):
            r = self.duffy_override[b] if self.duffy_override is not None else duffy_rates(b, self.duffy_mult)
            rates[band == b] = r
        r12 = rates[:, 0] * self.m_prog
        r1c = rates[:, 1]
        r2c = rates[:, 2]
        r1 = r12 + r1c
        e1 = -np.expm1(-r1 * DT)
        probs = np.column_stack([np.exp(-r1 * DT), r12 / r1 * e1, r1c / r1 * e1,
                                 np.exp(-r2c * DT), -np.expm1(-r2c * DT),
                                 np.full(N, np.exp(-h1 * DT)), np.full(N, -np.expm1(-h1 * DT)),
                                 np.full(N, np.exp(-h2 * DT)), np.full(N, -np.expm1(-h2 * DT))])
        surv = life_table_survival(self.life_table)
        cfp = fp_cost_array(self.fp_mult)
        c1, c2, t1, t2 = stage_weighted_costs(self.name, self.init_mult, self.term_mult)
        return dict(sh=np.ascontiguousarray(sh), probs=np.ascontiguousarray(probs), surv=surv,
                    cfp=np.ascontiguousarray(cfp), c_test=self.c_test, c_dx1=c1, c_dx2=c2,
                    c_term1=t1, c_term2=t2, sens=self.sens, spec=self.spec)


# ----------------------------------------------------------------------------------------------
# C library wrapper
# ----------------------------------------------------------------------------------------------
_lib = np.ctypeslib.load_library("lib2.so", os.path.join(HERE, "libc2"))
_d1 = np.ctypeslib.ndpointer(np.double, ndim=1, flags="aligned, contiguous")
_d2 = np.ctypeslib.ndpointer(np.double, ndim=2, flags="aligned, contiguous")
_d2w = np.ctypeslib.ndpointer(np.double, ndim=2, flags="aligned, contiguous, writeable")
_d1w = np.ctypeslib.ndpointer(np.double, ndim=1, flags="aligned, contiguous, writeable")
_i1 = np.ctypeslib.ndpointer(np.int64, ndim=1, flags="aligned, contiguous")
_lib.setup.restype = None
_lib.setup.argtypes = [ctypes.c_int64, ctypes.c_double, _d1, _d2, _d1, _d1] + [ctypes.c_double] * 8
_lib.eval_all.restype = None
_lib.eval_all.argtypes = [ctypes.c_int64, _i1, _d2w]
_lib.eval_policy.restype = None
_lib.eval_policy.argtypes = [_i1, _d1w, ctypes.c_void_p]
OUT = ["cost", "benefit", "lifetime", "lcost", "inc1", "inc2", "scr1", "scr2", "tests", "fp",
       "cost_scr", "cost_tx", "cost_term", "ly"]
O = {k: i for i, k in enumerate(OUT)}


def _setup(group):
    a = group.arrays()
    _lib.setup(N, DT, a["sh"], a["probs"], a["surv"], a["cfp"], a["c_test"], a["c_dx1"], a["c_dx2"],
               a["c_term1"], a["c_term2"], a["sens"][0], a["sens"][1], a["spec"])


def steps_of(ages):
    return np.ascontiguousarray(np.array([int(round(a / DT)) for a in sorted(ages)], dtype=np.int64))


def evaluate_all(group, cand_ages):
    _setup(group)
    st = steps_of(cand_ages)
    res = np.zeros((1 << len(st), len(OUT)))
    _lib.eval_all(len(st), st, res)
    return res


def evaluate(group, policy_ages, trace=False):
    _setup(group)
    st = np.ascontiguousarray(np.concatenate([steps_of(policy_ages), [-1]]).astype(np.int64))
    out = np.zeros(len(OUT))
    if trace:
        tr = np.zeros((N, 6))
        _lib.eval_policy(st, out, tr.ctypes.data)
        return out, tr
    _lib.eval_policy(st, out, None)
    return out


# ----------------------------------------------------------------------------------------------
# Registry-style summaries
# ----------------------------------------------------------------------------------------------
def group_rates(tr, col, groups=AGE_GROUPS):
    alive = tr[:, 0]
    out = []
    for lo, hi in groups:
        m = (AGES >= lo) & (AGES < hi)
        out.append(tr[m, col].sum() / (alive[m].sum() * DT) * 1e5)
    return np.array(out)


def age_adjusted(tr, cols):
    alive = tr[:, 0]
    ev = tr[:, cols].sum(axis=1) if isinstance(cols, (list, tuple)) else tr[:, cols]
    rates = []
    for lo, hi in zip(STD_EDGES[:-1], STD_EDGES[1:]):
        m = (AGES >= lo) & (AGES < hi)
        py = alive[m].sum() * DT
        rates.append(ev[m].sum() / py if py > 0 else 0.0)
    return float((np.array(rates) * STD).sum() / STD.sum() * 1e5)


# Status quo used for calibration. (i) Women on a biennial schedule are screened at even or at odd ages;
# averaging the two phases avoids an artifact of a synchronized cohort (5-year age bands alternately containing
# 3 and 2 screens). (ii) Screening does not stop abruptly at 74: in 2015, 51.5% of women aged 75 and over had a
# mammogram in the past 2 years, against 71.3% at 50-64 and 72.2% at 65-74 (NCHS, Health, United States 2016,
# Table 70). A share CONT75 = 51.5/71.7 of screened women therefore continue biennial screening up to age 84.
STATUS_QUO_PHASES = [list(range(50, 75, 2)), list(range(51, 75, 2))]
STATUS_QUO_CONT = [list(range(76, 85, 2)), list(range(75, 85, 2))]
CONT75 = 51.5 / 71.7


def status_quo_trace(group, uptake=None, sq_ages=None, cont=None):
    u = UPTAKE[group.name] if uptake is None else uptake
    r = CONT75 if cont is None else cont
    o0, t0 = evaluate(group, [], trace=True)
    if sq_ages is not None:
        o1, t1 = evaluate(group, sq_ages, trace=True)
        return u * o1 + (1 - u) * o0, u * t1 + (1 - u) * t0
    o1 = 0.0
    t1 = 0.0
    for a, c in zip(STATUS_QUO_PHASES, STATUS_QUO_CONT):
        oa, ta = evaluate(group, a, trace=True)
        oc, tc = evaluate(group, a + c, trace=True)
        o1 = o1 + ((1 - r) * oa + r * oc) / len(STATUS_QUO_PHASES)
        t1 = t1 + ((1 - r) * ta + r * tc) / len(STATUS_QUO_PHASES)
    return u * o1 + (1 - u) * o0, u * t1 + (1 - u) * t0
