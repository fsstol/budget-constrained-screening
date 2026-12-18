# Recalibrated case study (R2 revision)

Code, inputs and outputs for Section 5 of the revised manuscript: U.S. breast cancer screening with four
risk groups, budget equal to the cost of biennial screening 50–74 for all women.

## Build and run (from this folder)

```
gcc -x c -fPIC -shared -O3 -Wall libc2/model2.c -o libc2/lib2.so -lm
python3 calibrate.py        # ~1 min  -> calibration.json   (Table 3 targets, Figure 3)
python3 validate_calib.py   # seconds -> validation.json    (Table 3 validation rows)
python3 valid2.py           # seconds -> validation2.json   (CISNET validation rows, censoring at 100)
python3 app_base.py         # ~1 min  -> res_base.npy, app_base.json (Tables 5-7, frontier)
python3 app_extra.py        # ~2 min  -> app_extra.json, figures (Section 5.4, Figures 4-5)
python3 sens2.py 0 2 & python3 sens2.py 1 2   # ~15 min with 2 cores -> sens2_part*.json (Table 9)
python3 sens3.py 0 2 & python3 sens3.py 1 2   # ~10 min with 2 cores -> sens3_part*.json (Table 10, recalibrated)
python3 lowbudget.py        # seconds -> lowbudget.json (Discussion, settings without organized screening)
python3 fixed_policy.py     # seconds -> fixed_policy.json (base-case allocations kept fixed in every scenario; Tables 9-10)
python3 extra_checks.py     # seconds -> extra_checks.json (population-level benchmarks of Table 3, outcomes after
                            #            age 100, greedy and LP gaps in deaths per 100,000)
python3 make_tables.py      # rows of Tables 9 and 10 (expects sens2_all.json / sens3_all.json: merge the parts)
python3 bench.py            # ~20 s, run on an idle machine -> bench.json (Table 4)
```

Requirements: Python 3.10+, numpy, scipy, pandas, matplotlib, a C compiler. `results/` contains the outputs
used in the manuscript; `figures/` the figure files referenced by `main.tex`.

## Files

| File | Content |
|---|---|
| `libc2/model2.c` | Forward recursion over age (flooding on the time-expanded model): age-dependent rates, false-positive and terminal-care costs. Reproduces the original `libc` exactly on a common configuration. |
| `model2.py` | All inputs with sources (Duffy 1997; Lehman 2017; Stout 2014; SEER CSR 1975–2017; Arias & Xu 2022; White 2017; Trentham-Dietz 2024), ctypes wrapper, registry-style summaries. |
| `mckp.py` | Exact MCKP solver (merging of efficient frontiers) and greedy LP algorithm (Algorithm 1, Proposition 2). |
| `calibrate.py` | Per-group calibration (8 onset knots, progression multiplier, two post-diagnosis multipliers). |
| `validate_calib.py` | Out-of-sample checks (detection rate, lifetime risks, sojourn time, overdiagnosis). |
| `app_base.py` | Application: exact optimum, greedy, LP bound, intervals, frontier, minimum budget for equal mortality. |
| `app_extra.py` | Common schedule, no-group-worse-off constraint, 3-year grid, figures. |
| `sens2.py` | One-way sensitivity analysis (28 scenarios plus the base case). |
| `sens3.py` | Scenarios with recalibration (sensitivity, progression, uptake, CISNET 40-74 target, group differences halved/removed). |
| `valid2.py` | CISNET validation (mortality reductions, mammograms per 1,000 women alive at 40) and censoring at age 100. |
| `fixed_policy.py` | Base-case optimal and no-group-worse-off allocations evaluated, without re-optimization, under every one-way and recalibrated scenario. |
| `extra_checks.py` | Population-level model values for the all-women benchmarks of Table 3; state masses at age 100 and omitted breast cancer deaths after 100 (constant rates, other-cause hazard of ages 95-100); greedy and LP gaps in deaths per 100,000. |
| `lowbudget.py` | Optimal allocation, uniform program and best common schedule at 1/4 and 1/2 of the incremental budget. |
| `make_tables.py`, `report_numbers.py` | LaTeX rows of Tables 9-10 and a printout of every number reported in Section 5. |
| `bench.py` | Simulation vs. flooding benchmark. |

## Notes

* Calibration (`calibrate.py`): weighted nonlinear least squares (`scipy.optimize.least_squares`, method `trf`,
  `x_scale="jac"`, at most 400 function evaluations, default tolerances `ftol = xtol = gtol = 1e-8`). Residuals:
  log ratio of model to target incidence for the 13 age groups 25-29 to 85+ (weight 1); localized share
  (weight 1/0.005, i.e. 0.5 percentage point = one unit); log ratio of age-adjusted mortality (weight 5, i.e. 20% =
  one unit); CISNET mortality reduction of biennial 50-74 (weight 1/0.005). Parameters: eight log onset hazards at
  ages 20, 30, ..., 90 and the logs of the three multipliers. Starting values: onset hazards
  (2, 15, 100, 220, 300, 450, 470, 350) x 1e-5 per year, log multipliers (0, -0.5, -0.5). The three multipliers are
  fitted to three heavily weighted targets; exact reproduction of these targets is not evidence of identification.
* Outcomes stop at age 100 (administrative exit, per entrant). `extra_checks.py` continues the model beyond 100
  with constant rates: omitted breast cancer deaths are 18-21 per 100,000 women and change the main gain from 47.8
  to 47.5 per 100,000.

* Status quo used for calibration (2013-2017): biennial screening 50-74 with group-specific uptake (White et al.
  2017), screening ages split equally between even and odd years, and continued biennial screening up to age 84 for
  a share 51.5/71.7 = 0.72 of screened women (NCHS, Health, United States 2016, Table 70: 51.5% of women 75+ vs.
  71-72% at 50-74 with a mammogram in the past 2 years). Without the phase split, a synchronized cohort produces an
  artificial zigzag in 5-year age-specific incidence; without screening after 74, a dip at 75-79 that SEER does not show.
* The scenario calibrated also to the CISNET reduction for biennial 40-74 reproduces that target only with
  age-specific incidence 15-44% below SEER at 35-49 and 14-34% above at 55-74 (see `results/sens3_all.json`, `diag`).

* The budget uses the exact total-spending formulation (Remark 1): lifetime cost per woman, entrant shares
  derived from Census population shares and group life expectancies.
* Costs are 2012 US$ (Stout et al. 2014). Node-positive costs and survival weight regional and distant values by
  each group's stage mix.
* The Python flooding in the original repository (`models/discrete/model_discrete.py::eval_fixed`) computes the
  treatment cost as time fraction / E(T) and does not match the C code; it is not used here, but it should be
  fixed or removed in the public repository.
