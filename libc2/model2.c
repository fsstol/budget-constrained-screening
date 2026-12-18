/*
 * Policy evaluator for the recalibrated case study (R2 revision).
 *
 * Same forward recursion over age as libc/policies.h (time-expanded base model,
 * Section 4.2 of the paper), extended with:
 *   - age-dependent transition probabilities (arrays per age step),
 *   - an age-specific onset curve (survival without preclinical onset),
 *   - false-positive work-up costs and terminal-care costs at cancer death,
 *   - no preclinical cancer deaths (deaths occur after clinical diagnosis).
 *
 * States: H, U1 (preclinical node-negative / early), U2 (preclinical node-positive / late),
 *         T1, T2 (diagnosed), plus absorbing Dc (cancer death) and Do (other causes).
 * Other-cause mortality enters multiplicatively through the life-table survival S(a),
 * i.e., as a competing risk independent of breast cancer.
 */
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

typedef double real_t;
typedef int64_t int_t;

#define N_PROB 9   /* per-step probabilities, see enum below */
enum { P_U1U1, P_U1U2, P_U1T1, P_U2U2, P_U2T2, P_T1T1, P_T1DC, P_T2T2, P_T2DC };

#define N_OUT 14
enum {
    O_COST,        /* lifetime cost / expected lifetime (per person-year)          */
    O_BENEFIT,     /* minus probability of cancer death                             */
    O_LIFETIME,    /* expected lifetime (years)                                     */
    O_LCOST,       /* expected lifetime cost per entrant                            */
    O_INC1, O_INC2,/* expected number of early / late diagnoses per entrant         */
    O_SCR1, O_SCR2,/* of which screen-detected                                      */
    O_TESTS,       /* expected number of screens per entrant                        */
    O_FP,          /* expected number of false-positive screens per entrant         */
    O_COST_SCR,    /* lifetime screening + false-positive cost                      */
    O_COST_TX,     /* lifetime treatment (initial) cost                             */
    O_COST_TERM,   /* lifetime terminal-care cost                                   */
    O_LY           /* expected life-years (same as O_LIFETIME, kept for clarity)    */
};

static int_t N = 0;            /* number of age steps */
static real_t dt = 0.01;
static real_t *sh = NULL;      /* survival without onset, length N              */
static real_t *probs = NULL;   /* N x N_PROB                                    */
static real_t *surv = NULL;    /* other-cause survival S(a), length N           */
static real_t *cfp = NULL;     /* cost of one false-positive work-up at each age, length N */
static real_t c_test = 0, c_dx1 = 0, c_dx2 = 0, c_term1 = 0, c_term2 = 0;
static real_t sens1 = 0, sens2 = 0, spec = 1;

void setup(int_t n_steps, real_t step,
           const real_t *sh_src, const real_t *probs_src, const real_t *surv_src, const real_t *cfp_src,
           real_t ctest, real_t cdx1, real_t cdx2, real_t cterm1, real_t cterm2,
           real_t s1, real_t s2, real_t sp)
{
    if (n_steps != N) {
        free(sh); free(probs); free(surv); free(cfp);
        N = n_steps;
        sh = malloc(sizeof(real_t) * N);
        probs = malloc(sizeof(real_t) * N * N_PROB);
        surv = malloc(sizeof(real_t) * N);
        cfp = malloc(sizeof(real_t) * N);
    }
    dt = step;
    memcpy(sh, sh_src, sizeof(real_t) * N);
    memcpy(probs, probs_src, sizeof(real_t) * N * N_PROB);
    memcpy(surv, surv_src, sizeof(real_t) * N);
    memcpy(cfp, cfp_src, sizeof(real_t) * N);
    c_test = ctest; c_dx1 = cdx1; c_dx2 = cdx2; c_term1 = cterm1; c_term2 = cterm2;
    sens1 = s1; sens2 = s2; spec = sp;
}

/* Evaluate one policy given as sorted screening step indices (terminated by -1).
 * If trace != NULL it receives per-step arrays (N x 6): alive, inc1, inc2, mort, scr, tests. */
static void eval_one(const int_t *screen_steps, real_t *out, real_t *trace)
{
    real_t H = 1.0, U1 = 0.0, U2 = 0.0, T1 = 0.0, T2 = 0.0;
    int_t k = 0;
    int_t next = screen_steps[0];
    real_t cost_scr = 0, cost_tx = 0, cost_term = 0, ly = 0, death = 0;
    real_t inc1 = 0, inc2 = 0, scr1 = 0, scr2 = 0, tests = 0, fp = 0;

    for (int_t i = 1; i < N; i++) {
        const real_t *p = &probs[(i - 1) * N_PROB];
        real_t a1 = 1.0, b1 = 0.0, a2 = 1.0, b2 = 0.0;
        int screen = (next >= 0 && i == next);
        if (screen) {
            next = screen_steps[++k];
            a1 = 1.0 - sens1; b1 = sens1;
            a2 = 1.0 - sens2; b2 = sens2;
        }
        const real_t s = surv[i];
        /* screening at the start of the step acts on the current preclinical states */
        const real_t d1 = U1 * b1, d2 = U2 * b2;          /* screen-detected */
        const real_t U1r = U1 * a1, U2r = U2 * a2;        /* remaining undiagnosed */
        const real_t f1 = U1r * p[P_U1T1];                /* symptomatic early */
        const real_t f2 = U2r * p[P_U2T2];                /* symptomatic late  */
        const real_t g12 = U1r * p[P_U1U2];               /* progression */
        const real_t dc1 = T1 * p[P_T1DC], dc2 = T2 * p[P_T2DC];

        if (screen) {
            const real_t screened = H + U1 + U2;
            tests += screened * s;
            fp += H * (1.0 - spec) * s;
            cost_scr += (screened * c_test + H * (1.0 - spec) * cfp[i]) * s;
            scr1 += d1 * s; scr2 += d2 * s;
        }
        inc1 += (d1 + f1) * s; inc2 += (d2 + f2) * s;
        cost_tx += ((d1 + f1) * c_dx1 + (d2 + f2) * c_dx2) * s;
        cost_term += (dc1 * c_term1 + dc2 * c_term2) * s;
        death += (dc1 + dc2) * s;
        ly += (H + U1 + U2 + T1 + T2) * dt * s;

        if (trace) {
            real_t *tr = &trace[i * 6];
            tr[0] = (H + U1 + U2 + T1 + T2) * s;
            tr[1] = (d1 + f1) * s;
            tr[2] = (d2 + f2) * s;
            tr[3] = (dc1 + dc2) * s;
            tr[4] = (d1 + d2) * s;
            tr[5] = screen ? (H + U1 + U2) * s : 0.0;
        }

        const real_t nH = sh[i];
        const real_t nU1 = (sh[i - 1] - sh[i]) + U1r * p[P_U1U1];
        const real_t nU2 = g12 + U2r * p[P_U2U2];
        const real_t nT1 = d1 + f1 + T1 * p[P_T1T1];
        const real_t nT2 = d2 + f2 + T2 * p[P_T2T2];
        H = nH; U1 = nU1; U2 = nU2; T1 = nT1; T2 = nT2;
    }
    const real_t lcost = cost_scr + cost_tx + cost_term;
    out[O_COST] = lcost / ly;
    out[O_BENEFIT] = -death;
    out[O_LIFETIME] = ly;
    out[O_LCOST] = lcost;
    out[O_INC1] = inc1; out[O_INC2] = inc2;
    out[O_SCR1] = scr1; out[O_SCR2] = scr2;
    out[O_TESTS] = tests; out[O_FP] = fp;
    out[O_COST_SCR] = cost_scr; out[O_COST_TX] = cost_tx; out[O_COST_TERM] = cost_term;
    out[O_LY] = ly;
}

/* All 2^n subsets of the candidate screening steps (bitmask order). results: (2^n) x N_OUT */
void eval_all(int_t n_cand, const int_t *cand_steps, real_t *results)
{
    const int_t n_pol = (int_t)1 << n_cand;
    int_t *steps = malloc(sizeof(int_t) * (n_cand + 1));
    for (int_t m = 0; m < n_pol; m++) {
        int_t c = 0;
        for (int_t j = 0; j < n_cand; j++)
            if ((m >> j) & 1) steps[c++] = cand_steps[j];
        steps[c] = -1;
        eval_one(steps, &results[m * N_OUT], NULL);
    }
    free(steps);
}

/* One policy, with optional per-step trace (N x 6). */
void eval_policy(const int_t *steps_terminated, real_t *out, real_t *trace)
{
    eval_one(steps_terminated, out, trace);
}
