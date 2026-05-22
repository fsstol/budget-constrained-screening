#pragma once
static const real_t EPS = 1e-6;

enum output_names {
    cost,
    benefit,
    lifetime,

    incidence1,
    incidence2,
    mortality1,
    mortality2,
    prevalence1,
    prevalence2,

    N_OUTPUTS
};

typedef struct {
    int_t n_screenings;
    real_t* restrict t_screenings;

    real_t* restrict probs1;
    real_t* restrict probs2;

    real_t* restrict outputs;
} policy;

static void eval_policy(policy* p) {
    real_t* restrict probs1 = p->probs1;
    real_t* restrict probs2 = p->probs2;
    for (int_t s=0; s<N_STATES; s++) probs1[s] = 0.0;
    probs1[H] = 1.0;

    int_t i_next = 0;
    real_t t_next = p->t_screenings[0];

    real_t val_cost = 0.0;
    real_t val_benefit = 0.0;
    real_t val_lifetime = 0.0;

    real_t val_incidence1 = 0.0;
    real_t val_incidence2 = 0.0;
    real_t val_mortality1 = 0.0;
    real_t val_mortality2 = 0.0;
    real_t val_prevalence1 = 0.0;
    real_t val_prevalence2 = 0.0;

    for (int_t i=1; i<N_TIMES; i++) {
        const real_t t = (real_t)i*dt;

        real_t a1 = 1.0; real_t b1 = 0.0;
        real_t a2 = 1.0; real_t b2 = 0.0;
        const int screen = t + EPS >= t_next;
        if (screen) {
            t_next = p->t_screenings[++i_next];
            a1 = 1.0-parameters[true_positive1]; b1 = parameters[true_positive1];
            a2 = 1.0-parameters[true_positive2]; b2 = parameters[true_positive2];
        }

        probs2[H] = survivals_h[i];

        probs2[U1] = (survivals_h[i-1] - survivals_h[i]) + probs1[U1]*parameters[p_u1_u1]*a1;
        probs2[U2] = probs1[U1]*parameters[p_u1_u2]*a1 + probs1[U2]*parameters[p_u2_u2]*a2;

        const real_t f_u1_t1 = probs1[U1]*(parameters[p_u1_t1]*a1 + b1);
        const real_t f_u2_t2 = probs1[U2]*(parameters[p_u2_t2]*a2 + b2);

        probs2[T1] = f_u1_t1 + probs1[T1]*parameters[p_t1_t1];
        probs2[T2] = f_u2_t2 + probs1[T2]*parameters[p_t2_t2];

        const real_t db1 = probs1[U1]*parameters[p_u1_dc]*a1 + probs1[T1]*parameters[p_t1_dc];
        const real_t db2 = probs1[U2]*parameters[p_u2_dc]*a2 + probs1[T2]*parameters[p_t2_dc];
        const real_t dc = screen*(probs1[H] + probs1[U1] + probs1[U2])*parameters[C_test] + f_u1_t1*parameters[C_treat1] + f_u2_t2*parameters[C_treat2];
        const real_t dl = probs1[H] + probs1[U1] + probs1[U2] + probs1[T1] + probs1[T2];

        const real_t surv_i = survivals_ext[i];

        val_benefit += -(db1+db2)*surv_i;
        val_cost += dc*surv_i;
        val_lifetime += dl*dt*surv_i;

        val_incidence1 += f_u1_t1*surv_i;
        val_incidence2 += f_u2_t2*surv_i;
        val_mortality1 += db1*surv_i;
        val_mortality2 += db2*surv_i;
        val_prevalence1 += probs1[T1]*surv_i*dt;
        val_prevalence2 += probs1[T2]*surv_i*dt;

        real_t* restrict tmp = probs1; probs1 = probs2; probs2 = tmp;
    }

    p->outputs[cost] = val_cost/val_lifetime;
    p->outputs[benefit] = val_benefit;
    p->outputs[lifetime] = val_lifetime;

    p->outputs[incidence1] = val_incidence1/val_lifetime * 1e5;
    p->outputs[incidence2] = val_incidence2/val_lifetime * 1e5;
    p->outputs[mortality1] = val_mortality1/val_lifetime * 1e5;
    p->outputs[mortality2] = val_mortality2/val_lifetime * 1e5;
    p->outputs[prevalence1] = val_prevalence1/val_lifetime * 1e5;
    p->outputs[prevalence2] = val_prevalence2/val_lifetime * 1e5;
}

void eval_policies(
        const int_t n_screenings, const real_t* restrict t_screenings,
        real_t* restrict results
) {
    const int_t n_policies = 1ll << n_screenings;
    policy p;
    p.t_screenings = malloc(sizeof(real_t)*(n_screenings+1));
    p.probs1 = malloc(sizeof(real_t)*N_STATES);
    p.probs2 = malloc(sizeof(real_t)*N_STATES);

    for (int_t i_policy=0; i_policy<n_policies; i_policy++) {
        p.outputs = &results[N_OUTPUTS*i_policy];
        p.n_screenings = 0;
        int_t num = i_policy;
        int_t pos = 0;
        while (num) {
            if (num & 1) p.t_screenings[p.n_screenings++] = t_screenings[pos];
            pos++;
            num >>= 1;
        }
        p.t_screenings[p.n_screenings++] = INFINITY;

        eval_policy(&p);
    }

    free(p.t_screenings);
    free(p.probs1);
    free(p.probs2);
}
