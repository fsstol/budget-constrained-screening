#pragma once

#include <string.h>

enum param_names {
    // Costs
    C_test,
    C_treat1,
    C_treat2,

    // Screening effectiveness
    true_positive1,
    true_positive2,

    // Evolution
    onset_shape,
    onset_scale,

    r_u1_u2,
    r_u1_t1,
    r_u1_dc,
    
    r_u2_t2,
    r_u2_dc,

    r_t1_dc,
    r_t2_dc,

    N_PARAMETERS_BASE,

    // Derived parameters
    p_u1_u1,
    p_u1_u2,
    p_u1_t1,
    p_u1_dc,

    p_u2_u2,
    p_u2_t2,
    p_u2_dc,

    p_t1_t1,
    p_t2_t2,
    p_t1_dc,
    p_t2_dc,

    N_PARAMETERS
};
static real_t* restrict parameters = NULL;

static real_t* restrict survivals_ext = NULL;
static real_t* restrict survivals_h = NULL;

static void update_parameters() {
    const real_t r_u1 = parameters[r_u1_u2] + parameters[r_u1_t1] + parameters[r_u1_dc];
    const real_t e_u1 = -expm1(-r_u1*dt);
    parameters[p_u1_u1] = exp(-r_u1*dt);
    parameters[p_u1_u2] = parameters[r_u1_u2]/r_u1 * e_u1;
    parameters[p_u1_t1] = parameters[r_u1_t1]/r_u1 * e_u1;
    parameters[p_u1_dc] = parameters[r_u1_dc]/r_u1 * e_u1;

    const real_t r_u2 = parameters[r_u2_t2] + parameters[r_u2_dc];
    const real_t e_u2 = -expm1(-r_u2*dt);
    parameters[p_u2_u2] = exp(-r_u2*dt);
    parameters[p_u2_t2] = parameters[r_u2_t2]/r_u2 * e_u2;
    parameters[p_u2_dc] = parameters[r_u2_dc]/r_u2 * e_u2;

    parameters[p_t1_t1] = exp(-parameters[r_t1_dc]*dt);
    parameters[p_t2_t2] = exp(-parameters[r_t2_dc]*dt);
    parameters[p_t1_dc] = -expm1(-parameters[r_t1_dc]*dt);
    parameters[p_t2_dc] = -expm1(-parameters[r_t2_dc]*dt);

    for (int_t i=0; i<N_TIMES; i++) {
        const real_t t = (real_t)i*dt;
        survivals_h[i] = exp(-pow(t/parameters[onset_scale], parameters[onset_shape]));
    }
}

void init_parameters() {
    if (parameters == NULL) parameters = malloc(sizeof(real_t)*N_PARAMETERS);

    // Costs
    parameters[C_test] = 1e0;
    parameters[C_treat1] = 0e3;
    parameters[C_treat2] = 0e3;

    // Screening effectiveness
    parameters[true_positive1] = 0.6;
    parameters[true_positive2] = 0.9;

    // Evolution
    parameters[onset_shape] = 8.0;
    parameters[onset_scale] = 60.0;

    parameters[r_u1_u2] = 0.0125;
    parameters[r_u1_t1] = 0.0;
    parameters[r_u1_dc] = 0.0;

//    parameters[r_u2_t2] = 0.25;
    parameters[r_u2_t2] = 0.0;
    parameters[r_u2_dc] = 0.015;
//    parameters[r_u2_dc] = 0.0;

//    parameters[r_t1_dc] = 0.5e-3;
//    parameters[r_t2_dc] = 1e-3;
    parameters[r_t1_dc] = 0.0;
    parameters[r_t2_dc] = 0.0;

    if (survivals_ext == NULL) survivals_ext = malloc(sizeof(real_t)*N_TIMES);
    if (survivals_h == NULL) survivals_h = malloc(sizeof(real_t)*N_TIMES);
    for (int_t i=0; i<N_TIMES; i++) {
        const real_t t = (real_t)i*dt;
        survivals_ext[i] = exp(-pow(t/80, 8));
    }
    update_parameters();
}

void finish() {
    if (parameters != NULL) free(parameters);
    if (survivals_ext != NULL) free(survivals_ext);
    if (survivals_h != NULL) free(survivals_h);
}

void set_parameters(
        const real_t* parameters_src,
        const real_t* survivals_ext_src
) {
    memcpy(parameters, parameters_src, N_PARAMETERS_BASE*sizeof(real_t));
    memcpy(survivals_ext, survivals_ext_src, N_TIMES*sizeof(real_t));
    update_parameters();
}
