#pragma once
#include <stdlib.h>
#include <stdio.h>
#include <tgmath.h>

#define DOUBLE_PRECISION

#ifdef DOUBLE_PRECISION
typedef double real_t;
#else
typedef float real_t;
#endif

typedef int64_t int_t;

enum states {
    H,
    U1, U2,
    T1, T2,
    N_STATES
};

static const real_t dt = 1e-2;
static const real_t MAX_TIME = 100;
static const int_t N_TIMES = (int_t)(MAX_TIME/dt);
