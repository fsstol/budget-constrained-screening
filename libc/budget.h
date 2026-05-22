#pragma once
#include <math.h>

void optimal(
        int_t n_groups, int_t n_policies, double budget,
        const double* restrict costs, const double* restrict benefits,
        long* restrict result_indices, double* restrict result_value, double* restrict result_cost
) {

    long* indices = malloc(n_groups * sizeof(long));
    long* best_indices = malloc(n_groups * sizeof(long));
    for (long i=0; i<n_groups; i++) {
        indices[i] = 0;
        best_indices[i] = -1;
    }
    indices[0] = -1;
    double best_val = -INFINITY;
    double best_cost = -INFINITY;

    while (1) {
        int not_carry = 0;
        for (long pos=0; pos<n_groups; pos++) {
            long digit = indices[pos] + 1;
            not_carry = digit < n_policies;
            indices[pos] = (not_carry)*digit;
            if (not_carry) break;
        }
        if (!not_carry) break;

        double benefit = 0.0;
        for (long i=0; i<n_groups; i++) benefit += benefits[i*n_policies + indices[i]];
        if (benefit < best_val) continue;

        double cost = 0.0;
        for (long i=0; i<n_groups; i++) cost += costs[i*n_policies + indices[i]];
        if (cost > budget) continue;

        best_cost = cost;
        best_val = benefit;
        for (long i=0; i<n_groups; i++) best_indices[i] = indices[i];
    }

    result_cost[0] = best_cost;
    result_value[0] = best_val;
    for (long i=0; i<n_groups; i++) result_indices[i] = best_indices[i];
    free(indices);
    free(best_indices);
}
