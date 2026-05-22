import ctypes
import pickle
import random
import time

from itertools import product, combinations, chain

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.stats import gaussian_kde

from models.discrete.model_discrete import *
from models.discrete.risk_discrete import *
from models.risk_base import *

pd.options.display.precision = 6
pd.options.display.min_rows = int(1e1)
pd.options.display.max_rows = int(2e1)
pd.options.display.width = 300
pd.options.display.max_columns = 200
fmt = "{:.3e}"

random.seed(0)
np.random.seed(0)

size_type = np.int64
lib = np.ctypeslib.load_library('lib.so', './')

n_groups = len(risk_names)
n_outputs = 9


class Results:
    weights: np.ndarray
    t_screenings: np.ndarray

    costs_matrix: np.ndarray
    benefits_matrix: np.ndarray
    lifetimes_matrix: np.ndarray

    outputs_base: np.ndarray


def lib_init():
    real_type = np.ctypeslib.ndpointer(np.double, ndim=1, flags='aligned, contiguous')
    res_real_type = np.ctypeslib.ndpointer(np.double, ndim=2, flags='aligned, contiguous, writeable')

    double_type = np.ctypeslib.ndpointer(np.double, ndim=2, flags='aligned, contiguous')
    res_double_type = np.ctypeslib.ndpointer(float, ndim=1, flags='aligned, contiguous, writeable')

    res_indices_type = np.ctypeslib.ndpointer(size_type, ndim=1, flags='aligned, contiguous, writeable')

    lib.init_parameters.restype = None
    lib.init_parameters.argtypes = []
    lib.finish.restype = None
    lib.finish.argtypes = []

    lib.set_parameters.restype = None
    lib.set_parameters.argtypes = [
        real_type,  # real_t* parameters_src,
        real_type,  # real_t* survivals_ext_src
    ]

    lib.eval_policies.restype = None
    lib.eval_policies.argtypes = [
        ctypes.c_int64, real_type,  # const int_t n_screenings, const real_t* restrict t_screenings,
        res_real_type,  # real_t* restrict results
    ]

    lib.optimal.restype = None
    lib.optimal.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_double,
        double_type, double_type,
        res_indices_type, res_double_type, res_double_type,
    ]

    lib.init_parameters()


def main_compare():
    eps = 1e-10
    print("#"*120)
    print("dt =", dt)

    risk_name = risk_names[0]
    risk_group = RiskDiscrete(risk_name=risk_name)
    model = Discrete(risk_group)

    print("Model size:", len(model.states), "states,", sum(len(state.neighbors) for state in model.states) + len(model.end), "edges")

    print()
    print("Running simulations:", n_sims)

    t1 = time.perf_counter()
    model.calculate_sim(n_sims)
    t2 = time.perf_counter()

    print("linear")
    flows, probs_lin = model.calculate_lin()

    t3 = time.perf_counter()

    print("dag")
    flows, probs_dag = model.calculate_dag()

    t4 = time.perf_counter()

    df = pd.DataFrame(index=[state.name for state in model.states])
    df["stable"] = probs_lin
    df["dag"] = probs_dag

    t_sim = t2-t1
    t_lin = t3-t2
    t_dag = t4-t3

    print(df)
    print()
    print("times:")
    print("\tsim:", fmt.format(t_sim))
    print("\tlin:", fmt.format(t_lin), "\t", np.log10(t_sim/t_lin))
    print("\tdag:", fmt.format(t_dag), "\t", np.log10(t_sim/t_dag))
    print()

    assert np.all(df["stable"] >= -eps)
    assert np.all(df["dag"] >= -eps)
    assert np.allclose(df["stable"], df["dag"], atol=1e-6, rtol=1e-6)


def main_eval_python():
    print()
    print("#"*120)
    print("Running python evaluations")
    print("dt =", dt)
    print()

    print("names:", risk_names)
    print("weights:", list(weights))
    print()

    results = Results()
    results.weights = weights

    risk_groups = []
    models = []
    for i, risk_name in enumerate(risk_names):
        risk_group = RiskDiscrete(risk_name)
        risk_groups.append(risk_group)

        model = Discrete(risk_group)
        models.append(model)

    print("size:", len(model.states), sum(len(state.neighbors) for state in model.states) + len(model.end))
    print()

    costs_base = np.zeros(n_groups, dtype=float)
    benefits_base = np.zeros(n_groups, dtype=float)
    lifetimes_base = np.zeros(n_groups, dtype=float)
    incidences_base = np.zeros(n_groups, dtype=float)
    prevalences_base = np.zeros(n_groups, dtype=float)
    mortalities_base = np.zeros(n_groups, dtype=float)

    baseline = ([],)*n_groups  # baseline: no testing
    for i, (model, pol) in enumerate(zip(models, baseline)):
        cost, benefit, lifetime = models[i].eval_fixed(pol)
        costs_base[i], benefits_base[i], lifetimes_base[i] = cost, benefit, lifetime
        incidences_base[i], prevalences_base[i], mortalities_base[i] = model.get_statistics()

    cost_base = np.dot(costs_base, weights)
    benefit_base = np.dot(benefits_base, weights)
    lifetime_base = np.dot(lifetimes_base, weights)
    incidence_base = np.dot(incidences_base, weights)
    prevalence_base = np.dot(prevalences_base, weights)
    mortality_base = np.dot(mortalities_base, weights)

    print("baseline:")
    print("\tlifetime:", lifetime_base, lifetimes_base)
    print("\tcost    :", cost_base, costs_base)
    print("\tbenefit :", benefit_base, benefits_base)
    print()
    print("\tincidence :", incidence_base, incidences_base)
    print("\tprevalence:", prevalence_base, prevalences_base)
    print("\tmortality :", mortality_base, mortalities_base)
    print()

    results.costs_base = costs_base
    results.benefits_base = benefits_base
    results.cost_base = cost_base
    results.lifetimes_base = lifetimes_base

    t0 = time.perf_counter()

    possible_ages = np.arange(40.0, 71.0, 4.0, dtype=float)
    n_ages = len(possible_ages)
    policies = list(chain.from_iterable(combinations(possible_ages, r) for r in range(n_ages+1)))
    n_policies = len(policies)
    print("policies:", n_policies)

    costs_matrix = np.zeros((n_groups, n_policies), dtype=np.double)
    benefits_matrix = np.zeros((n_groups, n_policies), dtype=np.double)
    lifetimes_matrix = np.zeros((n_groups, n_policies), dtype=np.double)
    indices = product(range(n_groups), range(n_policies))

    for i, j in tqdm(indices, smoothing=0, total=n_groups*n_policies):
        cost, benefit, lifetime = models[i].eval_fixed(policies[j])
        costs_matrix[i, j] = cost
        benefits_matrix[i, j] = benefit
        lifetimes_matrix[i, j] = lifetime

    results.policies = policies
    results.costs_matrix = costs_matrix
    results.benefits_matrix = benefits_matrix
    results.lifetimes_matrix = lifetimes_matrix

    t1 = time.perf_counter()
    print("evaluation time:", fmt.format(t1-t0))


def main_eval_c():
    print()
    print("#"*120)
    print("Running C evaluations")
    print("dt =", dt)
    print()

    print("names:", risk_names)
    print("weights:", weights)
    print()

    results = Results()
    results.weights = weights

    paramss = []
    df_params = pd.DataFrame(index=["shape", "scale", "U1->U2", "U1->T1", "U1->Dc", "U2->T2", "U2->Dc", "T1->Dc", "T2->Dc"])
    for i, risk_name in enumerate(risk_names):
        prefix, params = get_params_calibrated(risk_name)
        params = np.concat([prefix, params])
        assert len(params) == 14
        paramss.append(params)
        df_params[risk_name] = params[5:]
    print(df_params)
    survival_ext = get_survival_ext()
    assert len(survival_ext) == int(100.0/dt)+1

    outputs_bases = np.zeros((n_outputs, n_groups+1), dtype=float)

    # baseline: no screening
    for i, params in enumerate(paramss):
        n_screenings = 0
        t_screenings = np.zeros(0, dtype=float)
        res_arr = np.zeros((1, n_outputs), dtype=float)
        lib.set_parameters(
            params,  # const real_t* parameters_src,
            survival_ext,  # const real_t* survivals_ext_src
        )
        lib.eval_policies(
            n_screenings, t_screenings,  # const int_t n_screenings, const real_t* restrict t_screenings,
            res_arr,  # real_t* restrict results
        )
        outputs_bases[:, 1+i] = res_arr[0, :]
    outputs_bases[:, 0] = np.dot(outputs_bases[:, 1:], weights)

    index = ["cost", "benefit", "lifetime", "incidence1", "incidence2", "mortality1", "mortality2", "prevalence1", "prevalence2"]
    outputs_df = pd.DataFrame(outputs_bases, index=index, columns=["Total"] + risk_names)
    print("baseline:")
    print(outputs_df)

    results.outputs_base = outputs_bases

    # Define policies
    t_screenings = np.arange(40, 71, 2, dtype=float)

    n_screenings = len(t_screenings)
    n_policies = 1 << n_screenings
    print("possible ages:", t_screenings)
    print("policies:", n_policies, "->", n_policies*n_groups)

    costs_matrix = np.zeros((n_groups, n_policies), dtype=np.double)
    benefits_matrix = np.zeros((n_groups, n_policies), dtype=np.double)
    lifetimes_matrix = np.zeros((n_groups, n_policies), dtype=np.double)

    res_arr = np.zeros((n_policies, n_outputs), dtype=float, order="C")
    t0 = time.perf_counter()
    for i in range(n_groups):
        params = paramss[i]
        lib.set_parameters(
            params,  # const real_t* parameters_src,
            survival_ext,  # const real_t* survivals_ext_src
        )
        lib.eval_policies(
            n_screenings, t_screenings,  # const int_t n_screenings, const real_t* restrict t_screenings,
            res_arr,  # real_t* restrict results
        )
        costs_matrix[i, :] = res_arr[:, 0]
        benefits_matrix[i, :] = res_arr[:, 1]
        lifetimes_matrix[i, :] = res_arr[:, 2]
    t1 = time.perf_counter()

    results.t_screenings = t_screenings
    results.costs_matrix = costs_matrix
    results.benefits_matrix = benefits_matrix
    results.lifetimes_matrix = lifetimes_matrix

    print("evaluation time:", fmt.format(t1-t0), "->", "{:.3f}".format(n_policies*n_groups/(t1-t0)), "pol/s")

    with open('data/results.pkl', 'wb') as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main_optimize():
    print()
    print("#"*120)
    print("Running global optimization")

    with open('data/results.pkl', 'rb') as handle:
        results: Results = pickle.load(handle)

    weights = results.weights
    lifetimes_matrix = results.lifetimes_matrix
    costs_matrix = results.costs_matrix
    benefits_matrix = results.benefits_matrix

    costs_base = results.outputs_base[0, 1:]
    benefits_base = results.outputs_base[1, 1:]
    lifetimes_base = results.outputs_base[2, 1:]
    cost_base = np.dot(costs_base, weights)
    benefit_base = np.dot(benefits_base, weights)
    lifetime_base = np.dot(lifetimes_base, weights)

    print("baseline:")
    print("\tlifetime:", lifetime_base, lifetimes_base)
    print("\tcost    :", cost_base, costs_base)
    print("\tbenefit :", benefit_base, benefits_base)
    print()
    print("Pareto policies:")

    indices_pareto = set()
    costs_pareto = {}
    benefits_pareto = {}
    n_groups, n_policies = costs_matrix.shape
    for i in range(n_groups):
        costs = costs_matrix[i, :]
        benefits = benefits_matrix[i, :]
        tuples = sorted(zip(costs, benefits, range(n_policies)))
        b_cur = -np.inf
        c_pareto = []
        b_pareto = []
        p_pareto = []
        for c, b, index in tuples:
            if b > b_cur:
                c_pareto.append(c)
                b_pareto.append(b)
                p_pareto.append(index)

                b_cur = b

        indices_pareto.update(p_pareto)
        costs_pareto[i] = c_pareto
        benefits_pareto[i] = b_pareto

        print(f"\tgroup {i}: {len(b_pareto)}/{n_policies}")

    indices_pareto = np.array(sorted(list(indices_pareto)))

    t0 = time.perf_counter()
    w = weights.reshape((n_groups, 1))
    costs_matrix_pareto = np.array(costs_matrix[:, indices_pareto] * w, dtype=np.double, order="C")
    benefits_matrix_pareto = np.array(benefits_matrix[:, indices_pareto] * w, dtype=np.double, order="C")
    lifetimes_pareto = np.array(lifetimes_matrix[:, indices_pareto], dtype=np.double, order="C")
    n_policies_pareto = len(indices_pareto)

    best_indices = np.full(n_groups, -1, dtype=np.int64)
    best_benefit = np.full(1, -np.inf, dtype=np.double)
    best_cost = np.full(1, -np.inf, dtype=np.double)
    lib.optimal(
        n_groups, n_policies_pareto, cost_base,
        costs_matrix_pareto, benefits_matrix_pareto,
        best_indices, best_benefit, best_cost
    )

    n_screenings = len(results.t_screenings)
    bit_range = np.arange(n_screenings, dtype=int)
    bitmasks = 1 << bit_range
    def get_ages(value):
        return results.t_screenings[np.argwhere((value & bitmasks) >> bit_range).flatten()].tolist()

    best_costs = np.array([costs_matrix_pareto[i, best_indices[i]] for i in range(n_groups)]) / weights
    best_benefits = np.array([benefits_matrix_pareto[i, best_indices[i]] for i in range(n_groups)]) / weights
    best_cost = (best_costs*weights).sum()
    best_benefit = (best_benefits*weights).sum()
    best_lifetimes = np.array([lifetimes_pareto[i, best_indices[i]] for i in range(n_groups)])

    t1 = time.perf_counter()
    print()
    print("optimization time:", fmt.format(t1 - t0))

    print("best ages:", [get_ages(v) for v in indices_pareto[best_indices]])
    print("\tlifetime:", np.dot(best_lifetimes, weights), best_lifetimes)
    print("\tcost    :", best_cost, best_costs)
    print("\tbenefit :", best_benefit, best_benefits)

    print()
    print("Plotting results")

    colors_markers = ["green", "blue", "crimson", "purple"]
    colormaps = ["Greens", "Blues", "Reds", "Purples"]

    triples = {}
    for i in range(n_groups):
        costs = costs_matrix[i, :]
        benefits = benefits_matrix[i, :]
        b_pareto = np.array(benefits_pareto[i])
        c_pareto = costs_pareto[i]

        x0 = best_costs[i]
        xi = np.array(c_pareto)
        yi = np.array(b_pareto)
        k = len(c_pareto)
        j = 0
        while j < k-1:
            x = xi[j]
            y = yi[j]

            slopes = (yi[j+1:] - y)/(xi[j+1:] - x)
            idx = np.argmax(slopes)
            j = j+1+idx
            if xi[j] >= x0:
                slope = slopes[idx]
                y0 = y + slope*(x0-x)
                triples[i] = (x0, y0, slope)
                break
        if k == 1:
            x0 = xi[0]
            y0 = np.nan
            slope = np.nan
            triples[i] = (x0, y0, slope)

        plt.clf()

        n = costs.shape[0]
        data = np.zeros((2, n), dtype=float)
        data[0, :] = costs
        data[1, :] = -benefits
        nbins = 200
        kde = gaussian_kde(data, bw_method=1e-1)
        dx = data[0, :].max() - data[0, :].min()
        dy = data[1, :].max() - data[1, :].min()
        f = 0.05
        xi, yi = np.mgrid[data[0, :].min()-dx*f:data[0, :].max()+dx*f:nbins*1j, data[1, :].min()-dy*f:data[1, :].max()+dy*f:nbins*1j]
        zi = kde(np.vstack([xi.flatten(), yi.flatten()]))
        plt.pcolormesh(xi, yi, zi.reshape(xi.shape), cmap=colormaps[i])

        color_marker = colors_markers[i]
        plt.step(c_pareto, -b_pareto, "o-k", markersize=1, linewidth=1/2, where='post', label="Efficient policies", zorder=1)
        plt.scatter([costs_base[i]], [-benefits_base[i]], c=color_marker, s=48, marker='x', label="Baseline", zorder=2)
        plt.scatter([best_costs[i]], [-best_benefits[i]], c=color_marker, s=96, marker='*', label="Optimal", zorder=3)

        plt.title(risk_names[i])
        plt.xlabel("Cost (per person, per year)")
        plt.ylabel("Probability of dying from cancer")
        plt.legend(loc="best")
        plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=2))
        plt.tight_layout()
        plt.savefig(f"output/screening_{i}.pdf", dpi=300, bbox_inches='tight')


def main_single_policy():
    print()
    print("#"*120)
    print("Running single-policy optimization")

    color_marker = "blue"

    with open('data/results.pkl', 'rb') as handle:
        results: Results = pickle.load(handle)
    n_groups, n_policies = results.costs_matrix.shape
    w = results.weights

    base_cost = np.dot(results.costs_matrix[:, 0], w)
    base_benefit = np.dot(results.benefits_matrix[:, 0], w)
    base_lifetime = np.dot(results.lifetimes_matrix[:, 0], w)

    print("policies:", n_policies)
    print("\tbaseline lifetime =", base_lifetime)
    print("\tbaseline cost =", base_cost)
    print("\tbaseline benefit =", base_benefit)

    costs_w = np.dot(results.costs_matrix.T, w)
    benefits_w = np.dot(results.benefits_matrix.T, w)
    indices = np.where(costs_w <= base_cost)[0]

    index = indices[benefits_w[indices].argmax()]
    best_cost = np.dot(results.costs_matrix[:, index], w)
    best_benefit = np.dot(results.benefits_matrix[:, index], w)
    best_lifetime = np.dot(results.lifetimes_matrix[:, index], w)

    n_screenings = len(results.t_screenings)
    bit_range = np.arange(n_screenings, dtype=int)
    bitmasks = 1 << bit_range
    best_policy = results.t_screenings[np.argwhere((index & bitmasks) >> bit_range).flatten()].tolist()

    print()
    print("best single policy:", index, best_policy)
    print("\tlifetime:", best_lifetime, results.lifetimes_matrix[:, index])
    print("\tcost:", best_cost, results.costs_matrix[:, index])
    print("\tbenefit:", best_benefit, results.benefits_matrix[:, index])

    tuples = sorted(zip(costs_w, benefits_w, range(n_policies)))
    b_cur = -np.inf
    idx_pareto = []
    for c, b, index in tuples:
        if b > b_cur:
            idx_pareto.append(index)
            b_cur = b
    print(f"single: {len(idx_pareto)}/{n_policies}")

    plt.clf()

    data = np.zeros((2, n_policies), dtype=float)
    data[0, :] = costs_w
    data[1, :] = -benefits_w
    nbins = 200
    kde = gaussian_kde(data, bw_method=1e-1)
    dx = data[0, :].max() - data[0, :].min()
    dy = data[1, :].max() - data[1, :].min()
    f = 0.05
    xi, yi = np.mgrid[data[0, :].min()-dx*f:data[0, :].max()+dx*f:nbins*1j, data[1, :].min()-dy*f:data[1, :].max()+dy*f:nbins*1j]
    zi = kde(np.vstack([xi.flatten(), yi.flatten()]))
    plt.pcolormesh(xi, yi, zi.reshape(xi.shape), cmap="Greens")

    plt.step(costs_w[idx_pareto], -benefits_w[idx_pareto], ".-k", markersize=1, linewidth=1/2, where='post', label="Efficient policies", zorder=1)
    plt.scatter([base_cost], [-base_benefit], c=color_marker, s=48, marker='x', label="Baseline", zorder=2)
    plt.scatter([best_cost], [-best_benefit], c=color_marker, s=96, marker='*', label="Optimal", zorder=3)

    plt.xlabel("Cost (per person, per year)")
    plt.ylabel("Probability of dying from cancer")
    plt.legend(loc="best")
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=2))
    plt.tight_layout()

    plt.savefig(f"output/screening_single.pdf", dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    lib_init()

    main_compare()
    main_eval_python()
    main_eval_c()
    main_optimize()
    main_single_policy()

    lib.finish()
