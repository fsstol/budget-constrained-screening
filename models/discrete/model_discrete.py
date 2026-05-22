from itertools import product

from models.discrete.risk_discrete import *
from models.model_base import *
from models.risk_base import *

stages = range(1, n_stages + 1)


def get_times_aperiodic(p):
    cutoffs, frequencies = p
    k = len(cutoffs)

    times_real = []
    for i in range(k-1):
        c = cutoffs[i]
        f = frequencies[i]
        c_next = cutoffs[i+1]
        r = np.arange(c, c_next, f)
        times_real.extend(r)
    r = np.arange(cutoffs[k-1], t_end, frequencies[k-1])
    times_real.extend(r)

    indices = [int(round(t / dt)) for t in times_real]
    times_rounded = [times[i] for i in indices]
    return times_rounded


class Discrete(Model):
    H: dict[float, State]
    U: dict[tuple[int, float], State]
    T: dict[tuple[int, float], State]
    D: State
    T_indices: list
    risk_group: RiskDiscrete
    ages: list

    def __init__(self, risk_group: RiskDiscrete):
        super().__init__()
        self.risk_group = risk_group

        self.H = {}
        self.U = {}
        self.T = {}
        self.D = State(f"D")
        self.Do = State(f"Do")
        self.D.t0 = 0
        self.Do.t0 = 0
        self.states.append(self.D)
        self.states.append(self.Do)
        self.end = {self.D, self.Do}
        self.T_indices = []
        self.U_indices = []

        for t in times:
            s = State(f"H_{round(t, 6)}")
            s.t0 = t
            self.states.append(s)
            self.H[t] = s

        for i, t in product(stages, times):
            s = State(f"U_{i},{round(t, 6)}")
            s.t0 = t
            self.states.append(s)
            self.U[i, t] = s

        for i, t in product(stages, times):
            s = State(f"T_{i},{round(t, 6)}")
            s.t0 = t
            self.states.append(s)
            self.T[i, t] = s

        # artificially connect to unreachable states
        for i in stages:
            self.H[t_start].add_transition(self.U[i, t_start], 0.0, 0.0)
            self.H[t_start].add_transition(self.T[i, t_start], 0.0, 0.0)

        for j, t in enumerate(times):
            t_next, p_ho = self.get_next(j, t)

            # from healthy states
            rate_initial = self.risk_group.initial(t + dt/2)
            rate = rate_initial

            expc = -np.expm1(-rate * dt) * (1.0-p_ho)
            p_hu = rate_initial/rate * expc
            p_hh = np.exp(-rate * dt) * (1.0-p_ho)

            if t_next >= 0:
                self.H[t].add_transition(self.Do, p_ho, dt)
                self.H[t].add_transition(self.U[1, t_next], p_hu, dt)
                self.H[t].add_transition(self.H[t_next], p_hh, dt)
            else:
                self.H[t].add_transition(self.Do, 1.0, dt)

        for i, (j, t) in product(stages, enumerate(times)):
            # from untreated states
            t_next, prob_other = self.get_next(j, t)

            rate_pu = self.risk_group.progress_untreated(i, t + dt/2)
            rate_su = self.risk_group.self_detection(i, t + dt/2)
            rate_du = self.risk_group.death_untreated(i, t + dt/2)

            rate_u = rate_pu + rate_su + rate_du
            expc = -np.expm1(-rate_u * dt) * (1-prob_other)
            p_ou = prob_other
            p_pu = rate_pu/rate_u * expc
            p_su = rate_su/rate_u * expc
            p_du = rate_du/rate_u * expc
            p_qu = np.exp(-rate_u * dt) * (1.0-prob_other)

            # from treated states
            rate_dt = self.risk_group.death_treated(i, t + dt/2)

            rate_t = rate_dt
            expc = -np.expm1(-rate_t * dt) * (1.0-prob_other)
            p_ot = prob_other
            p_dt = rate_dt / rate_t * expc
            p_qt = np.exp(-rate_t * dt) * (1.0-prob_other)

            if t_next >= 0:
                self.U[i, t].add_transition(self.U[i, t_next], p_qu, dt)
                self.U[i, t].add_transition(self.T[i, t_next], p_su, dt)
                self.U[i, t].add_transition(self.D, p_du, dt)
                self.U[i, t].add_transition(self.Do, p_ou, dt)

                self.T[i, t].add_transition(self.T[i, t_next], p_qt, dt)
                self.T[i, t].add_transition(self.D, p_dt, dt)
                self.T[i, t].add_transition(self.Do, p_ot, dt)

                if i < n_stages:
                    self.U[i, t].add_transition(self.U[i+1, t_next], p_pu, dt)

            else:
                self.U[i, t].add_transition(self.Do, 1.0, dt)
                self.T[i, t].add_transition(self.Do, 1.0, dt)

        self.start = self.H[t_start]
        self.postprocess()

        self.T_indices = [[self.T[i, t].index for t in times] for i in stages]
        self.U_indices = [[self.U[i, t].index for t in times] for i in stages]

    def get_next(self, j, t):
        if j == len(times) - 1:
            t_next = -1
            prob_other = 1.0
        else:
            t_next = times[j + 1]
            prob_other = self.risk_group.prob_death_other(t)

        return t_next, prob_other

    def print(self, flows_array, probs_array):
        print("\tH:", sum(probs_array[self.H[t].index] for t in times))
        print("\tU:", sum(probs_array[self.U[i, t].index] for i, t in product(stages, times)))
        print("\tT:", sum(probs_array[self.T[i, t].index] for i, t in product(stages, times)))
        print("\tDc:", probs_array[self.D.index])
        print("\tDo:", probs_array[self.Do.index])
        print("\ttotal:", probs_array.sum())
        print()

    def eval_baseline(self, total_time: float, times_array: np.ndarray, state: State):
        benefit = -int(state == self.D)
        cost_treat = sum(C_treat[i-1]*(times_array[self.T_indices[i-1]] > 0).any() for i in stages)

        return cost_treat, benefit

    def get_flows(self, u_states: dict[State, int]):
        flows = {state: 0.0 for state in self.states}
        flows[self.start] = 1.0
        T = 0.0
        for state in self.states:
            flow = flows[state]
            neighbors = state.neighbors
            probs = state.probs

            i = u_states.get(state, -1)
            if i >= 0:
                probs = self.correct_probs(state, i)

            for other, prob in zip(neighbors, probs):
                f = prob * flow
                flows[other] += f
                if other in self.end:
                    T += f * (state.t0 + dt)

        return flows, T

    def eval_fixed(self, times_effect):
        u_states = {self.U[i, t]: i for i, t in product(stages, times_effect)}

        flows, T = self.get_flows(u_states)
        flows_array, probs_array = self.get_arrays(flows)

        u_indices = [s.index for s in u_states.keys()]
        h_indices = [self.H[t].index for t in times_effect]

        benefit = -flows_array[self.D.index]
        cost_test = C_test * (flows_array[h_indices].sum() + flows_array[u_indices].sum())
        cost_treat = sum(C_treat[i-1]*probs_array[self.T_indices[i-1]].sum() for i in stages)
        cost = (cost_test + cost_treat)/T

        return cost, benefit, T

    def correct_probs(self, state, i):
        probs = np.array(state.probs)
        p = self.risk_group.test(i)
        probs = (1.0-p)*probs
        probs[1] += p

        return probs

    def get_statistics(self):
        flows, T = self.get_flows(dict())
        flows_array, probs_array = self.get_arrays(flows)

        incidence = 0.0
        mean = 0.0
        for i, t in enumerate(times[:-1]):
            u1: State = self.U[1, t]
            u2: State = self.U[2, t]
            t_next = times[i+1]

            idx_T1 = u1.neighbors.index(self.T[1, t_next])
            idx_T2 = u2.neighbors.index(self.T[2, t_next])
            shock = flows[u1] * u1.probs[idx_T1] + flows[u2] * u2.probs[idx_T2]
            incidence += shock
            mean += t_next*shock
        mean /= incidence

        T_indices = [self.T[j, t].index for j, t in product(stages, times)]
        prevalence = probs_array[T_indices].sum()

        mortality = flows[self.D]

        return incidence/T * 1e5, prevalence * 1e5, mortality/T * 1e5
