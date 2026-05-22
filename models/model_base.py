import random
from abc import ABC, abstractmethod

import numpy as np
import scipy as sp
from tqdm import tqdm


def interval(nums: np.ndarray, denoms: np.ndarray):
    n = nums.shape[0]
    nums_mean = np.mean(nums)
    denoms_mean = np.mean(denoms)
    t = denoms_mean*n
    r_mean = nums_mean/denoms_mean
    z = nums - r_mean*denoms
    s = np.sqrt(np.sum(z*z)/(n-1))
    r_sigma = s/np.sqrt(t*nums_mean)
    return r_mean, r_sigma


class State:
    name: str
    index: int
    hold: float
    neighbors: list
    probs: list
    times: list
    t0: float

    def __init__(self, name: str):
        self.name = name

        self.hold = 0.0
        self.neighbors = []
        self.probs = []
        self.times = []

    def add_transition(self, other, prob, time):
        self.neighbors.append(other)
        self.probs.append(prob)
        self.times.append(time)
        self.hold += prob*time

    def __repr__(self):
        return self.name


class Model(ABC):
    states: list[State]
    start: State
    end: set[State]
    dag: bool
    csr_matrix: sp.sparse.csr_matrix

    def __init__(self):
        self.states = []
        self.end = set()
        self.start = None
        self.end = set()
        self.dag = True

    def postprocess(self):
        error = False
        for s in self.states:
            if s in self.end:
                continue
            if not np.isclose(sum(s.probs), 1.0, rtol=1e-6, atol=1e-6):
                print(s, sum(s.probs))
                error = True
        assert not error

        visited = set()
        stack = [self.start]
        while len(stack) > 0:
            state = stack.pop()
            visited.add(state)
            for other in state.neighbors:
                if other in visited:
                    continue
                stack.append(other)

        parents = {state: 0 for state in visited}
        for state in visited:
            for other, prob in zip(state.neighbors, state.probs):
                parents[other] += 1

        order = []
        stack = [self.start]
        while len(stack) > 0:
            state = stack.pop()
            order.append(state)
            for other in state.neighbors:
                parents[other] -= 1
                if parents[other] == 0:
                    stack.append(other)
        assert len(visited) == len(self.states)
        self.states = order
        for i, state in enumerate(self.states):
            state.index = i

        self.get_matrix()

    def get_matrix(self):
        n = len(self.states)

        data = []
        row_ind, col_ind = [], []
        for state in self.states:
            i = state.index
            neighbors = state.neighbors
            probs = state.probs

            data.append(-1.0)
            row_ind.append(i)
            col_ind.append(i)

            for other, prob in zip(neighbors, probs):
                j = other.index
                data.append(prob)
                row_ind.append(j)
                col_ind.append(i)

        self.csr_matrix = sp.sparse.csr_array((data, (row_ind, col_ind)), shape=(n, n))
        self.csr_matrix[0, 0] = 1.0

        self.r = [state.hold for state in self.states]
        self.b = np.zeros(n, dtype=float)
        self.b[0] = 1.0

    def calculate_lin(self):
        flows = sp.sparse.linalg.spsolve(self.csr_matrix, self.b, permc_spec='NATURAL')
        probs = flows * self.r
        probs = probs / probs.sum()

        self.print(flows, probs)
        return flows, probs

    def calculate_dag(self):
        flows = {state: 0.0 for state in self.states}
        flows[self.start] = 1.0
        for state in self.states:
            flow = flows[state]
            for other, prob in zip(state.neighbors, state.probs):
                flows[other] += prob * flow

        flows_array, probs_array = self.get_arrays(flows)

        self.print(flows_array, probs_array)
        return flows_array, probs_array

    def calculate_sim(self, trials):
        costs = []
        benefits = []
        lifetimes = []

        for _ in tqdm(range(trials), smoothing=0):
            lifetime = 0.0
            times_array = np.zeros(len(self.states))

            state = self.start
            while state not in self.end:
                m = len(state.neighbors)
                i = random.choices(range(m), weights=state.probs)[0]
                next_state = state.neighbors[i]
                t = state.times[i]
                times_array[state.index] += t
                lifetime += t
                state = next_state

            cost, benefit = self.eval_baseline(lifetime, times_array, state)
            costs.append(cost)
            benefits.append(benefit)
            lifetimes.append(lifetime)

        lifetimes = np.array(lifetimes)
        costs = np.array(costs)
        benefits = np.array(benefits)

        mean_lifetime = np.mean(lifetimes)
        mean_cost = np.mean(costs)
        mean_benefit = np.mean(benefits)
        cdivT_mean, cdivT_sigma, = interval(costs, lifetimes)
        divs = costs/lifetimes

        print()
        print("lifetime:", mean_lifetime, np.std(lifetimes), np.std(lifetimes)/mean_lifetime)
        print("cost:", mean_cost, np.std(costs), np.std(costs)/mean_cost)
        print("cost/time:", np.mean(divs), np.std(divs), np.std(divs)/np.mean(divs))
        print("cost/time:", cdivT_mean, cdivT_sigma, cdivT_sigma/cdivT_mean)
        print("benefit", mean_benefit, np.std(benefits), np.std(benefits)/np.abs(mean_benefit))
        print()

    def get_arrays(self, flows):
        flows_array = np.array([flows[state] for state in self.states], dtype=float)
        hold = np.array([state.hold for state in self.states], dtype=float)
        probs_array = flows_array * hold
        probs_array = probs_array / probs_array.sum()

        return flows_array, probs_array

    @abstractmethod
    def print(self, flows_array, probs_array):
        pass

    @abstractmethod
    def eval_baseline(self, total_time: float, times_array: np.ndarray, state: State):
        pass
