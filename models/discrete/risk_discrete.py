import numpy as np
import pandas as pd

from models.risk_base import *

n_stages = 2
C_test = 3e2
C_treat = [4e3, 100e3]
true_positives = [0.7, 0.95]

risk_names = ["White", "Black", "Hispanic", "Other"]
weights = np.array([59.3, 12.6, 18.9, 0.0], dtype=float)
weights[3] = 100.0 - weights.sum()
weights /= weights.sum()


# Life table source: https://www.ssa.gov/oact/STATS/table4c6.html
def get_survival_ext():
    survival: pd.Series = pd.read_csv("data/US_life_table_2021.csv", index_col="Age")["Total"] / 1e5
    n_t = len(times)
    diff = np.abs(times.reshape((n_t, 1)) - survival.index.values)
    idx = diff.argmin(axis=1)
    survival = survival[idx].values
    return survival

def get_survival_diff():
    survival: pd.Series = pd.read_csv("data/US_life_table_2021.csv", index_col="Age")["Total"] / 1e5
    times2 = np.arange(t_start + dt/2, t_end + dt, dt)
    times2 = np.round(times2, 10)
    n_t = len(times2)
    diff = np.abs(times2.reshape((n_t, 1)) - survival.index.values)
    idx = diff.argmin(axis=1)
    survival = survival[idx].values
    survival_diff = -pd.Series(survival, index=times).diff()/survival
    survival_diff.iat[0] = 1.0 - survival[0]
    survival_diff[np.isnan(survival_diff)] = 1.0
    return survival_diff


survival_diff = get_survival_diff()


def get_params_calibrated(risk_name):
    params = np.load(f"data/breast_{risk_name.lower()}.npy")
    prefix = np.array([C_test] + C_treat + true_positives, dtype=float)
    return prefix, params

class RiskDiscrete(RiskGroup):
    '''
    Parameters:
    'Incidence' shape, scale
    'U1->U2' rate
    'U1->T1' rate
    'U1->D1' rate
    'U2->T2' rate
    'U2->D2' rate
    'T1->D1' rate
    'T2->D2' rate
    '''

    def __init__(self, risk_name=None):
        super().__init__()
        prefix, params = get_params_calibrated(risk_name)

        self.survival_diff = survival_diff
        self.shape, self.scale = params[0:2]
        self.r_u1_u2, r_u1_t1, r_u1_d1 = params[2:5]
        r_u2_t2, r_u2_d2 = params[5:7]
        r_t1_d1, r_t2_d2 = params[7:9]

        self.beta = 1.0/self.scale
        self.r_u_d = {1: r_u1_d1, 2: r_u2_d2}
        self.r_u_t = {1: r_u1_t1, 2: r_u2_t2}
        self.r_t_d = {1: r_t1_d1, 2: r_t2_d2}

        print("Risk group:", risk_name)
        print("Weibull parameters:", self.shape, self.scale)
        print("Exponential rates:")
        print("\tU1->U2:", self.r_u1_u2)
        print("\tU->D:", self.r_u_d)
        print("\tU->T:", self.r_u_t)
        print("\tT->D:", self.r_t_d)
        print()

    def prob_death_other(self, t):
        return self.survival_diff[t]

    def initial(self, t):
        return self.beta*self.shape*np.pow(self.beta*t, self.shape-1.0)

    def progress_untreated(self, i, t):
        return self.r_u1_u2 if i == 1 else 0.0

    def self_detection(self, i, t):
        return self.r_u_t[i]

    def death_untreated(self, i, t):
        return self.r_u_d[i]

    def death_treated(self, i, t):
        return self.r_t_d[i]

    def test(self, i):
        if i == 0:
            return 0.0
        return true_positives[i-1]
