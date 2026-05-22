import numpy as np

from models.model_base import Model

dt = 1e-2
t_start = 0.0
t_end = 100.0
n_sims = int(1e5)
times = np.arange(t_start, t_end + dt, dt)


class RiskGroup:
    model: Model | None

    def __init__(self):
        self.model = None
