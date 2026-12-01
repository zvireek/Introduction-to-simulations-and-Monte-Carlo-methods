from src.config import BASELINE, BARRIER
from math import sqrt, exp
import numpy as np

def S(params, B_in, t):
    return params["S0"] * np.exp((params["r"] - params["sigma_squared"] / 2) * t + np.sqrt(params["sigma_squared"]) * B_in)

def brownian_path(n_time_steps, rng):
    Zs = rng.standard_normal(n_time_steps) # draw n standard normal random variables
    b_path = np.zeros(n_time_steps)
    b_path[0] = Zs[0]
    for i in range(1, n_time_steps):
        b_path[i] = b_path[i-1] + Zs[i]
    b_path = 1 / sqrt(n_time_steps) * b_path
    return b_path

def crude_estimator(params, barrier, rng):
    A = [0] * params["sample_size"]
    ts = np.arange(1, params["n"] + 1) / params["n"]
    for j in range(params["sample_size"]):

        B_in = brownian_path(params["n"], rng)
        S_in = S(params, B_in, ts)

        A[j] = exp(-params["r"]) * (np.maximum(S_in[-1] - params["K"], 0))
        for i in range(params["n"]):
            if S_in[i] >= barrier:
                A[j] = 0
                break

    return 1 / params["sample_size"] * sum(A)


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(crude_estimator(BASELINE, BARRIER, rng))
