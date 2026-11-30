from src.config import BASELINE, BARRIER
from math import sqrt, exp
import numpy as np

# set up seed

def S(params, B_in, t):
    return params["S0"] * np.exp((params["r"] - params["sigma_squared"] / 2) * t + np.sqrt(params["sigma_squared"]) * B_in)

def brownian_paths(Zs, n):
    b_paths = np.zeros(n)
    b_paths[0] = Zs[0]
    for i in range(1, n):
        b_paths[i] = b_paths[i-1] + Zs[i]
    b_paths = 1 / sqrt(n) * b_paths
    return b_paths

def crude_estimator(params, barrier, rng):
    A = [0] * params["sample_size"]
    for j in range(params["sample_size"]):

        Zs = rng.standard_normal(params["n"]) # draw n standard normal random variables
        sum_Z = 0

        B_in = brownian_paths(Zs, params["n"])
        ts = np.arange(1, params["n"] + 1) / params["n"]
        S_in = S(params, B_in, ts)

        A[j] = exp(-params["r"]) * (np.maximum(S(params, B_in[-1], t = 1) - params["K"], 0))
        for i in range(params["n"]):
            if S_in[i] >= barrier:
                A[j] = 0
                break

    return 1 / params["sample_size"] * sum(A)


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(crude_estimator(BASELINE, BARRIER, rng))
