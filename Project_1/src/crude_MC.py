from src.config import BASELINE, BARRIER
from random import gauss
from math import sqrt, exp

def S(params, B, t):
    return params["S0"] * exp((params["r"] - params["sigma_squared"] / 2) * t + sqrt(params["sigma_squared"]) * B)

def brownian_motion(t):
    pass

def crude_estimator(params=BASELINE, barrier = BARRIER):
    A = [0] * params["sample_size"]
    for j in range(params["sample_size"]):

        Zs = [gauss() for i in range(params["n"])]
        sum_Z = 0

        A[j] = exp(-params["r"]) * (S(params, gauss(), t = 1) - params["K"])
        for i in range(params["n"]):
            sum_Z += Zs[i]
            B_in = 1 / sqrt(params["n"]) * sum_Z
            S_in = S(params, B_in, i / params["n"])
            if S_in >= barrier:
                A[j] = 0
                break

    return 1 / params["sample_size"] * sum(A)


if __name__ == "__main__":
    print(crude_estimator())
