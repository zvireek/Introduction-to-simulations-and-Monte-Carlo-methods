from src.config import BASELINE, BARRIER
from src.utils import stock, brownian_path
from math import sqrt, exp
import numpy as np

def crude_estimator(params, barrier, rng):
    A = [0] * params["sample_size"]
    ts = np.arange(1, params["n"] + 1) / params["n"]

    for j in range(params["sample_size"]):

        b_path = brownian_path(params["n"], rng)
        stock_path = stock(params, b_path, ts)

        A[j] = exp(-params["r"]) * (np.maximum(stock_path[-1] - params["K"], 0))
        for i in range(params["n"]):
            if stock_path[i] >= barrier:
                A[j] = 0
                break

    return 1 / params["sample_size"] * sum(A)


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(crude_estimator(BASELINE, BARRIER, rng))
