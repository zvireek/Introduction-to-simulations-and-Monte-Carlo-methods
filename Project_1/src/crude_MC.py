from src.config import BASELINE, BARRIER
from src.utils import stock, brownian_path, discounted_payoff
from math import sqrt, exp
import numpy as np

def crude_estimator(params, barrier, rng):
    dsc_payoffs = np.zeros(params["sample_size"])
    ts = np.arange(1, params["n"] + 1) / params["n"]

    for j in range(params["sample_size"]):
        b_path = brownian_path(params["n"], rng)
        stock_path = stock(params, b_path, ts)
        dsc_payoffs[j] = discounted_payoff(stock_path, params, barrier)

    return 1 / params["sample_size"] * sum(dsc_payoffs)


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(crude_estimator(BASELINE, BARRIER, rng))
