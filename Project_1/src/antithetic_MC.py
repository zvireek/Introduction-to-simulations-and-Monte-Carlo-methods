from src.config import BASELINE, BARRIER
from src.utils import brownian_path_antithetic, stock, discounted_payoff
import numpy as np

def antithetic_estimator(params, barrier, rng):
    print("Simulating antithetic estimator.\nParameter n set to n=1.")
    dsc_payoffs = np.zeros(params["sample_size"])
    ts = np.arange(1, params["n"] + 1) / params["n"]

    for j in range(0, params["sample_size"] // 2, 2):
        b_paths_pair = brownian_path_antithetic(rng)

        stock_path1 = stock(params, b_paths_pair[0], ts)
        dsc_payoffs[j] = discounted_payoff(stock_path1, params, barrier)

        stock_path2 = stock(params, b_paths_pair[1], ts)
        dsc_payoffs[j+1] = discounted_payoff(stock_path2, params, barrier)

    return 1 / params["sample_size"] * sum(dsc_payoffs)


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(antithetic_estimator(BASELINE, BARRIER, rng))