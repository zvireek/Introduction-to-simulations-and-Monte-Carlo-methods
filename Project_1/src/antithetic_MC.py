import numpy as np
from tqdm import tqdm
from src.config import BASELINE, BARRIER
from src.utils import brownian_path_antithetic, stock, discounted_payoff

def antithetic_estimator(params, barrier, rng):
    if params["n"] != 1:
        print("Warning: parameter n is not equal to 1. Setting n=1 for antithetic estimator.")
        estimator_params = {**params, "n": 1}
    else:
        estimator_params = params

    dsc_payoffs = np.zeros(params["sample_size"])
    ts = np.array([1]) # for antithetic estimator, we only have one time step

    for j in tqdm(range(0, params["sample_size"], 2)):
        b_paths_pair = brownian_path_antithetic(rng)

        stock_path1 = stock(estimator_params, b_paths_pair[0], ts)
        dsc_payoffs[j] = discounted_payoff(stock_path1, estimator_params, barrier)

        stock_path2 = stock(estimator_params, b_paths_pair[1], ts)
        dsc_payoffs[j+1] = discounted_payoff(stock_path2, estimator_params, barrier)

    return 1 / params["sample_size"] * sum(dsc_payoffs)


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(antithetic_estimator(BASELINE, BARRIER, rng))