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

    if params["sample_size"] % 2 != 0:
        raise ValueError("sample_size must be even for the antithetic estimator.")

    dsc_payoffs = np.zeros(params["sample_size"])
    ts = np.array([1]) # for antithetic estimator, we only have one time step

    for j in tqdm(range(0, params["sample_size"], 2)):
        b_paths_pair = brownian_path_antithetic(rng)

        stock_path1 = stock(estimator_params, b_paths_pair[0], ts)
        dsc_payoffs[j] = discounted_payoff(stock_path1, estimator_params, barrier)

        stock_path2 = stock(estimator_params, b_paths_pair[1], ts)
        dsc_payoffs[j+1] = discounted_payoff(stock_path2, estimator_params, barrier)

    # AI-assisted: pair-based estimator variance and 95% confidence interval
    pair_means = 0.5 * (dsc_payoffs[0::2] + dsc_payoffs[1::2])
    estimator = np.mean(pair_means)
    estimator_variance = np.var(pair_means, ddof=1) / len(pair_means)
    half_width = 1.96 * np.sqrt(estimator_variance)
    ci_95 = (estimator - half_width, estimator + half_width)

    return estimator, estimator_variance, ci_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(antithetic_estimator(BASELINE, BARRIER, rng))