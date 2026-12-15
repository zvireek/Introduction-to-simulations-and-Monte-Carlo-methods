import numpy as np
from tqdm import tqdm
from src.config import BASELINE, BARRIER
from src.utils import stock, brownian_path, discounted_payoff

def crude_estimator(params, barrier, rng):
    dsc_payoffs = np.zeros(params["sample_size"])
    ts = np.arange(1, params["n"] + 1) / params["n"]

    for j in tqdm(range(params["sample_size"])):
        b_path = brownian_path(params["n"], rng)
        stock_path = stock(params, b_path, ts)
        dsc_payoffs[j] = discounted_payoff(stock_path, params, barrier)

    # AI-assisted: estimator variance and 95% confidence interval
    estimator = np.mean(dsc_payoffs)
    estimator_variance = np.var(dsc_payoffs, ddof=1) / params["sample_size"]
    half_width = 1.96 * np.sqrt(estimator_variance)
    ci_95 = (estimator - half_width, estimator + half_width)

    return estimator, estimator_variance, ci_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(crude_estimator(BASELINE, BARRIER, rng))
