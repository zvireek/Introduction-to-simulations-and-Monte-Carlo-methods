import numpy as np
from tqdm import tqdm
from src.config import BASELINE, BARRIER
from src.utils import stock, brownian_paths_batch, discounted_payoffs_batch


def crude_estimator(params, barrier, rng, chunk_size=100_000):
    # AI-assisted: chunked NumPy vectorization of path simulation and payoff evaluation
    sample_size = params["sample_size"]
    dsc_payoffs = np.empty(sample_size, dtype=float)
    ts = np.arange(1, params["n"] + 1) / params["n"]

    for start in tqdm(range(0, sample_size, chunk_size), desc="Crude MC"):
        end = min(start + chunk_size, sample_size)
        b_paths = brownian_paths_batch(end - start, params["n"], rng)
        stock_paths = stock(params, b_paths, ts)
        dsc_payoffs[start:end] = discounted_payoffs_batch(stock_paths, params, barrier)

    # AI-assisted: estimator variance and 95% confidence interval
    estimator = np.mean(dsc_payoffs)
    estimator_variance = np.var(dsc_payoffs, ddof=1) / sample_size
    half_width = 1.96 * np.sqrt(estimator_variance)
    ci_95 = (estimator - half_width, estimator + half_width)

    return estimator, estimator_variance, ci_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(crude_estimator(BASELINE, BARRIER, rng))
