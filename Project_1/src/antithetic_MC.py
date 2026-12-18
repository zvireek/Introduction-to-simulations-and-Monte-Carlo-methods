import numpy as np
from tqdm import tqdm
from src.config import BASELINE, BARRIER
from src.utils import stock, discounted_payoffs_batch


def antithetic_estimator(params, barrier, rng, chunk_size=100_000):
    if params["n"] != 1:
        print("Warning: parameter n is not equal to 1. Setting n=1 for antithetic estimator.")
        estimator_params = {**params, "n": 1}
    else:
        estimator_params = params

    if params["sample_size"] % 2 != 0:
        raise ValueError("sample_size must be even for the antithetic estimator.")

    n_pairs = params["sample_size"] // 2
    pair_means = np.empty(n_pairs, dtype=float)
    ts = np.array([1.0]) # for antithetic estimator, we only have one time step

    # AI-assisted: chunked NumPy vectorization of antithetic pairs (Z, -Z)
    for start in tqdm(range(0, n_pairs, chunk_size), desc="Antithetic MC"):
        end = min(start + chunk_size, n_pairs)
        zs = rng.standard_normal((end - start, 1))

        stock_paths_pos = stock(estimator_params, zs, ts)
        payoffs_pos = discounted_payoffs_batch(stock_paths_pos, estimator_params, barrier)

        stock_paths_neg = stock(estimator_params, -zs, ts)
        payoffs_neg = discounted_payoffs_batch(stock_paths_neg, estimator_params, barrier)

        pair_means[start:end] = 0.5 * (payoffs_pos + payoffs_neg)

    # AI-assisted: pair-based estimator variance and 95% confidence interval
    estimator = np.mean(pair_means)
    estimator_variance = np.var(pair_means, ddof=1) / len(pair_means)
    half_width = 1.96 * np.sqrt(estimator_variance)
    ci_95 = (estimator - half_width, estimator + half_width)

    return estimator, estimator_variance, ci_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(antithetic_estimator(BASELINE, BARRIER, rng))