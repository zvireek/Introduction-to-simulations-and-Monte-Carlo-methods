import numpy as np
from tqdm import tqdm
from src.config import BASELINE, BARRIER
from src.utils import stock, discounted_payoffs_batch

# This file was implemented by AI based on other estimators implemented by me.

def _simulate_cv_pairs(params, barrier, size, rng, chunk_size=100_000):
    """Draw `size` independent pairs (X = B(1), Y = discounted payoff) for n = 1."""
    ts = np.array([1.0])
    xs = np.empty(size, dtype=float)
    ys = np.empty(size, dtype=float)

    for start in tqdm(range(0, size, chunk_size), desc="Control Variate MC"):
        end = min(start + chunk_size, size)
        x_batch = rng.standard_normal(end - start)
        stock_paths = stock(params, x_batch[:, None], ts)
        xs[start:end] = x_batch
        ys[start:end] = discounted_payoffs_batch(stock_paths, params, barrier)

    return xs, ys


def _estimate_c(xs, ys):
    """Estimate optimal control variate weight c* = Cov(Y, X) / Var(X)."""
    var_x = np.var(xs, ddof=1)
    if var_x == 0:
        return 0.0
    cov_xy = np.cov(ys, xs, ddof=1)[0, 1]
    return cov_xy / var_x


def control_variate_estimator(params, barrier, rng, use_pilot=True, pilot_fraction=0.1):
    if params["n"] != 1:
        print("Warning: parameter n is not equal to 1. Setting n=1 for control variate estimator.")
        estimator_params = {**params, "n": 1}
    else:
        estimator_params = params

    total_budget = estimator_params["sample_size"]

    if use_pilot:
        pilot_size = max(2, int(pilot_fraction * total_budget))
        main_size = total_budget - pilot_size

        xs_pilot, ys_pilot = _simulate_cv_pairs(estimator_params, barrier, pilot_size, rng)
        c_hat = _estimate_c(xs_pilot, ys_pilot)

        xs_main, ys_main = _simulate_cv_pairs(estimator_params, barrier, main_size, rng)
        cv_payoffs = ys_main - c_hat * xs_main  # E[X] = E[B(1)] = 0
    else:
        xs, ys = _simulate_cv_pairs(estimator_params, barrier, total_budget, rng)
        c_hat = _estimate_c(xs, ys)
        cv_payoffs = ys - c_hat * xs

    estimator = np.mean(cv_payoffs)
    estimator_variance = np.var(cv_payoffs, ddof=1) / len(cv_payoffs)
    half_width = 1.96 * np.sqrt(estimator_variance)
    ci_95 = (estimator - half_width, estimator + half_width)

    return estimator, estimator_variance, ci_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print("Pilot CV:", control_variate_estimator(BASELINE, BARRIER, rng, use_pilot=True))
    rng = np.random.default_rng(BASELINE["seed"])
    print("Full-sample CV:", control_variate_estimator(BASELINE, BARRIER, rng, use_pilot=False))