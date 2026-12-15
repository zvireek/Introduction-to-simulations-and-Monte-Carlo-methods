from src.config import BASELINE, BARRIER
from src.utils import brownian_path_stratified, stock, discounted_payoff
import numpy as np
from tqdm import tqdm

def _evaluate_strata(params, barrier, samples_per_stratum, rng):
    m = len(samples_per_stratum)

    stratum_means = np.zeros(m)
    stratum_variances = np.zeros(m)

    ts = np.arange(1, params["n"] + 1) / params["n"]

    for i, n_i in tqdm(enumerate(samples_per_stratum), total=m, desc="Evaluating strata"):
        dsc_payoffs = np.zeros(n_i)
        for j in range(n_i):
            b_path = brownian_path_stratified(params["n"], m, i, rng)
            stock_path = stock(params, b_path, ts)
            dsc_payoffs[j] = discounted_payoff(stock_path, params, barrier)

        stratum_means[i] = np.mean(dsc_payoffs)
        stratum_variances[i] = np.var(dsc_payoffs, ddof=1)

    estimator = np.sum(stratum_means) / m
    estimator_variance = np.sum(stratum_variances / samples_per_stratum) / (m**2)
    half_width = 1.96 * np.sqrt(estimator_variance) # TODO switch constants for parametrized function
    ci_95 = (estimator - half_width, estimator + half_width)
    return estimator, estimator_variance, ci_95, stratum_variances

def proportional_stratified_estimator(params, barrier, rng):
    m = params["n_strata"]
    samples_per_stratum = np.full(m, params["sample_size"] // m)
    est, var, ci_95, _ = _evaluate_strata(
        params, barrier, samples_per_stratum, rng
    )
    return est, var, ci_95

def optimal_stratified_estimator(params, barrier, rng):
    m = params["n_strata"]
    pilot_size = int(0.1 * params["sample_size"])
    samples_per_stratum_pilot = np.full(m, max(2, pilot_size // m))
    _, _, _, pilot_variances = _evaluate_strata(
        params, barrier, samples_per_stratum_pilot, rng
    )
    pilot_stds = np.sqrt(pilot_variances)

    main_budget = params["sample_size"] - np.sum(samples_per_stratum_pilot)
    counts = np.full(m, 2)
    remaining = main_budget - 2 * m

    proportional_to_stds = np.floor(remaining * pilot_stds / np.sum(pilot_stds))
    leftover = int(remaining - np.sum(proportional_to_stds))
    proportional_to_stds[np.argmax(pilot_variances)] += leftover
    samples_per_stratum = counts + proportional_to_stds.astype(int)
    est, var, ci_95, _ = _evaluate_strata(params, barrier, samples_per_stratum, rng)

    return est, var, ci_95

def stratified_estimator(is_optimal, params, barrier, rng):
    if is_optimal:
        mu, s, ci_95 = optimal_stratified_estimator(params, barrier, rng)
    else:
        mu, s, ci_95 = proportional_stratified_estimator(params, barrier, rng)

    return mu, s, ci_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(stratified_estimator(False, BASELINE, BARRIER, rng))
    print(stratified_estimator(True, BASELINE, BARRIER, rng))

