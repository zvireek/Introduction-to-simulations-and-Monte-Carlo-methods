from src.config import BASELINE, BARRIER
from src.utils import brownian_path_stratified, stock, discounted_payoff
import numpy as np

def proportional_stratified_estimator(params, barrier, rng):
    samples_in_strata = params["sample_size"] // params["n_strata"]

    dsc_payoffs = np.zeros(samples_in_strata)
    stratum_means = np.zeros(params["n_strata"])
    stratum_variances = np.zeros(params["n_strata"])

    ts = np.arange(1, params["n"] + 1) / params["n"]

    for i in range(params["n_strata"]):
        for j in range(samples_in_strata):
            b_path = brownian_path_stratified(params["n"], params["n_strata"], i, rng)
            stock_path = stock(params, b_path, ts)
            dsc_payoffs[j] = discounted_payoff(stock_path, params, barrier)

        stratum_means[i] = np.mean(dsc_payoffs)
        stratum_variances[i] = 1 / (samples_in_strata - 1) * np.sum((dsc_payoffs - stratum_means[i])**2)

    estimator = 1 / params["n_strata"] * np.sum(stratum_means)
    estimator_variance = 1 / (params["n_strata"]**2) * np.sum(stratum_variances / samples_in_strata)
    confidence_interval_95 = (estimator - 1.96 * np.sqrt(estimator_variance), estimator + 1.96 * np.sqrt(estimator_variance)) # TODO switch constants for parametrized function

    return estimator, estimator_variance, confidence_interval_95

def optimal_stratified_estimator():
    pass

def stratified_estimator(is_optimal, params, barrier, rng):
    if is_optimal:
        mu, s, cf_95 = optimal_stratified_estimator(params, barrier, rng)
    else:
        mu, s, cf_95 = proportional_stratified_estimator(params, barrier, rng)

    return mu, s, cf_95


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(stratified_estimator(False, BASELINE, BARRIER, rng))
