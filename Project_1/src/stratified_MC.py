from src.config import BASELINE, BARRIER
from math import sqrt, exp
import numpy as np

def proportional_stratified_estimator(BASELINE):
    samples_in_strata = BASELINE["sample_size"] / BASELINE["n_strata"]

    payoff = np.zeros(BASELINE["n_strata"])
    stratum_means = np.zeros(BASELINE["n_strata"])
    stratum_variances = np.zeros(BASELINE["n_strata"])

    for i in range(BASELINE["n_strata"]):
        payoff[i] = 0 # TODO add function that calculates payoff Y_i_j
        stratum_means[i] = np.mean(payoff)
        stratum_variances[i] = 1 / (samples_in_strata - 1) * np.sum((payoff - stratum_means[i])**2)

    estimator = 1 / BASELINE["n_strata"] * np.sum(stratum_means)
    estimator_variance = 1 / (BASELINE["n_strata"]**2) * np.sum(stratum_variances / samples_in_strata)
    confidence_interval_95 = (estimator - 1.96 * sqrt(estimator_variance), estimator + 1.96 * sqrt(estimator_variance)) # TODO switch constants for parametrized function

    return estimator, estimator_variance, confidence_interval_95

def optimal_stratified_estimator():
    pass

def stratified_estimator(is_optimal, BASELINE, BARRIER, rng):

    if is_optimal:
        mu, s = optimal_stratified_estimator(BASELINE)
    else:
        mu, s = proportional_stratified_estimator()

    return 0


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(stratified_estimator(BASELINE, BARRIER, rng))
