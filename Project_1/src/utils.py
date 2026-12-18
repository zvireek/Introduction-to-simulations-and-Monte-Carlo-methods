import numpy as np
from numpy import sqrt, zeros, exp, sum, cumsum
from scipy.stats import chi2

def stock(params, B_in, t):
    return params["S0"] * exp((params["r"] - params["sigma_squared"] / 2) * t + sqrt(params["sigma_squared"]) * B_in)

def crossed_barrier(stock_path, barrier, params):
    for i in range(params["n"]):
        if stock_path[i] >= barrier:
            return True
    return False

def discounted_payoff(stock_path, params, barrier):
    if crossed_barrier(stock_path, barrier, params):
        return 0
    else:
        return exp(-params["r"]) * (max(stock_path[-1] - params["K"], 0))

# -------------------------------

def brownian_path(n_time_steps, rng):
    Zs = rng.standard_normal(n_time_steps) # draw n standard normal random variables
    b_path = zeros(n_time_steps)
    b_path[0] = Zs[0]

    for i in range(1, n_time_steps):
        b_path[i] = b_path[i-1] + Zs[i]

    b_path = 1 / sqrt(n_time_steps) * b_path
    return b_path


def brownian_path_stratified(n_time_steps, n_strata, i_strata, rng):
    Zs = rng.standard_normal(n_time_steps)
    Zs_len = sqrt(sum(Zs**2))
    Xs = Zs / Zs_len # random unit direction
    U = rng.uniform()
    D_squared = chi2.ppf((i_strata+U) / n_strata, df=n_time_steps) # random distance from origin
    Z = sqrt(D_squared) * Xs
    b_path = cumsum(Z) / sqrt(n_time_steps)
    return b_path


def brownian_path_antithetic(rng):
    """
    Returns a pair of two antithetic brownian paths for n = 1.
    """
    Z1 = rng.standard_normal()
    return (Z1, -Z1)


# --- AI-assisted: vectorized batch helpers for large sample sizes ---

def discounted_payoffs_batch(stock_paths, params, barrier):
    """Vectorized discounted barrier call payoffs for `stock_paths` of shape (batch_size, n)."""
    survived = np.all(stock_paths < barrier, axis=1)
    payoffs = np.exp(-params["r"]) * np.maximum(stock_paths[:, -1] - params["K"], 0.0)
    return np.where(survived, payoffs, 0.0)


def brownian_paths_batch(n_paths, n_time_steps, rng):
    """Vectorized Brownian motion paths of shape (n_paths, n_time_steps)."""
    zs = rng.standard_normal((n_paths, n_time_steps))
    return np.cumsum(zs, axis=1) / np.sqrt(n_time_steps)


def brownian_paths_stratified_batch(n_paths, n_time_steps, n_strata, i_strata, rng):
    """Vectorized stratified Brownian motion paths for stratum `i_strata` of shape (n_paths, n_time_steps)."""
    zs = rng.standard_normal((n_paths, n_time_steps))
    zs_len = np.sqrt(np.sum(zs**2, axis=1, keepdims=True))
    xs = zs / zs_len
    u = rng.uniform(size=n_paths)
    d_squared = chi2.ppf((i_strata + u) / n_strata, df=n_time_steps)
    z = np.sqrt(d_squared)[:, None] * xs
    return np.cumsum(z, axis=1) / np.sqrt(n_time_steps)
