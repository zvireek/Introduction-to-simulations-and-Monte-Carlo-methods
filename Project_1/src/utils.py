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
    Z1, Z2 = rng.standard_normal(), rng.standard_normal()
    

    return (0, 0)