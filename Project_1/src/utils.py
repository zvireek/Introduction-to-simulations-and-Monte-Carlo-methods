from numpy import sqrt, zeros, exp

def stock(params, B_in, t):
    return params["S0"] * exp((params["r"] - params["sigma_squared"] / 2) * t + sqrt(params["sigma_squared"]) * B_in)

def brownian_path(n_time_steps, rng):
    Zs = rng.standard_normal(n_time_steps) # draw n standard normal random variables
    b_path = zeros(n_time_steps)
    b_path[0] = Zs[0]
    for i in range(1, n_time_steps):
        b_path[i] = b_path[i-1] + Zs[i]
    b_path = 1 / sqrt(n_time_steps) * b_path
    return b_path

def crossed_barrier(stock_path, barrier, params):
    for i in range(params["n"]):
        if stock_path[i] >= barrier:
            return True
    return False