from src.config import BASELINE, BARRIER
from src.utils import stock, discounted_payoff
import numpy as np

def control_variate_estimator(params, barrier, rng):
    pass

if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(control_variate_estimator(BASELINE, BARRIER, rng))