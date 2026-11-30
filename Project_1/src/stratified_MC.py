from src.config import BASELINE, BARRIER
from math import sqrt, exp
import numpy as np

def stratified_estimator(BASELINE, BARRIER, rng):
    pass


if __name__ == "__main__":
    rng = np.random.default_rng(BASELINE["seed"])
    print(stratified_estimator(BASELINE, BARRIER, rng))
