import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_swap import rho_test

x = np.arange(12.0)
assert np.isclose(rho_test(x, x ** 3)[0], 1) and rho_test(x, x ** 3)[1] < 1e-4
assert np.isclose(rho_test(x, -x)[0], -1) and rho_test(x, -x)[1] > 0.999
y = np.array([3, 1, 4, 1.5, 9, 2, 6, 5, 3.5, 8, 9.7, 7])
rho, p = rho_test(x, y)
assert np.isclose(rho, 1 - 6 * ((x + 1 - (y.argsort().argsort() + 1)) ** 2).sum() / (12 * 143))
assert abs(rho_test(x[:4], [1, 0, 2, 3])[1] - 4 / 24) < 0.01  # 4 of the 24 orders give rho >= 0.8
print("all tests passed")
