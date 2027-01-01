import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import score_langs as sl

x = np.array([1.0, 2, 2, 5])
assert np.allclose(sl.rank(x), [0.5, 2, 2, 3.5])  # tied values share the average rank
assert np.allclose(sl.rank(np.array([0.1 + 0.2, 0.3])), [1, 1])
assert np.isclose(sl.spearman(x, x), 1) and np.isclose(sl.spearman(x, -x), -1)
assert np.isclose(sl.spearman(np.arange(5.0), np.array([5.0, 6, 7, 8, 7])), 0.8207826816681233)  # scipy docs example
rng = np.random.default_rng(1)
z = rng.normal(size=2000)
a, b = z + rng.normal(size=2000) * 0.5, z + rng.normal(size=2000) * 0.5
assert sl.spearman(a, b) > 0.6 and abs(sl.partial(a, b, z)) < 0.1
assert sl.test(1.0, np.full(9999, 1.0))[3] == 2 / 10000 and sl.test(0.0, np.zeros(99))[3] == 1.0
assert np.isclose(sl.outcomes(np.array([75.0]), np.array([50.0]))["kept"][0], 0.5)
rows = [["a", 0.04], ["b", 0.01], ["c", 0.03]]
sl.holm(rows)
assert np.allclose([r[-1] for r in rows], [0.06, 0.03, 0.06])
print("all tests passed")
