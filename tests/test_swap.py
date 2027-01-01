import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle/swap"))
import swap

h = swap.hadamard(512)
assert np.allclose(h @ h, np.eye(512), atol=1e-5)
assert all(np.sign(h[r, c]) == (-1) ** bin(r & c).count("1") for r, c in ((3, 5), (7, 7), (511, 510), (0, 9)))  # as in llama-model.cpp
rng = np.random.default_rng(0)
s, x, w_f = rng.choice([-1.0, 1.0], 4096), rng.normal(size=4096), rng.normal(size=(3, 4096))
rotate = lambda v: ((v * s).reshape(-1, 512) @ h).ravel()  # runtime: signs, then H
assert np.allclose(swap.unrotate(w_f, s, False) @ x, w_f @ rotate(x), atol=1e-3)
tiled = x.reshape(2, 16, 128).transpose(1, 0, 2).ravel()  # runtime: ggml [hd, nk, rep] -> [hd, rep, nk] before the signs
assert np.allclose(swap.unrotate(w_f, s, True) @ x, w_f @ rotate(tiled), atol=1e-3)
print("all tests passed")
