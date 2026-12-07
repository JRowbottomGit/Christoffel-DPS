"""Offline Christoffel-DPS sensor placement (Section 4.2 of the paper).

Snapshots are the rows of X, shape (M, N): M fields on N grid or mesh points.
Each function returns point indices in the order they were chosen, so
order[:m] is the placement for a budget of m sensors.
"""
import numpy as np
from scipy.linalg import qr


def christoffel_function(X, n_pairs=5000, seed=0):
    """Empirical Christoffel function, eq. (4.2).

    K[j] is the largest value at point j of the normalised difference of two
    snapshots. All pairs are used if there are at most n_pairs of them,
    otherwise n_pairs random ones.
    """
    M, N = X.shape
    if M * (M - 1) // 2 <= n_pairs:
        a, b = np.triu_indices(M, k=1)
    else:
        rng = np.random.default_rng(seed)
        a = rng.integers(0, M, size=n_pairs)
        b = rng.integers(0, M - 1, size=n_pairs)
        b[b >= a] += 1                      # b != a
    K = np.zeros(N)
    for s in range(0, len(a), 500):
        d = X[a[s:s + 500]] - X[b[s:s + 500]]
        norm2 = np.einsum("ij,ij->i", d, d)
        ok = norm2 > 1e-30
        if ok.any():
            K = np.maximum(K, (d[ok] ** 2 / norm2[ok, None]).max(axis=0))
    return K


def christoffel_dps(X, n_pairs=5000, seed=0):
    """Christoffel-DPS: draw points without replacement with probability
    proportional to the Christoffel function."""
    K = christoffel_function(X, n_pairs, seed)
    rng = np.random.default_rng(seed)
    order = rng.choice(len(K), size=np.count_nonzero(K), replace=False, p=K / K.sum())
    return np.concatenate([order, np.flatnonzero(K == 0)])


def greedy_christoffel_dps(X):
    """Greedy Christoffel-DPS (Algorithm 1): column-pivoted QR of the
    mean-subtracted snapshots."""
    _, order = qr(X - X.mean(axis=0), mode="r", pivoting=True)
    return order
