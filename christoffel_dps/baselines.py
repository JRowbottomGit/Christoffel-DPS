"""Baseline placements used in the paper: random, A/D/E-optimal design on a
POD basis, and SSPOR. Same conventions as placement.py."""
import numpy as np
from scipy.linalg import qr


def pod(X, r):
    """POD of the snapshots X (M, N): basis V (N, r) and coefficients (M, r)."""
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:r].T
    return V, Xc @ V


def random_placement(N, seed=0):
    return np.random.default_rng(seed).permutation(N)


def optimal_design(V, var, m, criterion, sigma=0.1):
    """Greedy A-, D- or E-optimal design ("A", "D" or "E") for a Gaussian prior
    on the POD coefficients with variances var (r,), and measurement noise
    sigma. With var = 1 the A-optimal design is, up to the noise term, QR
    pivoting on the POD modes (SSPOR), and it carries on past r sensors."""
    N, r = V.shape
    S = np.diag(np.maximum(var, 1e-10))                # posterior covariance
    free = np.ones(N, dtype=bool)
    order = []
    for _ in range(m):
        SV = S @ V.T                                   # (r, N)
        gain = np.einsum("rn,rn->n", V.T, SV)          # v_j' S v_j
        if criterion == "A":
            score = (SV ** 2).sum(axis=0) / (sigma ** 2 + gain + 1e-30)
        elif criterion == "D":
            score = gain
        elif criterion == "E":
            w = np.linalg.eigh(S)[1][:, -1]            # direction of largest variance
            score = (w @ SV) ** 2 / (sigma ** 2 + gain + 1e-30)
        else:
            raise ValueError(criterion)
        score[~free] = -np.inf
        j = int(np.argmax(score))
        order.append(j)
        free[j] = False
        Sv = S @ V[j]
        S = S - np.outer(Sv, Sv) / (sigma ** 2 + V[j] @ Sv)
        if np.trace(S) < 1e-14:                        # nothing left to learn
            break
    return np.array(order + np.flatnonzero(free).tolist())[:m]


def pod_greedy(V, var):
    """Greedy Christoffel-DPS on snapshots truncated to their POD modes: QR
    pivoting on the modes weighted by their standard deviations."""
    _, order = qr((V * np.sqrt(var)).T, mode="r", pivoting=True)
    return order


def sspor(X, r, m=None):
    """SSPOR (Manohar et al. 2018) as implemented in PySensors: QR pivoting
    on an r-mode SVD basis."""
    from pysensors import SSPOR
    from pysensors.basis import SVD
    from pysensors.optimizers import QR
    model = SSPOR(basis=SVD(n_basis_modes=r, algorithm="arpack"), optimizer=QR(),
                  n_sensors=m or X.shape[1])
    model.fit(X)
    return np.asarray(model.ranked_sensors_)
