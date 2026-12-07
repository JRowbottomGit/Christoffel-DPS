"""Online ensemble Christoffel-DPS (Section 4.3, Algorithm 2).

An ensemble of DPS chains is run with shared sensors. At a drift step the
chains' denoised estimates x0, shape (chains, C, N), are scored and the
sensors updated. Sensors are a list of C index arrays, one per channel.
"""
import numpy as np
from scipy.spatial import cKDTree


def christoffel_score(x0):
    """Eq. (4.4): empirical Christoffel function of the ensemble x0 (chains, N)."""
    a, b = np.triu_indices(len(x0), k=1)
    d = x0[a] - x0[b]
    norm2 = np.einsum("ij,ij->i", d, d)
    ok = norm2 > 1e-30
    if not ok.any():
        return np.zeros(x0.shape[1])
    return (d[ok] ** 2 / norm2[ok, None]).max(axis=0)


def spacing_score(x0):
    """Spread of the ensemble at each point: the sum of the square roots of
    the gaps between the chains' sorted values. Used for the ensemble results
    in the paper."""
    gaps = np.diff(np.sort(x0, axis=0), axis=0)
    return np.sqrt(np.maximum(gaps, 0.0)).sum(axis=0)


class Relocate:
    """Algorithm 2. All sensors are in place from the first step. At a drift
    step each mobile sensor (all but the first n_fixed of a channel) moves to
    the highest-scoring free point within `radius`, and chains whose
    measurement log-likelihood is more than delta per sensor below the best
    are dropped."""
    before_guidance = True

    def __init__(self, coords, steps, n_fixed=3, radius=0.1, score=christoffel_score,
                 sigma=0.1, delta=1.0):
        self.steps, self.n_fixed, self.score = set(steps), n_fixed, score
        self.sigma, self.delta = sigma, delta
        tree = cKDTree(coords)
        self.near = tree.query_ball_tree(tree, r=radius)

    def __call__(self, x0, sensors, read):
        sensors = [self.move(s, self.score(x0[:, c])) for c, s in enumerate(sensors)]
        y = read(sensors)
        loglik = sum(-0.5 * ((x0[:, c, s] - y[c]) ** 2).sum(axis=1) / self.sigma ** 2
                     for c, s in enumerate(sensors))
        keep = np.flatnonzero(loglik.max() - loglik <= self.delta * sum(map(len, sensors)))
        return sensors, keep

    def move(self, sensors, score):
        sensors = list(sensors)
        taken = set(sensors[:self.n_fixed])
        mobile = range(self.n_fixed, len(sensors))
        for k in sorted(mobile, key=lambda k: -score[sensors[k]]):   # best-placed sensor moves first
            here = best = sensors[k]
            taken.discard(here)
            for j in self.near[here]:
                if j not in taken and score[j] > score[best]:
                    best = j
            sensors[k] = best
            taken.add(best)
        return np.array(sensors, dtype=int)


class Acquire:
    """Sequential acquisition (Darcy and Kolmogorov flow experiments).
    Sampling starts with no sensors. At each drift step a batch is
    added, drawn without replacement with probability proportional to the
    score, until each channel has m. With shared=True all channels use one
    sensor set, scored on the channel mean."""
    before_guidance = False

    def __init__(self, m, steps, score=christoffel_score, shared=False, seed=0):
        self.m, self.steps, self.score, self.shared = m, set(steps), score, shared
        self.batch = int(np.ceil(m / len(self.steps)))
        self.rng = np.random.default_rng(seed)

    def __call__(self, x0, sensors, read):
        if self.shared:
            s = self.draw(sensors[0], self.score(x0.mean(axis=1)))
            return [s] * len(sensors), None
        return [self.draw(s, self.score(x0[:, c])) for c, s in enumerate(sensors)], None

    def draw(self, sensors, score):
        p = np.clip(score.astype(float), 0.0, None)
        p[sensors] = 0.0
        n = min(self.batch, self.m - len(sensors), np.count_nonzero(p))
        if n <= 0:
            return sensors
        new = self.rng.choice(len(p), size=n, replace=False, p=p / p.sum())
        return np.concatenate([sensors, new])
