import numpy as np

from christoffel_dps.baselines import optimal_design, pod, pod_greedy
from christoffel_dps.online import Acquire, Relocate, christoffel_score, spacing_score
from christoffel_dps.placement import christoffel_dps, christoffel_function, greedy_christoffel_dps

rng = np.random.default_rng(0)
X = rng.normal(size=(40, 25)) @ rng.normal(size=(25, 60))       # 40 snapshots on 60 points


def test_christoffel_function_is_the_max_over_all_pairs():
    K = np.zeros(X.shape[1])
    for a in range(len(X)):
        for b in range(a):
            d = X[a] - X[b]
            K = np.maximum(K, d ** 2 / (d @ d))
    assert np.allclose(christoffel_function(X), K)
    assert np.allclose(christoffel_score(X), K)


def test_christoffel_dps_is_a_permutation():
    order = christoffel_dps(X, seed=1)
    assert sorted(order) == list(range(X.shape[1]))


def test_greedy_is_algorithm_1():
    R = (X - X.mean(axis=0)).T.copy()                            # rows: one fingerprint per point
    picks = []
    for _ in range(10):
        norms = (R ** 2).sum(axis=1)
        norms[picks] = -1
        picks.append(int(np.argmax(norms)))
        q = R[picks[-1]] / np.linalg.norm(R[picks[-1]])
        R = R - np.outer(R @ q, q)
    assert greedy_christoffel_dps(X)[:10].tolist() == picks


def test_pod_greedy_matches_greedy_on_truncated_snapshots():
    V, C = pod(X, 8)
    assert pod_greedy(V, C.var(axis=0))[:8].tolist() == greedy_christoffel_dps(C @ V.T)[:8].tolist()


def test_optimal_designs_pick_distinct_points():
    V, C = pod(X, 8)
    for criterion in "ADE":
        order = optimal_design(V, C.var(axis=0), 20, criterion)
        assert len(set(order.tolist())) == 20


def test_relocate_keeps_anchors_and_moves_within_radius():
    coords = rng.uniform(size=(200, 2))
    update = Relocate(coords, steps=[0], n_fixed=2, radius=0.2, score=spacing_score)
    start = np.arange(6)
    moved = update.move(start, rng.uniform(size=200))
    assert moved[:2].tolist() == [0, 1]
    assert (np.linalg.norm(coords[moved] - coords[start], axis=1) <= 0.2).all()


def test_acquire_reaches_the_budget_without_repeats():
    x0 = rng.normal(size=(5, 1, 300))
    update = Acquire(m=17, steps=[1, 2, 3, 4], seed=0)
    sensors = [np.array([], dtype=int)]
    for _ in update.steps:
        sensors, _ = update(x0, sensors, None)
    assert len(sensors[0]) == len(set(sensors[0].tolist())) == 17
