"""Test fields and snapshots for the three benchmarks.

A field is an array (C, N). Sensors are placed per group of channels: one
group on Pinball, two on Darcy (a and u), one on Kolmogorov flow, where the
three snapshots of a field share their sensors. The data belong to the
projects below; the README says where to get them.
"""
from pathlib import Path

import numpy as np


class Pinball:
    """GRIFDIR's Pinball data: Pinball_Y{train,valid,test}.pt, each
    (trajectories, 31 time steps, 7525 mesh nodes)."""
    groups = 1

    def __init__(self, path):
        import torch
        self.Y = {s: torch.load(Path(path) / f"Pinball_Y{s}.pt", weights_only=True).numpy()
                  for s in ("train", "valid", "test")}

    def field(self, split, trajectory, time):
        return self.Y[split][trajectory, time][None]

    def snapshots(self, group=0):
        Y = self.Y["train"]
        return Y.reshape(-1, Y.shape[-1]).astype(np.float64)


class Darcy:
    """DiffusionPDE's Darcy test set (darcy.mat): coefficient a and solution u
    on a 128 x 128 grid."""
    groups = 2

    def __init__(self, path):
        from scipy.io import loadmat
        raw = loadmat(str(path))
        self.a, self.u = (raw[k].reshape(len(raw[k]), -1).astype(np.float32)
                          for k in ("thresh_a_data", "thresh_p_data"))

    def field(self, i):
        return np.stack([self.a[i], self.u[i]])

    def snapshots(self, group):
        return (self.a, self.u)[group]


class Kolmogorov:
    """Kolmogorov flow at Re = 1000 (kf_2d_re1000_256_40seed.npy), cut into
    fields of three consecutive snapshots and shuffled with seed 1234; the
    last quarter is the test set, as in sparse-reconstruction. With
    held_out_from the fields are not shuffled and the test set is those from
    that index on (the split of the PhySense model)."""
    groups = 1

    def __init__(self, path, held_out_from=None):
        raw = np.load(path, mmap_mode="r")
        steps = raw.shape[1] - raw.shape[1] % 3
        fields = np.asarray(raw[:, :steps]).reshape(-1, 3, 256 * 256).astype(np.float32)
        if held_out_from is None:
            fields = fields[np.random.default_rng(1234).permutation(len(fields))]
            held_out_from = int(0.75 * len(fields))
        self.test = fields[held_out_from:]

    def field(self, i):
        return self.test[i]

    def snapshots(self, group=0):
        return self.test.reshape(-1, self.test.shape[-1])
