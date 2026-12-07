"""Reconstruct a field from point measurements by diffusion posterior sampling.

A field is an array (C, N): C channels on N grid or mesh points. Sensors are
a list of C index arrays, the points measured in each channel.
"""
import numpy as np


def relative_error(x, x_true):
    return np.linalg.norm(x - x_true) / np.linalg.norm(x_true)


class Measurements:
    """Sensor readings of x_true. A point is read once: asking for it again
    returns the same value."""

    def __init__(self, x_true, noise=0.0, seed=0):
        self.x, self.noise, self.rng, self.seen = x_true, noise, np.random.default_rng(seed), {}

    def __call__(self, sensors):
        for c, s in enumerate(sensors):
            for j in s:
                if (c, j) not in self.seen:
                    self.seen[c, j] = self.x[c, j] + self.noise * self.rng.normal()
        return [np.array([self.seen[c, j] for j in s]) for c, s in enumerate(sensors)]


def reconstruct(model, x_true, sensors, seeds=(0,), online=None, noise=0.0, noise_seed=0):
    """Reconstruct x_true from its values at the sensors.

    One chain is run per seed. With `online` (Relocate or Acquire, see
    online.py) the sensors are updated at its drift steps; otherwise they are
    fixed. Returns the chain that fits the final measurements best, and the
    final sensors.
    """
    read = Measurements(x_true, noise, noise_seed)
    sensors = [np.asarray(s, dtype=int) for s in sensors]
    z = model.init(seeds)
    for i in range(model.n_steps):
        x0 = model.denoise(z, i)
        drift = online is not None and i in online.steps
        keep = None
        if drift and online.before_guidance:
            sensors, keep = online(x0.detach().cpu().numpy(), sensors, read)
        z = model.step(z, x0, i, sensors, read(sensors), keep)
        if drift and not online.before_guidance:
            sensors, _ = online(x0.detach().cpu().numpy(), sensors, read)
    x = model.decode(z)
    y = read(sensors)
    misfit = sum(w * ((x[:, c, s] - y[c]) ** 2).mean(axis=1)
                 for c, (s, w) in enumerate(zip(sensors, model.weights)) if len(s))
    return x[np.argmin(misfit)], sensors
