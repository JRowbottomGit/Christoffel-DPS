"""Masked diffusion for sparse flow reconstruction (Amoros-Trepat et al.,
2026), used for the Kolmogorov flow experiments. Needs a clone of
https://github.com/tum-pbs/sparse-reconstruction, which holds the pretrained
weights.

A field is three consecutive vorticity snapshots on a periodic 256 x 256
grid, and all three are measured at the same points. There is no gradient
guidance: at each DDIM step the denoised estimate is blended with the
measurements, interpolated to the whole grid, under a mask that is a
Gaussian bump around each sensor. The sampler, mask and interpolation are
adapted from diffusion.py and utils.py in that repository.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.interpolate import griddata

MEAN, STD = 0.0, 4.7852                 # vorticity normalisation of the Re=1000 data


def soft_mask(ids, side, width):
    """Largest of the Gaussian bumps centred on the sensors (domain [0, 2 pi)^2).
    The outer ring of pixels is set to one, as in the original code."""
    dx = 2 * np.pi / side
    r = 0
    while np.exp(-(dx * r) ** 2 / (2 * width ** 2)) > 1e-6:
        r += 1
    ax = (r * dx - np.arange(2 * r + 1) * dx) ** 2
    bump = np.exp(-(ax[:, None] + ax[None, :]) / (2 * width ** 2))
    mask = np.zeros((side, side))
    mask[[0, -1], :] = mask[:, [0, -1]] = 1
    for i, j in zip(ids // side, ids % side):
        r0, r1, c0, c1 = max(0, i - r), min(side, i + r + 1), max(0, j - r), min(side, j + r + 1)
        mask[r0:r1, c0:c1] = np.fmax(mask[r0:r1, c0:c1],
                                     bump[r0 - i + r:r1 - i + r, c0 - j + r:c1 - j + r])
    return mask


def interpolate(ids, values, side):
    """Nearest-neighbour interpolation of the readings to the periodic grid."""
    rows, cols = ids // side, ids % side
    points = [(rows + a * side, cols + b * side) for a in range(3) for b in range(3)]
    points = np.concatenate([np.stack(p, axis=1) for p in points])
    grid = np.mgrid[0:3 * side, 0:3 * side]
    full = griddata(points, np.tile(values, 9), tuple(grid), method="nearest")
    return full[side:2 * side, side:2 * side]


class SparseReconstruction:
    weights = [1.0, 1.0, 1.0]           # three snapshots, equally weighted

    def __init__(self, repo, n_steps=100, width=0.038, device="cuda", chunk=None):
        """width: width of the bump around a sensor. chunk: chains per network
        call (None: all at once)."""
        repo = Path(repo)
        sys.path.insert(0, str(repo))
        from networks import Model

        def namespace(d):
            return argparse.Namespace(**{k: namespace(v) if isinstance(v, dict) else v
                                         for k, v in d.items()})
        config = namespace(yaml.safe_load(open(repo / "configs" / "kmflow_re1000_rs256.yml")))
        config.device = self.device = torch.device(device)
        self.net = Model(config)
        self.net.load_state_dict(torch.load(repo / "pretrained_weights" / "checkpoint.pt",
                                            map_location=self.device))
        self.net.to(self.device).eval()
        self.side = config.data.image_size

        T = 1000                        # training diffusion steps
        betas = torch.tensor(np.linspace(1e-4, 0.02, T))
        self.alpha_bar = (1 - betas).cumprod(dim=0).float().to(self.device)
        self.mask_level = torch.tensor(np.linspace(0, 1, T) ** 3).float().to(self.device)
        self.times = list(range(0, T, T // n_steps))[::-1]         # T - T/n, ..., 0
        self.n_steps, self.width, self.chunk = len(self.times), width, chunk
        self._obs = None

    def init(self, seeds):
        """Standard normal noise, one chain per seed: (chains, 3, H, W)."""
        self._obs = None                # readings belong to one reconstruction
        z = [torch.randn(1, 3, self.side, self.side, generator=torch.Generator().manual_seed(s))
             for s in seeds]
        return torch.cat(z).to(self.device)

    @torch.no_grad()
    def denoise(self, z, i):
        t = self.times[i]
        self._eps = torch.cat([self.net(part, torch.full((len(part),), float(t), device=self.device))
                               for part in z.split(self.chunk or len(z))])
        a = self.alpha_bar[t]
        self._x0 = (z - self._eps * (1 - a).sqrt()) / a.sqrt()
        return (self._x0 * STD + MEAN).flatten(2)

    @torch.no_grad()
    def step(self, z, x0, i, sensors, y, keep=None):
        keep = np.arange(len(z)) if keep is None else keep
        t = self.times[i]
        a_next = self.alpha_bar[self.times[i + 1]] if t > 0 else torch.ones((), device=self.device)
        mask, obs = self._observations(sensors[0], y)
        mask = mask * self.mask_level[t]
        blended = self._x0[keep] * (1 - mask) + obs * mask
        return a_next.sqrt() * blended + (1 - a_next).sqrt() * self._eps[keep]

    def decode(self, z):
        return (z * STD + MEAN).flatten(2).cpu().numpy()

    def _observations(self, ids, y):
        """Mask (H, W) and interpolated, normalised readings (3, H, W) for the
        current sensors; rebuilt only when the sensors change."""
        key = tuple(ids)
        if self._obs is None or self._obs[0] != key:
            if len(ids) == 0:
                mask, obs = np.zeros((self.side, self.side)), np.zeros((3, self.side, self.side))
            else:
                order = np.argsort(ids)
                mask = soft_mask(ids[order], self.side, self.width)
                obs = np.stack([interpolate(ids[order], v[order], self.side) for v in y])
            to = dict(dtype=torch.float32, device=self.device)
            self._obs = (key, torch.as_tensor(mask, **to), (torch.as_tensor(obs, **to) - MEAN) / STD)
        return self._obs[1], self._obs[2]
