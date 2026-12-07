"""DiffusionPDE (Huang et al., NeurIPS 2024), used for the Darcy experiments:
a joint EDM prior over the coefficient a and the solution u, sampled with
observation and PDE-residual guidance. Needs a clone of
https://github.com/jhhuangchloe/DiffusionPDE and its pretrained Darcy model.

The sampler and the PDE residual are adapted from
DiffusionPDE/scripts/generate_darcy.py and carry its licence (CC BY-NC-SA 4.0).
"""
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F


def darcy_residual(a, u):
    """div(a grad u) + 1 by central differences; a and u are (B, 1, H, W)."""
    dx = torch.tensor([-1.0, 0.0, 1.0], dtype=u.dtype, device=u.device).view(1, 1, 1, 3) / 2
    dy = dx.view(1, 1, 3, 1)
    flux_x = a * F.conv2d(u, dx, padding=(0, 1))
    flux_y = a * F.conv2d(u, dy, padding=(1, 0))
    return F.conv2d(flux_x, dx, padding=(0, 1)) + F.conv2d(flux_y, dy, padding=(1, 0)) + 1


class DiffusionPDE:
    weights = [5.0, 5000.0]             # observation guidance on a and on u

    def __init__(self, checkpoint, diffusionpde, n_steps=2000, pde_weight=100.0,
                 guide_on="corrected", device="cuda", chunk=None):
        """guide_on: "corrected" guides on the denoised estimate after the Heun
        correction, as DiffusionPDE does; "first" guides on the first estimate,
        which halves the cost of the gradient (used for the ensemble runs).
        chunk: chains per network call (None: all at once)."""
        sys.path.insert(0, str(diffusionpde))        # the pickle needs their dnnlib and torch_utils
        with open(checkpoint, "rb") as f:
            self.net = pickle.load(f)["ema"].to(device)
        self.device = torch.device(device)
        self.side = self.net.img_resolution
        lo, hi, rho = max(0.002, self.net.sigma_min), min(80.0, self.net.sigma_max), 7.0
        t = torch.arange(n_steps, dtype=torch.float64, device=self.device) / (n_steps - 1)
        sigmas = (hi ** (1 / rho) + t * (lo ** (1 / rho) - hi ** (1 / rho))) ** rho
        self.sigmas = torch.cat([self.net.round_sigma(sigmas), torch.zeros_like(sigmas[:1])])
        self.n_steps, self.pde_weight, self.guide_on, self.chunk = n_steps, pde_weight, guide_on, chunk

    def init(self, seeds):
        """Noise at the largest noise level, one chain per seed: (chains, 2, H, W)."""
        z = [torch.randn(1, 2, self.side, self.side, device=self.device,
                         generator=torch.Generator(self.device).manual_seed(s)) for s in seeds]
        return torch.cat(z).to(torch.float64) * self.sigmas[0]

    def denoise(self, z, i):
        """One Heun step without guidance (kept for step()) and the denoised
        estimate in physical units, (chains, 2, N)."""
        z.requires_grad_(True)          # the guidance in step() differentiates through this
        s, s_next = self.sigmas[i], self.sigmas[i + 1]
        x0 = self._net(z, s)
        d = (z - x0) / s
        z_next = z + (s_next - s) * d
        if i < self.n_steps - 1:
            if self.guide_on == "corrected":
                x0 = self._net(z_next, s_next)
                d_next = (z_next - x0) / s_next
            else:
                with torch.no_grad():
                    d_next = (z_next - self._net(z_next, s_next)) / s_next
            z_next = z + (s_next - s) * (0.5 * d + 0.5 * d_next)
        self._z_next = z_next
        return self._physical(x0)

    def step(self, z, x0, i, sensors, y, keep=None):
        keep = np.arange(len(z)) if keep is None else keep
        misfit = []
        for c in (0, 1):                # norm of the misfit at the sensors, one per chain
            idx = torch.as_tensor(sensors[c], device=self.device)
            target = torch.as_tensor(y[c], dtype=torch.float64, device=self.device)
            misfit.append(torch.linalg.norm(x0[keep][:, c, idx] - target, dim=1))
        a, u = (x0[keep][:, c].reshape(-1, 1, self.side, self.side) for c in (0, 1))
        residual = torch.linalg.norm(darcy_residual(a, u).flatten(1), dim=1) / self.side ** 2
        g_a, g_u, g_pde = (torch.autograd.grad(loss.sum(), z, retain_graph=True)[0][keep]
                           for loss in (*misfit, residual))
        obs = self.weights[0] * g_a + self.weights[1] * g_u
        z_next = self._z_next[keep]
        if i <= 0.8 * self.n_steps:
            return (z_next - obs).detach()
        return (z_next - 0.1 * obs - self.pde_weight * g_pde).detach()

    def decode(self, z):
        """(chains, 2, N) in physical units. The binary coefficient a is left
        continuous; threshold at 7.5 to get the values 3 and 12."""
        return self._physical(z).detach().cpu().numpy()

    def _physical(self, x):
        a = (x[:, 0] + 1.5) / 0.2
        u = (x[:, 1] + 0.9) / 115
        return torch.stack([a, u], dim=1).flatten(2)

    def _net(self, z, sigma):
        out = []
        for part in z.split(self.chunk or len(z)):
            level = sigma * torch.ones(len(part), dtype=torch.float64, device=self.device)
            out.append(self.net(part, level, class_labels=None).to(torch.float64))
        return torch.cat(out)
