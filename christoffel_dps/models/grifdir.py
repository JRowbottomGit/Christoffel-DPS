"""GRIFDIR mesh diffusion model (Rowbottom et al., 2026), used for the Pinball
experiments. Needs a clone of https://github.com/JRowbottomGit/GRIFDIR.

Sampling is the variance-exploding Heun ODE with DPS guidance: the gradient
of the measurement misfit is preconditioned by the noise covariance C and by
sigma^2, normalised by the misfit, and weighted linearly down to zero.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


class GRIFDIR:
    weights = [1.0]                     # one channel

    def __init__(self, checkpoint, grifdir, n_steps=50, guidance=1.0, heun_steps=None,
                 device="cpu", chunk=None):
        """heun_steps: steps that get the second-order correction (None: all).
        chunk: chains per network call (None: all at once)."""
        sys.path.insert(0, str(grifdir))
        from config import merge_config
        from diffusion.noise import RBFKernel
        from diffusion.precond import EDMDenoiser
        from model_mesh_utils import get_model

        ckpt = Path(checkpoint)
        cfg = merge_config(OmegaConf.load(ckpt / "config.yaml"))
        cfg.data.ms_base_dir = cfg.data.ms_finest_dir = str(ckpt / "mesh")
        self.coords = np.asarray(torch.load(ckpt / "mesh" / "Pinball_mesh_coords.pt",
                                            weights_only=False), dtype=np.float64)
        self.device = torch.device(device)
        self.pos = torch.tensor(self.coords, dtype=torch.float32, device=self.device)
        edges = torch.load(ckpt / "mesh" / "edge_index.pt", weights_only=True).long().to(self.device)
        net = get_model(cfg, edges, len(self.coords), self.device)
        net.load_state_dict(torch.load(ckpt / "model_ema_latest.pt", map_location=self.device,
                                       weights_only=True))
        net.eval().requires_grad_(False)
        self.noise = RBFKernel(self.pos, scale=cfg.noise.scale, eps=cfg.noise.eps, device=self.device)
        self.net = EDMDenoiser(net, self.noise, cfg)

        lo, hi = (torch.log10(torch.tensor(s)).item() for s in (cfg.sde.sigma_min, cfg.sde.sigma_max))
        self.sigmas = torch.cat([torch.logspace(hi, lo, n_steps), torch.zeros(1)]).to(self.device)
        self.n_steps, self.guidance, self.heun_steps, self.chunk = n_steps, guidance, heun_steps, chunk

    def init(self, seeds):
        """White noise at the largest noise level, one chain per seed: (chains, 1, N)."""
        z = [torch.randn(1, 1, len(self.coords), device=self.device,
                         generator=torch.Generator(self.device).manual_seed(s)) for s in seeds]
        return self.sigmas[0] * torch.cat(z)

    def denoise(self, z, i):
        z.requires_grad_(True)          # the guidance in step() differentiates through this
        return self._net(z, self.sigmas[i])

    def step(self, z, x0, i, sensors, y, keep=None):
        s, s_next = self.sigmas[i], self.sigmas[i + 1]
        keep = np.arange(len(z)) if keep is None else keep
        idx = torch.as_tensor(sensors[0], device=self.device)
        correction = 0.0
        if len(idx):
            target = torch.tensor(y[0], dtype=torch.float32, device=self.device)
            misfit = ((x0[keep][:, 0, idx] - target) ** 2).sum(dim=1)          # one per chain
            grad = torch.autograd.grad(misfit.sum(), z)[0][keep, 0]
            grad = torch.cat([self.noise.apply_C(g) for g in grad.split(self.chunk or len(grad))])
            grad = grad * s ** 2 / misfit.detach().sqrt().clamp(min=1e-8)[:, None]
            weight = self.guidance * (1.0 - i / max(self.n_steps - 1, 1))
            correction = weight * grad[:, None]
        with torch.no_grad():
            z, x0 = z[keep], x0[keep]
            d = (z - x0) / (s + 1e-8)
            z_next = z + (s_next - s) * d
            if s_next > 1e-8 and (self.heun_steps is None or i in self.heun_steps):
                d_next = (z_next - self._net(z_next, s_next)) / (s_next + 1e-8)
                z_next = z + (s_next - s) * (0.5 * d + 0.5 * d_next)
            return (z_next - correction).detach()

    def decode(self, z):
        return z.cpu().numpy()

    def _net(self, z, sigma):
        out = []
        for part in z.split(self.chunk or len(z)):
            level = torch.full((len(part), 1, 1), sigma.item(), device=self.device)
            out.append(self.net(part, level, self.pos.expand(len(part), -1, -1)))
        return torch.cat(out)
