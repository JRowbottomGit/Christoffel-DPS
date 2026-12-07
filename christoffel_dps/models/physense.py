"""PhySense (Ma et al., NeurIPS 2025), used for the PhySense rows of the
results tables. Needs a modified copy of https://github.com/thuml/PhySense
that adds the models for the three benchmarks; the checkpoints are in
checkpoints/physense_*.

PhySense reconstructs a field by integrating a learned velocity from noise
with a few Euler steps. The sensor positions and readings are inputs of the
network, so there is no guidance and the sensors stay fixed during sampling.

PhySense's own placement puts sensors at arbitrary positions, between mesh
nodes or pixels, and reads the field there by interpolation. reconstruct_at
does the same for a given set of positions.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def _weights(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    return {k.removeprefix("module."): v for k, v in state.items()}


def idw(values, points, queries, k=8):
    """values (N, C) at points (N, 2), interpolated to queries (M, 2) by
    inverse-distance weighting of the k nearest points, as in PhySense."""
    d, idx = torch.topk(torch.cdist(queries, points, p=2) + 1e-12, k, dim=1, largest=False)
    w = 1.0 / d
    w = w / w.sum(dim=1, keepdim=True)
    return (w.unsqueeze(-1) * values[idx, :]).sum(dim=1)


def bilinear(field, rows, cols):
    """field (B, H, W, C) at fractional pixel positions (rows[i], cols[i]),
    by bilinear interpolation as in PhySense: (B, M, C)."""
    xx, xy = torch.arange(field.shape[1]), torch.arange(field.shape[2])
    out = torch.empty(field.shape[0], len(rows), field.shape[-1])
    for i, (xs, ys) in enumerate(zip(rows, cols)):
        a = torch.clamp(torch.sum(torch.ge(xs[None], xx[None, :]), 1) - 1, 0, field.shape[1] - 2)
        b = torch.clamp(torch.sum(torch.ge(ys[None], xy[None, :]), 1) - 1, 0, field.shape[2] - 2)
        x0, x1, y0, y1 = xx[a], xx[a + 1], xy[b], xy[b + 1]
        wa, wb, wc, wd = (x1 - xs) * (y1 - ys), (x1 - xs) * (ys - y0), (xs - x0) * (y1 - ys), (xs - x0) * (ys - y0)
        out[:, i, :] = ((field[:, a, b, :] * wa + field[:, a, b + 1, :] * wb + field[:, a + 1, b, :] * wc
                         + field[:, a + 1, b + 1, :] * wd) / ((x1 - x0) * (y1 - y0)))[:, 0, :]
    return out


class PhySenseMesh:
    """Transolver on the Pinball mesh. Fields are min-max normalised with
    norm.json, which sits beside the checkpoint. The model's own sampler runs
    all its Euler steps in one call, so this counts as a single step."""
    weights = [1.0]
    n_steps = 1

    def __init__(self, checkpoint, physense, coords, euler_steps=5, device="cuda"):
        sys.path.insert(0, str(Path(physense) / "Car-Aerodynamics"))
        from models import physense_transolver_pinball

        self.device = torch.device(device)
        self.net = physense_transolver_pinball.Model()
        self.net.load_state_dict(_weights(checkpoint))
        self.net.to(self.device).eval()
        norm = json.load(open(Path(checkpoint).parent / "norm.json"))
        self.lo, self.span = norm["y_min"], norm["y_max"] - norm["y_min"]
        self.pos = torch.as_tensor(np.asarray(coords), dtype=torch.float32, device=self.device)
        self.euler_steps = euler_steps

    def init(self, seeds):
        self.seeds = list(seeds)
        return torch.zeros(len(self.seeds), 1, len(self.pos), device=self.device)

    def denoise(self, z, i):
        return z

    def step(self, z, x0, i, sensors, y, keep=None):
        idx = torch.as_tensor(sensors[0], device=self.device)
        field = torch.zeros(len(self.pos), 1, device=self.device)       # read only at the sensors
        field[idx, 0] = (torch.as_tensor(y[0], dtype=torch.float32, device=self.device) - self.lo) / self.span
        out = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            _, x, _ = self.net.sample(SimpleNamespace(pos=self.pos, y=field), sensor_indices=idx,
                                      n_steps=self.euler_steps, return_pred=True)
            out.append(x.T)
        return torch.stack(out)

    def decode(self, z):
        return (z * self.span + self.lo).cpu().numpy()

    @torch.no_grad()
    def reconstruct_at(self, x_true, xy, seed):
        """Reconstruct x_true (1, N) from sensors at positions xy (m, 2)."""
        net, n = self.net, self.euler_steps
        y = ((torch.as_tensor(x_true[0], dtype=torch.float32, device=self.device) - self.lo) / self.span)[:, None]
        xy = torch.as_tensor(xy, dtype=torch.float32, device=self.device)
        feature = torch.cat((xy, idw(y, self.pos, xy)), dim=-1)[None]
        torch.manual_seed(seed)
        z = torch.randn_like(y)
        for i in range(n):                  # the Euler loop of the model's sampler
            x = torch.cat((self.pos, z), dim=-1)[None]
            x = torch.cat((x, net.get_grid(self.pos[None])), dim=-1)
            fx = net.preprocess(x)
            fx = fx + net.placeholder[None, None, :]
            t = (torch.ones(1) * i / n).to(self.device).unsqueeze(-1).repeat(len(y), 1)
            t = net.t_embedder(t).squeeze()
            t = t + net.sensor_encoder_2(feature).mean(dim=1).squeeze()
            z = z + net.mlp_head(net.transformer(fx, t, net.sensor_encoder(feature)), t)[0] * (1.0 / n)
        return self.decode(z.T)


class PhySenseGrid:
    """Patch transformer on a regular grid (Darcy and Kolmogorov flow). All
    channels are measured at the same points. A field x is passed to the
    network as scale * x + shift, per channel."""

    def __init__(self, checkpoint, physense, side, scale, shift, n_steps=10, device="cuda"):
        sys.path.insert(0, str(Path(physense) / "Turbulent-Flow"))
        from models import physense_for_pipe_crossattn

        channels = len(scale)
        args = SimpleNamespace(model=SimpleNamespace(in_channels=channels, out_channels=channels,
                                                     image_size=[side, side], patch_size=[4, 4],
                                                     domain=[1.0, 1.0]))
        self.device = torch.device(device)
        self.net = physense_for_pipe_crossattn.Model(args=args)
        self.net.load_state_dict(_weights(checkpoint))
        self.net.to(self.device).eval()
        self.net.pos = self.net.pos.to(self.device)
        self.scale, self.shift = (torch.tensor(v, dtype=torch.float32, device=self.device) for v in (scale, shift))
        self.side, self.n_steps, self.weights = side, n_steps, [1.0] * channels

    def init(self, seeds):
        """Standard normal noise, one chain per seed: (chains, H, W, C)."""
        z = [torch.randn(1, self.side, self.side, len(self.scale), generator=torch.Generator().manual_seed(s))
             for s in seeds]
        return torch.cat(z).to(self.device)

    def denoise(self, z, i):
        return z

    @torch.no_grad()
    def step(self, z, x0, i, sensors, y, keep=None):
        idx = torch.as_tensor(sensors[0], device=self.device)
        value = torch.as_tensor(np.stack(y, axis=-1), dtype=torch.float32, device=self.device)   # (m, C)
        value = (value * self.scale + self.shift).expand(len(z), -1, -1)
        t = torch.ones(len(z), device=self.device) * i / self.n_steps
        return z + self.net(z, t, idx // self.side, idx % self.side, value) * (1.0 / self.n_steps)

    def decode(self, z):
        x = (z - self.shift) / self.scale                                # (chains, H, W, C)
        return x.permute(0, 3, 1, 2).flatten(2).cpu().numpy()

    @torch.no_grad()
    def reconstruct_at(self, x_true, xy, seed):
        """Reconstruct x_true (C, N) from sensors at pixel positions xy (m, 2),
        given as (row, column) and not necessarily whole numbers."""
        net, n = self.net, self.n_steps
        field = torch.as_tensor(x_true, dtype=torch.float32).reshape(-1, self.side, self.side).permute(1, 2, 0)
        field = (field.to(self.device) * self.scale + self.shift)[None]
        rows, cols = (torch.as_tensor(xy[:, k], dtype=torch.float32) for k in (0, 1))
        feature = torch.cat([bilinear(net.pos.cpu(), rows, cols), bilinear(field.cpu(), rows, cols)], dim=-1)
        feature = feature.to(self.device)
        z = self.init([seed])
        for i in range(n):                  # the network's forward pass with interpolated sensor positions
            t = torch.ones(1, device=self.device) * i / n
            x = torch.cat((z, net.pos.repeat(1, 1, 1, 1)), dim=-1).permute(0, 3, 1, 2)
            x = net.dropout(net.to_patch_embedding(x))
            te = net.t_embedder(t)[:, None, :].repeat(1, x.shape[1], 1)
            x = net.mlp_head(net.transformer(x, te, net.sensor_encoder(feature)), te)
            x = x.reshape(1, net.patch_num_height, net.patch_num_width, net.patch_height, net.patch_width,
                          net.out_channels).permute(0, 1, 3, 2, 4, 5).contiguous()
            z = z + x.reshape(1, self.side, self.side, net.out_channels) * (1.0 / n)
        return self.decode(z)[0]
