# Christoffel-DPS

**Optimal sensor placement in diffusion posterior sampling for arbitrary distributions**

James Rowbottom\*, Nick Huang\*, Carola-Bibiane Schönlieb, Ben Adcock &nbsp;(\*equal contribution)

NeurIPS 2026 · [Paper (arXiv:2605.06861)](https://arxiv.org/abs/2605.06861)

<p align="center">
  <img src="assets/overview.png" width="640" alt="Offline and online Christoffel-DPS on the Pinball flow">
</p>

Christoffel-DPS places sensors for state reconstruction with generative priors.
The Christoffel function of the prior measures how well a sensor location
separates plausible states. Sampling from it gives sensor placements for
arbitrary, non-Gaussian priors. A greedy variant selects sensors by
column-pivoted QR of the snapshots, and an online variant re-estimates the
Christoffel function on an ensemble of diffusion posterior sampling (DPS)
chains and moves the sensors during sampling.

---

## Installation

```bash
pip install -e .
```

The diffusion models are used from their own repositories, cloned next to this
one with their requirements installed:

| Experiment | Model | Weights and data |
|---|---|---|
| Pinball flow | [GRIFDIR](https://github.com/JRowbottomGit/GRIFDIR) | checkpoint in `checkpoints/grifdir_pinball`; data with `python data_tools/download_data.py` in GRIFDIR |
| Darcy flow | [DiffusionPDE](https://github.com/jhhuangchloe/DiffusionPDE) | pretrained models and test data linked from its README |
| Kolmogorov flow | [sparse-reconstruction](https://github.com/tum-pbs/sparse-reconstruction) | weights in the repository; `kf_2d_re1000_256_40seed.npy` from [BaratiLab](https://github.com/BaratiLab/Diffusion-based-Fluid-Super-resolution) in its `data/` folder |

The SSPOR baseline needs `pip install python-sensors`. The PhySense rows of the
tables use [PhySense](https://github.com/thuml/PhySense) models trained on each
benchmark with a modified copy of its code; the checkpoints are in
`checkpoints/physense_*`. Running them needs that code in `../PhySense` and
`pip install timm einops`.

---

## Usage

### Sensor placement

The offline methods need only snapshots of the field, an array `X` of shape
`(snapshots, points)`. Each returns the points in the order they are chosen.

```python
from christoffel_dps.placement import christoffel_dps, greedy_christoffel_dps

sensors = greedy_christoffel_dps(X)[:10]      # greedy Christoffel-DPS, 10 sensors
sensors = christoffel_dps(X, seed=0)[:10]     # Christoffel sampling
```

### Reconstruction

```python
from christoffel_dps.models.grifdir import GRIFDIR
from christoffel_dps.online import Relocate
from christoffel_dps.reconstruct import reconstruct, relative_error

model = GRIFDIR("checkpoints/grifdir_pinball", "../GRIFDIR", device="cuda")

# x_true: the field, shape (channels, points); one sensor array per channel
x, _ = reconstruct(model, x_true, [sensors])

# online ensemble Christoffel-DPS: 20 chains, sensors move at the drift steps
online = Relocate(model.coords, steps=[5, 9, 14, 18, 23, 27, 32, 36, 41, 45])
x, final_sensors = reconstruct(model, x_true, [sensors], seeds=range(20), online=online, noise=0.1)

print(relative_error(x, x_true))
```

### Other diffusion models

`reconstruct` works with any model that provides `init`, `denoise`, `step` and
`decode`; `christoffel_dps/models/grifdir.py` is a short example.

---

## Experiments

One table entry, a placement method at a sensor budget, is run with

```bash
python experiments/run.py grifdir_pinball greedy 10
python experiments/run.py grifdir_pinball ensemble 10
python experiments/run.py diffusionpde_darcy greedy 100
python experiments/run.py sparse_reconstruction_kolmogorov greedy 1000
python experiments/run.py physense_pinball greedy 10
```

Methods: `random`, `a_optimal`, `d_optimal`, `e_optimal`, `sspor`, `sspor_qr`,
`christoffel`, `greedy`, `ensemble`, and on Darcy `d_optimal_reg`,
`e_optimal_reg`. The settings of each experiment are in
`experiments/configs`, and the sensor locations in `results/sensors`
(`--recompute` computes them from the snapshots).

---

## Results

Relative L2 reconstruction error against the number of sensors.

<p align="center">
  <img src="assets/pinball.png" width="32%" alt="Pinball">
  <img src="assets/darcy.png" width="32%" alt="Darcy">
  <img src="assets/kolmogorov.png" width="32%" alt="Kolmogorov flow">
</p>

Full tables and evaluation settings are in [`results/`](results/README.md).

---

## Citation

```bibtex
@inproceedings{rowbottom2026christoffel,
  title     = {Christoffel-{DPS}: Optimal sensor placement in diffusion posterior sampling for arbitrary distributions},
  author    = {Rowbottom, James and Huang, Nick and Sch{\"o}nlieb, Carola-Bibiane and Adcock, Ben},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

Apache-2.0. `christoffel_dps/models/diffusionpde.py` is adapted from
[DiffusionPDE](https://github.com/jhhuangchloe/DiffusionPDE) (CC BY-NC-SA 4.0) and
`christoffel_dps/models/sparse_reconstruction.py` from
[sparse-reconstruction](https://github.com/tum-pbs/sparse-reconstruction).
