# Results

Relative L2 reconstruction error, averaged over the test fields (`fields`). The same numbers are in the CSV files.

## Pinball flow (GRIFDIR)

| Placement | Fields | m = 1 | m = 5 | m = 10 | m = 15 | m = 20 | m = 25 | m = 30 |
|---|---|---|---|---|---|---|---|---|
| Random | 20 | 0.961 | 0.856 | 0.741 | 0.573 | 0.496 | 0.348 | 0.197 |
| A-optimal | 20 | 0.849 | 0.555 | 0.318 | 0.181 | 0.126 | 0.077 | 0.060 |
| D-optimal | 20 | 0.760 | 0.460 | 0.277 | 0.108 | 0.083 | 0.069 | 0.061 |
| E-optimal | 20 | 0.849 | 0.511 | 0.296 | 0.192 | 0.137 | 0.129 | 0.076 |
| SSPOR (PySensors) | 20 | 0.865 | 0.611 | 0.441 | 0.258 | 0.176 | 0.103 | 0.065 |
| SSPOR (QR on POD modes) | 20 | 0.877 | 0.649 | 0.471 | 0.376 | 0.224 | 0.136 | 0.110 |
| Christoffel-DPS | 20 | 0.895 | 0.723 | 0.542 | 0.454 | 0.262 | 0.158 | 0.129 |
| greedy Christoffel-DPS | 20 | 0.760 | 0.460 | 0.276 | 0.110 | 0.074 | 0.051 | 0.057 |
| ensemble Christoffel-DPS | 20 | 0.885 | 0.329 | 0.152 | 0.088 | 0.043 | 0.049 | 0.037 |
| ensemble Christoffel-DPS (eq. 4.4 score) | 20 | 0.885 | 0.356 | 0.168 | 0.076 | 0.045 | 0.043 | 0.044 |
| PhySense walk (SSPOR init) | 100 | 0.931 | 0.807 | 0.613 | 0.581 | 0.511 | 0.480 | 0.456 |
| PhySense walk (random init) | 100 | 0.850 | 0.897 | 0.762 | 0.527 | 0.428 | 0.395 | 0.433 |
| PhySense greedy Christoffel | 100 | 0.945 | 0.702 | 0.515 | 0.402 | 0.374 | 0.338 | 0.331 |

## Darcy flow (DiffusionPDE)

| Placement | Fields | m = 1 | m = 5 | m = 10 | m = 25 | m = 50 | m = 100 | m = 200 | m = 500 |
|---|---|---|---|---|---|---|---|---|---|
| Random | 10 | 0.286 | 0.229 | 0.174 | 0.136 | 0.107 | 0.104 | 0.069 | 0.049 |
| A-optimal | 10 | 0.290 | 0.219 | 0.182 | 0.126 | 0.108 | 0.099 | 0.089 | 0.080 |
| D-optimal | 10 | 0.306 | 0.358 | 0.378 | 0.396 | 0.379 | 0.397 | 0.351 | 0.337 |
| E-optimal | 10 | 0.294 | 0.345 | 0.418 | 0.450 | 0.467 | 0.407 | 0.365 | 0.354 |
| D-optimal (reg.) | 10 | 0.316 | 0.305 | 0.302 | 0.338 | 0.349 | 0.392 | 0.311 | 0.330 |
| E-optimal (reg.) | 10 | 0.300 | 0.321 | 0.346 | 0.498 | 0.443 | 0.364 | 0.370 | 0.292 |
| SSPOR (PySensors) | 10 | 0.317 | 0.269 | 0.213 | 0.137 | 0.113 | 0.088 | 0.071 | 0.051 |
| Christoffel-DPS | 10 | 0.291 | 0.226 | 0.188 | 0.141 | 0.138 | 0.088 | 0.082 | 0.077 |
| greedy Christoffel-DPS | 10 | 0.296 | 0.198 | 0.156 | 0.108 | 0.108 | 0.062 | 0.047 | 0.032 |
| ensemble Christoffel-DPS | 5 | 0.341 | 0.314 | 0.228 | 0.144 | 0.161 | 0.097 | 0.096 | 0.066 |
| ensemble Christoffel-DPS (eq. 4.4 score) | 5 | 0.269 | 0.292 | 0.243 | 0.179 | 0.140 | 0.081 | 0.120 | 0.072 |
| PhySense walk (SSPOR init) | 100 | 0.644 | 0.197 | 0.126 | 0.055 | 0.036 | 0.030 | 0.025 | 0.023 |
| PhySense walk (random init) | 100 | 0.595 | 0.248 | 0.117 | 0.060 | 0.039 | 0.031 | 0.025 | 0.023 |
| PhySense greedy Christoffel | 100 | 0.664 | 0.163 | 0.096 | 0.047 | 0.035 | 0.028 | 0.024 | 0.023 |

## Kolmogorov flow (sparse-reconstruction)

| Placement | Fields | m = 1 | m = 25 | m = 50 | m = 100 | m = 500 | m = 1000 | m = 2000 |
|---|---|---|---|---|---|---|---|---|
| Random | 10 | 1.285 | 1.248 | 1.190 | 1.094 | 0.629 | 0.345 | 0.182 |
| A-optimal | 10 | 1.221 | 1.181 | 1.143 | 1.021 | 0.611 | 0.520 | 0.454 |
| D-optimal | 10 | 1.289 | 1.247 | 1.156 | 1.046 | 0.777 | 0.707 | 0.635 |
| E-optimal | 10 | 1.266 | 1.231 | 1.168 | 1.059 | 0.500 | 0.274 | 0.163 |
| SSPOR (PySensors) | 10 | 1.310 | 1.238 | 1.163 | 1.079 | 0.620 | 0.358 | 0.180 |
| SSPOR (QR on POD modes) | 10 | 1.310 | 1.250 | 1.201 | 1.117 | 0.812 | 0.696 | 0.576 |
| Christoffel-DPS | 10 | 1.309 | 1.244 | 1.180 | 1.082 | 0.627 | 0.344 | 0.187 |
| greedy Christoffel-DPS | 10 | 1.290 | 1.260 | 1.189 | 1.049 | 0.439 | 0.218 | 0.126 |
| ensemble Christoffel-DPS | 5 | 1.203 | 1.177 | 1.158 | 1.152 | 0.948 | 0.786 | 0.560 |
| PhySense walk (SSPOR init) | 100 | 1.158 | 1.161 | 1.035 | 0.938 | 0.637 | 0.583 | 0.576 |
| PhySense walk (random init) | 100 | 1.149 | 1.156 | 1.058 | 0.947 | 0.635 | 0.587 | 0.579 |
| PhySense greedy Christoffel | 100 | 1.161 | 1.144 | 1.058 | 0.896 | 0.652 | 0.586 | 0.574 |

## Evaluation settings

| | Pinball flow | Darcy flow | Kolmogorov flow |
|---|---|---|---|
| Test fields | 20, drawn from all 500 trajectories | first 10 of the test set | first 10 of the test set |
| Reverse steps | 50 | 500 (ensemble: 250) | 100 |
| Sensors | m | m on the coefficient a and m on the solution u; error of u | m, shared by the three snapshots |
| Snapshots for placement | all trajectories (greedy: training split) | test set | test set |
| A-optimal | greedy design | sampled in proportion to the A-optimal gain | greedy design, run with this code; the paper's row sampled in proportion to the A-optimal gain |
| SSPOR (QR on POD modes) | `optimal_design` with a unit prior | – | `optimal_design` with a unit prior |
| Ensemble | Algorithm 2: 20 chains, 10 drift steps, 3 anchors | sequential acquisition: 10 chains, 5 drift steps | sequential acquisition: 20 chains, 5 drift steps |
| Ensemble score | `spacing_score`; second row `christoffel_score`, eq. (4.4) | `spacing_score`; second row `christoffel_score`, eq. (4.4) | `spacing_score` |

The PhySense rows use [PhySense](https://github.com/thuml/PhySense) models trained on each benchmark with a modified copy of its code; the checkpoints are in `checkpoints/physense_*`. They are averaged over 100 held-out snapshots. With `experiments/configs/physense_*.yaml`, the method `greedy` runs the PhySense greedy Christoffel row, and `walk_sspor` and `walk_random` run the walk rows from the sensor positions PhySense's own placement arrived at (`results/sensors/physense_*.npz`).
