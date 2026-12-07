"""Run one cell of a results table: a placement method at a sensor budget.

    python experiments/run.py grifdir_pinball greedy 10
    python experiments/run.py grifdir_pinball ensemble 10 --score christoffel
    python experiments/run.py physense_pinball greedy 10

Methods: random, a_optimal, d_optimal, e_optimal, d_optimal_reg,
e_optimal_reg, sspor, sspor_qr, christoffel, greedy, ensemble. With a PhySense
config also walk_sspor and walk_random: the sensor positions of PhySense's own
placement, started from the SSPOR sensors or from random ones.

Sensor locations are read from results/sensors; --recompute computes them
from the snapshots instead.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

import benchmarks
from christoffel_dps import baselines, online, placement
from christoffel_dps.reconstruct import reconstruct, relative_error

ROOT = Path(__file__).resolve().parents[1]


def build_model(cfg, ens, device):
    steps = (ens or {}).get("steps", cfg["steps"])
    code = ROOT / cfg["code"]
    if cfg["model"] == "grifdir":
        from christoffel_dps.models.grifdir import GRIFDIR
        heun = set(ens["drift_steps"]) if ens and ens.get("heun") == "drift" else None
        return GRIFDIR(ROOT / cfg["checkpoint"], code, steps, heun_steps=heun, device=device)
    if cfg["model"] == "diffusionpde":
        from christoffel_dps.models.diffusionpde import DiffusionPDE
        guide_on = (ens or {}).get("guide_on", "corrected")
        return DiffusionPDE(ROOT / cfg["checkpoint"], code, steps, guide_on=guide_on, device=device)
    if cfg["model"] == "sparse_reconstruction":
        from christoffel_dps.models.sparse_reconstruction import SparseReconstruction
        return SparseReconstruction(code, steps, device=device)
    if cfg["model"] == "physense_mesh":
        import torch
        from christoffel_dps.models.physense import PhySenseMesh
        coords = torch.load(ROOT / cfg["mesh"], weights_only=False)
        return PhySenseMesh(ROOT / cfg["checkpoint"], code, coords, steps, device=device)
    from christoffel_dps.models.physense import PhySenseGrid
    return PhySenseGrid(ROOT / cfg["checkpoint"], code, cfg["side"], cfg["scale"], cfg["shift"], steps, device=device)


def place(method, X, cfg):
    """Sensor ordering from one group's snapshots X (M, N)."""
    if method == "random":
        return baselines.random_placement(X.shape[1], cfg["seed"])
    if method == "christoffel":
        return placement.christoffel_dps(X, cfg["pairs"], cfg["seed"])
    if method == "greedy":
        return placement.greedy_christoffel_dps(X)
    if method == "sspor":
        return baselines.sspor(X, cfg["pod_modes"])
    V, C = baselines.pod(X, cfg["pod_modes"])
    var = C.var(axis=0)
    if method == "sspor_qr":                    # QR pivoting on the POD modes
        var, method = np.ones_like(var), "a_optimal"
    if method.endswith("_reg"):
        var = var + cfg["reg"] * var.max()
    return baselines.optimal_design(V, var, max(cfg["budgets"]), method[0].upper(), cfg["sigma"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("benchmark", help="a config in experiments/configs, without .yaml")
    p.add_argument("method")
    p.add_argument("m", type=int, help="number of sensors")
    p.add_argument("--fields", type=int, nargs="+", help="which evaluation fields (default: all)")
    p.add_argument("--score", choices=["spacing", "christoffel"], help="ensemble score (default: from the config)")
    p.add_argument("--recompute", action="store_true", help="compute the sensors instead of loading them")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = yaml.safe_load(open(ROOT / "experiments" / "configs" / f"{args.benchmark}.yaml"))
    ens = cfg["ensemble"] if args.method == "ensemble" else None
    data = getattr(benchmarks, cfg["dataset"])(ROOT / cfg["data"], **cfg.get("data_args", {}))
    model = build_model(cfg, ens, args.device)
    if "trajectories" in cfg:           # [split, trajectory, number of leading time steps]
        fields = [[s, j, t] for s, j, n in cfg["trajectories"] for t in range(n)]
    else:
        fields = cfg["fields"] if isinstance(cfg["fields"], list) else [[i] for i in range(cfg["fields"])]
    chosen = args.fields or range((ens or {}).get("fields", len(fields)))

    key = "ensemble_init" if ens and ens["mode"] == "relocate" else args.method
    walk = args.method.startswith("walk")       # positions (m, 2), between mesh nodes or pixels
    if walk:
        saved = np.load(ROOT / "results" / "sensors" / f"{args.benchmark}.npz")[f"{key}/{args.m}"]
    elif ens and ens["mode"] == "acquire":
        saved = None
    elif args.recompute:
        method = "greedy" if ens else args.method
        saved = np.array([[place(method, data.snapshots(g), cfg)[:args.m] for g in range(data.groups)]])
    else:
        saved = np.load(ROOT / "results" / "sensors" / f"{cfg.get('sensors', args.benchmark)}.npz")[f"{key}/{args.m}"]

    errors = []
    for i in chosen:
        x_true = data.field(*fields[i])
        if walk:
            x = model.reconstruct_at(x_true, saved, cfg["seed"] + 1000 * i)
            errors.append(relative_error(x[cfg.get("metric", slice(None))], x_true[cfg.get("metric", slice(None))]))
            print(f"field {i}: relative L2 error {errors[-1]:.4f}", flush=True)
            continue
        groups = [[]] if saved is None else list(saved[min(i, len(saved) - 1)])
        if "sensor_group" in cfg:       # every channel is measured at this group's sensors
            groups = [groups[cfg["sensor_group"]]]
        sensors = groups * (len(x_true) // len(groups))          # one index array per channel
        seed = cfg["seed"] + 1000 * i
        if ens is None:
            x, _ = reconstruct(model, x_true, sensors, seeds=[seed])
        else:
            score = getattr(online, (args.score or ens["score"]) + "_score")
            if ens["mode"] == "relocate":
                update = online.Relocate(model.coords, ens["drift_steps"], ens["anchors"], ens["radius"],
                                         score, ens["noise"], ens["prune"])
            else:
                update = online.Acquire(args.m, ens["drift_steps"], score, ens.get("shared", False), seed)
            seeds = [seed] + [seed + 100 * args.m + e for e in range(1, ens["chains"])]
            x, _ = reconstruct(model, x_true, sensors, seeds, update,
                               noise=ens.get("noise", 0.0), noise_seed=seed + 100 * args.m)
        c = cfg.get("metric", slice(None))
        errors.append(relative_error(x[c], x_true[c]))
        print(f"field {i}: relative L2 error {errors[-1]:.4f}", flush=True)
    print(f"{args.benchmark}  {args.method}  m={args.m}:  "
          f"{np.mean(errors):.4f} +- {np.std(errors):.4f} over {len(errors)} fields")


if __name__ == "__main__":
    main()
