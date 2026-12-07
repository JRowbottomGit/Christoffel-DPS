"""Plot error against the number of sensors from a results table.

    python experiments/figures.py grifdir_pinball
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main(name):
    header, *rows = csv.reader(open(ROOT / "results" / f"{name}.csv"))
    budgets = [int(c[2:]) for c in header[2:]]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for method, _fields, *errors in rows:
        ours = "Christoffel-DPS" in method
        ax.plot(budgets, [float(e) for e in errors], marker="o", ms=3,
                lw=1.8 if ours else 1.0, ls="-" if ours else "--", label=method)
    ax.set(xlabel="number of sensors $m$", ylabel="relative $L^2$ error", yscale="log")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"{name}.pdf")
    print(f"-> results/{name}.pdf")


if __name__ == "__main__":
    main(sys.argv[1])
