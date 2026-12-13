"""Closed-form rank-constrained linear baseline for the phase-torus experiment.

This script does not train a network. It maps phase dimension d to the linear
span r=2d and signal-subspace eigenvalue lambda=D/r, then reports population
per-coordinate MSEs for the best rank-H direct x-pred and n-pred predictors.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def risks(d: int, D: int, H: int, sigma: float) -> tuple[float, float]:
    r = 2 * d
    if D <= r:
        raise ValueError("The phase-torus construction requires D > 2d.")
    lam = D / r
    nu = sigma ** 2
    bayes = r * lam * nu / (lam + nu)
    rx = bayes + max(r - H, 0) * lam ** 2 / (lam + nu)
    if H <= D - r:
        rn = bayes + (D - r - H) * nu + r * nu ** 2 / (lam + nu)
    else:
        rn = bayes + (D - H) * nu ** 2 / (lam + nu)
    return rx / D, rn / D


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--D", type=int, default=256)
    parser.add_argument("--H", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--d", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for d in args.d:
        rx, rn = risks(d, args.D, args.H, args.sigma)
        rows.append({"d": d, "linear_span_r": 2 * d, "lambda": args.D / (2 * d),
                     "x_pred_mse": rx, "n_pred_mse": rn, "gap_n_minus_x": rn - rx})
    print("d,r,lambda,x_pred_mse,n_pred_mse,gap_n_minus_x")
    for row in rows:
        print(f"{row['d']},{row['linear_span_r']},{row['lambda']:.8g},"
              f"{row['x_pred_mse']:.8f},{row['n_pred_mse']:.8f},"
              f"{row['gap_n_minus_x']:.8f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
