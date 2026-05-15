from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--x", type=str, default="avg_total_tokens")
    p.add_argument("--y", type=str, default="accuracy")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--label", action="store_true")
    return p.parse_args()


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _pareto(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    # Lower x is better, higher y is better.
    points = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier = []
    best_y = -1e18
    for x, y, label in points:
        if y > best_y:
            frontier.append((x, y, label))
            best_y = y
    return frontier


def main() -> None:
    args = _parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    points = []
    for row in rows:
        x = _to_float(row.get(args.x))
        y = _to_float(row.get(args.y))
        if x is None or y is None:
            continue
        label = row.get("strategy", "")
        points.append((x, y, label))

    if not points:
        raise RuntimeError("No numeric points found to plot.")

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is required for plotting. Install it first.") from exc

    frontier = _pareto(points)
    fx = [p[0] for p in frontier]
    fy = [p[1] for p in frontier]

    plt.figure(figsize=(7, 4))
    plt.scatter([p[0] for p in points], [p[1] for p in points], alpha=0.6, s=20)
    plt.plot(fx, fy, color="red", linewidth=2, label="Pareto frontier")
    if args.label:
        for x, y, label in points:
            if label:
                plt.annotate(label, (x, y), fontsize=8, alpha=0.8)
    plt.xlabel(args.x)
    plt.ylabel(args.y)
    plt.title("Accuracy vs Cost Frontier")
    plt.legend()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
