"""High-K prequential benchmark with two planted, hidden regime switches."""

import argparse
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np

from tsagn import OnlineLMS
from tsagn_v2 import GraphV2


MODELS = ("thermo-graph-v2", "no-phase", "no-mitosis", "dense-stencil", "frozen")
REGIMES = ("linear-a", "linear-b", "bilinear-b")
NOISE = 0.04


def ring_probes(sites, ports, rng):
    """Distinct non-self offsets for each receiving sensor, in random order."""
    offsets = np.stack([rng.choice(sites - 1, size=ports, replace=False) + 1 for _ in range(sites)])
    return (np.arange(sites)[:, None] + offsets) % sites


def _graph_metrics(graph, truth):
    live = graph.bond > 0
    nodes = int(graph.active.sum())
    edges = int(live.sum())
    incumbent = live[:graph.n]
    pair = graph.pair[:graph.n]
    product = pair[:, 0] >= 0
    correct = ((pair[:, 0] == truth[:, 0]) & (pair[:, 1] == truth[:, 1])) | (
        (pair[:, 1] == truth[:, 0]) & (pair[:, 0] == truth[:, 1])
    )
    hits = np.take_along_axis(incumbent, truth, axis=1)
    return {
        "nodes": nodes,
        "edges": edges,
        "density": edges / (nodes * (nodes - 1)),
        "driver_recall": float(np.mean(hits)),
        "product_incumbents": int(product.sum()),
        "true_product_incumbents": int(correct.sum()),
    }


def run_seed(seed, sites=512, ports=64, regime_steps=240):
    """Evaluate all learners on identical frames, with no regime labels."""
    if seed < 0 or not 4 <= ports < sites or regime_steps < 1:
        raise ValueError("require seed >= 0, 4 <= ports < sites, and regime_steps >= 1")
    topology_seed, stream_seed, graph_seed = np.random.SeedSequence(seed).spawn(3)
    topology_rng = np.random.default_rng(topology_seed)
    stream_rng = np.random.default_rng(stream_seed)
    sources = ring_probes(sites, ports, topology_rng)
    plant = np.stack([topology_rng.choice(ports, size=4, replace=False) for _ in range(sites)])
    first, second = plant[:, :2], plant[:, 2:]
    sender_a = np.take_along_axis(sources, first, axis=1)
    sender_b = np.take_along_axis(sources, second, axis=1)
    graphs = {
        "thermo-graph-v2": GraphV2(sources, graph_seed),
        "no-phase": GraphV2(sources, graph_seed, phase=False),
        "no-mitosis": GraphV2(sources, graph_seed, mitosis=False),
    }
    full = graphs["thermo-graph-v2"]
    dense = OnlineLMS(sites, ports + 1, full.rules)
    frozen = None

    for tick in range(3 * regime_steps):
        regime = tick // regime_steps
        if tick == regime_steps:
            frozen = deepcopy(full)
        x = 2.0 * stream_rng.integers(0, 2, size=sites) - 1.0
        forecasts = {name: graph.forecast(x) for name, graph in graphs.items()}
        frozen_pred = forecasts["thermo-graph-v2"].own[:sites] if frozen is None else frozen.forecast(x).own[:sites]
        dense_features = np.column_stack((x, x[sources]))

        # Reveal y after the graph forecasts. OnlineLMS scores the prediction
        # from its pre-update coefficients before using y for its local update.
        a, b = x[sender_a if regime == 0 else sender_b].T
        noiseless = 0.08 * x + 0.43 * a + 0.35 * b
        if regime == 2:
            noiseless = 0.04 * x + 0.20 * a + 0.18 * b + 0.52 * a * b
        noise = NOISE * (2.0 * stream_rng.integers(0, 2, size=sites) - 1.0)
        y = noiseless + noise

        row = {"seed": seed, "tick": tick, "regime": REGIMES[regime]}
        row.update({name: float(np.mean((y - pred.own[:sites])**2)) for name, pred in forecasts.items()})
        row["dense-stencil"] = dense.step(dense_features, y)
        row["frozen"] = float(np.mean((y - frozen_pred)**2))
        for name, graph in graphs.items():
            events = graph.observe(x, y, forecasts[name])
            metrics = _graph_metrics(graph, first if regime == 0 else second)
            row.update({f"{name}_{key}": value for key, value in vars(events).items()})
            row.update({f"{name}_{key}": value for key, value in metrics.items()})
        yield row


def summarize(runs, regime_steps, emit=print):
    """Report mean and between-seed sample SD over matched, causal windows."""
    pre, shock, late = min(100, regime_steps), min(20, regime_steps), min(100, regime_steps)
    emit(f"Prequential MSE across {len(runs)} seed(s), mean ± sample SD for multiple seeds")
    for regime in (1, 2):
        switch = regime * regime_steps
        end = switch + regime_steps
        windows = (slice(switch - pre, switch), slice(switch, switch + shock), slice(end - late, end))
        emit(f"\n{REGIMES[regime - 1]} → {REGIMES[regime]} at tick {switch}")
        emit(f"{'model':18s} {f'pre ({pre})':>19s} {f'shock ({shock})':>19s} {f'late ({late})':>19s}")
        for model in (*MODELS, "oracle"):
            cells = []
            for window in windows:
                if model == "oracle":
                    cells.append(f"{NOISE**2:.5f}")
                    continue
                values = [np.mean([row[model] for row in run[window]]) for run in runs]
                value = f"{np.mean(values):.5f}"
                if len(values) > 1:
                    value += f" ± {np.std(values, ddof=1):.5f}"
                cells.append(value)
            emit(f"{model:18s} " + " ".join(f"{cell:>19s}" for cell in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=512)
    parser.add_argument("--ports", type=int, default=64)
    parser.add_argument("--regime-steps", type=int, default=240, help="ticks per regime")
    parser.add_argument("--seed", type=int, default=17, help="first of the consecutive seeds")
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--csv", type=Path, help="write every seed and transition")
    args = parser.parse_args()
    if args.seed < 0 or args.runs < 1 or not 4 <= args.ports < args.sites or args.regime_steps < 1:
        parser.error("require a nonnegative seed, runs >= 1, 4 <= ports < sites, and regime-steps >= 1")

    print(f"sites={args.sites} | K={args.ports} | ticks per regime={args.regime_steps} | "
          f"seeds={args.seed}–{args.seed + args.runs - 1}")
    runs = []
    for seed in range(args.seed, args.seed + args.runs):
        runs.append(list(run_seed(seed, args.sites, args.ports, args.regime_steps)))
        print(f"Completed seed {seed}", flush=True)
    summarize(runs, args.regime_steps)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=runs[0][0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for run in runs for row in run)
        print(f"\nWrote {sum(map(len, runs))} rows to {args.csv}")


if __name__ == "__main__":
    main()
