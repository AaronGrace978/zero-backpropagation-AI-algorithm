"""Paired TSAGN study on delayed hierarchical and carrier-modulated targets."""

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tsagn import OnlineLMS
from tsagn_v2 import GraphV2
from tsagn_v3 import GraphV3, wrap


MODELS = ("thermo-graph-v3", "no-phase", "no-mitosis", "no-multihop",
          "raw-only-v3", "dense-stencil", "frozen")
REGIMES = ("linear", "hierarchical", "carrier")
OMEGA = 0.11
NOISE = 0.04


@dataclass
class Plant:
    sources: np.ndarray
    forecast_ports: np.ndarray
    raw_truth: np.ndarray
    relay: np.ndarray
    readout: np.ndarray
    upstream: np.ndarray
    carrier: np.ndarray


def plant_graph(sites, ports, rng):
    permutation = rng.permutation(sites)
    quarter = sites // 4
    relay, readout, carrier = permutation[:3 * quarter].reshape(3, quarter)
    upstream = rng.permutation(relay)
    wave = np.isin(np.arange(sites), carrier)
    quiet = np.flatnonzero(~wave)
    raw_truth = np.empty((sites, 2), dtype=int)
    for site in range(sites):
        pool = carrier if wave[site] else quiet
        raw_truth[site] = rng.choice(pool[pool != site], size=2, replace=False)
    # Only the modulated raw source is in the carrier bank at these readouts.
    raw_truth[readout, 0] = rng.choice(carrier, size=quarter)
    for site, intermediate in zip(readout, upstream):
        pool = quiet[(quiet != site) & (quiet != intermediate)]
        raw_truth[site, 1] = rng.choice(pool)
    sources = np.empty((sites, ports), dtype=int)
    forecast_ports = np.zeros_like(sources, dtype=bool)
    relay_for = dict(zip(readout, upstream))
    flux = ports // 2
    for site, true_raw in enumerate(raw_truth):
        fixed = list(true_raw)
        if site in relay_for:
            fixed.append(relay_for[site])
        others = rng.choice(sites - len(fixed) - 1, size=ports - len(fixed), replace=False)
        for excluded in sorted([site, *fixed]):
            others += others >= excluded
        order = rng.permutation(ports)
        sources[site] = np.concatenate((fixed, others))[order]
        labels = np.zeros(ports, dtype=bool)
        labels[2:2 + flux] = True
        # Keep the planted delayed channel and sample the other channel types.
        fixed_forecast = int(site in relay_for)
        labels[2 + fixed_forecast:] = rng.permutation(labels[2 + fixed_forecast:])
        forecast_ports[site] = labels[order]
    return Plant(sources, forecast_ports, raw_truth, relay, readout, upstream, carrier)


def response(x, previous, plant, regime, phase):
    a, b = x[plant.raw_truth].T
    y = 0.08 * x + 0.43 * a + 0.35 * b
    if regime >= 1:
        inner = plant.relay
        y[inner] = 0.04 * a[inner] + 0.04 * b[inner] + 0.82 * a[inner] * b[inner]
        outer = plant.readout
        if regime == 1:
            old_a, old_b = previous[plant.raw_truth[plant.upstream]].T
            composite = old_a * old_b
            y[outer] = 0.05 * x[outer] + 0.22 * a[outer] + 0.12 * composite + 0.54 * composite * a[outer]
        else:
            y[outer] = 0.08 * x[outer] + 0.57 * np.cos(phase) * a[outer] + 0.26 * b[outer]
    return y


def _score(row, name, error, plant):
    row[name] = float(np.mean(error**2))
    row[name + "_readout"] = float(np.mean(error[plant.readout]**2))
    row[name + "_relay"] = float(np.mean(error[plant.relay]**2))


def _topology(graph, plant, phase):
    live = graph.bond > 0
    nodes = int(graph.active.sum())
    edge_rows, ports = np.nonzero(live)
    senders = graph.sources[edge_rows, ports]
    edges = len(edge_rows)
    delta = graph.phase[senders] - graph.phase[edge_rows]
    same_reference = graph.locked[senders] == graph.locked[graph.site[edge_rows]]
    matched = np.cos(delta[same_reference])
    pair = graph.pair[plant.readout]
    assigned = pair[:, 0] >= 0
    rows = plant.readout[assigned, None]
    links = graph.sources[rows, pair[assigned]]
    types = graph.forecast_ports[rows, pair[assigned]]
    has_upstream = np.any(types & (links == plant.upstream[assigned, None]), axis=1)
    has_raw = np.any(~types & (links == plant.raw_truth[rows, 0]), axis=1)
    return {
        "nodes": nodes,
        "edges": edges,
        "density": edges / (nodes * (nodes - 1)),
        "forecast_edges": int(np.count_nonzero(graph.forecast_ports[edge_rows, ports])),
        "true_readout_pairs": int(np.count_nonzero(has_upstream & has_raw)),
        "same_reference_cosine": float(np.mean(matched)) if len(matched) else 1.0,
        "carrier_omega": float(np.mean(graph.omega[plant.carrier])),
        "quiet_omega": float(np.mean(np.abs(graph.omega[plant.readout]))),
        "carrier_lock": float(np.mean(graph.locked[plant.carrier])),
        "carrier_phase_error": float(np.mean(np.abs(wrap(graph.phase[plant.carrier] - phase)))) if phase is not None else 0.0,
    }


def run_seed(seed, sites=512, ports=64, regime_steps=360):
    if seed < 0 or sites < 16 or not 4 <= ports < sites or regime_steps < 1:
        raise ValueError("require seed >= 0, sites >= 16, 4 <= ports < sites, and regime-steps >= 1")
    layout_seed, stream_seed, graph_seed = np.random.SeedSequence(seed).spawn(3)
    plant = plant_graph(sites, ports, np.random.default_rng(layout_seed))
    rng = np.random.default_rng(stream_seed)
    sources, channels = plant.sources, plant.forecast_ports
    graphs = {
        "thermo-graph-v3": GraphV3(sources, channels, graph_seed),
        "no-phase": GraphV3(sources, channels, graph_seed, phase=False),
        "no-mitosis": GraphV3(sources, channels, graph_seed, mitosis=False),
        "no-multihop": GraphV2(sources, graph_seed),
        "raw-only-v3": GraphV3(sources, np.zeros_like(channels), graph_seed),
    }
    full = graphs["thermo-graph-v3"]
    dense = OnlineLMS(sites, ports + 1, full.rules)
    frozen = None
    previous = np.zeros(sites)
    phase_offset = rng.uniform(-np.pi, np.pi)
    carrier = np.zeros((sites, 2))

    for tick in range(3 * regime_steps):
        regime = tick // regime_steps
        if tick == regime_steps:
            frozen = deepcopy(full)
        phase = None
        if regime == 2:
            phase = phase_offset + OMEGA * (tick - 2 * regime_steps)
            carrier[plant.carrier] = [np.cos(phase), np.sin(phase)]
        x = 2.0 * rng.integers(0, 2, size=sites) - 1
        for graph in graphs.values():
            if isinstance(graph, GraphV3):
                graph.advance_phase(carrier)
        predictions = {name: graph.forecast(x) for name, graph in graphs.items()}
        reference = predictions["thermo-graph-v3"] if frozen is None else frozen.forecast(x)
        dense_features = np.column_stack((x, x[sources]))
        dense_pred = np.clip(np.sum(dense.theta * dense_features, axis=1), -1, 1)

        y = response(x, previous, plant, regime, phase)
        y += NOISE * (2.0 * rng.integers(0, 2, size=sites) - 1)
        row = {"seed": seed, "tick": tick, "regime": REGIMES[regime]}
        for name, prediction in predictions.items():
            _score(row, name, y - prediction.own[:sites], plant)
        _score(row, "frozen", y - reference.own[:sites], plant)
        _score(row, "dense-stencil", y - dense_pred, plant)
        dense.step(dense_features, y)
        for name, graph in graphs.items():
            events = graph.observe(x, y, predictions[name])
            if name == "thermo-graph-v3":
                row.update(vars(events))
        if frozen is not None:
            frozen.publish(reference)
        row.update(_topology(full, plant, phase))
        previous = x
        yield row


def summarize(runs, steps, emit=print):
    pre = min(100, steps)
    shock = min(20, steps)
    windows = (
        ("A late", slice(steps - pre, steps)),
        ("B shock", slice(steps, steps + shock)),
        ("B late", slice(2 * steps - pre, 2 * steps)),
        ("C shock", slice(2 * steps, 2 * steps + shock)),
        ("C late", slice(3 * steps - pre, 3 * steps)),
    )
    for label, suffix in (("All sites", ""), ("Readouts", "_readout")):
        emit(f"\n{label} prequential MSE | {len(runs)} seed(s) | mean ± sample SD")
        emit(f"{'model':18s} " + " ".join(f"{name:>19s}" for name, _ in windows))
        for model in MODELS:
            cells = []
            for _, window in windows:
                values = [np.mean([row[model + suffix] for row in run[window]]) for run in runs]
                spread = f" ± {np.std(values, ddof=1):.5f}" if len(runs) > 1 else ""
                cells.append(f"{np.mean(values):.5f}{spread}")
            emit(f"{model:18s} " + " ".join(f"{cell:>19s}" for cell in cells))


def plot_study(runs, steps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#007f83", "#6842a4", "#c55216", "#617089", "#8e5f0c", "#2868a6", "#a24261")
    labels = ("Full v3", "No phase", "No mitosis", "No multihop (v2)",
              "Raw-only v3", "Dense stencil", "Frozen")
    fig, (loss, phase) = plt.subplots(2, 1, sharex=True, figsize=(10.6, 6.5),
                                     gridspec_kw={"height_ratios": [2.2, 1]})
    ticks = np.arange(steps * 3)
    for model, label, color in zip(MODELS, labels, colors):
        curve = np.mean([[r[model + "_readout"] for r in run] for run in runs], axis=0)
        # Smooth within each regime so the loss trace never crosses a boundary.
        for index, segment in enumerate(np.split(curve, 3)):
            width = min(15, len(segment))
            smooth = np.convolve(segment, np.ones(width), mode="same")
            smooth /= np.convolve(np.ones(len(segment)), np.ones(width), mode="same")
            start = index * steps
            loss.plot(ticks[start:start + steps], smooth, color=color,
                      linewidth=2.2 if model == MODELS[0] else 1.25,
                      label=label if index == 0 else None)
    loss.axhline(NOISE**2, color="#809099", linewidth=0.9, linestyle=":", label="Noise floor")
    loss.set(yscale="log", ylabel="Readout MSE")
    loss.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.04),
                fontsize=9, columnspacing=1.8)
    omega = np.mean([[r["carrier_omega"] for r in run] for run in runs], axis=0)
    quiet = np.mean([[r["quiet_omega"] for r in run] for run in runs], axis=0)
    phase.plot(ticks, omega, color=colors[0], linewidth=2, label="Carrier-site estimate")
    phase.plot(ticks, quiet, color="#687889", linewidth=1.2, label="Quiet readout magnitude")
    phase.plot(ticks[2 * steps:], np.full(steps, OMEGA), color="#b95b22", linestyle="--",
               linewidth=1, label="Planted frequency")
    phase.set(xlabel="Transition", ylabel="Frequency (rad/tick)", xlim=(0, len(ticks) - 1))
    phase.legend(frameon=False, loc="center left", fontsize=9)
    for ax in (loss, phase):
        ax.axvspan(steps, 2 * steps, color="#eaf3f5", alpha=0.65, zorder=0)
        for boundary in (steps, 2 * steps):
            ax.axvline(boundary, color="#81949b", linestyle="--", linewidth=0.85)
        ax.grid(axis="y", color="#dbe3e7", linewidth=0.55, alpha=0.85)
        ax.spines[["top", "right"]].set_visible(False)
    for index, label in enumerate(("A · Linear", "B · Hierarchical", "C · Carrier")):
        phase.text((index + 0.5) * steps, 0.92, label, ha="center", va="top",
                   transform=phase.get_xaxis_transform(), color="#34454d", fontsize=9)
    fig.suptitle("TSAGN v3 adaptation on hidden rule changes", x=0.09, ha="left",
                 fontsize=17, fontweight="bold", y=0.98)
    fig.text(0.09, 0.925, f"Matched mean across {len(runs)} seeds · 15-tick smoothing within each regime",
             color="#475a65", fontsize=10)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.77, bottom=0.10, hspace=0.30)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=512)
    parser.add_argument("--ports", type=int, default=64)
    parser.add_argument("--regime-steps", type=int, default=360)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plot", type=Path, help="save a PNG (requires Matplotlib)")
    args = parser.parse_args()
    if args.seed < 0 or args.runs < 1 or args.sites < 16 or not 4 <= args.ports < args.sites or args.regime_steps < 1:
        parser.error("require seed >= 0, runs >= 1, sites >= 16, 4 <= ports < sites, and regime-steps >= 1")

    print(f"sites={args.sites} | K={args.ports} | ticks per regime={args.regime_steps} | "
          f"seeds={args.seed}–{args.seed + args.runs - 1}")
    runs = []
    for seed in range(args.seed, args.seed + args.runs):
        runs.append(list(run_seed(seed, args.sites, args.ports, args.regime_steps)))
        print(f"Completed seed {seed}", flush=True)
    summarize(runs, args.regime_steps)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=runs[0][0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for run in runs for row in run)
        print(f"\nWrote {sum(map(len, runs))} rows to {args.csv}")
    if args.plot:
        plot_study(runs, args.regime_steps, args.plot)
        print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
