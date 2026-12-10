"""Matched online forecasts on a simulated Mackey–Glass delay shift."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np

from tsagn import OnlineLMS, TSAGN
from tsagn_v2 import V2_RULES


MODELS = ("tsagn", "no-phase", "no-mitosis", "dense-stencil", "frozen", "persistence")
DELAYS = (17, 30)
THRESHOLD_SCALE = 0.05


def mackey_glass(seed, channels, steps, flip, *, warmup=800, substeps=10):
    """Generate current and causal lag taps, with one output frame per time unit."""
    rng = np.random.default_rng(seed)
    delay = max(DELAYS) * substeps
    start = delay + warmup * substeps
    history = np.empty((start + steps * substeps + 1, channels))
    initial = rng.uniform(0.65, 1.45, channels)
    angle = rng.uniform(-np.pi, np.pi, channels)
    time = np.arange(delay + 1)[:, None] / substeps
    history[:delay + 1] = initial + 0.06 * np.sin(0.23 * time + angle)
    dt = 1 / substeps

    def rate(current, old):
        return 0.2 * old / (1 + old**10) - 0.1 * current

    for i in range(delay, len(history) - 1):
        tau = DELAYS[int(i >= start + flip * substeps)] * substeps
        x, left, right = history[i], history[i - tau], history[i - tau + 1]
        middle = (left + right) / 2
        k1 = rate(x, left)
        k2 = rate(x + dt * k1 / 2, middle)
        k3 = rate(x + dt * k2 / 2, middle)
        k4 = rate(x + dt * k3, right)
        history[i + 1] = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    index = start + np.arange(steps + 1) * substeps
    observed = np.column_stack((history[index], *(history[index - lag * substeps] for lag in DELAYS)))
    return np.tanh(2.8 * (observed - 1))


def probe_layout(seed, channels, probes):
    """Expose both causal lag taps among the equally available candidates."""
    rng = np.random.default_rng(seed)
    sites = channels * 3
    sources, forecast_ports = [], []
    for i in range(sites):
        stream = i % channels
        shared = [j for j in (stream, stream + channels, stream + 2 * channels) if j != i]
        excluded = np.array([i, *shared])
        candidates = np.setdiff1d(np.arange(sites), excluded)
        peers = np.concatenate((shared, rng.choice(candidates, probes - 2, replace=False)))
        delayed = np.zeros(probes, dtype=bool)
        delayed[2:2 + probes // 2] = True
        rng.shuffle(delayed[2:])
        order = rng.permutation(probes)
        sources.append(peers[order])
        forecast_ports.append(delayed[order])
    return np.asarray(sources), np.asarray(forecast_ports)


def run_seed(seed, channels=32, probes=64, steps=1000, flip=500, *, threshold_scale=THRESHOLD_SCALE):
    if seed < 0 or not 2 <= probes < channels * 3 or not 0 < flip < steps:
        raise ValueError("require seed >= 0, 2 <= probes < 3 * channels, and 0 < flip < steps")
    stream_seed, layout_seed = np.random.SeedSequence(seed).spawn(2)
    frames = mackey_glass(stream_seed, channels, steps, flip)
    sources, ports = probe_layout(layout_seed, channels, probes)
    config = dict(sites=channels * 3, probes=probes, seed=seed, sources=sources,
                  forecast_ports=ports, backend="numpy", threshold_scale=threshold_scale)
    models = {"tsagn": TSAGN(**config), "no-phase": TSAGN(**config, phase=False),
              "no-mitosis": TSAGN(**config, mitosis=False)}
    full = models["tsagn"]
    dense = OnlineLMS(channels * 3, probes + 1, V2_RULES)
    predictions = {name: model.step(frames[0]).forecast for name, model in models.items()}
    previous = frames[0]
    dense_features = np.column_stack((previous, previous[sources]))
    frozen, pending = None, None

    for tick, observation in enumerate(frames[1:]):
        if tick == flip:
            frozen = deepcopy(full._engine)
            pending = full._pending
        dense_forecast = np.clip(np.sum(dense.theta * dense_features, axis=1), -1, 1)
        dense.step(dense_features, observation)
        outputs = dict(predictions, **{"dense-stencil": dense_forecast, "persistence": previous})
        outputs["frozen"] = predictions["tsagn"] if frozen is None else pending.own[:full.sites]
        if frozen is not None:
            frozen.publish(pending)
            pending = frozen.forecast(observation)
        row = {"seed": seed, "tick": tick, "tau": DELAYS[int(tick >= flip)]}
        for name in MODELS:
            errors = (observation - outputs[name])**2
            row[name] = float(np.mean(errors[:channels]))
            row[name + "_all"] = float(np.mean(errors))
        for name, model in models.items():
            result = model.step(observation)
            predictions[name] = result.forecast
            if name == "tsagn":
                stats = result.stats
                live = model._engine.bond > 0
                row.update(nodes=stats.live_nodes, edges=stats.active_edges, added=stats.added,
                           pruned=stats.pruned, mitosis=stats.mitosis, mutant_wins=stats.mutant_wins,
                           forecast_edges=int(np.count_nonzero(live & model._engine.forecast_ports)),
                           surprise=float(np.mean(result.surprise[:channels])))
                for j, delay in enumerate(DELAYS, start=1):
                    address = np.arange(channels)[:, None] + j * channels
                    hits = live[:channels] & ~ports[:channels] & (sources[:channels] == address)
                    row[f"lag{delay}_coverage"] = float(np.mean(hits.any(axis=1)))
        yield row
        previous = observation
        dense_features = np.column_stack((previous, previous[sources]))


def summarize(runs, flip, emit=print):
    steps = len(runs[0])
    pre, shock, late = min(100, flip), min(20, steps - flip), min(100, steps - flip)
    windows = (slice(flip - pre, flip), slice(flip, flip + shock), slice(steps - late, steps))
    emit(f"Current-channel prequential MSE across {len(runs)} seed(s), mean ± sample SD")
    emit(f"{'model':17}  {f'pre ({pre})':>20}  {f'shock ({shock})':>20}  {f'late ({late})':>20}")
    for model in MODELS:
        cells = []
        for window in windows:
            values = [np.mean([row[model] for row in run[window]]) for run in runs]
            spread = f" ± {np.std(values, ddof=1):.6f}" if len(values) > 1 else ""
            cells.append(f"{np.mean(values):.6f}{spread}")
        emit(f"{model:17}  " + "  ".join(f"{cell:>20}" for cell in cells))


def plot_study(runs, flip, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (loss, topology) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                         gridspec_kw={"height_ratios": [2.1, 1]})
    colors = ("#007f83", "#6941a5", "#ae501a", "#355f9d", "#ad4866", "#4f5660")
    labels = ("TSAGN", "No phase", "No mitosis", "Dense stencil NLMS", "Frozen", "Persistence")
    ticks = np.arange(len(runs[0]))
    for name, label, color in zip(MODELS, labels, colors):
        curve = np.mean([[row[name] for row in run] for run in runs], axis=0)
        for start, end in ((0, flip), (flip, len(ticks))):
            segment = curve[start:end]
            kernel = np.ones(min(21, len(segment)))
            mean = np.convolve(segment, kernel, "same") / np.convolve(np.ones_like(segment), kernel, "same")
            loss.plot(ticks[start:end], mean, color=color, linewidth=2.0 if name == "tsagn" else 1.25,
                      linestyle="--" if name == "no-phase" else "-", label=label if start == 0 else None)
    for key, label, color in (("edges", "All live bonds", colors[3]),
                              ("forecast_edges", "Delayed forecast bonds", colors[0])):
        curve = np.mean([[row[key] for row in run] for run in runs], axis=0)
        topology.plot(ticks, curve, color=color, linewidth=1.7, label=label)
    loss.set(yscale="log", ylabel="Current-channel MSE")
    loss.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=9)
    topology.set(xlabel="Scored transition", ylabel="Mean live bonds", xlim=(0, len(ticks) - 1))
    topology.legend(frameon=False, loc="lower right", ncol=2, fontsize=9)
    for ax in (loss, topology):
        ax.axvline(flip, color="#788e96", linestyle="--", linewidth=0.9)
        ax.axvspan(flip, len(ticks) - 1, color="#eef5f6", zorder=0)
        ax.grid(axis="y", color="#dbe3e7", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Online forecasting through a Mackey–Glass delay shift", x=0.095, y=0.98,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(0.095, 0.925, f"Delay 17 → 30 at tick {flip} · {len(runs)} matched seeds · 21-tick loss smoothing",
             color="#455661", fontsize=10)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.77, bottom=0.105, hspace=0.22)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--probes", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--flip", type=int, default=500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--threshold-scale", type=float, default=THRESHOLD_SCALE)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.runs < 1 or not 2 <= args.probes < args.channels * 3 or not 0 < args.flip < args.steps:
        parser.error("require runs >= 1, seed >= 0, 2 <= probes < 3 * channels, and 0 < flip < steps")
    if not np.isfinite(args.threshold_scale) or not 0.085 * args.threshold_scale > 0:
        parser.error("threshold-scale must be positive and finite")
    runs = []
    for seed in range(args.seed, args.seed + args.runs):
        runs.append(list(run_seed(seed, args.channels, args.probes, args.steps, args.flip,
                                  threshold_scale=args.threshold_scale)))
        print(f"Completed seed {seed}", flush=True)
    summarize(runs, args.flip)
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=runs[0][0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for run in runs for row in run)
        print(f"Wrote {sum(map(len, runs))} rows to {args.csv}")
    if args.plot:
        plot_study(runs, args.flip, args.plot)
        print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
