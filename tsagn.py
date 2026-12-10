"""Thermodynamic Self-Assembling Graph Network and causal ring benchmark."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PORT_OFFSETS = (-3, -2, -1, 1, 2, 3)


@dataclass(frozen=True)
class Rules:
    degree: int = 2
    learning: float = 0.24
    neighbor_learning: float = 0.18
    epsilon: float = 0.012
    evidence_rate: float = 0.10
    bond_rate: float = 0.17
    utility_scale: float = 0.016
    attach: float = 0.005
    detach: float = 0.13
    initial_bond: float = 0.65
    agreement_scale: float = 0.24
    coupling: float = 0.38
    fast_heat: float = 0.36
    slow_heat: float = 0.045
    critical_heat: float = 0.085
    critical_excess: float = 0.052
    cooldown: int = 85
    trial: int = 24
    win_ratio: float = 0.95


@dataclass
class Forecast:
    rows: np.ndarray
    features: np.ndarray
    own: np.ndarray


@dataclass
class Events:
    added: int = 0
    pruned: int = 0
    splits: int = 0
    retired: int = 0
    mutant_wins: int = 0


class Graph:
    """One sensor per site, with room for an incumbent and a challenger."""

    def __init__(self, sources, seed, *, rules=Rules(), mitosis=True, phase=True):
        sources = np.asarray(sources, dtype=int)
        if sources.ndim != 2 or not len(sources):
            raise ValueError("sources must be a nonempty (sites, ports) array")
        sites, ports = sources.shape
        if (
            not 1 <= rules.degree <= ports
            or np.any((sources < 0) | (sources >= sites))
            or np.any(sources == np.arange(sites)[:, None])
            or np.any(np.diff(np.sort(sources, axis=1), axis=1) == 0)
        ):
            raise ValueError("each site needs distinct, valid, non-self ports")
        self.n = sites
        self.rules = rules
        self.mitosis = mitosis
        self.phase_lock = phase
        self.site = np.tile(np.arange(sites), 2)
        self.sources = sources[self.site]
        self.active = np.zeros(2 * sites, dtype=bool)
        self.active[:sites] = True
        self.lineage = np.full(2 * sites, -1, dtype=np.int64)
        self.lineage[:sites] = np.arange(sites)
        self.generation = np.zeros(sites, dtype=np.int64)

        rng = np.random.default_rng(seed)
        self.phase = rng.uniform(-np.pi, np.pi, 2 * sites)
        self.frequency = rng.uniform(0.095, 0.125, sites)[self.site]
        self.theta = np.zeros((2 * sites, 1 + ports))
        self.bond = np.zeros((2 * sites, ports))
        self.incoming = np.zeros((2 * sites, ports, 2))
        self.cross = np.zeros_like(self.bond)
        self.power = np.zeros_like(self.bond)
        self.heat = np.zeros(2 * sites)
        self.background = np.zeros(2 * sites)
        self.trial_loss = np.zeros(2 * sites)
        self.trial_left = np.zeros(sites, dtype=int)
        self.wait = np.full(sites, rules.cooldown, dtype=int)

    def forecast(self, x):
        """Read only. The target x(t+1) is supplied later to observe()."""
        rows = np.flatnonzero(self.active)
        features = self._features(x, rows)
        predicted = np.clip(np.sum(self.theta[rows] * features, axis=1), -1, 1)
        return Forecast(rows, features, predicted)

    def _features(self, x, rows):
        own = x[self.site[rows]]
        messages = x[self.sources[rows]]
        return np.column_stack((own, self.bond[rows] * messages))

    def observe(self, x, y, forecast):
        """Apply synchronous local updates and return event counts for the tick."""
        rules = self.rules
        rows = forecast.rows
        sites = self.site[rows]
        src = self.sources[rows]
        bonds = self.bond[rows]
        live = bonds > 0
        e = y[sites] - forecast.own
        messages = x[src]

        # A receiver forecasts each live sender's next message using both sensors.
        incoming_features = np.broadcast_arrays(x[sites, None], messages)
        incoming_features = np.stack(incoming_features, axis=-1)
        incoming = self.incoming[rows]
        neighbor_pred = np.clip(np.sum(incoming * incoming_features, axis=-1), -1, 1)
        neighbor_error = y[src] - neighbor_pred
        norm = rules.epsilon + np.sum(incoming_features**2, axis=-1)
        change = rules.neighbor_learning * live * neighbor_error / norm
        self.incoming[rows] = np.clip(incoming + change[..., None] * incoming_features, -2, 2)

        # The sender's published forecast and the receiver's forecast share a target.
        agreement = np.exp(-(neighbor_pred - forecast.own[src])**2 / rules.agreement_scale)
        phase_delta = self.phase[src] - self.phase[rows, None]
        mass = bonds.sum(axis=1)
        delta = self.frequency[rows]
        phase_gate = 1.0
        if self.phase_lock:
            alignment = bonds * agreement * np.sin(phase_delta)
            delta = delta + rules.coupling * alignment.sum(axis=1) / np.maximum(1, mass)
            phase_gate = 0.5 + 0.5 * (1 + np.cos(phase_delta)) / 2
        self.phase[rows] = (self.phase[rows] + delta + np.pi) % (2 * np.pi) - np.pi

        incoming_loss = np.sum(bonds * neighbor_error**2, axis=1) / np.maximum(rules.epsilon, mass)
        friction = np.where(mass > 0, 0.9 * e**2 + 0.1 * incoming_loss, e**2)
        self.heat[rows] += rules.fast_heat * (friction - self.heat[rows])
        self.background[rows] += rules.slow_heat * (friction - self.background[rows])

        theta = self.theta[rows]
        utility = self._port_utility(rows, messages, y[sites], forecast.features, theta)

        normalizer = rules.epsilon + np.sum(forecast.features**2, axis=1)
        theta += (rules.learning * e / normalizer)[:, None] * forecast.features
        self.theta[rows] = np.clip(theta, -2, 2)

        target = np.minimum(1, utility / rules.utility_scale) * (0.35 + 0.65 * agreement) * phase_gate
        bonds = np.where(live, bonds + rules.bond_rate * (target - bonds), 0)
        dropped = live & (bonds < rules.detach)
        bonds[dropped] = 0
        self.bond[rows] = bonds
        removed_rows, removed_ports = np.nonzero(dropped)
        self._clear_ports(rows[removed_rows], removed_ports)

        # A port cannot dissolve and immediately reattach on the same tick.
        score = np.where(live, -np.inf, utility)
        port = np.argmax(score, axis=1)
        attach = (np.max(score, axis=1) >= rules.attach) & ((bonds > 0).sum(axis=1) < rules.degree)
        self._attach(rows[attach], port[attach])
        events = Events(added=int(attach.sum()), pruned=int(dropped.sum()))

        if self.mitosis:
            self._divide_and_select(e, events)
        return events

    def _port_utility(self, rows, messages, target, features, theta):
        # Estimate residual covariance after removing one linear tap.
        ports = slice(1, 1 + messages.shape[1])
        raw = np.sum(theta * features, axis=1)
        minus_port = np.clip(raw[:, None] - theta[:, ports] * features[:, ports], -1, 1)
        residual = target[:, None] - minus_port
        rate = self.rules.evidence_rate
        self.cross[rows] += rate * (residual * messages - self.cross[rows])
        self.power[rows] += rate * (messages**2 - self.power[rows])
        return self.cross[rows]**2 / (self.power[rows] + self.rules.epsilon)

    def _clear_ports(self, rows, ports):
        self.theta[rows, 1 + ports] = 0
        self.incoming[rows, ports] = 0

    def _attach(self, rows, ports):
        rules = self.rules
        self.bond[rows, ports] = rules.initial_bond
        estimate = self.cross[rows, ports] / (self.power[rows, ports] + rules.epsilon)
        self.theta[rows, ports + 1] = np.clip(estimate / rules.initial_bond, -2, 2)
        self.incoming[rows, ports] = 0

    def _divide_and_select(self, error, events):
        rules = self.rules
        self.wait -= self.wait > 0
        competing = np.flatnonzero(self.trial_left > 0)
        self.trial_loss[competing] += error[competing]**2
        self.trial_loss[self.n + competing] += error[self.n:]**2
        self.trial_left[competing] -= 1

        finished = competing[self.trial_left[competing] == 0]
        winners = finished[self.trial_loss[self.n + finished] < rules.win_ratio * self.trial_loss[finished]]
        self._copy(self.n + winners, winners)
        self.lineage[winners] = self.lineage[self.n + winners]
        self._retire(self.n + finished)
        events.retired = len(finished)
        events.mutant_wins = len(winners)

        hot = (self.heat[:self.n] >= rules.critical_heat) & (
            self.heat[:self.n] - self.background[:self.n] >= rules.critical_excess
        )
        baseline = np.flatnonzero(hot & (self.wait == 0) & (self.trial_left == 0))
        mutant = self.n + baseline
        if not len(baseline):
            return
        self._copy(baseline, mutant)
        self.active[mutant] = True
        self.generation[baseline] += 1
        self.lineage[baseline] = baseline + self.n * (2 * self.generation[baseline] - 1)
        self.lineage[mutant] = self.lineage[baseline] + self.n

        self.phase[mutant] = np.where(self.phase[baseline] < 0,
                                      self.phase[baseline] + np.pi,
                                      self.phase[baseline] - np.pi)
        self._mutate(mutant)
        self.trial_loss[baseline] = 0
        self.trial_loss[mutant] = 0
        self.trial_left[baseline] = rules.trial
        self.wait[baseline] = max(rules.cooldown, rules.trial)
        events.splits = len(baseline)

    def _retire(self, rows):
        self.active[rows] = False
        self.lineage[rows] = -1
        self.bond[rows] = 0

    def _mutate(self, mutant):
        rules = self.rules
        # Replace the mutant's lateral rule with the strongest probe by
        # unexplained residual, regardless of which port the baseline uses.
        unexplained = self.cross[mutant] - (
            self.power[mutant] * self.theta[mutant, 1:] * self.bond[mutant]
        )
        port = np.argmax(unexplained**2 / (rules.epsilon + self.power[mutant]), axis=1)
        self.theta[mutant, 1:] = 0
        self.bond[mutant] = 0
        self.incoming[mutant] = 0
        self._attach(mutant, port)

    def _copy(self, source, destination):
        for state in (self.theta, self.bond, self.incoming, self.cross, self.power,
                      self.heat, self.background, self.phase):
            state[destination] = state[source]

    def topology(self, old_port, new_port):
        live = self.bond > 0
        n = int(self.active.sum())
        edges = int(live.sum())
        incumbent_edges = int(live[:self.n].sum())
        phase_delta = self.phase[self.sources] - self.phase[:, None]
        mass = self.bond.sum()
        return {
            "nodes": n,
            "edges": edges,
            "density": edges / (n * (n - 1)),
            "old_share": live[:self.n, old_port].sum() / max(1, incumbent_edges),
            "new_share": live[:self.n, new_port].sum() / max(1, incumbent_edges),
            "phase_cos": float(np.sum(self.bond * np.cos(phase_delta)) / mass) if mass else 0.0,
        }


class OnlineLMS:
    """Fixed-feature, causal NLMS control with equally local labels."""

    def __init__(self, sites, width, rules):
        self.theta = np.zeros((sites, width))
        self.rules = rules

    def step(self, features, target):
        prediction = np.clip(np.sum(self.theta * features, axis=1), -1, 1)
        error = target - prediction
        gain = self.rules.learning / (self.rules.epsilon + np.sum(features**2, axis=1))
        self.theta = np.clip(self.theta + (gain * error)[:, None] * features, -2, 2)
        return float(np.mean(error**2))


MODEL_KEYS = ("graph", "no_mitosis", "no_phase", "fixed_stencil", "self_only", "frozen", "persistence")


def simulate(seed=17, sites=512, steps=600, flip=300, every=25, *, controls=True, emit=print):
    """Score prequentially: make each forecast, reveal one frame, then update."""
    if sites <= 2 * max(PORT_OFFSETS) or not 0 < flip < steps or every < 1:
        raise ValueError("need at least 7 sites, 0 < flip < steps, and every >= 1")
    env_seed, graph_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(env_seed)
    sources = (np.arange(sites)[:, None] + PORT_OFFSETS) % sites
    old_port, new_port = PORT_OFFSETS.index(-1), PORT_OFFSETS.index(2)
    full = Graph(sources, graph_seed)
    graphs = {"graph": full}
    if controls:
        graphs.update(no_mitosis=Graph(sources, graph_seed, mitosis=False),
                      no_phase=Graph(sources, graph_seed, phase=False))
        stencil = OnlineLMS(sites, len(PORT_OFFSETS) + 1, full.rules)
        self_only = OnlineLMS(sites, 1, full.rules)
    x = rng.uniform(-1, 1, sites)
    frozen_bond = frozen_theta = None
    history = []
    if emit:
        emit(f"seed={seed} | sites={sites} | transitions={steps} | MSE is prequential")
        emit(" steps       MSE stencil   nodes   edges   density    +E   -E split  win   old→new")
        emit(f"      0         -      - {sites:7d}       0    0.000%     0    0     0    0    0%→ 0%")

    start = 0
    for tick in range(steps):
        if tick == flip:
            frozen_bond = full.bond[:sites].copy()
            frozen_theta = full.theta[:sites].copy()
            if emit:
                emit(f"--- rule flip at transition {tick}: source offset -1 → +2 ---")
        forecasts = {name: graph.forecast(x) for name, graph in graphs.items()}
        frozen_pred = None
        if controls and frozen_theta is not None:
            features = np.column_stack((x, frozen_bond * x[sources]))
            frozen_pred = np.clip(np.sum(frozen_theta * features, axis=1), -1, 1)

        driving_port = old_port if tick < flip else new_port
        noise = 0.18 * rng.choice((-1.0, 1.0), size=sites)
        y = 0.12 * x + 0.70 * x[sources[:, driving_port]] + noise
        row = {"seed": seed, "tick": tick, "regime": int(tick >= flip)}
        for name, graph in graphs.items():
            pred = forecasts[name]
            row[name] = float(np.mean((y - pred.own[:sites])**2))
            events = graph.observe(x, y, pred)
            if name == "graph":
                row.update(vars(events))
                row.update(graph.topology(old_port, new_port))
        if controls:
            row["fixed_stencil"] = stencil.step(np.column_stack((x, x[sources])), y)
            row["self_only"] = self_only.step(x[:, None], y)
            row["frozen"] = row["graph"] if frozen_pred is None else float(np.mean((y - frozen_pred)**2))
            row["persistence"] = float(np.mean((y - x)**2))
        history.append(row)
        x = y

        boundary = tick + 1 in (flip, steps) or tick == flip
        if boundary or tick + 1 - start == every:
            if emit:
                window = history[start:]
                mse = np.mean([item["graph"] for item in window])
                stencil_mean = np.mean([item["fixed_stencil"] for item in window]) if controls else None
                comparison = "      -" if stencil_mean is None else f"{stencil_mean:7.4f}"
                added, pruned, splits, wins = (
                    sum(item[key] for item in window)
                    for key in ("added", "pruned", "splits", "mutant_wins")
                )
                emit(f"{start:3d}–{tick:<3d} {mse:8.4f} {comparison} {row['nodes']:7d} {row['edges']:7d} "
                     f"{row['density']:9.3%} {added:5d} {pruned:4d} {splits:5d} {wins:4d} "
                     f"{row['old_share']:5.0%}→{row['new_share']:3.0%}")
            start = tick + 1
    return history


def summarize(runs, flip, emit=print):
    """Average matched per-seed window means and report between-seed SD."""
    pre = min(100, flip)
    shock = min(20, len(runs[0]) - flip)
    late = min(100, len(runs[0]) - flip)
    windows = (slice(flip - pre, flip), slice(flip, flip + shock), slice(-late, None))
    emit(f"\nMSE across {len(runs)} seed(s), mean ± between-seed SD when n > 1 "
         f"| pre={pre}, shock={shock}, late={late} transitions")
    emit(f"{'model':16s} {'pre':>17s} {'shock':>17s} {'late':>17s}")
    for name in MODEL_KEYS:
        if name not in runs[0][0]:
            continue
        cells = []
        for window in windows:
            per_seed = [np.mean([row[name] for row in run[window]]) for run in runs]
            mean = np.mean(per_seed)
            cells.append(f"{mean:.5f} ± {np.std(per_seed, ddof=1):.5f}" if len(runs) > 1 else f"{mean:.5f}")
        emit(f"{name:16s} " + " ".join(f"{value:>17s}" for value in cells))
    emit(f"{'oracle E[MSE]':16s} " + " ".join(f"{0.18**2:17.5f}" for _ in windows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=512)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--flip", type=int, help="first transition under the new rule (default: midpoint)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--runs", type=int, default=1, help="number of consecutive, paired seeds")
    parser.add_argument("--every", type=int, default=25, help="terminal logging interval")
    parser.add_argument("--csv", type=Path, help="write unsmoothed per-transition metrics")
    parser.add_argument("--graph-only", action="store_true", help="skip controls")
    args = parser.parse_args()
    if args.runs < 1 or args.seed < 0:
        parser.error("require --runs >= 1 and --seed >= 0")
    flip = args.steps // 2 if args.flip is None else args.flip
    if args.sites < 7 or not 0 < flip < args.steps or args.every < 1:
        parser.error("need at least 7 sites, 0 < flip < steps, and every >= 1")
    runs = [
        simulate(seed, args.sites, args.steps, flip, args.every, controls=not args.graph_only,
                 emit=print if seed == args.seed else None)
        for seed in range(args.seed, args.seed + args.runs)
    ]
    summarize(runs, flip)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=runs[0][0].keys())
            writer.writeheader()
            writer.writerows(row for run in runs for row in run)


if __name__ == "__main__":
    main()
