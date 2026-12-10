"""Causal streaming API shared by the portable and NumPy engines."""

from dataclasses import dataclass
from math import isfinite, pi
from numbers import Real
from operator import index
from random import Random


@dataclass(frozen=True)
class GraphStats:
    tick: int
    live_nodes: int
    active_edges: int
    added: int
    pruned: int
    mitosis: int
    retired: int
    mutant_wins: int


@dataclass(frozen=True)
class StepResult:
    forecast: tuple[float, ...]
    friction: tuple[float, ...]
    surprise: tuple[float, ...]
    stats: GraphStats


def initial_oscillators(sites, seed):
    rng = Random(seed)
    return ([rng.uniform(-pi, pi) for _ in range(2 * sites)],
            [rng.uniform(0.095, 0.125) for _ in range(sites)])


def _numpy_engine(sources, channels, seed, phase, mitosis, threshold_scale):
    import numpy as np
    from dataclasses import replace

    from tsagn_v2 import V2_RULES
    from tsagn_v3 import GraphV3

    class ArrayGraph(GraphV3):
        def _edge_feedback(self, x, y, forecast, error, bonds, receivers, ports):
            agreement, gate, friction = super()._edge_feedback(x, y, forecast, error, bonds, receivers, ports)
            self._friction = friction[:self.n]
            incumbent = forecast.rows[:self.n]
            heat = self.heat[incumbent]
            background = self.background[incumbent]
            hot = heat + self.rules.fast_heat * (self._friction - heat)
            slow = background + self.rules.slow_heat * (self._friction - background)
            self._surprise = np.maximum(0, hot - slow)
            return agreement, gate, friction

        def observe(self, x, y, forecast):
            events = super().observe(np.asarray(x), np.asarray(y), forecast)
            return events, self._friction, self._surprise

        def forecast(self, x):
            return super().forecast(np.asarray(x))

        def counts(self):
            return int(np.count_nonzero(self.active)), int(np.count_nonzero(self.bond))

    rules = replace(V2_RULES, degree=min(2, len(sources[0])),
                    attach=V2_RULES.attach * threshold_scale,
                    utility_scale=V2_RULES.utility_scale * threshold_scale,
                    critical_heat=V2_RULES.critical_heat * threshold_scale,
                    critical_excess=V2_RULES.critical_excess * threshold_scale)
    graph = ArrayGraph(sources, channels, seed, rules=rules, phase=phase, mitosis=mitosis)
    angles, omega = initial_oscillators(len(sources), seed)
    graph.phase[:] = angles
    if phase:
        graph.omega[:] = omega
    return graph


def _vector(values, size, name):
    try:
        values = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a length-{size} vector") from exc
    if len(values) != size or any(not isinstance(v, Real) or abs(v) > 1 or not isfinite(v) for v in values):
        raise ValueError(f"{name} must have {size} finite real entries in [-1, 1]")
    return tuple(map(float, values))


class TSAGN:
    """One online tick per sensor frame, with no runtime dependencies by default."""

    def __init__(self, sites=512, probes=64, seed=17, *, phase=True, mitosis=True,
                 backend="python", sources=None, forecast_ports=None, threshold_scale=1.0):
        sites, probes, seed = index(sites), index(probes), index(seed)
        if not 1 <= probes < sites or seed < 0:
            raise ValueError("require 1 <= probes < sites and seed >= 0")
        if backend not in ("python", "numpy"):
            raise ValueError("backend must be 'python' or 'numpy'")
        if not isinstance(threshold_scale, Real) or not isfinite(threshold_scale) or 0.085 * threshold_scale <= 0:
            raise ValueError("threshold_scale must be positive and finite")
        self.threshold_scale = float(threshold_scale)
        self.sites, self.probes, self.seed = sites, probes, seed
        self.phase, self.mitosis, self.backend = bool(phase), bool(mitosis), backend
        rng = Random(seed)
        if sources is None:
            sources = [[j + (j >= site) for j in rng.sample(range(sites - 1), probes)]
                       for site in range(sites)]
        else:
            sources = [[index(j) for j in row] for row in sources]
        if len(sources) != sites or any(len(row) != probes or len(set(row)) != probes or
                                       any(j == i or not 0 <= j < sites for j in row)
                                       for i, row in enumerate(sources)):
            raise ValueError("sources must contain distinct, non-self sender indices per site")
        if forecast_ports is None:
            forecast_ports = [([False] * (probes - probes // 2) + [True] * (probes // 2))
                              for _ in range(sites)]
            for row in forecast_ports:
                rng.shuffle(row)
        else:
            forecast_ports = [list(map(bool, row)) for row in forecast_ports]
        if len(forecast_ports) != sites or any(len(row) != probes for row in forecast_ports):
            raise ValueError("forecast_ports must match sources")
        self.sources = tuple(map(tuple, sources))
        self.forecast_ports = tuple(map(tuple, forecast_ports))
        if backend == "numpy":
            self._engine = _numpy_engine(sources, forecast_ports, seed, self.phase, self.mitosis,
                                         self.threshold_scale)
        else:
            from ._portable import PortableGraph
            self._engine = PortableGraph(sources, forecast_ports, seed, phase=self.phase, mitosis=self.mitosis,
                                         threshold_scale=self.threshold_scale)
        self._last_x = None
        self._pending = None
        self._tick = 0

    def step(self, x, *, carrier=None):
        """Score the previous forecast on x, then predict the next frame.

        Friction and surprise describe the just-scored prediction. On the first
        call they are zero because there is no earlier forecast. An optional
        carrier contains one bounded quadrature pair per site.
        """
        x = _vector(x, self.sites, "x")
        if carrier is not None:
            try:
                carrier = tuple(_vector(row, 2, "carrier row") for row in carrier)
            except TypeError as exc:
                raise ValueError("carrier must have one quadrature pair per site") from exc
            if len(carrier) != self.sites:
                raise ValueError("carrier must have one quadrature pair per site")
        if self._pending is None:
            friction = surprise = (0.0,) * self.sites
            added = pruned = mitosis = retired = mutant_wins = 0
        else:
            events, friction, surprise = self._engine.observe(self._last_x, x, self._pending)
            added, pruned, mitosis, retired, mutant_wins = (
                int(events.added), int(events.pruned), int(events.splits), int(events.retired), int(events.mutant_wins)
            )
        self._engine.advance_phase(carrier)
        self._pending = self._engine.forecast(x)
        self._last_x = x
        self._tick += 1
        nodes, edges = self._engine.counts()
        stats = GraphStats(self._tick, nodes, edges, added, pruned, mitosis, retired, mutant_wins)
        return StepResult(tuple(map(float, self._pending.own[:self.sites])),
                          tuple(map(float, friction)), tuple(map(float, surprise)), stats)

    def save(self, path):
        """Atomically save a versioned, pickle-free .npz checkpoint."""
        from .io import save
        save(self, path)

    @classmethod
    def load(cls, path, *, backend=None):
        """Restore a checkpoint. An explicit backend can override the saved one."""
        from .io import load
        return load(cls, path, backend)
