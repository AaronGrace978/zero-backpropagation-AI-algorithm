"""Dependency-free implementation of the v3 local equations."""

from copy import deepcopy
from dataclasses import dataclass
from math import atan2, cos, exp, hypot, pi, sin

from .core import initial_oscillators


EPS = 0.012
RATE = 0.045
ROW_STATE = (
    "theta", "bond", "incoming", "cross", "power", "heat", "background", "phase",
    "pair", "product_cross", "product_power", "anchor", "scout_cross", "scout_power",
)
STATE_FIELDS = ROW_STATE + (
    "active", "lineage", "generation", "trial_loss", "trial_left", "wait", "published",
    "omega", "reference", "drift", "locked",
)


def clip(value, limit=1):
    return min(limit, max(-limit, value))


def wrap(value):
    return (value + pi) % (2 * pi) - pi


def rows_of(rows, width, value=0.0):
    return [[value] * width for _ in range(rows)]


@dataclass
class Forecast:
    rows: list
    features: list
    own: list
    messages: list
    gated: list


@dataclass
class Events:
    added: int = 0
    pruned: int = 0
    splits: int = 0
    retired: int = 0
    mutant_wins: int = 0


class PortableGraph:
    def __init__(self, sources, forecast_ports, seed, *, mitosis, phase, threshold_scale):
        self.n, self.k = len(sources), len(sources[0])
        n, k = self.n, self.k
        size = 2 * n
        self.degree = min(2, k)
        self.threshold_scale = threshold_scale
        self.sources = sources + sources
        self.forecast_ports = forecast_ports + forecast_ports
        self.site = list(range(n)) * 2
        self.mitosis, self.phase_lock = mitosis, phase
        self.phase, self.omega = initial_oscillators(n, seed)
        if not phase:
            self.omega = [0.0] * n
        self.active = [True] * n + [False] * n
        self.lineage = list(range(n)) + [-1] * n
        self.generation = [0] * n
        self.theta = rows_of(size, k + 2)
        self.bond = rows_of(size, k)
        self.incoming = [rows_of(k, 2) for _ in range(size)]
        self.cross = rows_of(size, k)
        self.power = rows_of(size, k)
        self.heat = [0.0] * size
        self.background = [0.0] * size
        self.trial_loss = [0.0] * size
        self.trial_left = [0] * n
        self.wait = [85] * n
        self.published = [0.0] * n
        self.reference = rows_of(n, 2)
        self.drift = rows_of(n, 2)
        self.locked = [False] * n
        self.pair = rows_of(size, 2, -1)
        self.product_cross = [0.0] * size
        self.product_power = [0.0] * size
        self.anchor = [-1] * size
        self.scout_cross = rows_of(size, k)
        self.scout_power = rows_of(size, k)

    def counts(self):
        return sum(self.active), sum(w > 0 for row in self.bond for w in row)

    def advance_phase(self, carrier):
        if not self.phase_lock:
            return
        reference_phase = []
        for site in range(self.n):
            real, imag = carrier[site] if carrier is not None else (0.0, 0.0)
            amplitude = hypot(real, imag)
            present = amplitude >= 0.25
            real, imag = (real / amplitude, imag / amplitude) if present else (0.0, 0.0)
            previous_real, previous_imag = self.reference[site]
            u, v = self.drift[site]
            u += 0.2 * (real * previous_real + imag * previous_imag - u)
            v += 0.2 * (imag * previous_real - real * previous_imag - v)
            locked = present and hypot(u, v) >= 0.8
            self.reference[site], self.drift[site], self.locked[site] = [real, imag], [u, v], locked
            rate = clip(atan2(v, u), 0.45) if locked else 0.0
            self.omega[site] += 0.25 * (rate - self.omega[site])
            reference_phase.append(atan2(imag, real) if locked else 0.0)
        for row, active in enumerate(self.active):
            if active:
                site = self.site[row]
                free = wrap(self.phase[row] + self.omega[site])
                self.phase[row] = wrap(free + 0.68 * wrap(reference_phase[site] - free))

    def forecast(self, x):
        result = Forecast([], [], [], [], [])
        for row, active in enumerate(self.active):
            if not active:
                continue
            signal = [self.published[j] if delayed else x[j]
                      for j, delayed in zip(self.sources[row], self.forecast_ports[row])]
            gate = signal
            if self.phase_lock:
                gate = [value * cos(self.phase[j] - self.phase[row])
                        for value, j in zip(signal, self.sources[row])]
            a, b = self.pair[row]
            feature = [x[self.site[row]], *(w * value for w, value in zip(self.bond[row], gate)),
                       clip(signal[a] * signal[b]) if a >= 0 else 0.0]
            result.rows.append(row)
            result.features.append(feature)
            result.own.append(clip(sum(t * z for t, z in zip(self.theta[row], feature))))
            result.messages.append(signal)
            result.gated.append(gate)
        return result

    def publish(self, forecast):
        self.published = forecast.own[:self.n]

    def observe(self, x, y, forecast):
        events = Events()
        errors, friction, surprise = [], [], []
        old_phase = self.phase.copy()
        for i, row in enumerate(forecast.rows):
            site = self.site[row]
            signal, feature, gate = forecast.messages[i], forecast.features[i], forecast.gated[i]
            theta, target = self.theta[row], y[site]
            error = target - forecast.own[i]
            errors.append(error)
            live = [p for p, w in enumerate(self.bond[row]) if w > 0]
            factors, heat = self._feedback(row, x[site], y, signal, forecast.own, error, live, old_phase)
            self.heat[row] += 0.36 * (heat - self.heat[row])
            self.background[row] += 0.045 * (heat - self.background[row])
            if row < self.n:
                friction.append(heat)
                surprise.append(max(0.0, self.heat[row] - self.background[row]))

            raw = sum(t * z for t, z in zip(theta, feature))
            linear = sum(t * z for t, z in zip(theta[:-1], feature[:-1]))
            utility = self._utility(row, target, feature, gate, raw, linear)
            if self.mitosis and self.degree == 2:
                self._scout(row, signal, target - clip(linear), live)
            gain = 0.24 * error / (EPS + sum(z * z for z in feature))
            self.theta[row] = [clip(t + gain * z, 2) for t, z in zip(theta, feature)]
            self._rebond(row, live, factors, utility, events)

        if self.mitosis:
            self._select(forecast.rows, errors, events)
        self.publish(forecast)
        return events, friction, surprise

    def _feedback(self, row, own, target, signal, predictions, error, live, old_phase):
        site = self.site[row]
        factors, mass, loss, coupling = [], 0.0, 0.0, 0.0
        for port in live:
            sender = self.sources[row][port]
            neighbor = signal[port]
            c0, c1 = self.incoming[row][port]
            prediction = clip(c0 * own + c1 * neighbor)
            residual = target[sender] - prediction
            gain = 0.18 * residual / (EPS + own * own + neighbor * neighbor)
            self.incoming[row][port] = [clip(c0 + gain * own, 2), clip(c1 + gain * neighbor, 2)]
            agreement = exp(-(prediction - predictions[sender]) ** 2 / 0.24)
            w = self.bond[row][port]
            mass += w
            loss += w * residual * residual
            phase_gate = 1.0
            if (self.phase_lock and self.locked[sender] == self.locked[site]
                    and abs(self.omega[sender] - self.omega[site]) < 0.025):
                delta = old_phase[sender] - old_phase[row]
                coupling += w * agreement * sin(delta)
                phase_gate = 0.75 + 0.25 * cos(delta)
            factors.append((0.35 + 0.65 * agreement) * phase_gate)
        if self.phase_lock:
            self.phase[row] = wrap(old_phase[row] + 0.38 * coupling / max(1.0, mass))
        heat = 0.9 * error**2 + 0.1 * loss / max(EPS, mass) if mass else error**2
        return factors, heat

    def _utility(self, row, target, features, gated, raw, linear):
        cross, power = self.cross[row], self.power[row]
        utility = []
        for port, value in enumerate(gated):
            omitted = clip(raw - self.theta[row][port + 1] * features[port + 1])
            cross[port] += RATE * ((target - omitted) * value - cross[port])
            power[port] += RATE * (value * value - power[port])
            utility.append(cross[port] ** 2 / (power[port] + EPS))
        a, b = self.pair[row]
        if a >= 0:
            product = features[-1]
            self.product_cross[row] += RATE * ((target - clip(linear)) * product - self.product_cross[row])
            self.product_power[row] += RATE * (product * product - self.product_power[row])
            score = self.product_cross[row] ** 2 / (self.product_power[row] + EPS)
            utility[a], utility[b] = max(utility[a], score), max(utility[b], score)
        return utility

    def _scout(self, row, signal, residual, live):
        current = self.anchor[row]
        if current not in live:
            self.anchor[row] = max(live, key=lambda p: self.cross[row][p] ** 2 / (self.power[row][p] + EPS),
                                   default=-1)
            if current != self.anchor[row]:
                self.scout_cross[row] = [0.0] * self.k
                self.scout_power[row] = [0.0] * self.k
        anchor = self.anchor[row]
        if anchor >= 0:
            cross, power = self.scout_cross[row], self.scout_power[row]
            for port, value in enumerate(signal):
                product = value * signal[anchor]
                cross[port] += RATE * (residual * product - cross[port])
                power[port] += RATE * (product * product - power[port])

    def _rebond(self, row, live, factors, utility, events):
        for port, factor in zip(live, factors):
            weight = self.bond[row][port]
            weight += 0.17 * (min(1.0, utility[port] / (0.085 * self.threshold_scale)) * factor - weight)
            if weight < 0.13:
                self.bond[row][port] = self.theta[row][port + 1] = 0.0
                self.incoming[row][port] = [0.0, 0.0]
                if port in self.pair[row]:
                    self._clear_product(row)
                events.pruned += 1
            else:
                self.bond[row][port] = weight
            utility[port] = -1.0
        if sum(w > 0 for w in self.bond[row]) < self.degree:
            port = max(range(self.k), key=utility.__getitem__)
            if utility[port] >= 0.038 * self.threshold_scale:
                self._attach(row, port)
                events.added += 1

    def _clear_product(self, row):
        self.pair[row] = [-1, -1]
        self.theta[row][-1] = self.product_cross[row] = self.product_power[row] = 0.0

    def _attach(self, row, port):
        self.bond[row][port] = 0.65
        estimate = self.cross[row][port] / (self.power[row][port] + EPS)
        self.theta[row][1 + port] = clip(estimate / 0.65, 2)
        self.incoming[row][port] = [0.0, 0.0]

    def _copy(self, source, destination):
        for name in ROW_STATE:
            values = getattr(self, name)
            values[destination] = deepcopy(values[source])

    def _mutate(self, row):
        score = [q * q / (s + EPS) for q, s in zip(self.cross[row], self.power[row])]
        first = max(range(self.k), key=score.__getitem__)
        second, coefficient = -1, 0.0
        if self.degree == 2:
            score[first] = -1.0
            second = max(range(self.k), key=score.__getitem__)
            anchor = self.anchor[row]
            if anchor >= 0:
                scout, power = self.scout_cross[row], self.scout_power[row]
                partner = max((p for p in range(self.k) if p != anchor),
                              key=lambda p: scout[p] ** 2 / (power[p] + EPS))
                if scout[partner] ** 2 / (power[partner] + EPS) >= 0.022:
                    first, second = anchor, partner
                    coefficient = clip(scout[partner] / (power[partner] + EPS), 2)
        self.theta[row][1:] = [0.0] * (self.k + 1)
        self.bond[row] = [0.0] * self.k
        self.incoming[row] = rows_of(self.k, 2)
        self._clear_product(row)
        self._attach(row, first)
        if second >= 0:
            self._attach(row, second)
            self.pair[row] = [first, second]
            self.theta[row][-1] = coefficient

    def _select(self, rows, errors, events):
        for mutant, trial_error in zip(rows[self.n:], errors[self.n:]):
            site = mutant - self.n
            self.trial_loss[site] += errors[site] ** 2
            self.trial_loss[mutant] += trial_error**2
            self.trial_left[site] -= 1
            if self.trial_left[site] == 0:
                if self.trial_loss[mutant] < 0.95 * self.trial_loss[site]:
                    self._copy(mutant, site)
                    self.lineage[site] = self.lineage[mutant]
                    events.mutant_wins += 1
                self.active[mutant] = False
                self.lineage[mutant] = -1
                self.bond[mutant] = [0.0] * self.k
                self._clear_product(mutant)
                events.retired += 1

        for site in range(self.n):
            self.wait[site] = max(0, self.wait[site] - 1)
            hot = (self.heat[site] >= 0.085 * self.threshold_scale and
                   self.heat[site] - self.background[site] >= 0.052 * self.threshold_scale)
            if hot and not self.wait[site] and not self.trial_left[site]:
                mutant = self.n + site
                self._copy(site, mutant)
                self.active[mutant] = True
                self.generation[site] += 1
                self.lineage[site] = site + self.n * (2 * self.generation[site] - 1)
                self.lineage[mutant] = self.lineage[site] + self.n
                self.phase[mutant] = self.phase[site] + (pi if self.phase[site] < 0 else -pi)
                self._mutate(mutant)
                self.trial_loss[site] = self.trial_loss[mutant] = 0.0
                self.trial_left[site] = 24
                self.wait[site] = 85
                events.splits += 1
