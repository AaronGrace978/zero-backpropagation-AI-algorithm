"""TSAGN with causal forecast channels and locally forced oscillators."""

from dataclasses import dataclass

import numpy as np

from tsagn import Events, Forecast, Graph
from tsagn_v2 import GraphV2, V2_RULES


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass
class MessageForecast(Forecast):
    messages: np.ndarray
    gated: np.ndarray


class GraphV3(GraphV2):
    """Each candidate is one raw sensor or one delayed forecast from its site."""

    def __init__(self, sources, forecast_ports, seed, *, rules=V2_RULES, mitosis=True, phase=True):
        super().__init__(sources, seed, rules=rules, mitosis=mitosis, phase=phase)
        forecast_ports = np.asarray(forecast_ports, dtype=bool)
        if forecast_ports.shape != self.bond[:self.n].shape:
            raise ValueError("forecast_ports must match the (sites, ports) source array")
        self.forecast_ports = forecast_ports[self.site]
        self.published = np.zeros(self.n)
        self.omega = self.frequency[:self.n].copy() if phase else np.zeros(self.n)
        self.reference = np.zeros((self.n, 2))
        self.drift = np.zeros_like(self.reference)
        self.locked = np.zeros(self.n, dtype=bool)
        self.anchor = np.full(2 * self.n, -1, dtype=int)
        self.scout_cross = np.zeros_like(self.bond)
        self.scout_power = np.zeros_like(self.bond)

    def advance_phase(self, carrier=None):
        """Track an optional observed per-site quadrature carrier before forecasting."""
        if not self.phase_lock:
            return
        reference = np.zeros_like(self.reference) if carrier is None else np.asarray(carrier, dtype=float)
        if reference.shape != self.reference.shape or not np.isfinite(reference).all():
            raise ValueError("carrier must be a finite (sites, 2) array")
        amplitude = np.linalg.norm(reference, axis=1)
        present = amplitude >= 0.25
        unit = np.divide(reference, amplitude[:, None], out=np.zeros_like(reference), where=present[:, None])
        prev_real, prev_imag = self.reference.T
        real, imag = unit.T
        rotation = np.column_stack((real * prev_real + imag * prev_imag,
                                    imag * prev_real - real * prev_imag))
        self.reference = unit
        self.drift += 0.2 * (rotation - self.drift)
        self.locked = present & (np.linalg.norm(self.drift, axis=1) >= 0.8)
        rate = np.clip(np.arctan2(self.drift[:, 1], self.drift[:, 0]), -0.45, 0.45)
        self.omega += 0.25 * (np.where(self.locked, rate, 0) - self.omega)

        rows = np.flatnonzero(self.active)
        sites = self.site[rows]
        reference_phase = np.where(self.locked, np.arctan2(imag, real), 0)
        free = wrap(self.phase[rows] + self.omega[sites])
        self.phase[rows] = wrap(free + 0.68 * wrap(reference_phase[sites] - free))

    def forecast(self, x):
        """Read only. Every forecast port reads the last publication buffer."""
        rows = np.flatnonzero(self.active)
        sources = self.sources[rows]
        messages = np.where(self.forecast_ports[rows], self.published[sources], x[sources])
        gated = messages
        if self.phase_lock:
            gated = messages * np.cos(self.phase[sources] - self.phase[rows, None])
        product = np.zeros(len(rows))
        paired = self.pair[rows, 0] >= 0
        first, second = self.pair[rows[paired]].T
        product[paired] = np.clip(messages[paired, first] * messages[paired, second], -1, 1)
        features = np.column_stack((x[self.site[rows]], self.bond[rows] * gated, product))
        own = np.clip(np.sum(self.theta[rows] * features, axis=1), -1, 1)
        return MessageForecast(rows, features, own, messages, gated)

    def publish(self, forecast):
        """Advance the one-tick buffer with the scored incumbent forecasts."""
        self.published = forecast.own[:self.n].copy()

    def observe(self, x, y, forecast):
        rules = self.rules
        rows = forecast.rows
        target = y[self.site[rows]]
        error = target - forecast.own
        theta = self.theta[rows]

        bonds = self.bond[rows]
        receivers, ports = np.nonzero(bonds)
        agreement, gate, friction = self._edge_feedback(x, y, forecast, error, bonds, receivers, ports)
        self.heat[rows] += rules.fast_heat * (friction - self.heat[rows])
        self.background[rows] += rules.slow_heat * (friction - self.background[rows])

        utility = self._port_utility(rows, forecast.gated, target, forecast.features, theta)
        if self.mitosis and rules.degree == 2:
            self._scout(forecast, target, theta, bonds)
        normalizer = rules.epsilon + np.sum(forecast.features**2, axis=1)
        theta += (rules.learning * error / normalizer)[:, None] * forecast.features
        self.theta[rows] = np.clip(theta, -2, 2)

        edge_target = np.minimum(1, utility[receivers, ports] / rules.utility_scale)
        edge_target *= (0.35 + 0.65 * agreement) * gate
        weight = bonds[receivers, ports]
        updated = weight + rules.bond_rate * (edge_target - weight)
        dropped = updated < rules.detach
        bonds[receivers, ports] = np.where(dropped, 0, updated)
        self.bond[rows] = bonds
        self._clear_ports(rows[receivers[dropped]], ports[dropped])

        # The set of dormant candidates is taken before cooling.
        score = utility.copy()
        score[receivers, ports] = -np.inf
        best = np.argmax(score, axis=1)
        added = (np.max(score, axis=1) >= rules.attach) & (np.count_nonzero(bonds, axis=1) < rules.degree)
        self._attach(rows[added], best[added])
        events = Events(added=int(added.sum()), pruned=int(dropped.sum()))
        if self.mitosis:
            self._divide_and_select(error, events)
        self.publish(forecast)
        return events

    def _edge_feedback(self, x, y, forecast, error, bonds, receivers, ports):
        """Learn the same-target agreement and phase coupling on live edges."""
        rules = self.rules
        rows = forecast.rows
        sites = self.site[rows]
        edge_rows = rows[receivers]
        sender = self.sources[edge_rows, ports]
        observed = np.column_stack((x[sites[receivers]], forecast.messages[receivers, ports]))
        coeff = self.incoming[edge_rows, ports]
        prediction = np.clip(np.sum(coeff * observed, axis=1), -1, 1)
        residual = y[sender] - prediction
        gain = rules.neighbor_learning * residual / (rules.epsilon + np.sum(observed**2, axis=1))
        self.incoming[edge_rows, ports] = np.clip(coeff + gain[:, None] * observed, -2, 2)

        agreement = np.exp(-(prediction - forecast.own[sender])**2 / rules.agreement_scale)
        weight = bonds[receivers, ports]
        mass = np.bincount(receivers, weights=weight, minlength=len(rows))
        gate = 1.0
        if self.phase_lock:
            delta = self.phase[sender] - self.phase[edge_rows]
            receiver_sites = sites[receivers]
            compatible = (self.locked[sender] == self.locked[receiver_sites]) & (
                np.abs(self.omega[sender] - self.omega[receiver_sites]) < 0.025
            )
            alignment = compatible * weight * agreement * np.sin(delta)
            coupling = np.bincount(receivers, weights=alignment, minlength=len(rows))
            self.phase[rows] = wrap(self.phase[rows] + rules.coupling * coupling / np.maximum(1, mass))
            # Dissimilar reference frames can carry useful modulation.
            gate = np.where(compatible, 0.75 + 0.25 * np.cos(delta), 1.0)

        loss = np.bincount(receivers, weights=weight * residual**2, minlength=len(rows))
        friction = np.where(mass > 0, 0.9 * error**2 + 0.1 * loss / np.maximum(rules.epsilon, mass), error**2)
        return agreement, gate, friction

    def _scout(self, forecast, target, theta, bonds):
        """Hold one live anchor and assess K possible product partners."""
        rows = forecast.rows
        indices = np.arange(len(rows))
        current = self.anchor[rows]
        utility = self.cross[rows]**2 / (self.power[rows] + self.rules.epsilon)
        utility[bonds == 0] = -np.inf
        best = np.argmax(utility, axis=1)
        best[bonds[indices, best] == 0] = -1
        anchor = np.where((current >= 0) & (bonds[indices, current] > 0), current, best)
        changed = rows[anchor != current]
        self.scout_cross[changed] = 0
        self.scout_power[changed] = 0
        self.anchor[rows] = anchor

        paired = anchor >= 0
        active = rows[paired]
        messages = forecast.messages[paired]
        products = messages * messages[np.arange(len(active)), anchor[paired], None]
        linear = np.sum(theta[paired, :-1] * forecast.features[paired, :-1], axis=1)
        residual = target[paired] - np.clip(linear, -1, 1)
        rate = self.rules.evidence_rate
        self.scout_cross[active] += rate * (products * residual[:, None] - self.scout_cross[active])
        self.scout_power[active] += rate * (products**2 - self.scout_power[active])

    def _attach(self, rows, ports):
        # The covariance already uses the signed, gated channel.
        Graph._attach(self, rows, ports)

    def _mutate(self, mutant):
        super()._mutate(mutant)
        if self.rules.degree < 2:
            return
        index = np.arange(len(mutant))
        anchor = self.anchor[mutant]
        score = self.scout_cross[mutant]**2 / (self.scout_power[mutant] + self.rules.epsilon)
        score[index, anchor] = -np.inf
        partner = np.argmax(score, axis=1)
        use_scout = (anchor >= 0) & (score[index, partner] >= 0.022)
        revised = mutant[use_scout]
        anchors, partners = anchor[use_scout], partner[use_scout]
        self.theta[revised, 1:] = 0
        self.bond[revised] = 0
        self.incoming[revised] = 0
        self._attach(revised, anchors)
        self._attach(revised, partners)
        self.pair[revised] = np.column_stack((anchors, partners))
        # A covariance observation can seed the scalar product coefficient.
        estimate = self.scout_cross[revised, partners] / (self.scout_power[revised, partners] + self.rules.epsilon)
        self.theta[revised, -1] = np.clip(estimate, -2, 2)

    def _copy(self, source, destination):
        super()._copy(source, destination)
        for state in (self.anchor, self.scout_cross, self.scout_power):
            state[destination] = state[source]
