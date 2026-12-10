"""Phase-gated TSAGN with one locally proposed interaction per node."""

import numpy as np

from tsagn import Graph, Rules


V2_RULES = Rules(evidence_rate=0.045, utility_scale=0.085, attach=0.038)


class GraphV2(Graph):
    """Two live ports and, after mitosis, at most their single product."""

    def __init__(self, sources, seed, *, rules=V2_RULES, mitosis=True, phase=True):
        if rules.degree not in (1, 2):
            raise ValueError("v2 allows at most two bonded ports")
        super().__init__(sources, seed, rules=rules, mitosis=mitosis, phase=phase)
        self.theta = np.pad(self.theta, ((0, 0), (0, 1)))
        self.pair = np.full((2 * self.n, 2), -1, dtype=int)
        self.product_cross = np.zeros(2 * self.n)
        self.product_power = np.zeros(2 * self.n)

    def _features(self, x, rows):
        sources = self.sources[rows]
        lateral = self.bond[rows] * x[sources]
        if self.phase_lock:
            lateral *= np.cos(self.phase[sources] - self.phase[rows, None])

        product = np.zeros(len(rows))
        has_pair = self.pair[rows, 0] >= 0
        pair_rows = rows[has_pair]
        a, b = self.pair[pair_rows].T
        left, right = self.sources[pair_rows, a], self.sources[pair_rows, b]
        product[has_pair] = np.clip(x[left] * x[right], -1, 1)
        return np.column_stack((x[self.site[rows]], lateral, product))

    def _port_utility(self, rows, messages, target, features, theta):
        utility = super()._port_utility(rows, messages, target, features, theta)
        indices = np.flatnonzero(self.pair[rows, 0] >= 0)
        if not len(indices):
            return utility

        # A bond can be useful solely through the product. Assign its partial
        # residual evidence to both prerequisite ports.
        pair_rows = rows[indices]
        product = features[indices, -1]
        linear = np.sum(theta[indices, :-1] * features[indices, :-1], axis=1)
        residual = target[indices] - np.clip(linear, -1, 1)
        rate = self.rules.evidence_rate
        self.product_cross[pair_rows] += rate * (residual * product - self.product_cross[pair_rows])
        self.product_power[pair_rows] += rate * (product**2 - self.product_power[pair_rows])
        score = self.product_cross[pair_rows]**2 / (self.product_power[pair_rows] + self.rules.epsilon)
        a, b = self.pair[pair_rows].T
        utility[indices, a] = np.maximum(utility[indices, a], score)
        utility[indices, b] = np.maximum(utility[indices, b], score)
        return utility

    def _attach(self, rows, ports):
        super()._attach(rows, ports)
        if self.phase_lock:
            delta = self.phase[self.sources[rows, ports]] - self.phase[rows]
            gate = np.cos(delta)
            # Seed the effective coefficient in the observed direction, with
            # a floor on the divisor near quadrature.
            divisor = np.copysign(np.maximum(0.5, np.abs(gate)), gate)
            seed = self.theta[rows, ports + 1] / divisor
            self.theta[rows, ports + 1] = np.clip(seed, -2, 2)

    def _clear_ports(self, rows, ports):
        super()._clear_ports(rows, ports)
        lost = np.any(self.pair[rows] == ports[:, None], axis=1)
        self._clear_product(rows[lost])

    def _clear_product(self, rows):
        self.pair[rows] = -1
        self.theta[rows, -1] = 0
        self.product_cross[rows] = 0
        self.product_power[rows] = 0

    def _mutate(self, mutant):
        score = self.cross[mutant]**2 / (self.power[mutant] + self.rules.epsilon)
        first = np.argmax(score, axis=1)
        self.theta[mutant, 1:] = 0
        self.bond[mutant] = 0
        self.incoming[mutant] = 0
        self._clear_product(mutant)
        self._attach(mutant, first)
        if self.rules.degree == 2:
            score[np.arange(len(mutant)), first] = -np.inf
            second = np.argmax(score, axis=1)
            self._attach(mutant, second)
            self.pair[mutant] = np.column_stack((first, second))

    def _retire(self, rows):
        super()._retire(rows)
        self._clear_product(rows)

    def _copy(self, source, destination):
        super()._copy(source, destination)
        for state in (self.pair, self.product_cross, self.product_power):
            state[destination] = state[source]
