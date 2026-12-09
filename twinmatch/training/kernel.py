"""Process row batches and produce exact, auditable tuning alternatives."""

from dataclasses import dataclass
from fractions import Fraction

from twinmatch.observations import wire


ZERO = Fraction(0)
AXES = ("left", "right")


def score(weights, one, other):
    return sum((w * a * b for w, a, b in zip(weights, one, other)), ZERO)


@dataclass(frozen=True)
class ProbeStep:
    loss: Fraction
    gradient: tuple
    comparisons: int
    violations: int


def against(rows, pool, weights, margin):
    total, left, right = ZERO, ZERO, ZERO
    acted, compared = 0, 0
    for row in rows:
        positive = score(weights, row.probe, row.target)
        for negative in pool:
            if row.origin == negative.origin:
                continue
            compared += 1
            gap = margin - (positive - score(weights, row.probe, negative.target))
            if gap <= 0:
                continue
            acted += 1
            total += gap
            left += row.probe[0] * (negative.target[0] - row.target[0])
            right += row.probe[1] * (negative.target[1] - row.target[1])
    return ProbeStep(total, (left, right), compared, acted)


@dataclass(frozen=True)
class Proposal:
    order: object
    revision: int
    previous: tuple
    trial: ProbeStep
    alternatives: tuple
    batch_sizes: tuple

    def read(self):
        return {"ticket":self.order.key, "from_version":self.revision, "loss":wire(self.trial.loss),
                "gradient":list(map(wire,self.trial.gradient)), "pairs":self.trial.comparisons,
                "violations":self.trial.violations, "batch_sizes":list(self.batch_sizes),
                "alternatives":{axis:list(map(wire,weights)) for axis,weights in zip(AXES,self.alternatives)}}


def train(order, version, weights):
    values = order.rows
    total = ZERO
    gradient = [ZERO, ZERO]
    comparisons = violations = 0
    sizes = []
    for start in range(0, len(values), order.capacity):
        group = values[start:start + order.capacity]
        sizes.append(len(group))
        result = against(group, group, weights, order.margin)
        total += result.loss
        gradient[0] += result.gradient[0]
        gradient[1] += result.gradient[1]
        comparisons += result.comparisons
        violations += result.violations
    if comparisons:
        total /= comparisons
        gradient = [value / comparisons for value in gradient]
    trial = ProbeStep(total, tuple(gradient), comparisons, violations)
    variants = [(weights[0] - order.rate * gradient[0], weights[1]),
                (weights[0], weights[1] - order.rate * gradient[1])]
    return Proposal(order, version, weights, trial, tuple(variants), tuple(sizes))
