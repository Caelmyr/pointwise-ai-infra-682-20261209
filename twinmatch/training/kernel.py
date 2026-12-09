"""Process a training round and produce exact, auditable tuning alternatives."""

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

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


def _common_denominator(values):
    scale = 1
    for value in values:
        scale = scale * value.denominator // gcd(scale, value.denominator)
    return scale


def against(rows, weights, margin):
    # Every eligible ordered pair of different-origin records belongs to the
    # whole round, independent of how the rows are split into processing
    # batches. All rational inputs are exact, so scale them to one common
    # denominator once and run the complete pair scan in plain integers (no
    # per-operation gcd); convert the accumulated totals back to Fractions only
    # when leaving the hot loop.
    rationals = [margin, *weights]
    for row in rows:
        rationals.extend(row.probe)
        rationals.extend(row.target)
    scale = _common_denominator(rationals)

    def scaled(value):
        return value.numerator * (scale // value.denominator)

    margin_i = scaled(margin)
    weight_i = tuple(scaled(value) for value in weights)
    probes = [tuple(scaled(value) for value in row.probe) for row in rows]
    targets = [tuple(scaled(value) for value in row.target) for row in rows]
    origins = [row.origin for row in rows]

    # Integer probe*target score components, weighted by the channel weight:
    # (w_c * probe_c * target_c) measured in scale**3 units.
    left_component = [
        [weight_i[0] * probe[0] * target[0] for target in targets] for probe in probes
    ]
    right_component = [
        [weight_i[1] * probe[1] * target[1] for target in targets] for probe in probes
    ]

    total = 0
    grad_left = 0
    grad_right = 0
    compared = 0
    acted = 0
    for index in range(len(rows)):
        positive = left_component[index][index] + right_component[index][index]
        probe_left, probe_right = probes[index]
        target_left, target_right = targets[index]
        left_row = left_component[index]
        right_row = right_component[index]
        origin = origins[index]
        for negative_index in range(len(rows)):
            if origin == origins[negative_index]:
                continue
            compared += 1
            # margin - (positive - negative_score), in scale**3 units.
            gap = margin_i * scale * scale - positive + (
                left_row[negative_index] + right_row[negative_index]
            )
            if gap <= 0:
                continue
            acted += 1
            total += gap
            negative_target = targets[negative_index]
            grad_left += probe_left * (negative_target[0] - target_left)
            grad_right += probe_right * (negative_target[1] - target_right)

    # gap values live in scale**3 units; raw gradient corrections in scale**2.
    loss_sum = Fraction(total, scale ** 3)
    gradient_sum = (Fraction(grad_left, scale ** 2), Fraction(grad_right, scale ** 2))
    return ProbeStep(loss_sum, gradient_sum, compared, acted)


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
    sizes = tuple(
        len(values[start:start + order.capacity])
        for start in range(0, len(values), order.capacity)
    )
    # The eligible ordered pairs are intrinsic to the whole round: a row's
    # independent negative comes from every different-origin record in the
    # round, not just its own processing batch. Scanning them once keeps the
    # pair count, loss, gradient and alternatives identical for every legal
    # capacity and ordering while ``sizes`` still reports the true partition.
    result = against(values, weights, order.margin)
    if result.comparisons:
        loss = result.loss / result.comparisons
        gradient = (result.gradient[0] / result.comparisons,
                    result.gradient[1] / result.comparisons)
    else:
        loss, gradient = ZERO, (ZERO, ZERO)
    trial = ProbeStep(loss, gradient, result.comparisons, result.violations)
    variants = [(weights[0] - order.rate * gradient[0], weights[1]),
                (weights[0], weights[1] - order.rate * gradient[1])]
    return Proposal(order, version, weights, trial, tuple(variants), sizes)
