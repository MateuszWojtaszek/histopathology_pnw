"""Type-1 Mamdani fuzzy system (task I2), vectorised over many input vectors.

The steps and operators of the lecture on the Mamdani model:
1. fuzzification: every linguistic variable has trapezoidal / triangular sets whose memberships
   sum to 1 at every point (`Variable` refuses other partitions),
2. firing strength of a rule: minimum over its conditions (AND); a condition that names several
   sets of a variable takes the maximum of their memberships (OR),
3. inference: the output set of a rule is cut at the firing strength (min),
4. aggregation: maximum over the rules,
5. defuzzification: centre of gravity, y* = sum(y mu(y)) / sum(mu(y)) on a grid of the output.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

Points = tuple[float, float, float, float]


def trapezoid(x, points: Points) -> np.ndarray:
    """Membership of the trapezoid a <= b <= c <= d: 0 outside (a, d), 1 on [b, c].

    b = c is a triangle; a = b (c = d) = -inf (inf) is a set with a flat left (right) shoulder.
    """
    a, b, c, d = points
    if not a <= b <= c <= d:
        raise ValueError(f"trapezoid points must not decrease: {points}")
    x = np.asarray(x, dtype=float)
    up = np.ones_like(x) if a == b else np.clip((x - a) / (b - a), 0, 1)
    down = np.ones_like(x) if c == d else np.clip((d - x) / (d - c), 0, 1)
    inside = (x >= a) & (x <= d)
    return np.where(inside, np.minimum(up, down), 0.0)


def partition(knots: Sequence[tuple[float, float]]) -> list[Points]:
    """Sets with the plateaus `knots` = [(b1, c1), (b2, c2), ...], each falling to 0 where the
    next one reaches 1, so that the memberships sum to 1. First and last set have shoulders."""
    out = []
    for i, (b, c) in enumerate(knots):
        a = knots[i - 1][1] if i else -np.inf
        d = knots[i + 1][0] if i + 1 < len(knots) else np.inf
        out.append((a, b if i else -np.inf, c if i + 1 < len(knots) else np.inf, d))
    return out


@dataclass(frozen=True)
class Variable:
    """A linguistic variable: name and {value name: trapezoid points}."""

    name: str
    sets: Mapping[str, Points]

    def __post_init__(self) -> None:
        knots = sorted({p for pts in self.sets.values() for p in pts if np.isfinite(p)})
        mid = [(p + q) / 2 for p, q in pairwise(knots)]
        x = np.array([*knots, *mid])
        total = sum(trapezoid(x, p) for p in self.sets.values())
        if not np.allclose(total, 1):
            raise ValueError(f"{self.name}: memberships do not sum to 1")

    def fuzzify(self, x) -> dict[str, np.ndarray]:
        return {value: trapezoid(x, points) for value, points in self.sets.items()}


@dataclass(frozen=True)
class Rule:
    """IF every (variable is value) of `when` THEN output is `then`."""

    name: str
    when: Mapping[str, str | tuple[str, ...]]
    then: str


@dataclass(frozen=True)
class Mamdani:
    inputs: tuple[Variable, ...]
    output: Variable
    rules: tuple[Rule, ...]
    n_grid: int = 201  # points of the output domain [0, 1]

    def __post_init__(self) -> None:
        values = {v.name: set(v.sets) for v in self.inputs}
        for rule in self.rules:
            for name, value in rule.when.items():
                if not {*((value,) if isinstance(value, str) else value)} <= values[name]:
                    raise ValueError(f"rule {rule.name}: {name} has no value {value}")
            if rule.then not in self.output.sets:
                raise ValueError(f"rule {rule.name}: no output value {rule.then}")

    def firing(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        """(n_rules, n) firing strengths of the input vectors `x` ({variable: n values})."""
        mu = {v.name: v.fuzzify(x[v.name]) for v in self.inputs}
        rows = []
        for rule in self.rules:
            terms = [
                mu[name][value]
                if isinstance(value, str)
                else np.max([mu[name][v] for v in value], axis=0)
                for name, value in rule.when.items()
            ]
            rows.append(np.min(terms, axis=0))
        return np.stack(rows)

    def evaluate(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        """Crisp output (centre of gravity) of every input vector; every vector must fire a rule."""
        firing = self.firing(x)
        y = np.linspace(0, 1, self.n_grid)
        mu = np.zeros((firing.shape[1], self.n_grid))
        for value, points in self.output.sets.items():
            rows = [i for i, r in enumerate(self.rules) if r.then == value]
            if rows:
                strength = firing[rows].max(axis=0)
                mu = np.maximum(mu, np.minimum(strength[:, None], trapezoid(y, points)))
        mass = mu.sum(axis=1)
        if (mass <= 0).any():
            raise ValueError("an input vector fires no rule (missing value or gap in the rules)")
        return mu @ y / mass
