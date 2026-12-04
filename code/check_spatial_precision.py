"""Exact variance of the raw-count R=1 estimator for diagonal dimers.

Compare a local moment calculation with enumeration of an entire small
image. No sampling or external libraries are needed.
"""

from fractions import Fraction
from itertools import product
from math import sqrt

from check_geometry import image_weights, pair_groups


ORIGIN = (0, 0)
DIMER = (1, 1)
LAGS = ((1, -1), (1, 1))
P = Fraction(3, 4)
U = Fraction(1, 3)


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def count_moment(cells):
    """Expand each detected count into the two dimers incident on its cell."""
    total = Fraction()
    for ends in product((0, 1), repeat=len(cells)):
        required = {}
        for cell, end in zip(cells, ends):
            bond = sub(cell, DIMER) if end else cell
            if bond in required and required[bond] != end:
                break
            required[bond] = end
        else:
            probability = Fraction(1)
            for end in required.values():
                probability *= P * (1 - U if end else U)
            total += probability
    return total


def placements(size, cells):
    """Number of translations placing every listed cell inside the window."""
    nx, ny = (max(0, size - max(coords) + min(coords)) for coords in zip(*cells))
    return nx * ny


def exact_variance(size):
    total = Fraction()
    for r, s in product(LAGS, repeat=2):
        # Two pair scores can share a dimer only if some endpoints coincide
        # or are separated by plus or minus its displacement.
        offsets = {add(sub(i, j), delta)
                   for i in (ORIGIN, r) for j in (ORIGIN, s)
                   for delta in (ORIGIN, DIMER, sub(ORIGIN, DIMER))}
        mean_product = count_moment((ORIGIN, r)) * count_moment((ORIGIN, s))
        normalization = P**4 * placements(size, (ORIGIN, r)) * placements(size, (ORIGIN, s))
        for offset in offsets:
            cells = ORIGIN, r, offset, add(offset, s)
            covariance = count_moment(cells) - mean_product
            total += r[1] * s[1] * covariance * placements(size, cells) / normalization
    return total


def direct_mean_variance(size):
    law = image_weights(size, size, DIMER, P, U)
    groups = [(dy, pairs) for dx, dy, pairs in pair_groups(size, size)
              if dx == 1 and abs(dy) == 1]
    mean = square = Fraction()
    for counts, probability in law.items():
        score = -sum(dy * Fraction(sum(counts[i] * counts[j] for i, j in pairs), len(pairs))
                     for dy, pairs in groups) / P**2
        mean += probability * score
        square += probability * score**2
    return mean, square - mean**2


if __name__ == "__main__":
    for size in (2, 3):
        mean, var = direct_mean_variance(size)
        assert mean == U * (1 - U)
        assert var == exact_variance(size)
        print(f"full {size}x{size} image law: mean={mean}, variance={var}")
    for size in (2, 4, 8, 16, 32, 64):
        variance = exact_variance(size)
        # Both lags have (size-1)^2 available pairs.
        proxy_squared = (4 / P**2)**2 * Fraction(2, (size - 1)**2)
        assert 0 < variance <= proxy_squared
        print(f"L={size:2}  SD={sqrt(variance):.7f}  L*SD={size*sqrt(variance):.7f}")
