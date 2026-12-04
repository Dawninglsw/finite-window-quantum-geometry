"""Exact small-window check for the detection-efficiency bounds (standard library)."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import isqrt

CELLS = list(product(range(2), repeat=2))
DIM = 2 * len(CELLS)
SIZE = 1 << DIM


def sqrt_fraction(x):
    y = F(isqrt(x.numerator), isqrt(x.denominator))
    assert y * y == x
    return y


def kernel(u):
    """Restrict the Hadamard-rotated diagonal-dimer projector to four cells."""
    matrix = [[F(0) for _ in range(DIM)] for _ in range(DIM)]
    cross = sqrt_fraction(u * (1 - u)) / 2
    for i, (x, y) in enumerate(CELLS):
        for s, t in product(range(2), repeat=2):
            matrix[2*i+s][2*i+t] = F(1, 2) if s == t else u - F(1, 2)
            if (x+1, y+1) in CELLS:
                j = CELLS.index((x+1, y+1))
                matrix[2*i+s][2*j+t] = matrix[2*j+t][2*i+s] = (-1)**t * cross
    return matrix


def determinant(rows):
    a = [row[:] for row in rows]
    value = F(1)
    for i in range(len(a)):
        pivot = next((j for j in range(i, len(a)) if a[j][i]), None)
        if pivot is None:
            return F(0)
        if pivot != i:
            a[i], a[pivot] = a[pivot], a[i]
            value *= -1
        value *= a[i][i]
        for j in range(i+1, len(a)):
            factor = a[j][i] / a[i][i]
            for k in range(i+1, len(a)):
                a[j][k] -= factor * a[i][k]
    return value


def mask_marginals(u):
    """Invert inclusion probabilities, then compute the marginal on each mask."""
    matrix = kernel(u)
    law = []
    for subset in range(SIZE):
        sites = [i for i in range(DIM) if subset >> i & 1]
        law.append(determinant([[matrix[i][j] for j in sites] for i in sites]))
    for i in range(DIM):
        for subset in range(SIZE):
            if not subset >> i & 1:
                law[subset] -= law[subset | (1 << i)]
    assert min(law) >= 0 and sum(law) == 1
    marginals = []
    for mask in range(SIZE):
        mass = defaultdict(F)
        for occupied, weight in enumerate(law):
            mass[occupied & mask] += weight
        # Every isolated selected orbital is a fair coin independent of the rest.
        for i in range(DIM):
            if mask >> i & 1 and all(j == i or not matrix[i][j]
                                      for j in range(DIM) if mask >> j & 1):
                assert all(mass[k] == mass[k ^ (1 << i)] for k in mass)
        marginals.append(mass)
    return marginals


def cell_counts(bits):
    return tuple(((bits >> (2*i)) & 3).bit_count() for i in range(len(CELLS)))


def grouped_law(marginals, p):
    law = defaultdict(F)
    for mask, conditional in enumerate(marginals):
        mask_prob = p**mask.bit_count() * (1-p)**(DIM-mask.bit_count())
        for bits, weight in conditional.items():
            if mask_prob * weight:
                law[cell_counts(bits)] += mask_prob * weight
    return law


def bond_law(u, p):
    """Unrotated independent bonds. Each bond produces at most one detected atom."""
    roots = sorted(set(CELLS) | {(x-1, y-1) for x, y in CELLS})
    law = {(0,) * len(CELLS): F(1)}
    for x, y in roots:
        choices = [(cell, w) for cell, w in [((x, y), p*u), ((x+1, y+1), p*(1-u))]
                   if cell in CELLS]
        nxt = defaultdict(F)
        for counts, weight in law.items():
            missing = 1 - sum(w for _, w in choices)
            if missing:
                nxt[counts] += weight * missing
            for cell, prob in choices:
                key = list(counts)
                key[CELLS.index(cell)] += 1
                nxt[tuple(key)] += weight * prob
        law = nxt
    return law


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2


if __name__ == "__main__":
    u0, u1 = F(1, 10), F(4, 29)
    m0, m1 = mask_marginals(u0), mask_marginals(u1)
    for p in [F(1), F(1, 2), F(1, 5), F(1, 10)]:
        laws = [grouped_law(m, p) for m in (m0, m1)]
        assert all(law == bond_law(u, p) for law, u in zip(laws, (u0, u1)))
        enhanced = sum(p**i.bit_count() * (1-p)**(DIM-i.bit_count()) * tv(a, b)
                       for i, (a, b) in enumerate(zip(m0, m1)))
        ordinary = tv(*laws)
        assert ordinary <= enhanced and enhanced**2 <= 20 * 4 * p*p * (u1-u0)**2/(3*u0)
        # The estimator for L=2,R=1 is the difference of the two diagonal products.
        moments = [sum(prob * ((c[1]*c[2]-c[0]*c[3])/p**2)**k
                       for c, prob in laws[0].items()) for k in (1, 2)]
        assert moments[0] == u0*(1-u0)
        variance = moments[1] - moments[0]**2
        assert variance <= 32/p**2
        print(f"p={str(p):4s} TV(counts)={float(ordinary):.9f} "
              f"TV(mask and bits)={float(enhanced):.9f} p^2 Var={float(p*p*variance):.9f}")
