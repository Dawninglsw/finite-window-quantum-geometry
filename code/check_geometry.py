"""Independent checks for cell-resolved density images of a filled dimer band.

Run with Python 3 and its standard library. The lattice constant is one.
The two orbitals at each cell have the same physical position. Each occupied
bond orbital places one particle at one of its two ends.
"""

from cmath import exp
from fractions import Fraction
from itertools import product
from math import ceil, fsum, isclose, log, pi, sqrt
from random import Random


def visible_bonds(width, height, displacement):
    """Enumerate infinite-lattice dimers touching an open rectangular window."""
    dx, dy = displacement
    sites = {(x, y): y * width + x for x in range(width) for y in range(height)}
    starts = set(sites) | {(x - dx, y - dy) for x, y in sites}
    return [(sites.get((x, y)), sites.get((x + dx, y + dy)))
            for x, y in sorted(starts)]


def image_weights(width, height, displacement, p, u=Fraction(1, 2)):
    """Compute the full probability law using integer weights, then normalize."""
    bonds = visible_bonds(width, height, displacement)
    denominator = u.denominator * p.denominator
    left_weight = u.numerator * p.numerator
    right_weight = (u.denominator - u.numerator) * p.numerator
    distribution = {(0,) * (width * height): 1}
    for bond in bonds:
        choices = [(index, weight) for index, weight in zip(bond, (left_weight, right_weight))
                   if index is not None]
        choices.append((None, denominator - sum(weight for _, weight in choices)))
        following = {}
        for counts, weight in distribution.items():
            for endpoint, factor in choices:
                if not factor:
                    continue
                image = list(counts)
                if endpoint is not None:
                    image[endpoint] += 1
                key = tuple(image)
                following[key] = following.get(key, 0) + weight * factor
        distribution = following
    total = denominator ** len(bonds)
    assert sum(distribution.values()) == total
    return {key: Fraction(weight, total) for key, weight in distribution.items()}


def pair_groups(width, height):
    """One representative of each +/- displacement pair with nonzero rx*ry."""
    for dx in range(1, width):
        for dy in range(1 - height, height):
            if dy == 0:
                continue
            pairs = [(y * width + x, (y + dy) * width + x + dx)
                     for x in range(width - dx)
                     for y in range(max(0, -dy), min(height, height - dy))]
            yield dx, dy, pairs


def image_estimate(counts, p, groups):
    """Estimate the visible-lag sum using the known single-particle efficiency.

    The true density is one particle per cell. Each factor therefore has
    detected mean p. Each distinct-cell covariance is attenuated by p^2.
    """
    answer = 0
    for dx, dy, pairs in groups:
        products = sum((counts[a] - p) * (counts[b] - p) for a, b in pairs)
        answer -= dx * dy * products / (len(pairs) * p * p)
    return answer


def numerical_metric(displacement, u):
    """Integrate the occupied spinor's Fubini-Study metric independently."""
    dx, dy = displacement
    step = 1e-5
    n = 8

    def phase_component(kx, ky):
        return exp(1j * (kx * dx + ky * dy)) * sqrt(1 - u)

    result = 0.0
    for ix, iy in product(range(n), repeat=2):
        kx, ky = 2 * pi * ix / n, 2 * pi * iy / n
        b = phase_component(kx, ky)
        bx = (phase_component(kx + step, ky) - phase_component(kx - step, ky)) / (2 * step)
        by = (phase_component(kx, ky + step) - phase_component(kx, ky - step)) / (2 * step)
        result += (bx.conjugate() * by - (bx.conjugate() * b) * (b.conjugate() * by)).real
    return result / n**2


def enumerate_checks(u):
    p = Fraction(3, 4)
    for width, height in [(2, 2), (3, 2)]:
        groups = list(pair_groups(width, height))
        laws = []
        for dy in [1, -1]:
            displacement = (2, dy)
            law = image_weights(width, height, displacement, p, u)
            laws.append(law)
            mean = sum(prob * image_estimate(image, p, groups) for image, prob in law.items())
            expected = u * (1 - u) * 2 * dy if width > 2 else 0
            assert mean == expected
            print(f"window {width}x{height}, d={displacement}, u={u}, exact E[estimate]={mean}")
            metric = numerical_metric(displacement, u)
            assert isclose(metric, u * (1 - u) * 2 * dy, abs_tol=1e-8)
        tv = sum(abs(laws[0].get(key, 0) - laws[1].get(key, 0))
                 for key in laws[0].keys() | laws[1].keys()) / 2
        assert (tv == 0) == (width <= 2)
        print(f"full-image total variation={tv}")
        if tv:
            # For equal priors, the minimum error is (1-TV)/2.
            # Hellinger affinity of independent images multiplies across frames.
            affinity = fsum(sqrt(float(prob * laws[1].get(image, 0)))
                            for image, prob in laws[0].items())
            error_target = 0.05
            necessary = ceil(log(4 * error_target * (1 - error_target))
                             / (2 * log(affinity)))
            sufficient = ceil(log(2 * error_target) / log(affinity))
            print(f"affinity={affinity:.9f}, minimum frames for 5% mean error"
                  f" lies in [{necessary}, {sufficient}]")


def simulation_check():
    width, height, p, frames = 4, 3, 0.75, 30000
    groups = list(pair_groups(width, height))
    rng = Random(20261204)
    for dy in [1, -1]:
        bonds = visible_bonds(width, height, (2, dy))
        total = square_total = 0.0
        for _ in range(frames):
            counts = [0] * (width * height)
            for bond in bonds:
                endpoint = bond[rng.randrange(2)]
                if endpoint is not None and rng.random() < p:
                    counts[endpoint] += 1
            estimate = image_estimate(counts, p, groups)
            total += estimate
            square_total += estimate**2
        mean = total / frames
        se = sqrt((square_total - total * mean) / (frames - 1) / frames)
        print(f"MC {width}x{height}, d=(2,{dy}), frames={frames}, mean={mean:.6f}, SE={se:.6f}")


if __name__ == "__main__":
    enumerate_checks(Fraction(1, 2))
    enumerate_checks(Fraction(1, 3))
    simulation_check()
