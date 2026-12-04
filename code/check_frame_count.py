"""Certify the frame threshold for the equal-prior two-orientation dimer test.

Requires NumPy. NumPy's object arrays store Python integers for all convolutions.
No logarithms, FFTs, or floating-point probabilities enter the bounds.
"""
from fractions import Fraction
from math import lcm

import numpy as np

from check_geometry import image_weights


def nearest_log_bin(ratio, scale):
    """Round scale*log2(ratio) to nearest by exact integer comparisons."""
    # floor(log2(ratio**(2*scale))) determines which side of each half-bin
    # threshold contains the ratio. There are no half-bin ties here.
    a = ratio.numerator ** (2 * scale)
    b = ratio.denominator ** (2 * scale)
    exponent = a.bit_length() - b.bit_length()
    below = a < (b << exponent) if exponent >= 0 else (a << -exponent) < b
    floor_exp = exponent - int(below)
    return (floor_exp + 1) // 2


def common_mass_bins(scale, u):
    p = Fraction(3, 4)
    plus = image_weights(3, 2, (2, 1), p, u)
    minus = image_weights(3, 2, (2, -1), p, u)
    # Any frame outside the intersection identifies the orientation perfectly.
    common = plus.keys() & minus.keys()
    exclusive = 1 - sum(plus[k] for k in common)
    assert exclusive == 1 - sum(minus[k] for k in common) == p**4 * (u * (1 - u))**2
    plus_bins, minus_bins = {}, {}
    grouped = {}
    for image in common:
        ratio = plus[image] / minus[image]
        grouped[ratio] = grouped.get(ratio, 0) + plus[image]
    for ratio, mass in grouped.items():
        index = nearest_log_bin(ratio, scale)
        plus_bins[index] = plus_bins.get(index, 0) + mass
        minus_bins[index] = minus_bins.get(index, 0) + mass / ratio
    assert all(plus_bins[j] == minus_bins[-j] for j in plus_bins)
    denominator = lcm(*(value.denominator for value in plus_bins.values()))
    return {j: int(prob * denominator) for j, prob in plus_bins.items()}, denominator


def error_bounds(weights, total, scale, frames, center):
    """Sum MIN(P,Q) within bins; only bins straddling log-LR zero need a bound."""
    folded = np.minimum(weights, weights[::-1])
    upper_numerator = int(folded.sum())
    correction = 0
    # For bin j>=0, P(path)/Q(path) >= 2^((j-frames/2)/scale).
    # Thus min(P,Q) >= min(1, 2^((j-frames/2)/scale))*Q.
    # Summing paths, Q(bin) >= min(P(bin),Q(bin)). Negative j by reflection.
    # Use 2^-x >= 1-x (x>=0) to keep all subsequent sums rational.
    for j in range(-(frames // 2), frames // 2 + 1):
        correction += max(frames - 2 * abs(j), 0) * folded[center + j]
    upper = Fraction(upper_numerator, 2 * total)
    lower = upper - Fraction(int(correction), 4 * scale * total)
    return lower, upper


def certify(scale, u):
    bins, denominator = common_mass_bins(scale, u)
    half_width = max(abs(j) for j in bins)
    weights = np.array([1], dtype=object)
    total = 1
    previous = None
    for frames in range(1, 100):
        updated = np.zeros(len(weights) + 2 * half_width, dtype=object)
        for j, multiplier in bins.items():
            start = half_width + j
            updated[start:start + len(weights)] += multiplier * weights
        weights = updated
        total *= denominator
        lower, upper = error_bounds(weights, total, scale, frames, frames * half_width)
        target = Fraction(1, 20)
        if upper <= target:
            if previous is None or previous[0] <= target:
                return False
            for n, interval in [(frames - 1, previous), (frames, (lower, upper))]:
                print(f"n={n}, equal-prior optimal error within "
                      f"[{float(interval[0]):.10f}, {float(interval[1]):.10f}] (rounded)")
            print(f"u={u}, smallest n: {frames}; exact rational comparisons at scale={scale}.")
            return True
        previous = (lower, upper)
    return False


if __name__ == "__main__":
    for bias in (Fraction(1, 2), Fraction(1, 3)):
        for resolution in (64, 128, 256, 512, 1024):
            if certify(resolution, bias):
                break
        else:
            raise RuntimeError(f"Could not separate adjacent frame counts for u={bias}.")
