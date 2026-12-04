"""Validate fixed-range ambiguities using Bloch diagonalization and a full photo law."""
from itertools import product

import numpy as np


def projection_and_metric(u, v, ratio, grid=191):
    angles = np.arange(grid) * (2 * np.pi / grid)
    x, y = np.meshgrid(angles, angles, indexing="ij")
    hopping = np.exp(1j * (u[0] * x + u[1] * y))
    hopping += ratio * np.exp(1j * (v[0] * x + v[1] * y))
    hamiltonian = np.zeros((grid, grid, 2, 2), dtype=complex)
    hamiltonian[:, :, 0, 1] = hopping
    hamiltonian[:, :, 1, 0] = hopping.conj()
    _, vectors = np.linalg.eigh(hamiltonian)
    lower = vectors[:, :, :, 0]
    projector = lower[:, :, :, None] * lower[:, :, None, :].conj()
    coeff = np.fft.fft2(projector, axes=(0, 1)) / grid**2
    indices = np.rint(np.fft.fftfreq(grid) * grid).astype(int)
    block_norms = np.sum(abs(coeff)**2, axis=(2, 3))
    metric = np.sum(indices[:, None] * indices[None, :] * block_norms) / 2
    return coeff, metric


def window_kernel(coeff, cells):
    return np.block([[coeff[x1-x2, y1-y2] for x2, y2 in cells]
                     for x1, y1 in cells])


def photo_probabilities(kernel, cells):
    # Sample det(I-K+ZK) at three roots per cell. Each cell holds at most two
    # particles, so the multidimensional DFT recovers every image probability.
    count = len(cells)
    roots = np.exp(2j * np.pi * np.arange(3) / 3)
    exponents = np.array(list(product(range(3), repeat=count)))
    values = []
    for start in range(0, len(exponents), 128):
        z = np.repeat(roots[exponents[start:start + 128]], 2, axis=1)
        values.extend(np.linalg.det(np.eye(2 * count) + (z[:, :, None] - 1) * kernel))
    weights = np.fft.fftn(np.reshape(values, [3] * count)) / 3**count
    assert np.max(abs(weights.imag)) < 1e-13
    assert np.min(weights.real) > -1e-13 and abs(weights.real.sum() - 1) < 1e-12
    return weights.real


def full_law_check(radius, offset, ratio, enumerate_images=False):
    length = 2 * radius - offset
    u = (radius, radius)
    v = (-radius, radius - offset)
    first, metric_one = projection_and_metric(u, v, ratio)
    other, metric_two = projection_and_metric(u, tuple(-i for i in v), ratio)
    exact_difference = radius * offset * ratio**2 / (4 * (1 - ratio**2))
    assert abs(metric_one - metric_two - exact_difference) < 1e-10
    cells = list(product(range(length), repeat=2))
    lookup = set(cells)
    swap = {cell for cell in cells if any(
        (cell[0] + sign*v[0], cell[1] + sign*v[1]) in lookup for sign in (-1, 1))}
    permutation = [2*i + (1-orbital if cell in swap else orbital)
                   for i, cell in enumerate(cells) for orbital in (0, 1)]
    small = window_kernel(first, cells)
    reflected = window_kernel(other, cells)
    residual = np.max(abs(small[np.ix_(permutation, permutation)] - reflected))
    assert residual < 1e-12
    print(f"R={radius} k={offset} L={length} s={ratio:g} "
          f"metric difference={metric_one-metric_two:.10g}, kernel residual={residual:.2g}")
    if enumerate_images:
        tv = 0.5 * np.sum(abs(photo_probabilities(small, cells)
                              - photo_probabilities(reflected, cells)))
        assert tv < 1e-11
        print(f"  all {3**len(cells)} image probabilities: TV={tv:.2g}")


def nonzero_covariance_check(radius, ratio):
    d = (radius, radius)
    coeff, metric = projection_and_metric(d, (-radius, -radius), ratio)
    visible_weight = np.sum(abs(coeff[d])**2)
    assert 0 < visible_weight < 0.25
    length = 3*radius
    for i, j in product(range(1 - length, length), repeat=2):
        if (i, j) == (0, 0):
            continue
        flat_cov_magnitude = visible_weight if (i, j) in (d, (-radius, -radius)) else 0
        assert abs(np.sum(abs(coeff[i, j])**2) - flat_cov_magnitude) < 1e-12
    difference = metric - radius**2 * visible_weight
    lower = radius**2 * ratio**2 / (2 * (1-ratio**2))
    assert difference >= lower - 1e-12
    print(f"nonzero covariances through L={length}: metric difference={difference:.10g}, "
          f"lower bound={lower:.10g}")


def first_visible_motif(radius, offset, ratio, efficiency):
    u = (radius, radius)
    v = (-radius, radius - offset)
    negative_v = tuple(-i for i in v)
    cells = [(0, 0), u, negative_v]
    empty = []
    for second_hop in (v, negative_v):
        kernel, _ = projection_and_metric(u, second_hop, ratio)
        empty.append(np.linalg.det(np.eye(6) - efficiency * window_kernel(kernel, cells)).real)
    angles = np.arange(4096) * (2 * np.pi / 4096)
    f = 1 + ratio * np.exp(1j * angles)
    f /= abs(f)
    alpha = abs(np.mean(f)) / 2
    beta = abs(np.mean(f * np.exp(-1j * angles))) / 2
    predicted = (1 - efficiency / 2)**2 * efficiency**4 * alpha**2 * beta**2
    assert abs(empty[0] - empty[1] - predicted) < 1e-14
    print(f"three-cell empty, p={efficiency:g}: {empty[0]:.12g}, {empty[1]:.12g}")


if __name__ == "__main__":
    full_law_check(2, 1, 0.4, enumerate_images=True)
    full_law_check(3, 1, 0.4)
    full_law_check(3, 2, 0.3)
    nonzero_covariance_check(1, 0.4)
    nonzero_covariance_check(2, 0.4)
    first_visible_motif(2, 1, 1/3, 1)
    first_visible_motif(1, 1, 1/3, 0.7)
