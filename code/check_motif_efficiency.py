"""Check the first-window efficiency exponent using unthinned occupation laws.

Diagonalize each Bloch Hamiltonian, recover each path's unthinned orbital
occupation law by inclusion-exclusion, then independently thin the resulting
cell counts.  NumPy is the only external dependency.
"""
from itertools import product
from math import comb

import numpy as np

from check_visibility_thresholds import projection_and_metric, window_kernel


def occupation_law(kernel):
    """Möbius inversion of inclusion probabilities on the orbital subsets."""
    width = kernel.shape[0]
    weights = np.ones(2**width)
    for mask in range(1, len(weights)):
        occupied = [j for j in range(width) if mask & (1 << j)]
        weights[mask] = np.linalg.det(kernel[np.ix_(occupied, occupied)]).real
    for j in range(width):
        for mask in range(len(weights)):
            if not mask & (1 << j):
                weights[mask] -= weights[mask | (1 << j)]
    assert min(weights) > -1e-13 and abs(sum(weights)-1) < 1e-12
    counts = np.zeros((3,)*(width//2))
    for mask, probability in enumerate(weights):
        cells = tuple(((mask >> j) & 3).bit_count() for j in range(0, width, 2))
        counts[cells] += probability
    return counts


def thin_three(law, p):
    channel = np.zeros((3, 3))
    for count in range(3):
        for seen in range(count+1):
            channel[seen, count] = comb(count, seen)*p**seen*(1-p)**(count-seen)
    return np.einsum("ia,jb,kc,abc->ijk", channel, channel, channel, law)


def components():
    paths, bonds = [], []
    for left in (0, 1):
        right = left+2
        # center, u-bound neighbor, v-bound neighbor
        paths += [[(left, 1), (right, 3), (right, 0)],
                  [(right, 2), (left, 0), (left, 3)]]
        bonds += [[(left, 2), (right, 1)]]
    return paths, bonds


def complete_law_parts(second_hop):
    coeff, _ = projection_and_metric((2, 2), second_hop, 1/3)
    paths, bonds = components()
    groups = paths+bonds
    cells = [cell for group in groups for cell in group]
    assert sorted(cells) == list(product(range(4), repeat=2))
    full = window_kernel(coeff, cells)
    blocks = [window_kernel(coeff, group) for group in groups]
    block_diag = np.zeros_like(full)
    start = 0
    for block in blocks:
        stop = start+len(block)
        block_diag[start:stop, start:stop] = block
        start = stop
    assert np.max(abs(full-block_diag)) < 1e-13
    paths = [occupation_law(block) for block in blocks[:4]]
    assert all(np.allclose(path, paths[0], atol=1e-13, rtol=0) for path in paths)
    singles = [occupation_law(block) for block in blocks[4:]]
    assert np.allclose(singles[0], singles[1], atol=1e-13, rtol=0)
    return paths[0], singles[0]


def check():
    plus, first_bond = complete_law_parts((-2, 1))
    minus, second_bond = complete_law_parts((2, -1))
    assert np.allclose(first_bond, second_bond, atol=1e-13, rtol=0)
    angles = 2*np.pi*np.arange(1024)/1024
    hopping = 1+np.exp(1j*angles)/3
    phase = hopping/abs(hopping)
    alpha = np.mean(phase).real/2
    beta = np.mean(phase*np.exp(-1j*angles)).real/2
    witness = np.zeros((3, 3, 3))
    for i, j in product(range(3), repeat=2):
        witness[2, i, j] = i*j
    for p in (1, 0.7, 0.25, 0.0625):
        path_plus, path_minus = (thin_three(law, p) for law in (plus, minus))
        distance = abs(path_plus-path_minus).sum()/2
        predicted = 2*alpha**2*beta**2*p**4*(2-p)**2
        assert abs(distance-predicted) < 7e-15
        difference = ((path_plus-path_minus)*witness).sum()
        assert abs(difference-alpha**2*beta**2*p**4) < 2e-15
        # Two equal single-bond factors can be integrated out exactly.
        plus4 = path_plus.ravel()
        minus4 = path_minus.ravel()
        for _ in range(3):
            plus4 = np.multiply.outer(plus4, path_plus.ravel()).ravel()
            minus4 = np.multiply.outer(minus4, path_minus.ravel()).ravel()
        full = abs(plus4-minus4).sum()/2
        assert distance-1e-14 <= full <= 4*distance+1e-14
        print(f"p={p:g}: TV(path)={distance:.9g}, TV(full)={full:.9g}, "
              f"TV(full)/p^4={full/p**4:.7g}, witness gap/p^4={difference/p**4:.8g}")


if __name__ == "__main__":
    check()
