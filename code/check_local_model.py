"""Finite-window mixed density moments of a sheared dispersive lattice insulator.

Run with Python 3 and NumPy. Crystal momenta have periods 2*pi; geometry is
reported per unit-area square cell with both orbitals at the same position.
The script uses population covariances, without observation or sampling noise.
"""

import numpy as np


def check_model(size, mass, shear, radii):
    # H = sin(X) sigma_x + sin(Y) sigma_y + (m+cos(X)+cos(Y)) sigma_z.
    # Mixing the two directions by an integer preserves lattice periodicity.
    k = 2 * np.pi * np.arange(size) / size
    kx, ky = np.meshgrid(k, k, indexing="ij")
    x = kx + shear * ky
    y = ky
    sx, cx = np.sin(x), np.cos(x)
    sy, cy = np.sin(y), np.cos(y)
    z = mass + cx + cy
    norm_sq = sx**2 + sy**2 + z**2

    # Occupied-band metric g_xy = (partial_x n).(partial_y n)/4,
    # where n = d / |d| and the derivatives refer to physical kx and ky.
    dkx_d_dot_dky_d = shear + sx * sy
    d_dot_dkx_d = sx * (cx - z)
    d_dot_dky_d = shear * d_dot_dkx_d + sy * (cy - z)
    a_xy = np.mean(dkx_d_dot_dky_d / norm_sq
                   - d_dot_dkx_d * d_dot_dky_d / norm_sq**2) / 4

    # Independent evaluation via LAPACK eigenvectors, using all four entries
    # of the occupied projector before Fourier transformation. Eigenvector
    # phases cancel at each momentum. Wick's identity gives C(r) off site.
    hamiltonian = np.empty((size, size, 2, 2), dtype=complex)
    hamiltonian[..., 0, 0] = z
    hamiltonian[..., 1, 1] = -z
    hamiltonian[..., 0, 1] = sx - 1j * sy
    hamiltonian[..., 1, 0] = sx + 1j * sy
    _, vectors = np.linalg.eigh(hamiltonian)
    occupied = vectors[..., 0]
    projector = occupied[..., :, None] * occupied[..., None, :].conj()
    coeff = np.fft.ifft2(projector, axes=(0, 1))
    square_norm = np.sum(abs(coeff)**2, axis=(-2, -1))
    r = np.rint(np.fft.fftfreq(size) * size).astype(int)
    rx, ry = np.meshgrid(r, r, indexing="ij")
    shell = np.maximum(abs(rx), abs(ry))
    # Multiplication by rx*ry automatically removes the contact term.
    weighted = 0.5 * rx * ry * square_norm
    all_lags = weighted.sum()
    values = []
    for radius in radii:
        visible = shell <= radius
        truncated = weighted[visible].sum()
        outside = ~visible
        # Cauchy-Schwarz on the omitted lags of this discrete Fourier grid.
        # This is not an infinite-volume certified tail bound.
        x_tail = np.sum(rx[outside]**2 * square_norm[outside])
        y_tail = np.sum(ry[outside]**2 * square_norm[outside])
        tail_bound = 0.5 * np.sqrt(x_tail * y_tail)
        assert abs(all_lags - truncated) <= tail_bound + 1e-13
        values.append((truncated, tail_bound))
    return a_xy, all_lags, np.array(values)


def main():
    radii = (0, 1, 2, 4, 8, 16, 24, 32)
    # Odd grids avoid ambiguity of signed distances on a Nyquist shell.
    for mass in (-1.0, -1.8):
        for shear in (-1, 1):
            coarse = check_model(129, mass, shear, radii)
            fine = check_model(257, mass, shear, radii)
            a_xy, all_lags, values = fine
            grid_change = np.max(abs(fine[2][:, 0] - coarse[2][:, 0]))
            # The minimum of |d|^2 is attained at a corner of the square
            # (cos X,cos Y) since the expression is bilinear in them.
            gap = 2 * min(abs(mass + 2), abs(mass), abs(mass - 2))
            print(f"m={mass}, shear={shear:+d}, band gap={gap:.2f}, BZ Axy={a_xy:+.12f}")
            print(f"129 -> 257: BZ change={abs(coarse[0]-a_xy):.3g}, "
                  f"max truncated-moment change={grid_change:.3g}, "
                  f"fine-grid all-lag discrepancy={abs(all_lags-a_xy):.3g}")
            print("radius    T_(radius+1)      absolute error    discrete tail bound")
            for radius, (truncated, bound) in zip(radii, values):
                print(f"{radius:6d}  {truncated:+.12f}  {abs(a_xy-truncated):.6e}"
                      f"      {bound:.6e}")
            assert abs(coarse[0] - a_xy) < 1e-9
            assert grid_change < 1e-9
            assert abs(all_lags - a_xy) < 1e-9
            assert np.sign(a_xy) == shear
            assert abs(values[-1, 0] - a_xy) < abs(values[1, 0] - a_xy)


if __name__ == "__main__":
    main()
