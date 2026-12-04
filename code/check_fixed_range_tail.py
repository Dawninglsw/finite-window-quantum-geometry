"""Check the fixed-range diagonal chain using only the Python standard library."""
from cmath import exp
from math import cos, fsum, pi, sqrt


def check(q, grid=2048, max_mode=75):
    angles = [2 * pi * j / grid for j in range(grid)]
    hopping = [exp(1j * x) + q * exp(-1j * x) for x in angles]
    phase = [v / abs(v) for v in hopping]
    # Both signs of the Fourier mode are needed for the off-diagonal block.
    weights = {}
    for m in range(-max_mode, max_mode + 1):
        samples = [u * exp(-1j * m * x) for u, x in zip(phase, angles)]
        cm = complex(fsum(z.real for z in samples), fsum(z.imag for z in samples)) / grid
        weights[m] = m * m * abs(cm) ** 2 / 4
        if m > 0 and m % 2:
            j = (m - 1) // 2
            central = 1.
            for k in range(1, j + 1):
                central *= 1 - 1 / (2 * k)
            assert abs(cm) + 2e-14 >= q ** j * central * sqrt(1 - q*q)
    exact = (1 + q*q) / (4 * (1 - q*q))
    bloch = fsum(((1 - q*q)/(1 + q*q + 2*q*cos(2*x)))**2 for x in angles) / (4*grid)
    assert abs(exact - bloch) < 1e-13
    residual = exact - fsum(weights.values())
    assert abs(residual) < 5e-13
    for length in (5, 9, 13, 17, 21, 25):
        visible = fsum(w for m, w in weights.items() if abs(m) < length)
        missing = fsum(w for m, w in weights.items() if abs(m) >= length)
        assert abs((exact - visible) - missing) < 5e-13
        print(f"{q:.2f}  {length:2d}  {missing:.10g}  {missing/(length*q**length):.8f}")


if __name__ == "__main__":
    print("b/a   L   omitted moment   omitted/(L q^L)")
    for ratio in (0.4, 0.6):
        check(ratio)

