"""Reconstruct the integrated mixed metric from short-distance covariances.

Independent calculations use the Bloch hopping and a periodic fourth-order
finite difference. Only Python's standard library is needed.
"""
import cmath
import math


def check_band(a, reach, sign, grid=4096):
    step = 2 * math.pi / grid
    roots = [cmath.exp(1j * j * step) for j in range(grid)]
    hoppings = [(1 + a*z)**2 / z for z in roots]
    phases = [v/abs(v) for v in hoppings]
    # A separate, two-dimensional Fourier mesh reads both visible diagonals.
    side = 257
    nodes = [cmath.exp(2j*math.pi*j/side) for j in range(side)]
    short = [0j]*4
    for i in range(side):
        row = [0j]*4
        for j in range(side):
            z = nodes[reach*(i+sign*j) % side]
            hopping = (1+a*z)**2/z
            phase = hopping/abs(hopping)
            for index, angle in enumerate((i+j, -i-j, i-j, j-i)):
                row[index] += phase*nodes[(reach*angle) % side]
        short = [total+part for total, part in zip(short, row)]
    c_plus, c_minus = [-sum(abs(v/side**2)**2 for v in short[k:k+2])/4
                       for k in (0, 2)]
    observed = c_minus-c_plus
    inferred = math.copysign(reach**2*(1/math.sqrt(abs(observed))-1)/4, observed)
    covariance = min(c_minus, c_plus)
    derivative = [(phases[(j-2) % grid] - 8*phases[(j-1) % grid]
                   + 8*phases[(j+1) % grid] - phases[(j+2) % grid])/(12*step)
                  for j in range(grid)]
    integrated = sign * reach**2 * math.fsum(abs(u)**2 for u in derivative)/(4*grid)
    expected = sign * reach**2 * (1+a*a)/(4*(1-a*a))
    assert abs(integrated-expected) < 2e-7 * max(1, abs(expected))
    assert abs(inferred-expected) < 2e-12 * max(1, abs(expected))
    assert abs(min(map(abs, hoppings))-(1-a)**2) < 1e-13
    assert abs(max(map(abs, hoppings))-(1+a)**2) < 1e-13
    return covariance, inferred, integrated


if __name__ == "__main__":
    for parameter in (0, 0.25, 0.5, 0.75, 0.85):
        for radius, orientation in ((1, 1), (2, -1)):
            cov, estimate, metric = check_band(parameter, radius, orientation)
            print(f"a={parameter:.2f} R={radius} sign={orientation:+d} "
                  f"C(d)={cov:.9f} recovered={estimate:.9f} integrated={metric:.9f}")
