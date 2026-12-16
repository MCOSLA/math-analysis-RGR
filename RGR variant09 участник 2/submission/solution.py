from math import fsum


def midpoint_3d(func, bounds, n):
    if n < 1:
        raise ValueError("n must be positive")
    (x0, x1), (y0, y1), (z0, z1) = bounds
    dx, dy, dz = (x1 - x0) / n, (y1 - y0) / n, (z1 - z0) / n
    xs = [x0 + (i + 0.5) * dx for i in range(n)]
    ys = [y0 + (i + 0.5) * dy for i in range(n)]
    zs = [z0 + (i + 0.5) * dz for i in range(n)]
    return dx * dy * dz * fsum(func(x, y, z) for x in xs for y in ys for z in zs)


def partial(func, point, index, h, central=True):
    if h <= 0:
        raise ValueError("h must be positive")
    right = list(point)
    right[index] += h
    if not central:
        return (func(right) - func(point)) / h
    left = list(point)
    left[index] -= h
    return (func(right) - func(left)) / (2 * h)


def gradient(func, point, h, central=True):
    return [partial(func, point, i, h, central) for i in range(len(point))]


def taylor_delay(s, h, order):
    if not 0 <= h < s:
        raise ValueError("Traffic increase must be in [0, s)")
    ratio = h / s
    return fsum(ratio ** j for j in range(order + 1)) / s
