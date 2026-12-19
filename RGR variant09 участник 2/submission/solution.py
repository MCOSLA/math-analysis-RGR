"""Численные методы команды. При импорте расчёты не запускаются."""
from itertools import product
from math import fsum, prod
from numbers import Integral


def _grid(bounds, n, dim):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n должно быть положительным целым")
    if len(bounds) != dim:
        raise ValueError(f"Требуется {dim} пар границ")
    return tuple((a, (b - a) / n) for a, b in bounds)


def _midpoint(func, bounds, n, dim):
    grid = _grid(bounds, n, dim)
    axes = [[a + (i + 0.5) * step for i in range(n)] for a, step in grid]
    cell = prod(step for _, step in grid)
    return cell * fsum(func(*point) for point in product(*axes))


def midpoint_3d(func, bounds, n):
    """Интеграл по коробке из трёх пар границ, n ячеек по каждой оси.

    func(u, v, w) возвращает число и уже содержит |J|.
    Для объёма после замены координат передайте сам |J|.
    """
    return _midpoint(func, bounds, n, 3)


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
