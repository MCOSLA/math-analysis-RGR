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
