"""Численные методы команды. При импорте расчёты не запускаются."""
import numpy as np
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


def midpoint_2d(func, bounds, n):
    """Сумма значений в центрах ячеек, умноженная на площадь ячейки."""
    return _midpoint(func, bounds, n, 2)


def trapezoid_2d(func, bounds, n):
    """На каждой оси крайние узлы имеют вес 1/2, внутренние — 1."""
    (x, hx), (y, hy) = _grid(bounds, n, 2)
    weights = [0.5] + [1.0] * (n - 1) + [0.5]
    return hx * hy * fsum(
        wi * wj * func(x + i * hx, y + j * hy)
        for i, wi in enumerate(weights) for j, wj in enumerate(weights)
    )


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


def compare_result(label, exact, measured):
    error = abs(measured - exact)
    relative = f"{100 * error / abs(exact):.5e}%" if exact else "не определена"
    print(f"{label}: {exact:.13g} | {measured:.13g} | {error:.5e} | {relative}")


def central_hessian(f, point, steps):
    x = np.asarray(point, dtype=float)
    result = np.empty((2, 2))
    for i, dx in enumerate(np.diag(steps)):
        for j, dy in enumerate(np.diag(steps)):
            result[i, j] = (f(x + dx + dy) - f(x + dx - dy)
                            - f(x - dx + dy) + f(x - dx - dy)) / (4 * steps[i] * steps[j])
    return result


def verify_delay(rate, mu, c, dr, dc, a, b, p):
    s = mu*c - rate
    direction = np.array([1, -mu])
    hessian = 2*np.outer(direction, direction)/s**3
    numeric = central_hessian(lambda x: 1/(mu*x[1]-x[0]), [rate, c], [.009, .0001])
    np.testing.assert_allclose(numeric, hessian, rtol=1e-6)
    compare_result("T_cc", hessian[1, 1], numeric[1, 1])
    print("3.2. Гессиан задержки", hessian, "det =", np.linalg.det(hessian))
    for growth, resource, order in [(s/2, 0, 3), (dr, dc, 2)]:
        exact = 1000/(mu*(c+resource) - (rate+growth))
        ratio = (growth - mu*resource)/s
        print(f"d_lambda={growth}, dc={resource}, точно {exact:.6f} мс")
        for n in range(1, order+1):
            estimate = 1000/s * sum(ratio**j for j in range(n+1))
            error = abs(exact-estimate)
            np.testing.assert_allclose(error/exact, abs(ratio)**(n+1))
            print(f"n={n}: {estimate:.6f} мс, ошибка {error:.6f} мс ({100*error/exact:.4f}%)")
    reserve = b/(p-a/mu)
    traffic = a*reserve**2/(b*mu)
    replicas = (reserve+traffic)/mu
    def gain(x):
        return p*x[0]-a*x[1]-b*x[0]/(mu*x[1]-x[0])
    point = np.array([traffic, replicas])
    steps = [.009, .0001]
    for step in np.diag(steps):
        np.testing.assert_allclose((gain(point+step)-gain(point-step))/(2*np.linalg.norm(step)), 0, atol=1e-7)
    matrix = central_hessian(gain, point, steps)
    np.testing.assert_allclose(np.linalg.det(matrix), -(b*mu/reserve**2)**2, rtol=1e-5)
    compare_result("det H_G", -(b*mu/reserve**2)**2, np.linalg.det(matrix))
    print("3.2.5*. Точка", point, "G =", gain(point), "Гессиан", matrix, "det =", np.linalg.det(matrix))


def verify_controller(rate, mu, target):
    q = target/(1-target)
    c = rate/(mu*target)
    A = rate*(1-target)**2/target
    threshold = A/4
    print(f"3.3. u={target:.7f}, q={q:.7f}, c={c:.7f}, A={A:.7f}, k*={threshold:.7f}")
    for k in [threshold/2, threshold*2]:
        def rhs(x):
            u = x[0]/(1+x[0])
            return np.array([rate-mu*x[1]*u, k*x[1]*(u/target-1)])
        x = np.array([q, c])
        np.testing.assert_allclose(rhs(x), 0, atol=1e-10)
        jac = np.column_stack([(rhs(x+h)-rhs(x-h))/2e-5 for h in np.eye(2)*1e-5])
        roots = np.linalg.eigvals(jac)
        np.testing.assert_allclose(roots**2+A*roots+k*A, 0, atol=1e-5)
        compare_result("trace J", -A, np.trace(jac))
        print(f"k={k:.6f}, корни", roots)


def verify_costs(rate, speeds, c, a, b, total):
    load = rate/np.array(speeds)
    optimal = load+np.sqrt(b*load/a)
    def cost(x):
        return a*x+b*load/(x-load)
    print("3.4. Ресурс", optimal, "затраты", cost(optimal), "исходные", cost(c)[0])
    np.testing.assert_allclose((cost(optimal+1e-5)-cost(optimal-1e-5))/2e-5, 0, atol=1e-8)
    free = total-load.sum()
    allocation = load+free*np.sqrt(load)/np.sqrt(load).sum()
    # Перебор всех допустимых распределений с шагом 0.0001.
    grid = np.arange(load[0]+.0001, total-load[1]-.00005, .0001)
    values = cost(np.array([grid, total-grid]).T).sum(axis=1)
    best = grid[values.argmin()]
    np.testing.assert_allclose(best, allocation[0], atol=.000051, rtol=0)
    print("При ограничении", allocation, "запасы", allocation*speeds-rate,
          "затраты", cost(allocation).sum(), "по сетке", best, values.min())
    compare_result("c1", allocation[0], best)
    compare_result("c2", allocation[1], total-best)
    compare_result("Phi", cost(allocation).sum(), values.min())
    return load[0]/optimal[0]
