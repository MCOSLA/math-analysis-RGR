"""Вариант 9. Участник 4: динамика регулятора и оптимизация."""

import numpy as np
from numba import njit

TRAFFIC, MU, MU2 = 810.0, 90.0, 135.0
A_COST = B_COST = 1.0
DAY = 86400.0


def equilibrium(u):
    return u / (1 - u), TRAFFIC / (MU * u)


def decay(u):
    return TRAFFIC * (1 - u)**2 / u


@njit
def euler(u, k, dt, duration, q0, c0):
    path = np.empty((int(round(duration / dt)) + 1, 2))
    path[0] = q0, c0
    for i in range(len(path) - 1):
        q, c = path[i]
        load = q / (1 + q)
        q1 = q + dt * (TRAFFIC - MU * c * load)
        c1 = c + dt * k * c * (load / u - 1)
        if q1 < 0 or c1 <= 0 or not np.isfinite(q1 + c1):
            path[i + 1:] = np.nan
            break
        path[i + 1] = q1, c1
    return path


def cost_pair(c):
    margin = np.array([MU, MU2]) * c - TRAFFIC
    if np.any(margin <= 0):
        return np.inf
    return A_COST * sum(c) + B_COST * sum(TRAFFIC / margin)


def descent(fun, start, steps, h, tol=1e-6, limit=120):
    x = np.array(start, dtype=float)
    history = [x.copy()]
    current = fun(x)
    for i in range(limit):
        grad = np.empty_like(x)
        for j, step in enumerate(h):
            dx = np.zeros_like(x)
            dx[j] = step
            grad[j] = (fun(x + dx) - fun(x - dx)) / (2 * step)
        if not np.all(np.isfinite(grad)) or np.linalg.norm(grad) < tol:
            break
        length = steps(i)
        while length > 1e-10:
            candidate = x - length * grad
            value = fun(candidate)
            if value <= current - 1e-4 * length * (grad @ grad):
                break
            length *= 0.5
        else:
            break
        x, current = candidate, value
        history.append(x.copy())
    return np.array(history)


def day_traffic(dt):
    t = np.arange(round(DAY / dt), dtype=float) * dt
    return TRAFFIC * (1 + 0.2 * np.sin(2 * np.pi * t / DAY)
                      + 0.5 * ((43200 <= t) & (t < 43800)))


@njit
def delayed_cost(u, k, dt, delay_steps, traffic, q, c):
    if not (0 < u < 1 and k > 0):
        return np.inf
    # History is constant for all candidate settings.
    history = np.full(delay_steps + 1, q / (1 + q))
    total = 0.0
    for i in range(len(traffic)):
        load = q / (1 + q)
        history[i % len(history)] = load
        past = history[(i - delay_steps) % len(history)]
        q1 = q + dt * (traffic[i] - MU * c * load)
        c1 = c + dt * k * c * (past / u - 1)
        if q1 < 0 or c1 <= 0 or not np.isfinite(q1 + c1):
            return np.inf
        total += A_COST * (c + c1) + B_COST * (q + q1)
        q, c = q1, c1
    return total / (2 * len(traffic))
