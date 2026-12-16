"""Воспроизведение пунктов 3.5.3–3.5.5 и 3.6."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solution import (TRAFFIC, MU, MU2, A_COST, B_COST, decay, equilibrium,
                      euler, cost_pair, descent, day_traffic, delayed_cost)

FIGURES = Path(__file__).with_name("figures")


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / (name + ".pdf"))
    plt.close()


def bisect(predicate, low, high):
    assert not predicate(low) and predicate(high)
    for _ in range(24):
        middle = (low + high) / 2
        if predicate(middle):
            high = middle
        else:
            low = middle
    return high


def euler_experiment():
    u, k = 0.75, 10.0
    q, c = equilibrium(u)
    a = decay(u)
    nu = np.roots([1, a, a*k])
    exact = min(-2*v.real/abs(v)**2 for v in nu)

    def unstable(dt):
        path = euler(u, k, dt, 20, q+1e-5, c)
        return not np.isfinite(path).all() or np.max(abs(path[-1] - [q, c])) > 5e-5

    step = bisect(unstable, 0.95*exact, 1.05*exact)
    print(f"Euler: theoretical limit {exact:.7f} s, numerical {step:.7f} s")
    fig, axes = plt.subplots(2, 1, sharex=True)
    for dt in (0.97*exact, 1.03*exact):
        path = euler(u, k, dt, 4, q+0.001, c)
        for i, label in enumerate(("Queue q", "Resource c")):
            axes[i].plot(np.arange(len(path))*dt, path[:, i], label=f"dt={dt:.5f} s")
            axes[i].set_ylabel(label)
            axes[i].legend()
    axes[-1].set_xlabel("Time, s")
    save("euler")


def flapping_experiment():
    fig, axes = plt.subplots(3, 1, figsize=(7, 7))
    for u, ax in zip((0.6, 0.75, 0.9), axes):
        q, c = equilibrium(u)
        a = decay(u)
        exact = a/4
        thresholds = []
        for dt in (0.01/a, 0.005/a):
            def oscillates(k):
                delta = euler(u, k, dt, 60/a, q, c+0.001)[:, 1] - c
                signs = np.sign(delta[abs(delta) > 1e-12])
                return len(signs) > 1 and np.count_nonzero(np.diff(signs)) >= 2
            thresholds.append(bisect(oscillates, 0.9*exact, 2*exact))
        print(f"Flapping u={u}: k*={exact:.6f}, numerical "
              f"{thresholds[0]:.6f} and {thresholds[1]:.6f}")
        dt = 0.005/a
        for k in (0.95*exact, thresholds[-1], 1.7*exact):
            delta = euler(u, k, dt, 35/a, q, c+0.001)[:, 1] - c
            ax.plot(np.arange(len(delta))*dt, delta, label=f"k={k:.3f}")
        ax.axhline(0, color="grey", linewidth=0.5)
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.set_ylabel(f"c-c*, u={u}")
        ax.legend()
    axes[-1].set_xlabel("Time, s")
    save("flapping")


def gradient_experiment():
    rates = np.array([MU, MU2])
    exact = (TRAFFIC + np.sqrt(B_COST*TRAFFIC*rates/A_COST))/rates
    print(f"Analytical minimum {exact}; cost={cost_pair(exact):.8f}")
    x, y = np.meshgrid(np.linspace(9.2, 20, 110), np.linspace(6.2, 12, 100))
    z = (x+y)*A_COST + B_COST*(TRAFFIC/(MU*x-TRAFFIC) + TRAFFIC/(MU2*y-TRAFFIC))
    plt.contour(x, y, z, levels=np.linspace(cost_pair(exact)+0.01, 42, 16))
    for label, steps in [("Constant", lambda n: 1.0), ("Decreasing", lambda n: 2/(1+0.08*n))]:
        path = descent(cost_pair, (10, 10), steps, (1e-5, 1e-5))
        print(f"{label}: iterations={len(path)-1}, point={path[-1]}, cost={cost_pair(path[-1]):.8f}")
        plt.plot(*path.T, ".-", label=label)
    plt.plot(*exact, "kx", label="Analytical minimum")
    plt.xlabel("c1")
    plt.ylabel("c2")
    plt.legend()
    save("gradient")


def tuning_experiment():
    dt = 0.005
    u0 = np.sqrt(A_COST*TRAFFIC/MU)/(np.sqrt(A_COST*TRAFFIC/MU)+np.sqrt(B_COST))
    k0 = decay(u0)/4
    q, c = equilibrium(u0)
    # Optimize k on a dimensionless scale k/k0 so both coordinates can move.
    traffic = day_traffic(dt)

    def cost(point):
        return delayed_cost(point[0], k0*point[1], dt, 4, traffic, q, c)

    initial = np.array([u0, 1.0])
    path = descent(cost, initial, lambda n: 0.01, (1e-4, 0.02), tol=2e-5, limit=40)
    for label, point in [("Initial", initial), ("Tuned", path[-1])]:
        print(f"{label}: u={point[0]:.7f}, k={k0*point[1]:.7f}, cost={cost(point):.9f}")
    print(f"Tuning iterations: {len(path)-1}")
    # Recheck at half the step, maintaining the same physical delay and initial history.
    del traffic
    finer = day_traffic(dt/2)
    for point in (initial, path[-1]):
        print(f"Half step: {delayed_cost(point[0], k0*point[1], dt/2, 8, finer, q, c):.9f}")
    del finer
    traffic = day_traffic(dt)
    u_values = np.linspace(min(path[:, 0])-0.015, max(path[:, 0])+0.015, 13)
    k_values = np.linspace(min(path[:, 1])-0.25, max(path[:, 1])+0.25, 9)
    z = [[cost((u, k)) for u in u_values] for k in k_values]
    contours = plt.contourf(u_values, k_values*k0, np.ma.masked_invalid(z), levels=15)
    plt.colorbar(contours, label="Mean cost")
    plt.plot(path[:, 0], path[:, 1]*k0, "w.-", label="Descent")
    plt.xlabel("Target load u0")
    plt.ylabel("Gain k, 1/s")
    plt.legend()
    save("tuning")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    euler_experiment()
    flapping_experiment()
    gradient_experiment()
    tuning_experiment()
