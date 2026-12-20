"""Вариант 9. Запуск из PowerShell: python experiments.py."""
from math import cos, log, pi, sin
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from solution import (TRAFFIC, MU, MU2, A_COST, B_COST, decay, equilibrium,
                      euler, cost_pair, descent, day_traffic, delayed_cost)
from solution import gradient, partial, taylor_delay, midpoint_2d, trapezoid_2d, midpoint_3d

A, B, C, ALPHA = 3, 3, 2, np.pi / 4
BOX = ((0, A), (0, B), (0, C))
FIG = Path(__file__).resolve().parent / "figures"
BLUE, RED = "#145780", "#b94923"
MID = "Средние"
METHODS = [(MID, midpoint_2d), ("Трапеции", trapezoid_2d)]


def decimal(value, digits=8):
    return f"{value:.{digits}f}".replace(".", ",")


def scientific(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return "$" + mantissa.replace(".", "{,}") + r"\cdot10^{" + str(int(exponent)) + "}$"


def table_row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def square(x, y):
    return x**2 + x*y + y**2


def triangle(xi, eta):
    return 27*(1-xi)*(xi + (1-xi)*eta)


def rotated(u, v, w):
    return u**2 + v**2 + w**2


def domains():
    fig = Figure(figsize=(7, 2.8), layout="constrained")
    for ax, title, vertices in zip(fig.subplots(1, 2), ["Квадрат", "Треугольник"],
                                   [[(0, 0), (A, 0), (A, B), (0, B)],
                                    [(0, 0), (A, 0), (0, B)]]):
        ax.fill(*zip(*vertices), fc="#daedf3", ec=BLUE, lw=2)
        ax.scatter(*zip(*vertices), color=RED, zorder=4)
        ax.set(title=title, xlabel="x", ylabel="y", aspect="equal",
               xticks=range(A+1), yticks=range(B+1), xlim=(-.2, 3.2), ylim=(-.2, 3.2))
        if len(vertices) == 3:
            ax.text(1.45, 1.8, "x + y = 3", rotation=-45, color=BLUE)
    fig.savefig(FIG / "domains.pdf")

    fig = Figure(figsize=(8, 3.8))
    base = np.array([[0, 0], [A, 0], [A, B], [0, B]])
    for i, angle in enumerate([ALPHA, 0]):
        ax = fig.add_subplot(1, 2, i+1, projection="3d")
        c, s = np.cos(angle), np.sin(angle)
        xy = base @ np.array([[c, s], [-s, c]])
        bottom, top = [np.column_stack((xy, np.full(4, z))) for z in (0, C)]
        faces = [bottom, top] + [[bottom[j-1], bottom[j], top[j], top[j-1]]
                                 for j in range(4)]
        ax.add_collection3d(Poly3DCollection(faces, facecolors="#67becb",
                                            edgecolors=BLUE, alpha=.24))
        ax.plot(*np.vstack([top, top[0]]).T, color=RED)
        ax.set_proj_type("ortho")
        ax.auto_scale_xyz(*np.vstack([bottom, top]).T)
        ax.set_box_aspect([*np.ptp(xy, axis=0), C])
        x, y, z = "uvw" if i else "xyz"
        ax.set(xlabel=x, ylabel=y, zlabel=z, zticks=[0, 1, 2],
               title=["Исходная область", "После замены"][i])
        ax.tick_params(labelsize=8, pad=0)
        ax.view_init(24, -60)
    fig.savefig(FIG / "rotation.pdf", bbox_inches="tight", pad_inches=.25)


def series(name, func, bounds, exact, scale, coefficients):
    """Проверяем знаковое отклонение по независимым формулам для квадратных функций."""
    triple = len(bounds) == 3
    fig = Figure(figsize=(7, 2.65), layout="constrained")
    ax = fig.subplots()
    rows = []
    print(name, "exact =", exact)
    methods = [(MID, midpoint_3d)] if triple else METHODS
    for (label, method), coef, color, marker in zip(methods, coefficients,
                                                    (BLUE, RED), ("o", "s")):
        points = []
        for n in ((8, 16, 32, 64) if triple else (4, 8, 16, 32, 64)):
            h = scale / n
            value = method(func, bounds, n)
            error = abs(value - exact)
            relative = error / abs(exact)
            if not np.isclose(value - exact, coef/n**2, atol=1e-12, rtol=0):
                raise ArithmeticError((name, label, n, value))
            if error:
                points.append((h, error))
            row = (label, n, h, value, error, relative)
            print(*row, "steps =", tuple((b-a)/n for a,b in bounds))
            rows.append(table_row(label, n, decimal(h, 6), decimal(value),
                                  scientific(error), scientific(relative)))
        if points:
            ax.loglog(*zip(*points), marker=marker, color=color,
                      label="Средние прямоугольники" if label == MID else label)
    table = [
        r"\begin{tabular}{lrrrrr}\hline",
        r"Метод & $n$ & $h$ & Значение $Q_n$ & Абс. ошибка & Отн. ошибка\\ \hline",
        *rows,
        r"\hline\end{tabular}",
    ]
    (FIG / (name + ".tex")).write_text("\n".join(table) + "\n", encoding="utf-8")
    if ax.lines:
        ax.set_title({"square": "Квадрат", "triangle": "Треугольник", "rotated": "Поворот осей"}[name])
        ax.set(xlabel=f"Шаг h = {scale}/n", ylabel="Абсолютная ошибка")
        ax.grid(True, which="both", alpha=.2)
        ax.legend()
        fig.savefig(FIG / (name + ".pdf"))


def run_participant_1():
    FIG.mkdir(exist_ok=True)
    series("square", square, BOX[:2], 297/4, 3, [-13.5, 27])
    series("triangle", triangle, ((0, 1), (0, 1)), 9, 1, [9/8, -9/4])
    series("rotated", rotated, BOX, 132, 1, [-33])
    series("volume", lambda u, v, w: 1, BOX, 18, 1, [0])
    domains()


N_VALUES = (8, 16, 32, 64)
R, H = 2.0, 4.0
RESOURCE = 10.0
POINT = (TRAFFIC, RESOURCE)
S = MU * RESOURCE - TRAFFIC


def delay(point):
    traffic, resource = point
    return 1.0 / (MU * resource - traffic)


def cylinder(r, theta, z):
    return (1 + r*r + z) * r


def hemisphere(r, theta, phi):
    return r**4 * cos(phi)**2 * sin(phi)


def save(fig, filename):
    fig.savefig(FIG / filename, bbox_inches="tight")
    plt.close(fig)


def draw_domains():
    theta = np.linspace(0, np.pi, 90)
    radius = np.linspace(0, R, 24)
    rr, tt = np.meshgrid(radius, theta)
    xx, yy = rr * np.cos(tt), rr * np.sin(tt)
    fig, ax = plt.subplots(figsize=(6, 4.6), subplot_kw={"projection": "3d"})
    ax.plot_surface(xx, yy, 0*rr, alpha=.24, color="#3c74ad")
    ax.plot_surface(xx, yy, 0*rr+H, alpha=.37, color="#3c74ad")
    a, z = np.meshgrid(theta, np.linspace(0, H, 25))
    ax.plot_surface(R*np.cos(a), R*np.sin(a), z, alpha=.32, color="#3c74ad")
    x, z = np.meshgrid(np.linspace(-R, R, 35), np.linspace(0, H, 25))
    ax.plot_surface(x, 0*x, z, alpha=.15, color="#ffa457")
    ax.plot(R*np.cos(theta), R*np.sin(theta), H+0*theta, color="#124e78")
    ax.plot([0, 0], [0, R], [H, H], color="#124e78", linewidth=2)
    ax.text(0, R/2, H+.13, "R = 2")
    ax.plot([-R, -R], [0, 0], [0, H], color="#a84e10", linewidth=2)
    ax.text(-R, 0, H/2, "H = 4")
    ax.text(R, 0, .35, "y = 0", color="#783b12")
    ax.set(xlabel="x", ylabel="y", zlabel="z", xlim=(-2, 2), ylim=(0, 2), zlim=(0, 4))
    ax.set(xticks=(-2, 0, 2), yticks=(0, 1, 2), zticks=(0, 2, 4))
    ax.set_box_aspect((4, 2, 4))
    ax.view_init(23, -55)
    save(fig, "cylinder.pdf")

    theta = np.linspace(0, 2*np.pi, 90)
    fig, ax = plt.subplots(figsize=(6, 4.6), subplot_kw={"projection": "3d"})
    tt, pp = np.meshgrid(theta, np.linspace(0, np.pi/2, 45))
    ax.plot_surface(R*np.sin(pp)*np.cos(tt), R*np.sin(pp)*np.sin(tt), R*np.cos(pp),
                    alpha=.36, color="#4d937f")
    rr, tt = np.meshgrid(radius, theta)
    ax.plot_surface(rr*np.cos(tt), rr*np.sin(tt), 0*rr, alpha=.25, color="#519780")
    ax.plot(R*np.cos(theta), R*np.sin(theta), 0*theta, color="#216659")
    ax.plot([0, R], [0, 0], [0, 0], color="#bf5219", linewidth=2)
    ax.text(R/2, 0, .13, "R = 2")
    ax.text(-1, -1, .05, "z = 0", color="#185a50")
    ax.set(xlabel="x", ylabel="y", zlabel="z", xlim=(-2, 2), ylim=(-2, 2), zlim=(0, 2))
    ax.set(xticks=(-2, 0, 2), yticks=(-2, 0, 2), zticks=(0, 1, 2))
    ax.set_box_aspect((4, 4, 2))
    ax.view_init(25, -58)
    save(fig, "hemisphere.pdf")


def integral_experiment(name, func, jacobian, bounds, exact, volume):
    rows = []
    print("\n" + name, "exact =", exact, "geometric volume =", volume)
    for n in N_VALUES:
        value = midpoint_3d(func, bounds, n)
        vol = midpoint_3d(jacobian, bounds, n)
        error = abs(value - exact)
        rows.append((n, value, error, error/exact, vol, abs(vol-volume), abs(vol-volume)/volume))
        print(f"n={n:2d}  I={value:.10f}  abs={error:.5e}  rel={error/exact:.5e}  V={vol:.10f}")
    hs = np.array([1/n for n in N_VALUES])
    errors = [row[2] for row in rows]
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    ax.loglog(hs, errors, "o-", label="Средние прямоугольники")
    ax.loglog(hs, errors[0] * (hs/hs[0])**2, "--", label=r"Опорная линия $Ch^2$")
    ax.set_title("Полуцилиндр" if name == "cylinder" else "Полушар")
    ax.set(xlabel=r"Нормированный шаг $h=1/n$", ylabel=r"Абсолютная ошибка $|I_n-I|$")
    ax.grid(which="both", alpha=.28)
    ax.legend()
    save(fig, f"{name}_error.pdf")
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}\hline",
             r"Величина & Метод & $n$ & $h$ & Значение & Абс. ошибка & Отн. ошибка \\ \hline"]
    for n, value, err, rel, vol, verr, vrel in rows:
        lines.append(table_row("$I_n$", MID, n, decimal(1/n, 6), decimal(value),
                               scientific(err), scientific(rel)))
        lines.append(table_row("$V_n$", MID, n, decimal(1/n, 6), decimal(vol),
                               scientific(verr), scientific(vrel)))
    lines.extend([r"\hline", r"\end{tabular}"])
    (FIG / f"{name}_results.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    orders = [log(a/b, 2) for a,b in zip(errors, errors[1:])]
    assert all(1.95 < p < 2.05 for p in orders)
    return rows, orders


def derivative_experiment():
    hs = np.logspace(-16, 0, 321)
    exact = 1 / S**2
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    minima = []
    table = [r"\begin{tabular}{@{}lrrrr@{}}\hline",
             r"Схема & Шаг $h$ & Оценка $T_\lambda$ & Абс. ошибка & Отн. ошибка \\ \hline"]
    for central, label in ((False, "Односторонняя"), (True, "Центральная")):
        errors = np.array([abs(partial(delay, POINT, 0, float(h), central) - exact) for h in hs])
        i = int(np.argmin(errors))
        estimate = partial(delay, POINT, 0, float(hs[i]), central)
        table.append(table_row(label, scientific(hs[i]), decimal(estimate, 16),
                               scientific(errors[i]), scientific(errors[i]/abs(exact))))
        minima.append((hs[i], errors[i]))
        ax.loglog(hs, errors, label=label)
        ax.plot(hs[i], errors[i], "o")
        print(label, f"h_min={hs[i]:.10g}  error_min={errors[i]:.10g}")
    print("Точный градиент:", (exact, -MU*exact))
    print("Численный градиент:", gradient(delay, POINT, 0.001))
    ax.set(xlabel=r"Шаг $h$, запросов/с", ylabel=r"Абс. ошибка производной, $\mathrm{с}^2$")
    ax.grid(which="both", alpha=.25)
    ax.legend()
    ax.set_title("Ошибка производной по трафику")
    save(fig, "derivatives.pdf")
    table.append(r"\hline\end{tabular}")
    (FIG / "derivatives.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    return minima


def forecast_experiment():
    hs = np.linspace(0, 0.999 * S, 501)
    example = S / 2
    exact = delay((TRAFFIC + example, RESOURCE))
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    table = [r"\begin{tabular}{lrrr}\hline",
             r"Порядок & Прогноз, мс & Абс. ошибка, мс & Отн. ошибка, \% \\ \hline"]
    for order in (1, 2, 3):
        value = taylor_delay(S, example, order)
        print(f"Тейлор {order}: T={value:.10f}, ошибка={exact-value:.10f} с")
        table.append(table_row(order, decimal(1000*value, 6),
                               decimal(1000*abs(exact-value), 6),
                               decimal(100*abs(exact-value)/exact, 2)))
        predictions = np.array([taylor_delay(S, float(h), order) for h in hs])
        errors = np.abs(1 / (S - hs) - predictions)
        expected = (hs / S)**(order + 1) / (S - hs)
        assert np.allclose(errors, expected, rtol=1e-8, atol=1e-15)
        ax.semilogy(hs[1:], 1000*errors[1:], label=f"Порядок {order}")
    ax.axvline(example, color=".45", linestyle=":", label=r"$h=s/2$")
    ax.axvline(S, color=".65", linestyle="--", label=r"Граница $h=s$")
    ax.set(xlabel=r"Прирост трафика $h$, запросов/с", ylabel="Абсолютная ошибка, мс")
    ax.grid(which="both", alpha=.28)
    ax.legend()
    table.append(r"\hline\end{tabular}")
    (FIG / "forecast.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    ax.set_title("Ошибка прогноза задержки")
    save(fig, "forecast.pdf")
    assert abs(exact - 1/45) < 1e-14


def run_participant_2():
    FIG.mkdir(exist_ok=True)
    draw_domains()
    cylinder_rows, _ = integral_experiment("cylinder", cylinder, lambda r,t,z: r,
                                    ((0,R), (0,pi), (0,H)), 40*pi, 8*pi)
    hemisphere_rows, _ = integral_experiment("hemisphere", hemisphere, lambda r,t,p: r*r*sin(p),
                                    ((0,R), (0,2*pi), (0,pi/2)), 64*pi/15, 16*pi/3)
    assert max(row[5] for row in cylinder_rows) < 1e-12
    assert hemisphere_rows[-1][5] < hemisphere_rows[0][5]
    derivative_experiment()
    forecast_experiment()


def plot_delay_levels():
    replica_efficiency = 90
    requests_stream = np.linspace(600, 1000, 100)
    delay_levels = [0.005, 0.01, 0.015, 0.02, 0.03]

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for delay_level in delay_levels:
        # Из T = 1 / (μc − λ) выражаем ресурс c при фиксированной задержке.
        c = requests_stream / replica_efficiency + 1 / (replica_efficiency * delay_level)
        ax.plot(requests_stream, c, label=f"{delay_level * 1000:g} мс", linewidth=2)

    ax.scatter(810, 10, color="black", edgecolor="white", s=75, zorder=5,
               label="Рабочая точка (810, 10)")
    ax.set(title="Линии уровня задержки при μ = 90 запросов/с на реплику",
           xlabel="Входящий поток λ, запросов/с",
           ylabel="Вычислительный ресурс c, реплик",
           xlim=(600, 1000))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    figures = Path(__file__).resolve().parent / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "delay_levels.pdf")
    plt.close(fig)


def run_participant_3():
    from solution import verify_delay, verify_controller, verify_costs

    rate, mu, c = 810, 90, 10
    verify_delay(rate, mu, c, 45, 0.2, 1, 1, 0.025)
    for target in (0.6, 0.75, 0.9):
        verify_controller(rate, mu, target)
    target = verify_costs(rate, [mu, 135], c, 1, 1, 18)
    verify_controller(rate, mu, target)


def save_dynamics(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + ".pdf"))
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
        for i, label in enumerate(("Очередь q, запросов", "Ресурс c, реплик")):
            axes[i].plot(np.arange(len(path))*dt, path[:, i], label=f"Δt={dt:.5f} с")
            axes[i].set_ylabel(label)
            axes[i].legend()
    axes[-1].set_xlabel("Время, с")
    axes[0].set_title("Устойчивость явной схемы Эйлера")
    save_dynamics("euler")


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
        ax.set_ylabel(f"c − c*, реплик, u₀={u}")
        ax.legend()
    axes[-1].set_xlabel("Время, с")
    axes[0].set_title("Отклонение ресурса от равновесия")
    save_dynamics("flapping")


def gradient_experiment():
    rates = np.array([MU, MU2])
    exact = (TRAFFIC + np.sqrt(B_COST*TRAFFIC*rates/A_COST))/rates
    print(f"Аналитический минимум {exact}; cost={cost_pair(exact):.8f}")
    x, y = np.meshgrid(np.linspace(9.2, 20, 110), np.linspace(6.2, 12, 100))
    z = (x+y)*A_COST + B_COST*(TRAFFIC/(MU*x-TRAFFIC) + TRAFFIC/(MU2*y-TRAFFIC))
    levels = plt.contour(x, y, z, levels=np.linspace(cost_pair(exact)+0.01, 42, 16))
    plt.colorbar(levels, label="Затраты, усл. ед./с")
    rows = []
    for label, steps in [("Постоянный шаг", lambda n: 1.0), ("Убывающий шаг", lambda n: 1/(1+0.08*n))]:
        path = descent(cost_pair, (10, 10), steps, (1e-5, 1e-5))
        np.testing.assert_allclose(path[-1], exact, atol=2e-6, rtol=0)
        print(f"{label}: iterations={len(path)-1}, point={path[-1]}, cost={cost_pair(path[-1]):.8f}")
        errors = np.abs(path[-1] - exact)
        relative = errors / np.abs(exact) * 100
        rows.append(table_row(label.split()[0], len(path)-1,
                              *(decimal(value) for value in path[-1]),
                              *(scientific(value) for value in errors),
                              *(scientific(value) for value in relative)))
        plt.plot(*path.T, ".-", label=label)
    (FIG / "gradient_results.tex").write_text("\n".join(rows) + "\n" + r"\hline" + "\n", encoding="utf-8")
    plt.plot(*exact, "kx", label="Аналитический минимум")
    plt.xlabel("Ресурс c₁, реплик")
    plt.ylabel("Ресурс c₂, реплик")
    plt.legend()
    plt.title("Минимизация затрат двух звеньев")
    save_dynamics("gradient")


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
    physical_path = path * np.array([1.0, k0])
    fig, (overview, zoom) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    contours = overview.contourf(u_values, k_values*k0, np.ma.masked_invalid(z), levels=15)
    fig.colorbar(contours, ax=overview, label="Средние затраты, усл. ед./с")
    overview.plot(*physical_path.T, "w.-", markersize=3)
    overview.set(xlabel="Целевая загрузка u₀", ylabel="Коэффициент k, 1/с",
                 title="Средние затраты за сутки")

    # Show the true sequence in physical coordinates relative to the starting point.
    delta = (physical_path - physical_path[0]) * np.array([1e4, 1e5])
    zoom.plot(*delta.T, ".-", color=BLUE, markersize=4, label="Итерации")
    zoom.scatter(*delta[0], s=46, color="#168274", edgecolor="white", zorder=4, label="Начало")
    zoom.scatter(*delta[-1], s=49, marker="D", color=RED, edgecolor="white", zorder=4, label="Конец")
    if len(delta) >= 3:
        i = len(delta) // 3
        j = min(len(delta)-1, i + max(1, len(delta)//6))
        zoom.annotate("", xy=delta[j], xytext=delta[i],
                      arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, mutation_scale=14),
                      zorder=5)
    zoom.margins(x=0.09, y=0.12)
    zoom.grid(alpha=0.25)
    zoom.set(xlabel=r"$\Delta u_0 \cdot 10^{4}$",
             ylabel=r"$\Delta k \cdot 10^{5}$, 1/с", title="Траектория крупным планом")
    zoom.legend(loc="upper left")
    fig.savefig(FIG / "tuning.pdf", bbox_inches="tight")
    plt.close(fig)


def run_participant_4():
    FIG.mkdir(exist_ok=True)
    euler_experiment()
    flapping_experiment()
    gradient_experiment()
    tuning_experiment()


if __name__ == "__main__":
    run_participant_1()
    run_participant_2()
    run_participant_3()
    plot_delay_levels()
    run_participant_4()
