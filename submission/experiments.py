"""Вариант 9. Запуск из PowerShell: python experiments.py."""
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from solution import midpoint_2d, trapezoid_2d, midpoint_3d

A, B, C, ALPHA = 3, 3, 2, np.pi / 4
BOX = ((0, A), (0, B), (0, C))
FIG = Path(__file__).resolve().parent / "figures"
BLUE, RED = "#145780", "#b94923"
MID = "Средние"
METHODS = [(MID, midpoint_2d), ("Трапеции", trapezoid_2d)]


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
            rows.append(" & ".join(map(str, (*row[:3], f"{value:.9f}",
                                            f"{error:.8g}", f"{relative:.7f}" if error else "0"))) + r" \\")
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


if __name__ == "__main__":
    run_participant_1()
