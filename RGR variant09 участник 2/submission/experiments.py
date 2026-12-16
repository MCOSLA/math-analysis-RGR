from math import cos, log, pi, sin
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from solution import gradient, midpoint_3d, partial, taylor_delay


FIGURES = Path(__file__).resolve().parent / "figures"
N_VALUES = (8, 16, 32, 64)
R, H = 2.0, 4.0
MU, TRAFFIC, RESOURCE = 90.0, 810.0, 10.0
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
    fig.savefig(FIGURES / filename, bbox_inches="tight")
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
    ax.set(xlabel=r"Нормированный шаг $h=1/n$", ylabel=r"Абсолютная ошибка $|I_n-I|$")
    ax.grid(which="both", alpha=.28)
    ax.legend()
    save(fig, f"{name}_error.pdf")
    lines = [r"\begin{tabular}{r r r r r r r}", r"\hline",
             r"$n$ & $I_n$ & $|I_n-I|$ & $\varepsilon_I$ & $V_n$ & $|V_n-V|$ & $\varepsilon_V$ \\ \hline"]
    for n, value, err, rel, vol, verr, vrel in rows:
        lines.append(f"{n} & {value:.8f} & {err:.2e} & {rel:.2e} & {vol:.8f} & {verr:.2e} & {vrel:.2e}" + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    (FIGURES / f"{name}_results.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    orders = [log(a/b, 2) for a,b in zip(errors, errors[1:])]
    assert all(1.95 < p < 2.05 for p in orders)
    return rows, orders


def derivative_experiment():
    hs = np.logspace(-16, 0, 321)
    exact = 1 / S**2
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    minima = []
    for central, label in ((False, "Односторонняя"), (True, "Центральная")):
        errors = np.array([abs(partial(delay, POINT, 0, float(h), central) - exact) for h in hs])
        i = int(np.argmin(errors))
        minima.append((hs[i], errors[i]))
        ax.loglog(hs, errors, label=label)
        ax.plot(hs[i], errors[i], "o")
        print(label, f"h_min={hs[i]:.10g}  error_min={errors[i]:.10g}")
    print("Точный градиент:", (exact, -MU*exact))
    print("Численный градиент:", gradient(delay, POINT, 0.001))
    ax.set(xlabel=r"Шаг $h$, запросов/с", ylabel=r"Абс. ошибка производной, $\mathrm{с}^2$")
    ax.grid(which="both", alpha=.25)
    ax.legend()
    save(fig, "derivatives.pdf")
    return minima


def forecast_experiment():
    hs = np.linspace(0, 0.999 * S, 501)
    example = S / 2
    exact = delay((TRAFFIC + example, RESOURCE))
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    for order in (1, 2, 3):
        value = taylor_delay(S, example, order)
        print(f"Тейлор {order}: T={value:.10f}, ошибка={exact-value:.10f} с")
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
    save(fig, "forecast.pdf")
    assert abs(exact - 1/45) < 1e-14


def run_participant_2():
    FIGURES.mkdir(exist_ok=True)
    draw_domains()
    cylinder_rows, _ = integral_experiment("cylinder", cylinder, lambda r,t,z: r,
                                    ((0,R), (0,pi), (0,H)), 40*pi, 8*pi)
    hemisphere_rows, _ = integral_experiment("hemisphere", hemisphere, lambda r,t,p: r*r*sin(p),
                                    ((0,R), (0,2*pi), (0,pi/2)), 64*pi/15, 16*pi/3)
    assert max(row[5] for row in cylinder_rows) < 1e-12
    assert hemisphere_rows[-1][5] < hemisphere_rows[0][5]
    derivative_experiment()
    forecast_experiment()


if __name__ == "__main__":
    run_participant_2()
