from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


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


if __name__ == "__main__":
    run_participant_3()
    plot_delay_levels()
