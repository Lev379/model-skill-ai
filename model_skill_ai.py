#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Вычислительный эксперимент к курсовой работе Атанесяна Л. Г.
 
Версия: 2.0
Дата подготовки: 06.12.2026
Назначение:
  1) расчёт трёх базовых сценариев обучения;
  2) анализ чувствительности параметров модели;
  3) проверка условий достижения целевого навыка;
  4) моделирование постепенного отказа от подсказок (RK4);
  5) проверка численных методов и экспорт результатов.
 
Все численные параметры являются сценарными допущениями, а не оценками
психологических констант или результатами эксперимента на людях.
"""
from __future__ import annotations
 
import csv
import math
import platform
import sys
from pathlib import Path
from typing import Callable
 
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
 
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})
 
# -------------------------- Базовые параметры -----------------------------
S0 = 0.30
ALPHA = 0.20       # скорость формирования навыка, неделя^-1
LAMBDA = 0.03      # коэффициент забывания, неделя^-1
ETA = 0.80         # относительная эффективность обучающей помощи ИИ
T_END = 12.0       # базовый период моделирования, недели
DT = 0.01          # желаемый шаг численного расчёта, недели
 
SCENARIOS: dict[str, tuple[float, float]] = {
    "Самостоятельное обучение": (1.00, 0.00),
    "ИИ в режиме подсказок": (0.65, 1.00),
    "Передача решения ИИ": (0.15, 0.10),
}
 
OUT_DIR = Path(__file__).resolve().parent / "results_model_skill_ai"
 
def write_csv(path: Path, rows: list[list[object]]) -> None:
    """Сохраняет таблицу в CSV с разделителем ';' и кодировкой Excel UTF-8."""
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file, delimiter=";").writerows(rows)
 
def effective_learning(p: float, q: float, eta: float = ETA) -> float:
    """Возвращает L = p + eta*q*(1-p). eta допускается больше 1."""
    for name, value in (("p", p), ("q", q), ("eta", eta)):
        if not math.isfinite(value):
            raise ValueError(f"Параметр {name} должен быть конечным числом")
    if not 0 <= p <= 1:
        raise ValueError("p должен находиться в интервале [0, 1]")
    if not 0 <= q <= 1:
        raise ValueError("q должен находиться в интервале [0, 1]")
    if eta < 0:
        raise ValueError("eta не может быть отрицательным")
    return p + eta * q * (1.0 - p)
 
def exact_solution(
    t: np.ndarray | float,
    s0: float,
    alpha: float,
    lam: float,
    learning: float,
) -> np.ndarray:
    """Аналитическое решение автономной модели при постоянном L."""
    if not 0 <= s0 <= 1:
        raise ValueError("S0 должен находиться в интервале [0, 1]")
    if min(alpha, lam, learning) < 0:
        raise ValueError("alpha, lambda и L должны быть неотрицательными")
    rate = alpha * learning + lam
    times = np.asarray(t, dtype=float)
    if rate == 0:
        return np.full_like(times, s0, dtype=float)
    equilibrium = alpha * learning / rate
    return equilibrium + (s0 - equilibrium) * np.exp(-rate * times)
 
def euler_solution(
    s0: float, alpha: float, lam: float, learning: float,
    t_end: float = T_END, desired_dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Явный метод Эйлера; возвращает фактический равномерный шаг."""
    if t_end <= 0 or desired_dt <= 0:
        raise ValueError("T и шаг расчёта должны быть положительными")
    steps = int(math.ceil(t_end / desired_dt))
    times = np.linspace(0.0, t_end, steps + 1)
    step = float(times[1] - times[0])
    values = np.empty(steps + 1, dtype=float)
    values[0] = s0
    for i in range(steps):
        derivative = alpha * learning * (1.0 - values[i]) - lam * values[i]
        values[i + 1] = values[i] + step * derivative
        if not -1e-10 <= values[i + 1] <= 1.0 + 1e-10:
            raise ArithmeticError("Метод Эйлера вышел за пределы [0, 1]; уменьшите шаг")
    return times, values, step
 
def rk4(
    derivative: Callable[[float, float], float],
    y0: float,
    t_end: float,
    desired_dt: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Универсальная реализация метода Рунге–Кутты четвёртого порядка."""
    if t_end <= 0 or desired_dt <= 0:
        raise ValueError("T и шаг расчёта должны быть положительными")
    steps = int(math.ceil(t_end / desired_dt))
    times = np.linspace(0.0, t_end, steps + 1)
    h = float(times[1] - times[0])
    values = np.empty(steps + 1, dtype=float)
    values[0] = y0
    for i in range(steps):
        t, y = float(times[i]), float(values[i])
        k1 = derivative(t, y)
        k2 = derivative(t + h / 2, y + h * k1 / 2)
        k3 = derivative(t + h / 2, y + h * k2 / 2)
        k4 = derivative(t + h, y + h * k3)
        values[i + 1] = y + h * (k1 + 2*k2 + 2*k3 + k4) / 6
        if not -1e-9 <= values[i + 1] <= 1.0 + 1e-9:
            raise ArithmeticError("RK4 вышел за пределы [0, 1]; проверьте параметры")
    return times, values, h
 
def time_to_target(learning: float, target: float = 0.80) -> float | None:
    """Время достижения target по аналитическому решению; None, если цель недостижима."""
    rate = ALPHA * learning + LAMBDA
    if rate == 0:
        return 0.0 if S0 >= target else None
    equilibrium = ALPHA * learning / rate
    if S0 >= target:
        return 0.0
    if equilibrium <= target:
        return None
    return -math.log((equilibrium - target) / (equilibrium - S0)) / rate
 
def fading_solution(
    p0: float,
    tau: float,
    q: float = 1.0,
    eta: float = ETA,
    t_end: float = T_END,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """RK4 для p(t)=1-(1-p0)*exp(-t/tau), то есть постепенного отказа от ИИ."""
    if not 0 <= p0 <= 1 or tau <= 0:
        raise ValueError("p0 должен быть в [0,1], tau должен быть положительным")
 
    def p_of_t(t: float) -> float:
        return 1.0 - (1.0 - p0) * math.exp(-t / tau)
 
    def derivative(t: float, s: float) -> float:
        p = p_of_t(t)
        learning = effective_learning(p, q, eta)
        return ALPHA * learning * (1.0 - s) - LAMBDA * s
 
    times, values, actual_dt = rk4(derivative, S0, t_end, dt)
    independent_share = np.array([p_of_t(float(t)) for t in times])
    return times, values, independent_share, actual_dt
 
def local_elasticity(parameter: str, base_value: float, base_result: float) -> float:
    """Численная локальная эластичность результата по параметру."""
    h = max(abs(base_value) * 1e-5, 1e-7)
 
    def evaluate(x: float) -> float:
        p, q = 0.65, 1.0
        eta = x if parameter == "eta" else ETA
        alpha = x if parameter == "alpha" else ALPHA
        lam = x if parameter == "lambda" else LAMBDA
        s0 = x if parameter == "S0" else S0
        t = x if parameter == "T" else T_END
        L = effective_learning(p, q, eta)
        return float(exact_solution(t, s0, alpha, lam, L))
 
    derivative = (evaluate(base_value + h) - evaluate(base_value - h)) / (2 * h)
    return derivative * base_value / base_result
 
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    times = np.linspace(0.0, T_END, 301)
    trajectory_rows: list[list[object]] = [["Сценарий", "p", "q", "eta", "L", "S(4)", "S(8)", "S(12)", "S*", "Время до S=0,8"]]
    trajectory_data: dict[str, np.ndarray] = {}
    learning_values: dict[str, float] = {}
 
    # 1. Три базовых сценария.
    for name, (p, q) in SCENARIOS.items():
        learning = effective_learning(p, q)
        values = exact_solution(times, S0, ALPHA, LAMBDA, learning)
        equilibrium = ALPHA * learning / (ALPHA * learning + LAMBDA)
        values_at = exact_solution(np.array([4.0, 8.0, 12.0]), S0, ALPHA, LAMBDA, learning)
        target_time = time_to_target(learning)
        trajectory_data[name] = values
        learning_values[name] = learning
        trajectory_rows.append([
            name, f"{p:.2f}", f"{q:.2f}", f"{ETA:.2f}", f"{learning:.3f}",
            *(f"{v:.6f}" for v in values_at), f"{equilibrium:.6f}",
            "не достигается" if target_time is None else f"{target_time:.3f}",
        ])
    write_csv(OUT_DIR / "scenario_results.csv", trajectory_rows)
 
    plt.figure(figsize=(9, 5.5))
    for name, values in trajectory_data.items():
        plt.plot(times, values, linewidth=2.2, label=name)
    plt.axhline(0.80, linestyle="--", linewidth=1.2, label="Целевой уровень 0,80")
    plt.xlabel("Время, недели")
    plt.ylabel("Уровень самостоятельного навыка S(t)")
    plt.title("Динамика самостоятельного навыка в трёх сценариях")
    plt.xlim(0, T_END)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure1_scenarios.png", dpi=240)
    plt.close()
 
    # 2. Чувствительность к p и q.
    pq_rows: list[list[object]] = [["p", "S(12) при q=0", "S(12) при q=0,5", "S(12) при q=1"]]
    p_grid = np.linspace(0.0, 1.0, 101)
    plt.figure(figsize=(9, 5.5))
    for q in (0.0, 0.5, 1.0):
        terminal = [float(exact_solution(T_END, S0, ALPHA, LAMBDA, effective_learning(float(p), q))) for p in p_grid]
        plt.plot(p_grid, terminal, linewidth=2.2, label=f"q = {q:.1f}")
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        pq_rows.append([f"{p:.2f}", *[
            f"{float(exact_solution(T_END, S0, ALPHA, LAMBDA, effective_learning(p, q))):.6f}"
            for q in (0.0, 0.5, 1.0)
        ]])
    write_csv(OUT_DIR / "sensitivity_p_q.csv", pq_rows)
    plt.xlabel("Доля самостоятельно выполняемых операций p")
    plt.ylabel("Уровень навыка через 12 недель S(12)")
    plt.title("Чувствительность результата к p и q")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend(title="Педагогическая полезность помощи")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure2_sensitivity_p_q.png", dpi=240)
    plt.close()
 
    # 3. Однофакторный анализ чувствительности alpha, lambda, eta, S0, T.
    p_base, q_base = 0.65, 1.0
    L_base = effective_learning(p_base, q_base)
    base_result = float(exact_solution(T_END, S0, ALPHA, LAMBDA, L_base))
    parameter_specs = [
        ("alpha", "α", ALPHA, "1/неделю"),
        ("T", "T", T_END, "недели"),
        ("lambda", "λ", LAMBDA, "1/неделю"),
        ("eta", "η", ETA, "безразмерная"),
        ("S0", "S₀", S0, "безразмерная"),
    ]
    sensitivity_rows: list[list[object]] = [["Параметр", "Базовое значение", "При 0,5×", "При 1,5×", "Локальная эластичность"]]
    elasticity_values: list[tuple[str, float]] = []
    for key, label, base, unit in parameter_specs:
        def calculate(value: float) -> float:
            p, q = p_base, q_base
            eta = value if key == "eta" else ETA
            alpha = value if key == "alpha" else ALPHA
            lam = value if key == "lambda" else LAMBDA
            s0 = value if key == "S0" else S0
            horizon = value if key == "T" else T_END
            return float(exact_solution(horizon, s0, alpha, lam, effective_learning(p, q, eta)))
        half, one_half = calculate(base * 0.5), calculate(base * 1.5)
        elasticity = local_elasticity(key, base, base_result)
        elasticity_values.append((label, elasticity))
        sensitivity_rows.append([label, f"{base:.4f}", f"{half:.6f}", f"{one_half:.6f}", f"{elasticity:+.3f}"])
    write_csv(OUT_DIR / "sensitivity_parameters.csv", sensitivity_rows)
 
    plt.figure(figsize=(8.5, 4.8))
    labels = [x[0] for x in elasticity_values]
    effects = [x[1] for x in elasticity_values]
    bars = plt.barh(labels, effects)
    plt.axvline(0, linewidth=0.8)
    plt.xlabel("Локальная эластичность S(12)")
    plt.title("Чувствительность S(12) к отдельным параметрам")
    plt.grid(axis="x", alpha=0.25)
    plt.xlim(-0.17, 0.30)
    for bar, value in zip(bars, effects):
        if value >= 0:
            plt.text(value + 0.008, bar.get_y() + bar.get_height()/2, f"{value:+.3f}", va="center", ha="left", fontsize=10)
        else:
            plt.text(value / 2, bar.get_y() + bar.get_height()/2, f"{value:+.3f}", va="center", ha="center", color="white", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure3_sensitivity_parameters.png", dpi=240)
    plt.close()
 
    # 4. Дополнительная проверка: eta > 1 допускает продуктивную обучающую поддержку.
    eta_rows: list[list[object]] = [["η", "L", "S(12)", "Разность с самостоятельным сценарием"]]
    self_result = float(exact_solution(T_END, S0, ALPHA, LAMBDA, 1.0))
    for eta in (0.8, 1.0, 1.2, 1.5):
        L = effective_learning(0.65, 1.0, eta)
        result = float(exact_solution(T_END, S0, ALPHA, LAMBDA, L))
        eta_rows.append([f"{eta:.2f}", f"{L:.3f}", f"{result:.6f}", f"{result - self_result:+.6f}"])
    write_csv(OUT_DIR / "sensitivity_eta_above_one.csv", eta_rows)
 
    # 5. Пороговые условия равновесия и время достижения S=0,8.
    target = 0.80
    L_min = LAMBDA * target / (ALPHA * (1.0 - target))
    threshold_rows: list[list[object]] = [["q", "L_min", "Минимальное p для S*≥0,8"]]
    for q in (0.0, 0.5, 1.0):
        eta_q = ETA * q
        p_min = 0.0 if eta_q >= L_min else (L_min - eta_q) / (1.0 - eta_q)
        threshold_rows.append([f"{q:.1f}", f"{L_min:.3f}", f"{p_min:.3f}"])
    write_csv(OUT_DIR / "threshold_conditions.csv", threshold_rows)
 
    # 6. Нетривиальный эксперимент: постепенный отказ от подсказок.
    p0_fade, q_fade = 0.35, 1.0
    fade_rows: list[list[object]] = [["Стратегия", "τ, недели", "p(12)", "S(6)", "S(12)", "S(16)", "Время до S=0,8"]]
    plt.figure(figsize=(9, 5.5))
    t_long = np.linspace(0.0, 16.0, 1601)
    const_L = effective_learning(p0_fade, q_fade)
    const_values = exact_solution(t_long, S0, ALPHA, LAMBDA, const_L)
    plt.plot(t_long, const_values, linestyle="--", linewidth=2.0, label="Постоянная доля самостоятельной работы")
    fade_times_to_targets: dict[float, float | None] = {}
    for tau in (8.0, 4.0, 2.0):
        t, vals, p_vals, actual_dt = fading_solution(p0_fade, tau, q_fade, t_end=16.0)
        plt.plot(t, vals, linewidth=2.0, label=f"Постепенное снижение помощи, τ={tau:.0f}")
        at = [float(vals[int(round(x / actual_dt))]) for x in (6.0, 12.0, 16.0)]
        idx = np.flatnonzero(vals >= target)
        t_target = float(t[idx[0]]) if len(idx) else None
        fade_times_to_targets[tau] = t_target
        fade_rows.append([
            f"Постепенный отказ от ИИ", f"{tau:.1f}", f"{p_vals[int(round(12/actual_dt))]:.6f}",
            f"{at[0]:.6f}", f"{at[1]:.6f}", f"{at[2]:.6f}",
            "не достигается" if t_target is None else f"{t_target:.3f}",
        ])
    self_long = exact_solution(t_long, S0, ALPHA, LAMBDA, 1.0)
    plt.plot(t_long, self_long, linewidth=1.8, label="Полностью самостоятельная практика")
    fade_rows.insert(1, ["Постоянная помощь при p=0,35", "—", f"{p0_fade:.6f}",
                         f"{const_values[int(6/0.01)]:.6f}", f"{const_values[int(12/0.01)]:.6f}",
                         f"{const_values[int(16/0.01)]:.6f}",
                         "не достигается" if time_to_target(const_L) is None else f"{time_to_target(const_L):.3f}"])
    write_csv(OUT_DIR / "fading_experiment.csv", fade_rows)
    plt.axhline(target, linestyle=":", linewidth=1.1, label="Целевой уровень 0,80")
    plt.xlabel("Время, недели")
    plt.ylabel("Уровень самостоятельного навыка S(t)")
    plt.title("Постепенный отказ от подсказок и динамика навыка")
    plt.xlim(0, 16)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure4_fading_support.png", dpi=240)
    plt.close()
 
    # 7. Проверка метода Эйлера для всех базовых сценариев.
    euler_rows: list[list[object]] = [["Сценарий", "Желаемый шаг", "Фактический шаг", "Максимальная абсолютная ошибка"]]
    for name, (p, q) in SCENARIOS.items():
        learning = effective_learning(p, q)
        for desired_step in (0.2, 0.1, 0.05, 0.01):
            te, se, actual_step = euler_solution(S0, ALPHA, LAMBDA, learning, T_END, desired_step)
            exact = exact_solution(te, S0, ALPHA, LAMBDA, learning)
            error = float(np.max(np.abs(se - exact)))
            euler_rows.append([name, f"{desired_step:.3f}", f"{actual_step:.8f}", f"{error:.10f}"])
    write_csv(OUT_DIR / "euler_verification.csv", euler_rows)
 
    # 8. Сравнение RK4 с уточнением шага для неавтономной модели.
    t1, s1, _, h1 = fading_solution(p0_fade, 4.0, q_fade, t_end=16.0, dt=0.02)
    t2, s2, _, h2 = fading_solution(p0_fade, 4.0, q_fade, t_end=16.0, dt=0.01)
    rk_error = float(np.max(np.abs(s1 - s2[::2])))
    write_csv(OUT_DIR / "rk4_step_check.csv", [
        ["Метод", "Шаг 1", "Шаг 2", "Максимальная разность"],
        ["RK4, стратегия постепенного отказа", f"{h1:.5f}", f"{h2:.5f}", f"{rk_error:.12f}"],
    ])
 
    # 9. Автоматические проверки модели и кода.
    assert abs(float(exact_solution(0.0, S0, ALPHA, LAMBDA, 1.0)) - S0) < 1e-12
    for name, (p, q) in SCENARIOS.items():
        L = effective_learning(p, q)
        curve = exact_solution(times, S0, ALPHA, LAMBDA, L)
        eq = ALPHA * L / (ALPHA * L + LAMBDA)
        assert np.all(np.diff(curve) >= -1e-12)  # S0 ниже равновесия для сценариев
        assert np.all((curve >= 0.0) & (curve <= 1.0))
        assert abs(float(exact_solution(1e6, S0, ALPHA, LAMBDA, L)) - eq) < 1e-10
        te, se, _ = euler_solution(S0, ALPHA, LAMBDA, L, T_END, 0.001)
        assert float(np.max(np.abs(se - exact_solution(te, S0, ALPHA, LAMBDA, L)))) < 1e-4
    assert rk_error < 1e-6
 
    versions = (
        f"Дата запуска: 06.12.2026\n"
        f"Python: {sys.version.replace(chr(10), ' ')}\n"
        f"Операционная система: {platform.platform()}\n"
        f"NumPy: {np.__version__}\n"
        f"Matplotlib: {matplotlib.__version__}\n"
        f"Параметры: S0={S0}, alpha={ALPHA}, lambda={LAMBDA}, eta={ETA}, T={T_END}, dt={DT}\n"
        f"Автоматические проверки: успешно пройдены\n"
        f"Максимальная разность RK4 при уточнении шага: {rk_error:.12g}\n"
    )
    (OUT_DIR / "run_info.txt").write_text(versions, encoding="utf-8")
 
    print(versions)
    print("\nТаблица сценариев:")
    for row in trajectory_rows[1:]:
        print(" | ".join(map(str, row)))
    print(f"\nРезультаты и графики сохранены: {OUT_DIR}")
 
if __name__ == "__main__":
    try:
        main()
    except (ValueError, ArithmeticError, OSError, AssertionError) as exc:
        raise SystemExit(f"Ошибка выполнения: {exc}") from exc
