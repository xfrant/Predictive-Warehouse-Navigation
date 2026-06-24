"программа построения графиков для анализа производительности робота"
from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SIMULATOR_FILE = "warehouse_navigation_sim_v45.py"
OUTPUT_DIR = Path("analysis_plots_v45_output")


USE_FAST_ANALYSIS_MODE = False

# Дополнительные операции цикла для расчета производительности, с.
PALLET_PICK_TIME_S = 20.0
PALLET_PLACE_TIME_S = 20.0
AUXILIARY_TIME_S = 20.0

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 10

Point = Tuple[float, float]


def load_simulator():
    """Загружает финальный файл симуляции как модуль без запуска main()."""
    base_dir = Path(__file__).resolve().parent
    simulator_path = base_dir / SIMULATOR_FILE
    if not simulator_path.exists():
        raise FileNotFoundError(
            f"Не найден {SIMULATOR_FILE}. Положи analysis_plots_v45.py в одну папку "
            "с финальной программой или измени SIMULATOR_FILE."
        )

    spec = importlib.util.spec_from_file_location("warehouse_navigation_sim_v45", simulator_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить модуль: {simulator_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, simulator_path


def make_dynamic_obstacles(sim) -> List[object]:
    """Создает тот же список динамических препятствий, что и в warehouse_navigation_sim_v45.py."""
    return [
        # Центральная вертикальная траектория: два объекта снизу вверх.
        sim.DynamicObstacle(
            start_x=80.0, start_y=8.0, end_x=80.0, end_y=132.0,
            speed=2.2, radius=1.5, start_time=4.0,
            waypoints=[(80.0, 8.0), (80.0, 50.0), (80.0, 90.0), (80.0, 132.0)],
            speed_amplitude=0.10, speed_period=7.0, speed_phase=0.0,
        ),
        sim.DynamicObstacle(
            start_x=80.0, start_y=8.0, end_x=80.0, end_y=132.0,
            speed=2.15, radius=1.5, start_time=15.0,
            waypoints=[(80.0, 8.0), (80.0, 50.0), (80.0, 90.0), (80.0, 132.0)],
            speed_amplitude=0.10, speed_period=8.0, speed_phase=1.4,
        ),

        # Нижний горизонтальный проход: два объекта движутся слева направо.
        sim.DynamicObstacle(
            start_x=8.0, start_y=50.5, end_x=150.0, end_y=50.5,
            speed=2.7, radius=1.5, start_time=0.0,
            waypoints=[(8.0, 50.5), (80.0, 50.5), (150.0, 50.5)],
            speed_amplitude=0.08, speed_period=6.5, speed_phase=1.2,
        ),
        sim.DynamicObstacle(
            start_x=8.0, start_y=50.5, end_x=150.0, end_y=50.5,
            speed=2.7, radius=1.5, start_time=11.0,
            waypoints=[(8.0, 50.5), (80.0, 50.5), (150.0, 50.5)],
            speed_amplitude=0.08, speed_period=6.0, speed_phase=2.0,
        ),

        # Правый боковой проход: один объект снизу вверх.
        sim.DynamicObstacle(
            start_x=147.0, start_y=8.0, end_x=147.0, end_y=132.0,
            speed=2.2, radius=1.5, start_time=12.0,
            waypoints=[(147.0, 8.0), (147.0, 50.0), (147.0, 90.0), (147.0, 132.0)],
            speed_amplitude=0.10, speed_period=8.0, speed_phase=2.1,
        ),

        # Верхний горизонтальный проход: два объекта справа налево.
        sim.DynamicObstacle(
            start_x=150.0, start_y=89.5, end_x=8.0, end_y=89.5,
            speed=2.2, radius=1.5, start_time=5.0,
            waypoints=[(150.0, 89.5), (144.0, 89.5), (90.0, 89.5), (8.0, 89.5)],
            speed_amplitude=0.08, speed_period=5.5, speed_phase=0.7,
        ),
        sim.DynamicObstacle(
            start_x=150.0, start_y=89.5, end_x=8.0, end_y=89.5,
            speed=2.1, radius=1.5, start_time=14.0,
            waypoints=[(150.0, 89.5), (144.0, 89.5), (90.0, 89.5), (8.0, 89.5)],
            speed_amplitude=0.08, speed_period=6.0, speed_phase=2.4,
        ),

        # Левый боковой проход: два объекта сверху вниз.
        sim.DynamicObstacle(
            start_x=13.0, start_y=132.0, end_x=13.0, end_y=8.0,
            speed=2.1, radius=1.5, start_time=19.0,
            waypoints=[(13.0, 132.0), (13.0, 90.0), (13.0, 50.0), (13.0, 8.0)],
            speed_amplitude=0.10, speed_period=9.0, speed_phase=2.8,
        ),
        sim.DynamicObstacle(
            start_x=13.0, start_y=132.0, end_x=13.0, end_y=8.0,
            speed=2.0, radius=1.5, start_time=36.0,
            waypoints=[(13.0, 132.0), (13.0, 90.0), (13.0, 50.0), (13.0, 8.0)],
            speed_amplitude=0.10, speed_period=9.5, speed_phase=1.1,
        ),
    ]


def build_scenario(sim) -> Dict[str, object]:
    """Собирает карту, маршрут, препятствия, модель робота и модель датчиков."""
    warehouse_map = sim.WarehouseMap.create()
    planner = sim.AStarPlanner(warehouse_map, obstacle_clearance=sim.GLOBAL_PATH_CLEARANCE_CELLS)

    start = sim.START_POINT
    goal = sim.GOAL_POINT

    raw_path = planner.plan(start, goal)
    if raw_path is None:
        raise RuntimeError("Маршрут A* не найден")

    simplified_path = sim.simplify_grid_path(
        raw_path,
        warehouse_map,
        clearance=sim.GLOBAL_PATH_CLEARANCE_CELLS,
    )
    path = sim.densify_path(simplified_path, spacing=1.0)

    if not sim.is_continuous_path_safe(path, warehouse_map, clearance=sim.GLOBAL_PATH_CLEARANCE_CELLS):
        raise RuntimeError("Маршрут проходит слишком близко к стеллажам")

    obstacles = make_dynamic_obstacles(sim)
    robot_geometry = sim.RobotGeometry(length=9.935, width=4.0)
    sensor_model = sim.SensorModel(
        lidar_range=42.0,
        lidar_fov_angle=math.radians(85.0),
        lidar_yaw=math.radians(22.0),
        camera_range=60.0,
        camera_fov_angle=math.radians(110.0),
        camera_yaw=math.radians(90.0),
        near_field_margin=14.0,
        x_offset=robot_geometry.length / 2.0 + 0.5,
        y_offset=robot_geometry.width / 2.0 + 0.2,
    )

    return {
        "warehouse_map": warehouse_map,
        "start": start,
        "goal": goal,
        "raw_path": raw_path,
        "simplified_path": simplified_path,
        "path": path,
        "obstacles": obstacles,
        "robot_geometry": robot_geometry,
        "sensor_model": sensor_model,
    }


def run_experiment(sim, scenario: Dict[str, object]) -> Tuple[object, object, object, object]:
    """Запускает реактивный и предиктивный алгоритмы с параметрами финальной программы."""
    path = scenario["path"]
    obstacles = scenario["obstacles"]
    warehouse_map = scenario["warehouse_map"]
    robot_geometry = scenario["robot_geometry"]
    sensor_model = scenario["sensor_model"]

    print("Запуск реактивного алгоритма...", flush=True)
    reactive_follower = sim.ReactiveStopFollower(
        path=path,
        obstacles=obstacles,
        robot_geometry=robot_geometry,
        sensor_model=sensor_model,
        warehouse_map=warehouse_map,
        static_safety_margin=sim.STATIC_SAFETY_MARGIN_CELLS,
        linear_speed=sim.MODEL_SPEED_LIMIT_CELLS,
        safety_margin=2.2,
    )
    reactive_result = reactive_follower.simulate(max_time=150.0)

    print("Запуск предиктивного алгоритма...", flush=True)
    if USE_FAST_ANALYSIS_MODE:
        prediction_time = 1.0
        v_samples = 2
        omega_samples = 3
    else:
        prediction_time = 3.0
        v_samples = 5
        omega_samples = 9

    predictive_follower = sim.PredictiveDWAFollower(
        warehouse_map=warehouse_map,
        path=path,
        obstacles=obstacles,
        robot_geometry=robot_geometry,
        sensor_model=sensor_model,
        max_speed=sim.MODEL_SPEED_LIMIT_CELLS,
        max_accel=4.2,
        safety_margin=6.0,
        hard_collision_margin=3.0,
        static_safety_margin=sim.STATIC_SAFETY_MARGIN_CELLS,
        prediction_time=prediction_time,
        v_samples=v_samples,
        omega_samples=omega_samples,
        obstacle_memory_time=10.0,
    )
    predictive_result = predictive_follower.simulate(max_time=150.0)
    print("Расчет алгоритмов завершен.", flush=True)

    return reactive_follower, reactive_result, predictive_follower, predictive_result


def result_metrics(result, resolution: float) -> Dict[str, float]:
    path_length_m = result.path_length * resolution
    average_speed_ms = path_length_m / result.total_time if result.total_time > 0 else 0.0
    min_clearance_m = result.min_obstacle_distance * resolution
    auxiliary_time = PALLET_PICK_TIME_S + PALLET_PLACE_TIME_S + AUXILIARY_TIME_S
    cycle_time = result.total_time + auxiliary_time
    productivity = 3600.0 / cycle_time if cycle_time > 0 else 0.0

    return {
        "goal_reached": float(result.reached_goal),
        "movement_time_s": result.total_time,
        "path_length_cells": result.path_length,
        "path_length_m": path_length_m,
        "average_speed_m_s": average_speed_ms,
        "stops_count": float(result.stops_count),
        "stop_time_s": result.stop_time,
        "min_clearance_cells": result.min_obstacle_distance,
        "min_clearance_m": min_clearance_m,
        "cycle_time_s": cycle_time,
        "productivity_pallets_h": productivity,
    }


def clearance_profile(result, obstacles, robot_geometry, resolution: float, dt: float) -> Tuple[List[float], List[float]]:
    """Возвращает профиль минимального зазора до активных динамических препятствий."""
    times: List[float] = []
    clearances_m: List[float] = []

    for index, state in enumerate(result.trajectory):
        t = index * dt
        min_clearance = float("inf")
        for obstacle in obstacles:
            if not obstacle.is_active(t):
                continue
            ox, oy = obstacle.position_at(t)
            clearance = robot_geometry.point_clearance(state, ox, oy) - obstacle.radius
            min_clearance = min(min_clearance, clearance)

        times.append(t)
        clearances_m.append(np.nan if math.isinf(min_clearance) else min_clearance * resolution)

    return times, clearances_m


def trajectory_rows(result, resolution: float, dt: float) -> List[Dict[str, float]]:
    rows = []
    for index, state in enumerate(result.trajectory):
        rows.append({
            "time_s": index * dt,
            "x_cells": state.x,
            "y_cells": state.y,
            "x_m": state.x * resolution,
            "y_m": state.y * resolution,
            "theta_rad": state.theta,
            "v_cells_s": state.v,
            "v_m_s": state.v * resolution,
            "omega_rad_s": state.omega,
        })
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def save_metric_bar(filename: str, title: str, ylabel: str, values: Dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    labels = list(values.keys())
    y = [values[label] for label in labels]
    bars = ax.bar(labels, y)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close(fig)


def save_metrics_summary(reactive_metrics: Dict[str, float], predictive_metrics: Dict[str, float]) -> None:
    names = [
        "Время\nдвижения",
        "Длина\nтраектории",
        "Средняя\nскорость",
        "Время\nостановок",
        "Мин.\nзазор",
        "Произв-ть",
    ]
    reactive_values = [
        reactive_metrics["movement_time_s"],
        reactive_metrics["path_length_m"],
        reactive_metrics["average_speed_m_s"],
        reactive_metrics["stop_time_s"],
        reactive_metrics["min_clearance_m"],
        reactive_metrics["productivity_pallets_h"],
    ]
    predictive_values = [
        predictive_metrics["movement_time_s"],
        predictive_metrics["path_length_m"],
        predictive_metrics["average_speed_m_s"],
        predictive_metrics["stop_time_s"],
        predictive_metrics["min_clearance_m"],
        predictive_metrics["productivity_pallets_h"],
    ]

    # Нормализация к значению реактивного алгоритма нужна только для общей сводной
    # диаграммы, потому что метрики имеют разные единицы измерения.
    reactive_norm = [100.0 for _ in reactive_values]
    predictive_norm = []
    for reactive, predictive in zip(reactive_values, predictive_values):
        if abs(reactive) < 1e-9:
            predictive_norm.append(0.0 if abs(predictive) < 1e-9 else 100.0)
        else:
            predictive_norm.append(100.0 * predictive / reactive)

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x - width / 2, reactive_norm, width, label="Реактивный алгоритм")
    ax.bar(x + width / 2, predictive_norm, width, label="Предиктивный алгоритм")
    ax.set_title("Сводное сравнение метрик, реактивный алгоритм = 100 %")
    ax.set_ylabel("Относительное значение, %")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_summary.png", dpi=300)
    plt.close(fig)


def save_speed_profiles(reactive_result, predictive_result, resolution: float, dt: float) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    tr = [i * dt for i in range(len(reactive_result.trajectory))]
    tp = [i * dt for i in range(len(predictive_result.trajectory))]
    vr = [state.v * resolution for state in reactive_result.trajectory]
    vp = [state.v * resolution for state in predictive_result.trajectory]

    ax.plot(tr, vr, label="Реактивный алгоритм", linewidth=2)
    ax.plot(tp, vp, label="Предиктивный алгоритм", linewidth=2)
    ax.set_title("Профиль скорости робота")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Скорость, м/с")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "speed_profiles.png", dpi=300)
    plt.close(fig)


def save_clearance_profiles(reactive_result, predictive_result, obstacles, robot_geometry, resolution: float, dt: float) -> None:
    tr, cr = clearance_profile(reactive_result, obstacles, robot_geometry, resolution, dt)
    tp, cp = clearance_profile(predictive_result, obstacles, robot_geometry, resolution, dt)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(tr, cr, label="Реактивный алгоритм", linewidth=2)
    ax.plot(tp, cp, label="Предиктивный алгоритм", linewidth=2)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_title("Профиль минимального зазора до динамических препятствий")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Зазор, м")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "clearance_profiles.png", dpi=300)
    plt.close(fig)


def save_trajectory_map(sim, scenario, reactive_result, predictive_result) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    sim.draw_static_scene(
        ax,
        scenario["warehouse_map"],
        scenario["path"],
        scenario["start"],
        scenario["goal"],
        scenario["obstacles"],
        shipping_zone=None,
    )
    ax.plot(
        [state.x for state in reactive_result.trajectory],
        [state.y for state in reactive_result.trajectory],
        linewidth=2,
        linestyle="--",
        label="Реактивный алгоритм",
    )
    ax.plot(
        [state.x for state in predictive_result.trajectory],
        [state.y for state in predictive_result.trajectory],
        linewidth=2,
        linestyle="-.",
        label="Предиктивный алгоритм",
    )
    ax.set_title("Траектории движения робота в расчетной складской среде")
    ax.set_xlabel("x, ячейки")
    ax.set_ylabel("y, ячейки")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    fig.tight_layout(rect=[0.0, 0.0, 0.78, 1.0])
    fig.savefig(OUTPUT_DIR / "trajectory_map.png", dpi=300)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sim, simulator_path = load_simulator()
    scenario = build_scenario(sim)
    reactive_follower, reactive_result, predictive_follower, predictive_result = run_experiment(sim, scenario)

    resolution = scenario["warehouse_map"].resolution
    dt = reactive_follower.dt

    reactive_metrics = result_metrics(reactive_result, resolution)
    predictive_metrics = result_metrics(predictive_result, resolution)

    metrics_rows = []
    for algorithm, metrics in [
        ("Реактивный алгоритм", reactive_metrics),
        ("Предиктивный алгоритм", predictive_metrics),
    ]:
        row = {"algorithm": algorithm}
        row.update(metrics)
        metrics_rows.append(row)
    write_csv(OUTPUT_DIR / "summary_metrics.csv", metrics_rows)
    write_csv(OUTPUT_DIR / "trajectory_reactive.csv", trajectory_rows(reactive_result, resolution, dt))
    write_csv(OUTPUT_DIR / "trajectory_predictive.csv", trajectory_rows(predictive_result, resolution, dt))

    save_metric_bar(
        "movement_time.png",
        "Время движения до цели",
        "Время, с",
        {
            "Реактивный": reactive_metrics["movement_time_s"],
            "Предиктивный": predictive_metrics["movement_time_s"],
        },
    )
    save_metric_bar(
        "path_length.png",
        "Длина траектории",
        "Длина, м",
        {
            "Реактивный": reactive_metrics["path_length_m"],
            "Предиктивный": predictive_metrics["path_length_m"],
        },
    )
    save_metric_bar(
        "average_speed.png",
        "Средняя скорость движения",
        "Скорость, м/с",
        {
            "Реактивный": reactive_metrics["average_speed_m_s"],
            "Предиктивный": predictive_metrics["average_speed_m_s"],
        },
    )
    save_metric_bar(
        "stop_time.png",
        "Суммарное время остановок",
        "Время, с",
        {
            "Реактивный": reactive_metrics["stop_time_s"],
            "Предиктивный": predictive_metrics["stop_time_s"],
        },
    )
    save_metric_bar(
        "min_clearance.png",
        "Минимальный зазор до динамического препятствия",
        "Зазор, м",
        {
            "Реактивный": reactive_metrics["min_clearance_m"],
            "Предиктивный": predictive_metrics["min_clearance_m"],
        },
    )
    save_metric_bar(
        "productivity.png",
        "Расчетная производительность",
        "Паллет/ч",
        {
            "Реактивный": reactive_metrics["productivity_pallets_h"],
            "Предиктивный": predictive_metrics["productivity_pallets_h"],
        },
    )

    save_metrics_summary(reactive_metrics, predictive_metrics)
    save_speed_profiles(reactive_result, predictive_result, resolution, dt)
    save_clearance_profiles(
        reactive_result,
        predictive_result,
        scenario["obstacles"],
        scenario["robot_geometry"],
        resolution,
        dt,
    )
    save_trajectory_map(sim, scenario, reactive_result, predictive_result)

    print(f"Файл симуляции: {simulator_path.name}")
    print(f"Папка результатов: {OUTPUT_DIR.resolve()}")
    print(f"Точек A*: {len(scenario['raw_path'])}")
    print(f"Точек после упрощения: {len(scenario['simplified_path'])}")
    print(f"Точек после интерполяции: {len(scenario['path'])}")
    print("\nРеактивный алгоритм")
    print(f"Цель достигнута: {bool(reactive_metrics['goal_reached'])}")
    print(f"Время движения: {reactive_metrics['movement_time_s']:.1f} с")
    print(f"Длина траектории: {reactive_metrics['path_length_m']:.2f} м")
    print(f"Средняя скорость: {reactive_metrics['average_speed_m_s']:.2f} м/с")
    print(f"Суммарное время остановок: {reactive_metrics['stop_time_s']:.1f} с")
    print(f"Минимальный зазор: {reactive_metrics['min_clearance_m']:.2f} м")
    print(f"Производительность: {reactive_metrics['productivity_pallets_h']:.2f} паллет/ч")

    print("\nПредиктивный алгоритм")
    print(f"Цель достигнута: {bool(predictive_metrics['goal_reached'])}")
    print(f"Время движения: {predictive_metrics['movement_time_s']:.1f} с")
    print(f"Длина траектории: {predictive_metrics['path_length_m']:.2f} м")
    print(f"Средняя скорость: {predictive_metrics['average_speed_m_s']:.2f} м/с")
    print(f"Суммарное время остановок: {predictive_metrics['stop_time_s']:.1f} с")
    print(f"Минимальный зазор: {predictive_metrics['min_clearance_m']:.2f} м")
    print(f"Производительность: {predictive_metrics['productivity_pallets_h']:.2f} паллет/ч")


if __name__ == "__main__":
    main()
