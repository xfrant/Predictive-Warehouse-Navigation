import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon as MplPolygon


GridPoint = Tuple[int, int]
Point = Tuple[float, float]

# Начальная и целевая точки расчетного сценария.
# Координаты задаются в ячейках дискретной карты в формате (x, y).
START_POINT: GridPoint = (20, 10)
GOAL_POINT: GridPoint = (140, 120)

# Единое ограничение максимальной линейной скорости для сравниваемых алгоритмов.
# При масштабе 0,2 м/ячейка значение 3,0 ячейки/с соответствует 0,60 м/с.
MODEL_SPEED_LIMIT_CELLS = 3.0

# Защитные отступы от статических препятствий.
# GLOBAL_PATH_CLEARANCE_CELLS задает отступ для глобального маршрута A*, чтобы
# центр робота проходил преимущественно по центральной части складских проходов.
STATIC_SAFETY_MARGIN_CELLS = 1.5
GLOBAL_PATH_CLEARANCE_CELLS = 7.0


@dataclass
class WarehouseMap:
    width: int
    height: int
    resolution: float
    grid: np.ndarray

    @classmethod
    def create(cls, width: int = 160, height: int = 140, resolution: float = 0.2) -> "WarehouseMap":
        """Создание дискретной карты складской среды.

        Параметр resolution задает физический размер одной ячейки карты.
        Значение 0,2 означает, что одна ячейка соответствует 0,2 м.
        """
        grid = np.zeros((height, width), dtype=np.uint8)

        # Границы склада
        grid[0, :] = 1
        grid[-1, :] = 1
        grid[:, 0] = 1
        grid[:, -1] = 1

        # Стеллажи представлены прямоугольными статическими препятствиями.
        racks = [
            (24, 38, 28, 62),
            (24, 38, 98, 132),

            (63, 77, 28, 62),
            (63, 77, 98, 132),

            (102, 116, 28, 62),
            (102, 116, 98, 132),
        ]

        for y1, y2, x1, x2 in racks:
            grid[y1:y2, x1:x2] = 1

        return cls(width=width, height=height, resolution=resolution, grid=grid)

    def is_free(self, point: GridPoint) -> bool:
        x, y = point
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        return self.grid[y, x] == 0

    def is_line_of_sight_free(self, start: Point, end: Point, step: float = 0.4) -> bool:
        """Проверка прямой видимости между датчиком и объектом.

        Луч считается заблокированным, если между начальной и конечной точками
        попадается занятая ячейка карты. Конечная точка не проверяется как
        препятствие, потому что там может находиться динамический объект.
        """
        x1, y1 = start
        x2, y2 = end
        distance = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(distance / step))

        for i in range(1, steps):
            tau = i / steps
            x = x1 + tau * (x2 - x1)
            y = y1 + tau * (y2 - y1)
            gx = int(round(x))
            gy = int(round(y))
            if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                return False
            if self.grid[gy, gx] == 1:
                return False
        return True

    def raycast_to_obstacle(self, origin: Point, angle: float, max_range: float, step: float = 0.4) -> Point:
        """Возвращает конец луча до первого статического препятствия или max_range."""
        ox, oy = origin
        last_x, last_y = ox, oy
        steps = max(1, int(max_range / step))

        for i in range(1, steps + 1):
            distance = min(max_range, i * step)
            x = ox + distance * math.cos(angle)
            y = oy + distance * math.sin(angle)
            gx = int(round(x))
            gy = int(round(y))
            if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
                return last_x, last_y
            if self.grid[gy, gx] == 1:
                return last_x, last_y
            last_x, last_y = x, y
        return last_x, last_y

    def is_circle_free(self, x: float, y: float, radius: float) -> bool:
        """Проверка, что круг с заданным радиусом не пересекает занятые ячейки."""
        x_min = max(0, int(math.floor(x - radius)))
        x_max = min(self.width - 1, int(math.ceil(x + radius)))
        y_min = max(0, int(math.floor(y - radius)))
        y_max = min(self.height - 1, int(math.ceil(y + radius)))

        for yy in range(y_min, y_max + 1):
            for xx in range(x_min, x_max + 1):
                if math.hypot(xx - x, yy - y) <= radius and self.grid[yy, xx] == 1:
                    return False
        return True

    def is_free_with_clearance(self, point: GridPoint, clearance: float) -> bool:
        """Проверка свободной ячейки с отступом от стеллажей и стен."""
        x, y = point
        return self.is_circle_free(float(x), float(y), clearance)

    def is_footprint_free(
        self,
        state: "RobotState",
        geometry: "RobotGeometry",
        static_margin: float = 0.0,
    ) -> bool:
        """Проверка пересечения габарита робота со стеллажами с защитным отступом.

        static_margin расширяет габаритный прямоугольник робота. Это нужно не
        для физического размера штабелера, а для соблюдения безопасного зазора
        относительно стеллажей. При static_margin > 0 алгоритм не может выбирать
        положения, в которых робот проходит вплотную к стеллажу.
        """
        corners = geometry.corners(state)
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]

        x_min = max(0, int(math.floor(min(xs) - 1 - static_margin)))
        x_max = min(self.width - 1, int(math.ceil(max(xs) + 1 + static_margin)))
        y_min = max(0, int(math.floor(min(ys) - 1 - static_margin)))
        y_max = min(self.height - 1, int(math.ceil(max(ys) + 1 + static_margin)))

        cos_t = math.cos(state.theta)
        sin_t = math.sin(state.theta)
        half_l = geometry.length / 2.0 + static_margin
        half_w = geometry.width / 2.0 + static_margin

        for yy in range(y_min, y_max + 1):
            for xx in range(x_min, x_max + 1):
                if self.grid[yy, xx] == 0:
                    continue

                dx = xx - state.x
                dy = yy - state.y
                local_x = dx * cos_t + dy * sin_t
                local_y = -dx * sin_t + dy * cos_t

                # Поправка 0,5 учитывает конечный размер ячейки дискретной карты.
                if abs(local_x) <= half_l + 0.5 and abs(local_y) <= half_w + 0.5:
                    return False

        return True


class AStarPlanner:
    def __init__(self, warehouse_map: WarehouseMap, obstacle_clearance: float = 2.0):
        self.map = warehouse_map
        self.obstacle_clearance = obstacle_clearance
        self.moves = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2)),
            (1, -1, math.sqrt(2)),
            (-1, 1, math.sqrt(2)),
            (-1, -1, math.sqrt(2)),
        ]

    @staticmethod
    def heuristic(a: GridPoint, b: GridPoint) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def reconstruct_path(self, came_from: Dict[GridPoint, GridPoint], current: GridPoint) -> List[GridPoint]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def plan(self, start: GridPoint, goal: GridPoint) -> Optional[List[GridPoint]]:
        if not self.map.is_free_with_clearance(start, self.obstacle_clearance):
            raise ValueError("Начальная точка находится слишком близко к препятствию")
        if not self.map.is_free_with_clearance(goal, self.obstacle_clearance):
            raise ValueError("Целевая точка находится слишком близко к препятствию")

        open_set: List[Tuple[float, GridPoint]] = []
        heapq.heappush(open_set, (0.0, start))

        came_from: Dict[GridPoint, GridPoint] = {}
        g_score: Dict[GridPoint, float] = {start: 0.0}
        f_score: Dict[GridPoint, float] = {start: self.heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                return self.reconstruct_path(came_from, current)

            for dx, dy, cost in self.moves:
                neighbor = (current[0] + dx, current[1] + dy)
                if not self.map.is_free_with_clearance(neighbor, self.obstacle_clearance):
                    continue

                tentative_g = g_score[current] + cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        return None


def densify_path(path: List[Point], spacing: float = 1.0) -> List[Point]:
    """Добавление промежуточных точек для более плавного следования по маршруту."""
    if len(path) <= 1:
        return path

    dense = [path[0]]
    for first, second in zip(path[:-1], path[1:]):
        x1, y1 = first
        x2, y2 = second
        distance = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(distance / spacing))

        for i in range(1, steps + 1):
            tau = i / steps
            dense.append((x1 + tau * (x2 - x1), y1 + tau * (y2 - y1)))

    return dense


def line_segment_is_safe(
    first: Point,
    second: Point,
    warehouse_map: WarehouseMap,
    clearance: float,
    step: float = 0.5,
) -> bool:
    """Проверка прямого участка маршрута на пересечение со статическими препятствиями."""
    x1, y1 = first
    x2, y2 = second
    distance = math.hypot(x2 - x1, y2 - y1)
    steps = max(1, int(distance / step))

    for i in range(steps + 1):
        tau = i / steps
        x = x1 + tau * (x2 - x1)
        y = y1 + tau * (y2 - y1)
        if not warehouse_map.is_circle_free(x, y, clearance):
            return False
    return True


def simplify_grid_path(
    raw_path: List[GridPoint],
    warehouse_map: WarehouseMap,
    clearance: float = 2.0,
    max_jump: int = 14,
) -> List[Point]:
    """Упрощение маршрута A* с сохранением безопасного прохода по карте.

    Ограничение max_jump не позволяет объединять слишком удаленные точки
    маршрута прямыми участками, которые могли бы привести корпус робота
    близко к углам стеллажей. За счет этого сохраняется движение по
    центральной части проходов.
    """
    if not raw_path:
        return []

    points = [(float(x), float(y)) for x, y in raw_path]
    simplified = [points[0]]
    i = 0

    while i < len(points) - 1:
        next_i = i + 1
        max_j = min(len(points) - 1, i + max_jump)
        for j in range(max_j, i, -1):
            if line_segment_is_safe(points[i], points[j], warehouse_map, clearance):
                next_i = j
                break
        simplified.append(points[next_i])
        i = next_i

    return simplified


def is_continuous_path_safe(
    path: List[Point],
    warehouse_map: WarehouseMap,
    clearance: float,
    step: float = 0.5,
) -> bool:
    """Проверка безопасности непрерывного маршрута с заданным отступом."""
    if len(path) < 2:
        return True

    for first, second in zip(path[:-1], path[1:]):
        x1, y1 = first
        x2, y2 = second
        distance = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(distance / step))

        for i in range(steps + 1):
            tau = i / steps
            x = x1 + tau * (x2 - x1)
            y = y1 + tau * (y2 - y1)
            if not warehouse_map.is_circle_free(x, y, clearance):
                return False

    return True


def build_task_path(start: GridPoint, goal: GridPoint) -> List[Point]:
    """Опорный маршрут складской операции.

    Робот стартует из зоны отгрузки в левом нижнем углу склада и подъезжает
    к удаленному правому верхнему стеллажу. Маршрут не пересекает стеллажи:
    сначала штабелер выезжает в свободный центральный проход, затем проходит
    через межстеллажный коридор и подъезжает к целевой точке у стеллажа.
    """
    return [
        (float(start[0]), float(start[1])),
        (72.0, 10.0),
        (72.0, 52.0),
        (88.0, 72.0),
        (88.0, 88.0),
        (116.0, 88.0),
        (144.0, 88.0),
        (144.0, 116.0),
        (float(goal[0]), float(goal[1])),
    ]


@dataclass
class RobotState:
    x: float
    y: float
    theta: float
    v: float = 0.0
    omega: float = 0.0


@dataclass
class RobotGeometry:
    """Габаритная модель робота-штабелера.

    Состояние q = (x, y, theta) относится к центру габаритного прямоугольника.
    length и width задаются в ячейках карты.
    """

    length: float = 9.935
    width: float = 4.0

    def corners(self, state: RobotState) -> List[Point]:
        half_l = self.length / 2.0
        half_w = self.width / 2.0
        local_corners = [
            (half_l, half_w),
            (half_l, -half_w),
            (-half_l, -half_w),
            (-half_l, half_w),
        ]

        cos_t = math.cos(state.theta)
        sin_t = math.sin(state.theta)
        return [
            (
                state.x + lx * cos_t - ly * sin_t,
                state.y + lx * sin_t + ly * cos_t,
            )
            for lx, ly in local_corners
        ]

    def point_clearance(self, state: RobotState, point_x: float, point_y: float) -> float:
        """Расстояние от точки до ориентированного прямоугольника робота."""
        dx = point_x - state.x
        dy = point_y - state.y
        cos_t = math.cos(state.theta)
        sin_t = math.sin(state.theta)

        local_x = dx * cos_t + dy * sin_t
        local_y = -dx * sin_t + dy * cos_t

        half_l = self.length / 2.0
        half_w = self.width / 2.0

        outside_x = max(abs(local_x) - half_l, 0.0)
        outside_y = max(abs(local_y) - half_w, 0.0)
        outside_distance = math.hypot(outside_x, outside_y)

        if outside_x > 0.0 or outside_y > 0.0:
            return outside_distance

        inside_x = half_l - abs(local_x)
        inside_y = half_w - abs(local_y)
        return -min(inside_x, inside_y)


@dataclass
class SensorModel:
    """Расчетная модель комплекса датчиков робота.

    Модель не имитирует полноценную обработку лидарных облаков или RGB-D данных.
    Она задает геометрические области, в которых динамическое препятствие считается
    обнаруженным. Координаты датчиков заданы в системе координат робота, поэтому
    зоны обзора поворачиваются вместе с корпусом штабелера.

    В модели используются:
    - два коротких фронтальных сектора лидаров безопасности на передних углах;
    - две боковые зоны 3D-камер, направленные влево и вправо от передней части;
    - ближний защитный контур вокруг габарита робота.
    """

    # Фронтальные лидары безопасности: короткие передние секторы.
    lidar_range: float = 30.0
    lidar_fov_angle: float = math.radians(70.0)
    lidar_yaw: float = math.radians(20.0)

    # 3D-камеры контролируют боковые зоны у передней части корпуса.
    camera_range: float = 42.0
    camera_fov_angle: float = math.radians(85.0)
    camera_yaw: float = math.radians(90.0)

    # Ближняя защитная зона вокруг прямоугольного габарита робота.
    near_field_margin: float = 8.0

    x_offset: float = 5.5
    y_offset: float = 2.0

    def sensor_origin(self, state: RobotState, x_offset: float, y_offset: float) -> Point:
        cos_t = math.cos(state.theta)
        sin_t = math.sin(state.theta)
        sx = state.x + x_offset * cos_t - y_offset * sin_t
        sy = state.y + x_offset * sin_t + y_offset * cos_t
        return sx, sy

    def sector_polygon(
        self,
        state: RobotState,
        x_offset: float,
        y_offset: float,
        yaw_offset: float,
        sensor_range: float,
        fov_angle: float,
        warehouse_map: Optional[WarehouseMap] = None,
        rays: int = 25,
    ) -> List[Point]:
        sx, sy = self.sensor_origin(state, x_offset, y_offset)
        sensor_theta = state.theta + yaw_offset
        half_angle = fov_angle / 2.0

        # Для визуализации сектор строится набором лучей. Если передан warehouse_map,
        # каждый луч обрезается первым стеллажом или границей склада.
        polygon = [(sx, sy)]
        for angle in np.linspace(sensor_theta - half_angle, sensor_theta + half_angle, rays):
            if warehouse_map is None:
                end = (sx + sensor_range * math.cos(angle), sy + sensor_range * math.sin(angle))
            else:
                end = warehouse_map.raycast_to_obstacle((sx, sy), angle, sensor_range)
            polygon.append(end)
        return polygon

    def point_in_sector(
        self,
        state: RobotState,
        point_x: float,
        point_y: float,
        x_offset: float,
        y_offset: float,
        yaw_offset: float,
        sensor_range: float,
        fov_angle: float,
        warehouse_map: Optional[WarehouseMap] = None,
    ) -> bool:
        sx, sy = self.sensor_origin(state, x_offset, y_offset)
        dx = point_x - sx
        dy = point_y - sy

        sensor_theta = state.theta + yaw_offset
        cos_t = math.cos(sensor_theta)
        sin_t = math.sin(sensor_theta)

        # Переход из глобальной системы координат карты в систему координат датчика.
        local_x = dx * cos_t + dy * sin_t
        local_y = -dx * sin_t + dy * cos_t

        if local_x < 0.0:
            return False

        distance = math.hypot(local_x, local_y)
        if distance > sensor_range:
            return False

        angle = abs(math.atan2(local_y, local_x))
        if angle > fov_angle / 2.0:
            return False

        # Лидары и камеры не видят сквозь стеллажи.
        if warehouse_map is not None and not warehouse_map.is_line_of_sight_free((sx, sy), (point_x, point_y)):
            return False

        return True

    def point_in_near_field(
        self,
        state: RobotState,
        robot_geometry: RobotGeometry,
        point_x: float,
        point_y: float,
    ) -> bool:
        return robot_geometry.point_clearance(state, point_x, point_y) <= self.near_field_margin

    def point_in_view(
        self,
        state: RobotState,
        point_x: float,
        point_y: float,
        robot_geometry: Optional[RobotGeometry] = None,
        warehouse_map: Optional[WarehouseMap] = None,
    ) -> bool:
        # Передние углы корпуса в системе координат робота.
        x_front = self.x_offset
        y_left = self.y_offset
        y_right = -self.y_offset

        lidar_left = self.point_in_sector(
            state, point_x, point_y,
            x_front, y_left, self.lidar_yaw,
            self.lidar_range, self.lidar_fov_angle, warehouse_map,
        )
        lidar_right = self.point_in_sector(
            state, point_x, point_y,
            x_front, y_right, -self.lidar_yaw,
            self.lidar_range, self.lidar_fov_angle, warehouse_map,
        )
        camera_left = self.point_in_sector(
            state, point_x, point_y,
            x_front, y_left, self.camera_yaw,
            self.camera_range, self.camera_fov_angle, warehouse_map,
        )
        camera_right = self.point_in_sector(
            state, point_x, point_y,
            x_front, y_right, -self.camera_yaw,
            self.camera_range, self.camera_fov_angle, warehouse_map,
        )
        near_field = False
        if robot_geometry is not None:
            near_field = self.point_in_near_field(state, robot_geometry, point_x, point_y)

        if near_field and warehouse_map is not None:
            # Ближняя зона безопасности тоже не должна «видеть» объект через стеллаж.
            near_field = warehouse_map.is_line_of_sight_free((state.x, state.y), (point_x, point_y))

        return lidar_left or lidar_right or camera_left or camera_right or near_field

    def sensor_polygons(self, state: RobotState, warehouse_map: Optional[WarehouseMap] = None) -> List[List[Point]]:
        x_front = self.x_offset
        y_left = self.y_offset
        y_right = -self.y_offset
        return [
            self.sector_polygon(state, x_front, y_left, self.lidar_yaw, self.lidar_range, self.lidar_fov_angle, warehouse_map),
            self.sector_polygon(state, x_front, y_right, -self.lidar_yaw, self.lidar_range, self.lidar_fov_angle, warehouse_map),
            self.sector_polygon(state, x_front, y_left, self.camera_yaw, self.camera_range, self.camera_fov_angle, warehouse_map),
            self.sector_polygon(state, x_front, y_right, -self.camera_yaw, self.camera_range, self.camera_fov_angle, warehouse_map),
        ]

    def visible_obstacles(
        self,
        state: RobotState,
        obstacles: List["DynamicObstacle"],
        current_time: float,
        robot_geometry: Optional[RobotGeometry] = None,
        warehouse_map: Optional[WarehouseMap] = None,
    ) -> List["DynamicObstacle"]:
        visible = []
        for obstacle in obstacles:
            if not obstacle.is_active(current_time):
                continue
            ox, oy = obstacle.position_at(current_time)
            if self.point_in_view(state, ox, oy, robot_geometry, warehouse_map):
                visible.append(obstacle)
        return visible


@dataclass
class DynamicObstacle:
    """Динамическое препятствие с заданным законом движения по ломаной."""

    start_x: float
    start_y: float
    end_x: float
    end_y: float
    speed: float
    radius: float = 1.2
    start_time: float = 0.0
    waypoints: Optional[List[Point]] = None
    linger_time: float = 0.5
    speed_amplitude: float = 0.0
    speed_period: float = 8.0
    speed_phase: float = 0.0

    def path_points(self) -> List[Point]:
        if self.waypoints is not None and len(self.waypoints) >= 2:
            return self.waypoints
        return [(self.start_x, self.start_y), (self.end_x, self.end_y)]

    def path_length(self) -> float:
        points = self.path_points()
        return sum(
            math.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(points[:-1], points[1:])
        )

    def finish_time(self) -> float:
        # Для переменной скорости точное время окончания зависит от профиля.
        # Берем запас по минимальной допустимой скорости, чтобы препятствие
        # не исчезало раньше фактического завершения траектории.
        min_speed = max(0.1, self.speed * (1.0 - abs(self.speed_amplitude)))
        return self.start_time + self.path_length() / min_speed + self.linger_time

    def is_active(self, t: float) -> bool:
        return self.start_time <= t <= self.finish_time()

    def speed_at(self, t: float) -> float:
        """Мгновенная скорость препятствия с плавным ускорением и замедлением."""
        if t <= self.start_time:
            return 0.0

        if self.speed_amplitude == 0.0:
            return self.speed

        tau = t - self.start_time
        modulation = math.sin(2.0 * math.pi * tau / self.speed_period + self.speed_phase)
        return max(0.1, self.speed * (1.0 + self.speed_amplitude * modulation))

    def traveled_distance(self, t: float) -> float:
        """Пройденное расстояние при синусоидальной модуляции скорости.

        Для повышения вычислительной эффективности используется аналитическое
        выражение интеграла скорости:
        v(t) = v0 * (1 + a * sin(wt + phi)).
        """
        if t <= self.start_time:
            return 0.0

        tau = t - self.start_time

        if self.speed_amplitude == 0.0:
            return self.speed * tau

        omega = 2.0 * math.pi / self.speed_period
        return self.speed * (
            tau
            + self.speed_amplitude
            * (math.cos(self.speed_phase) - math.cos(omega * tau + self.speed_phase))
            / omega
        )

    def position_at(self, t: float) -> Point:
        points = self.path_points()
        if t <= self.start_time:
            return points[0]

        remaining_distance = self.traveled_distance(t)

        for first, second in zip(points[:-1], points[1:]):
            x1, y1 = first
            x2, y2 = second
            segment_length = math.hypot(x2 - x1, y2 - y1)
            if segment_length == 0:
                continue

            if remaining_distance <= segment_length:
                tau = remaining_distance / segment_length
                return x1 + tau * (x2 - x1), y1 + tau * (y2 - y1)

            remaining_distance -= segment_length

        return points[-1]


@dataclass
class MotionResult:
    trajectory: List[RobotState]
    reached_goal: bool
    total_time: float
    path_length: float
    stops_count: int = 0
    stop_time: float = 0.0
    min_obstacle_distance: float = float("inf")


class PathFollower:
    """Модель следования робота по дискретизированному опорному маршруту."""

    def __init__(
        self,
        path: List[Point],
        dt: float = 0.1,
        linear_speed: float = 6.0,
        waypoint_tolerance: float = 0.4,
    ):
        self.path = path
        self.dt = dt
        self.linear_speed = linear_speed
        self.waypoint_tolerance = waypoint_tolerance

    def _move_one_step(
        self,
        state: RobotState,
        waypoint_index: int,
        linear_speed: Optional[float] = None,
    ) -> Tuple[RobotState, int, float]:
        speed = self.linear_speed if linear_speed is None else max(0.0, min(self.linear_speed, linear_speed))

        while waypoint_index < len(self.path):
            target_x, target_y = self.path[waypoint_index]
            dx = target_x - state.x
            dy = target_y - state.y
            distance = math.hypot(dx, dy)

            if distance < self.waypoint_tolerance:
                waypoint_index += 1
                continue

            desired_theta = math.atan2(dy, dx)
            step = min(speed * self.dt, distance)

            new_x = state.x + step * math.cos(desired_theta)
            new_y = state.y + step * math.sin(desired_theta)

            new_state = RobotState(
                x=new_x,
                y=new_y,
                theta=desired_theta,
                v=speed,
                omega=0.0,
            )
            return new_state, waypoint_index, step

        return RobotState(state.x, state.y, state.theta, 0.0, 0.0), waypoint_index, 0.0


class ReactiveStopFollower(PathFollower):
    """Реактивный алгоритм движения по маршруту с замедлением и остановкой при обнаружении препятствий."""

    def __init__(
        self,
        path: List[Point],
        obstacles: List[DynamicObstacle],
        dt: float = 0.1,
        linear_speed: float = 6.0,
        waypoint_tolerance: float = 0.4,
        safety_margin: float = 1.0,
        robot_geometry: Optional[RobotGeometry] = None,
        sensor_model: Optional[SensorModel] = None,
        warehouse_map: Optional[WarehouseMap] = None,
        static_safety_margin: float = 0.0,
    ):
        super().__init__(path, dt, linear_speed, waypoint_tolerance)
        self.obstacles = obstacles
        self.safety_margin = safety_margin
        self.robot_geometry = robot_geometry or RobotGeometry()
        self.sensor_model = sensor_model or SensorModel()
        self.map = warehouse_map
        self.static_safety_margin = static_safety_margin

    def obstacle_clearance(self, state: RobotState, t: float, observed_only: bool = False) -> float:
        min_clearance = float("inf")

        if observed_only:
            checked_obstacles = self.reactive_obstacles(state, t)
        else:
            checked_obstacles = [obstacle for obstacle in self.obstacles if obstacle.is_active(t)]

        for obstacle in checked_obstacles:
            ox, oy = obstacle.position_at(t)
            clearance = self.robot_geometry.point_clearance(state, ox, oy) - obstacle.radius
            min_clearance = min(min_clearance, clearance)
        return min_clearance

    def obstacle_local_position(self, state: RobotState, obstacle: "DynamicObstacle", t: float) -> Tuple[float, float]:
        ox, oy = obstacle.position_at(t)
        dx = ox - state.x
        dy = oy - state.y
        cos_t = math.cos(state.theta)
        sin_t = math.sin(state.theta)
        local_x = dx * cos_t + dy * sin_t
        local_y = -dx * sin_t + dy * cos_t
        return local_x, local_y

    def is_relevant_for_reactive_stop(self, state: RobotState, obstacle: "DynamicObstacle", t: float) -> bool:
        """Отбор препятствий, влияющих на реактивное управление.

        Препятствие, находящееся позади корпуса и удаляющееся от робота, не
        должно удерживать робот в остановке, поскольку оно уже не создает
        непосредственной опасности для дальнейшего движения по маршруту.
        """
        if not obstacle.is_active(t):
            return False

        local_x, _ = self.obstacle_local_position(state, obstacle, t)
        ox, oy = obstacle.position_at(t)
        current_clearance = self.robot_geometry.point_clearance(state, ox, oy) - obstacle.radius

        future_t = t + 0.6
        if obstacle.is_active(future_t):
            fx, fy = obstacle.position_at(future_t)
            future_clearance = self.robot_geometry.point_clearance(state, fx, fy) - obstacle.radius
        else:
            future_clearance = float("inf")

        rear_limit = -0.5 * self.robot_geometry.length - 1.0

        # Препятствие находится позади робота и удаляется от него.
        if local_x < rear_limit and future_clearance >= current_clearance - 0.05:
            return False

        return True

    def reactive_obstacles(self, state: RobotState, t: float) -> List["DynamicObstacle"]:
        visible = self.sensor_model.visible_obstacles(state, self.obstacles, t, self.robot_geometry, self.map)
        return [obstacle for obstacle in visible if self.is_relevant_for_reactive_stop(state, obstacle, t)]

    def front_obstacle_clearance(
        self,
        state: RobotState,
        t: float,
        corridor_margin: float = 6.0,
        max_front_distance: float = 45.0,
    ) -> float:
        """Зазор до обнаруженных препятствий в переднем коридоре движения.

        Фронтальный коридор используется для отделения препятствий,
        находящихся непосредственно по ходу движения, от боковых объектов.
        Это позволяет задавать замедление и остановку только для препятствий,
        потенциально пересекающих текущую траекторию робота.
        """
        min_clearance = float("inf")
        front_bumper = 0.5 * self.robot_geometry.length
        corridor_half_width = 0.5 * self.robot_geometry.width + corridor_margin

        for obstacle in self.reactive_obstacles(state, t):
            local_x, local_y = self.obstacle_local_position(state, obstacle, t)

            if local_x < 0.0:
                continue
            if local_x > front_bumper + max_front_distance:
                continue
            if abs(local_y) > corridor_half_width + obstacle.radius:
                continue

            ox, oy = obstacle.position_at(t)
            clearance = self.robot_geometry.point_clearance(state, ox, oy) - obstacle.radius
            min_clearance = min(min_clearance, clearance)

        return min_clearance

    def future_front_clearance(
        self,
        state: RobotState,
        waypoint_index: int,
        t: float,
        horizon: float = 0.6,
    ) -> float:
        """Краткосрочная проверка ближайшего фронтального участка.

        Проверка используется в реактивном алгоритме как дополнительное
        условие безопасности при движении непосредственно перед препятствием.
        """
        pseudo_state = RobotState(state.x, state.y, state.theta, state.v, state.omega)
        pseudo_index = waypoint_index
        min_clearance = float("inf")
        steps = max(1, int(horizon / self.dt))

        for j in range(steps + 1):
            future_time = t + j * self.dt
            min_clearance = min(
                min_clearance,
                self.front_obstacle_clearance(pseudo_state, future_time),
            )
            pseudo_state, pseudo_index, _ = self._move_one_step(pseudo_state, pseudo_index)
            if pseudo_index >= len(self.path):
                break

        return min_clearance

    def reactive_speed_by_clearance(self, observed_clearance: float) -> float:
        """Трехзонное реактивное регулирование скорости по текущему зазору.

        Дальняя зона соответствует небольшому снижению скорости, средняя зона —
        значительному снижению скорости, ближняя зона — полной остановке.
        """
        if math.isinf(observed_clearance):
            return self.linear_speed

        stop_margin = 5.0        # ближняя зона: полная остановка
        strong_slow_margin = 14.0 # средняя зона: сильное снижение скорости
        light_slow_margin = 35.0  # дальняя зона: раннее снижение скорости

        light_speed = 0.65 * self.linear_speed
        strong_speed = 0.25 * self.linear_speed

        if observed_clearance <= stop_margin:
            return 0.0
        if observed_clearance <= strong_slow_margin:
            return strong_speed
        if observed_clearance <= light_slow_margin:
            return light_speed
        return self.linear_speed

    def future_clearance(
        self,
        state: RobotState,
        waypoint_index: int,
        t: float,
        horizon: float = 1.2,
    ) -> float:
        """Минимальный зазор на ближайшем участке движения по маршруту.

        В реактивном алгоритме эта проверка применяется как ограниченная
        защитная оценка ближайших состояний без построения альтернативной
        траектории объезда.
        """
        pseudo_state = RobotState(state.x, state.y, state.theta, state.v, state.omega)
        pseudo_index = waypoint_index
        min_clearance = float("inf")
        steps = max(1, int(horizon / self.dt))

        for j in range(steps + 1):
            future_time = t + j * self.dt
            min_clearance = min(
                min_clearance,
                self.obstacle_clearance(pseudo_state, future_time, observed_only=True),
            )
            pseudo_state, pseudo_index, _ = self._move_one_step(pseudo_state, pseudo_index)
            if pseudo_index >= len(self.path):
                break

        return min_clearance

    def is_dangerous(self, state: RobotState, t: float) -> bool:
        return self.obstacle_clearance(state, t, observed_only=True) < self.safety_margin

    def will_be_dangerous_if_continue(self, state: RobotState, waypoint_index: int, t: float, horizon: float = 1.0) -> bool:
        """Проверка ближайшего участка для принятия решения об остановке.

        Метод оценивает несколько последующих дискретных положений робота при
        продолжении движения по текущему маршруту.
        """
        pseudo_state = RobotState(state.x, state.y, state.theta, state.v, state.omega)
        pseudo_index = waypoint_index
        steps = max(1, int(horizon / self.dt))

        for j in range(steps):
            future_time = t + j * self.dt
            if self.obstacle_clearance(pseudo_state, future_time, observed_only=True) < self.safety_margin:
                return True
            pseudo_state, pseudo_index, _ = self._move_one_step(pseudo_state, pseudo_index)
            if pseudo_index >= len(self.path):
                break
        return False

    def simulate(self, max_time: float = 120.0) -> MotionResult:
        if not self.path:
            raise ValueError("Маршрут пуст")

        state = RobotState(
            x=float(self.path[0][0]),
            y=float(self.path[0][1]),
            theta=0.0,
        )
        trajectory = [state]
        waypoint_index = 1
        total_time = 0.0
        path_length = 0.0
        stops_count = 0
        stop_time = 0.0
        was_stopped = False
        consecutive_stop_time = 0.0
        min_obstacle_distance = float("inf")

        while total_time < max_time and waypoint_index < len(self.path):
            min_obstacle_distance = min(
                min_obstacle_distance,
                self.obstacle_clearance(state, total_time),
            )

            # Скорость реактивного алгоритма определяется по обнаруженным препятствиям:
            # дальняя зона задает небольшое снижение скорости, средняя — значительное
            # снижение, а полная остановка проверяется отдельно для фронтального объекта.
            current_visible_clearance = self.front_obstacle_clearance(
                state,
                total_time,
                corridor_margin=6.0,
                max_front_distance=45.0,
            )
            reactive_speed = self.reactive_speed_by_clearance(current_visible_clearance)
            candidate_state, candidate_index, candidate_step = self._move_one_step(
                state, waypoint_index, linear_speed=reactive_speed
            )
            next_time = total_time + self.dt

            candidate_static_safe = True
            if self.map is not None:
                candidate_static_safe = self.map.is_footprint_free(
                    candidate_state,
                    self.robot_geometry,
                    self.static_safety_margin,
                )

            current_front_clearance = self.front_obstacle_clearance(state, total_time)
            candidate_front_clearance = self.front_obstacle_clearance(candidate_state, next_time)
            current_future_clearance = self.future_front_clearance(state, waypoint_index, total_time, horizon=1.0)
            candidate_future_clearance = self.future_front_clearance(candidate_state, candidate_index, next_time, horizon=1.0)

            # Реактивный алгоритм не формирует альтернативную траекторию объезда.
            # Если обнаруженное фронтальное препятствие создает опасное сближение
            # на ближайшем участке движения, робот выполняет остановку и ожидает
            # освобождения прохода. На дальнем и среднем расстоянии выполняется
            # только снижение скорости.
            stop_margin = 5.0
            release_margin = 6.0
            hard_dynamic_collision = candidate_front_clearance < 4.2

            unsafe_now = current_front_clearance < stop_margin
            unsafe_if_continue = candidate_future_clearance < stop_margin

            # После остановки учитываются только препятствия, продолжающие
            # находиться в зоне возможного конфликта с текущим маршрутом.
            waiting_for_safe_release = consecutive_stop_time > 0.0 and current_future_clearance < release_margin

            should_stop_for_dynamic = unsafe_now or unsafe_if_continue or waiting_for_safe_release or hard_dynamic_collision

            if not candidate_static_safe or should_stop_for_dynamic:
                stopped_state = RobotState(state.x, state.y, state.theta, 0.0, 0.0)
                trajectory.append(stopped_state)
                stop_time += self.dt
                consecutive_stop_time += self.dt
                total_time += self.dt

                if not was_stopped:
                    stops_count += 1
                    was_stopped = True
                continue

            was_stopped = False
            consecutive_stop_time = 0.0
            state = candidate_state
            waypoint_index = candidate_index
            path_length += candidate_step
            trajectory.append(state)
            total_time += self.dt

        return MotionResult(
            trajectory=trajectory,
            reached_goal=waypoint_index >= len(self.path),
            total_time=total_time,
            path_length=path_length,
            stops_count=stops_count,
            stop_time=stop_time,
            min_obstacle_distance=min_obstacle_distance,
        )


class PredictiveDWAFollower:
    """Предиктивный алгоритм локального управления на основе метода динамического окна."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        path: List[Point],
        obstacles: List[DynamicObstacle],
        dt: float = 0.1,
        prediction_time: float = 3.2,
        safety_margin: float = 2.2,
        hard_collision_margin: float = 0.7,
        static_safety_margin: float = 0.0,
        robot_geometry: Optional[RobotGeometry] = None,
        max_speed: float = 6.0,
        min_speed: float = 0.0,
        max_omega: float = 1.2,
        max_accel: float = 7.0,
        max_alpha: float = 3.0,
        v_samples: int = 7,
        omega_samples: int = 11,
        waypoint_tolerance: float = 1.0,
        lookahead_points: int = 10,
        sensor_model: Optional[SensorModel] = None,
        obstacle_memory_time: float = 5.0,
    ):
        self.map = warehouse_map
        self.path = path
        self.obstacles = obstacles
        self.sensor_model = sensor_model or SensorModel()
        self.obstacle_memory_time = obstacle_memory_time
        self.observed_obstacle_until: Dict[int, float] = {}
        self.dt = dt
        self.prediction_time = prediction_time
        self.safety_margin = safety_margin
        self.hard_collision_margin = hard_collision_margin
        self.static_safety_margin = static_safety_margin
        self.robot_geometry = robot_geometry or RobotGeometry()
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_omega = max_omega
        self.max_accel = max_accel
        self.max_alpha = max_alpha
        self.v_samples = v_samples
        self.omega_samples = omega_samples
        self.waypoint_tolerance = waypoint_tolerance
        self.lookahead_points = lookahead_points

        self.heading_weight = 1.6
        self.path_weight = 1.2
        self.clearance_weight = 4.4
        self.speed_weight = 2.6
        self.progress_weight = 9.5

    @staticmethod
    def normalize_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def distance_to_point(state: RobotState, point: Point) -> float:
        return math.hypot(state.x - point[0], state.y - point[1])

    def closest_path_index(self, state: RobotState, previous_index: int) -> int:
        search_end = min(len(self.path), previous_index + 35)
        best_index = previous_index
        best_distance = float("inf")
        for idx in range(previous_index, search_end):
            distance = self.distance_to_point(state, self.path[idx])
            if distance < best_distance:
                best_distance = distance
                best_index = idx
        return best_index

    def get_local_goal(self, state: RobotState, path_index: int) -> Tuple[Point, int]:
        path_index = self.closest_path_index(state, path_index)
        while path_index < len(self.path) - 1 and self.distance_to_point(state, self.path[path_index]) < self.waypoint_tolerance:
            path_index += 1
        goal_index = min(path_index + self.lookahead_points, len(self.path) - 1)
        return self.path[goal_index], path_index

    def dynamic_window(self, state: RobotState) -> Tuple[np.ndarray, np.ndarray]:
        v_min = max(self.min_speed, state.v - self.max_accel * self.dt)
        v_max = min(self.max_speed, state.v + self.max_accel * self.dt)
        w_min = max(-self.max_omega, state.omega - self.max_alpha * self.dt)
        w_max = min(self.max_omega, state.omega + self.max_alpha * self.dt)

        v_values = np.linspace(v_min, v_max, self.v_samples)
        omega_values = np.linspace(w_min, w_max, self.omega_samples)
        return v_values, omega_values

    def predict_robot_trajectory(self, state: RobotState, v: float, omega: float) -> List[RobotState]:
        predicted = []
        current = RobotState(state.x, state.y, state.theta, v, omega)
        steps = int(self.prediction_time / self.dt)

        for _ in range(steps):
            new_x = current.x + v * math.cos(current.theta) * self.dt
            new_y = current.y + v * math.sin(current.theta) * self.dt
            new_theta = self.normalize_angle(current.theta + omega * self.dt)
            current = RobotState(new_x, new_y, new_theta, v, omega)
            predicted.append(current)

        return predicted

    def tracked_obstacles(self, state: RobotState, current_time: float) -> List[DynamicObstacle]:
        """Возвращает препятствия, доступные локальному планировщику.

        Препятствие попадает в список после обнаружения фронтальным датчиком
        или ближней защитной областью. После первого обнаружения оно некоторое
        время удерживается в памяти трека, что соответствует простейшей модели
        сопровождения объекта при кратковременном выходе из сектора обзора.
        """
        visible_now = self.sensor_model.visible_obstacles(state, self.obstacles, current_time, self.robot_geometry, self.map)
        for obstacle in visible_now:
            self.observed_obstacle_until[id(obstacle)] = current_time + self.obstacle_memory_time

        tracked = []
        for obstacle in self.obstacles:
            if not obstacle.is_active(current_time):
                continue
            if self.observed_obstacle_until.get(id(obstacle), -float("inf")) >= current_time:
                tracked.append(obstacle)
        return tracked

    def trajectory_clearance(
        self,
        trajectory: List[RobotState],
        current_time: float,
        observed_obstacles: Optional[List[DynamicObstacle]] = None,
    ) -> float:
        min_clearance = float("inf")

        if not trajectory:
            return -float("inf")

        # Предиктивный алгоритм использует обнаруженные датчиками препятствия
        # и кратковременно удерживает их в памяти трека. Для этих объектов
        # оцениваются будущие положения на горизонте локального планирования.
        # Список отслеживаемых препятствий вычисляется один раз на цикл управления.
        if observed_obstacles is None:
            observed_obstacles = self.tracked_obstacles(trajectory[0], current_time)

        for k, state in enumerate(trajectory):
            # Первое предсказанное состояние соответствует моменту current_time + dt.
            t = current_time + (k + 1) * self.dt

            if not self.map.is_footprint_free(state, self.robot_geometry, self.static_safety_margin):
                return -float("inf")

            for obstacle in observed_obstacles:
                if not obstacle.is_active(t):
                    continue
                ox, oy = obstacle.position_at(t)
                clearance = self.robot_geometry.point_clearance(state, ox, oy) - obstacle.radius
                min_clearance = min(min_clearance, clearance)

                # Траектории с риском столкновения исключаются из рассмотрения.
                # Зона safety_margin дополнительно учитывается в целевой функции.
                if clearance < self.hard_collision_margin:
                    return -float("inf")

        return min_clearance

    def distance_to_global_path(self, state: RobotState, path_index: int) -> float:
        search_start = max(0, path_index - 5)
        search_end = min(len(self.path), path_index + 25)
        return min(
            math.hypot(state.x - self.path[idx][0], state.y - self.path[idx][1])
            for idx in range(search_start, search_end)
        )

    def score_trajectory(
        self,
        trajectory: List[RobotState],
        local_goal: Point,
        path_index: int,
        clearance: float,
        current_state: RobotState,
    ) -> float:
        if not trajectory:
            return -float("inf")

        final_state = trajectory[-1]
        goal_angle = math.atan2(local_goal[1] - final_state.y, local_goal[0] - final_state.x)
        heading_error = abs(self.normalize_angle(goal_angle - final_state.theta))
        heading_score = math.pi - heading_error

        path_distance = self.distance_to_global_path(final_state, path_index)
        path_score = -path_distance

        distance_now = math.hypot(current_state.x - local_goal[0], current_state.y - local_goal[1])
        distance_predicted = math.hypot(final_state.x - local_goal[0], final_state.y - local_goal[1])
        progress_score = distance_now - distance_predicted

        clearance_score = min(clearance, 16.0) - 9.0 * max(0.0, self.safety_margin - clearance)
        speed_score = final_state.v

        return (
            self.heading_weight * heading_score
            + self.path_weight * path_score
            + self.clearance_weight * clearance_score
            + self.speed_weight * speed_score
            + self.progress_weight * progress_score
        )

    def choose_control(self, state: RobotState, current_time: float, path_index: int) -> Tuple[float, float, int]:
        local_goal, path_index = self.get_local_goal(state, path_index)
        v_values, omega_values = self.dynamic_window(state)
        observed_obstacles = self.tracked_obstacles(state, current_time)

        best_score = -float("inf")
        best_v = 0.0
        best_omega = 0.0

        for v in v_values:
            for omega in omega_values:
                trajectory = self.predict_robot_trajectory(state, float(v), float(omega))
                clearance = self.trajectory_clearance(trajectory, current_time, observed_obstacles)
                if clearance == -float("inf"):
                    continue

                score = self.score_trajectory(trajectory, local_goal, path_index, clearance, state)
                if score > best_score:
                    best_score = score
                    best_v = float(v)
                    best_omega = float(omega)

        if best_score == -float("inf"):
            # Резервный режим применяется, если на текущем шаге не найдено
            # допустимое управление в динамическом окне. Робот доворачивает к
            # локальной цели, а при малой ошибке ориентации выполняет малый
            # поступательный шаг.
            target_angle = math.atan2(local_goal[1] - state.y, local_goal[0] - state.x)
            angle_error = self.normalize_angle(target_angle - state.theta)
            best_omega = max(-self.max_omega, min(self.max_omega, 1.8 * angle_error))
            if abs(angle_error) < math.radians(35.0):
                best_v = min(self.max_speed * 0.55, state.v + self.max_accel * self.dt)
            else:
                best_v = 0.0

            # Резервная команда дополнительно проверяется на безопасность.
            # Если поступательное движение недопустимо, разрешается только
            # поворот на месте либо полная остановка.
            fallback_traj = self.predict_robot_trajectory(state, best_v, best_omega)
            if self.trajectory_clearance(fallback_traj, current_time, observed_obstacles) == -float("inf"):
                best_v = 0.0
                fallback_traj = self.predict_robot_trajectory(state, best_v, best_omega)
                if self.trajectory_clearance(fallback_traj, current_time, observed_obstacles) == -float("inf"):
                    best_omega = 0.0

        return best_v, best_omega, path_index

    def simulate(self, max_time: float = 120.0) -> MotionResult:
        if not self.path:
            raise ValueError("Маршрут пуст")

        if len(self.path) > 1:
            initial_theta = math.atan2(self.path[1][1] - self.path[0][1], self.path[1][0] - self.path[0][0])
        else:
            initial_theta = 0.0

        state = RobotState(
            x=float(self.path[0][0]),
            y=float(self.path[0][1]),
            theta=initial_theta,
            v=0.0,
            omega=0.0,
        )

        trajectory = [state]
        total_time = 0.0
        path_length = 0.0
        stop_time = 0.0
        stops_count = 0
        was_stopped = False
        path_index = 1
        min_obstacle_distance = float("inf")

        while total_time < max_time:
            if self.distance_to_point(state, self.path[-1]) < self.waypoint_tolerance:
                break

            v, omega, path_index = self.choose_control(state, total_time, path_index)

            new_x = state.x + v * math.cos(state.theta) * self.dt
            new_y = state.y + v * math.sin(state.theta) * self.dt
            new_theta = self.normalize_angle(state.theta + omega * self.dt)
            new_state = RobotState(new_x, new_y, new_theta, v, omega)

            if not self.map.is_footprint_free(new_state, self.robot_geometry, self.static_safety_margin):
                # Положение, пересекающее статические препятствия или защитную
                # зону вокруг стеллажей, не допускается.
                rotate_state = RobotState(state.x, state.y, new_theta, 0.0, omega)
                if self.map.is_footprint_free(rotate_state, self.robot_geometry, self.static_safety_margin):
                    new_state = rotate_state
                    v = 0.0
                else:
                    new_state = RobotState(state.x, state.y, state.theta, 0.0, 0.0)
                    v = 0.0
                    omega = 0.0

            step = math.hypot(new_state.x - state.x, new_state.y - state.y)
            path_length += step

            if v < 0.05:
                stop_time += self.dt
                if not was_stopped:
                    stops_count += 1
                    was_stopped = True
            else:
                was_stopped = False

            for obstacle in self.obstacles:
                if not obstacle.is_active(total_time + self.dt):
                    continue
                ox, oy = obstacle.position_at(total_time + self.dt)
                clearance = self.robot_geometry.point_clearance(new_state, ox, oy) - obstacle.radius
                min_obstacle_distance = min(min_obstacle_distance, clearance)

            state = new_state
            trajectory.append(state)
            total_time += self.dt

        return MotionResult(
            trajectory=trajectory,
            reached_goal=self.distance_to_point(state, self.path[-1]) < self.waypoint_tolerance,
            total_time=total_time,
            path_length=path_length,
            stops_count=stops_count,
            stop_time=stop_time,
            min_obstacle_distance=min_obstacle_distance,
        )


def draw_static_scene(
    ax,
    warehouse_map: WarehouseMap,
    path: List[Point],
    start: GridPoint,
    goal: GridPoint,
    obstacles: Optional[List[DynamicObstacle]] = None,
    shipping_zone: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    ax.imshow(warehouse_map.grid, cmap="gray_r", origin="lower")

    if shipping_zone is not None:
        x1, x2, y1, y2 = shipping_zone
        ax.fill([x1, x2, x2, x1], [y1, y1, y2, y2], alpha=0.25, label="_nolegend_")

    # Опорный маршрут не выводится отдельно, чтобы на схеме были выделены
    # только фактические траектории сравниваемых алгоритмов.

    if obstacles:
        for idx, obs in enumerate(obstacles, start=1):
            pts = obs.path_points()
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                linewidth=2,
                linestyle=":",
                color="tab:red",
                label="Траектории динамических препятствий" if idx == 1 else None,
            )

    ax.scatter([start[0]], [start[1]], s=80, marker="o", label="Старт")
    ax.scatter([goal[0]], [goal[1]], s=80, marker="x", label="Цель")


def sensor_polygon_points(state: RobotState, sensor_model: SensorModel) -> List[Point]:
    """Оставлена для совместимости: возвращает первую зону датчика."""
    polygons = sensor_model.sensor_polygons(state)
    return polygons[0] if polygons else []


def sensor_zone_polygons(
    state: RobotState,
    sensor_model: SensorModel,
    warehouse_map: Optional[WarehouseMap] = None,
) -> List[List[Point]]:
    """Возвращает набор полигонов зон видимости датчиков.

    Если передана карта склада, лучи зон видимости обрезаются стеллажами,
    поэтому визуализация датчиков не проходит сквозь статические препятствия.
    """
    return sensor_model.sensor_polygons(state, warehouse_map)


def plot_comparison(
    warehouse_map: WarehouseMap,
    path: List[Point],
    start: GridPoint,
    goal: GridPoint,
    reactive: MotionResult,
    predictive: MotionResult,
    obstacles: List[DynamicObstacle],
    shipping_zone: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    draw_static_scene(ax, warehouse_map, path, start, goal, obstacles, shipping_zone)

    ax.plot(
        [s.x for s in reactive.trajectory],
        [s.y for s in reactive.trajectory],
        linewidth=2,
        linestyle="--",
        label="Реактивный алгоритм",
    )
    ax.plot(
        [s.x for s in predictive.trajectory],
        [s.y for s in predictive.trajectory],
        linewidth=2,
        linestyle="-.",
        label="Предиктивный алгоритм",
    )

    ax.set_title("Сравнение реактивного и предиктивного алгоритмов")
    ax.set_xlabel("x, ячейки")
    ax.set_ylabel("y, ячейки")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    plt.tight_layout(rect=[0.0, 0.0, 0.78, 1.0])
    plt.show()


def animate_robot_motion(
    warehouse_map: WarehouseMap,
    path: List[Point],
    trajectory: List[RobotState],
    start: GridPoint,
    goal: GridPoint,
    obstacles: Optional[List[DynamicObstacle]] = None,
    dt: float = 0.1,
    save_gif: bool = True,
    gif_filename: str = "motion.gif",
    title: str = "Анимация движения робота",
    frame_stride: int = 4,
    robot_geometry: Optional[RobotGeometry] = None,
    sensor_model: Optional[SensorModel] = None,
    shipping_zone: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    draw_static_scene(ax, warehouse_map, path, start, goal, obstacles, shipping_zone)

    robot_geometry = robot_geometry or RobotGeometry()
    robot_patch = MplPolygon(
        robot_geometry.corners(trajectory[0]),
        closed=True,
        fill=True,
        alpha=0.65,
        label="Габарит робота",
    )
    ax.add_patch(robot_patch)

    sensor_model = sensor_model or SensorModel()
    sensor_patches = []
    for idx, polygon in enumerate(sensor_zone_polygons(trajectory[0], sensor_model, warehouse_map)):
        patch = MplPolygon(
            polygon,
            closed=True,
            fill=True,
            alpha=0.10,
            label="Зоны обнаружения датчиков" if idx == 0 else None,
        )
        ax.add_patch(patch)
        sensor_patches.append(patch)

    trace_line, = ax.plot([], [], linewidth=2, linestyle="--", label="Пройденная траектория")

    obstacle_markers = []
    if obstacles:
        for idx, _ in enumerate(obstacles, start=1):
            marker, = ax.plot(
                [],
                [],
                marker="o",
                markersize=8,
                linestyle="None",
                color="tab:red",
                label="Динамические препятствия" if idx == 1 else None,
            )
            obstacle_markers.append(marker)

    ax.set_title(title)
    ax.set_xlabel("x, ячейки")
    ax.set_ylabel("y, ячейки")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)

    def update(frame: int):
        current = trajectory[frame]
        robot_patch.set_xy(robot_geometry.corners(current))
        for patch, polygon in zip(sensor_patches, sensor_zone_polygons(current, sensor_model, warehouse_map)):
            patch.set_xy(polygon)
        trace_line.set_data(
            [state.x for state in trajectory[: frame + 1]],
            [state.y for state in trajectory[: frame + 1]],
        )

        artists = [robot_patch, trace_line] + sensor_patches
        if obstacles:
            current_time = frame * dt
            visible_ids = {id(obstacle) for obstacle in sensor_model.visible_obstacles(current, obstacles, current_time, robot_geometry, warehouse_map)}
            for marker, obstacle in zip(obstacle_markers, obstacles):
                if obstacle.is_active(current_time):
                    ox, oy = obstacle.position_at(current_time)
                    marker.set_data([ox], [oy])
                    if id(obstacle) in visible_ids:
                        marker.set_alpha(1.0)
                        marker.set_markersize(8)
                    else:
                        marker.set_alpha(0.25)
                        marker.set_markersize(6)
                else:
                    marker.set_data([], [])
                artists.append(marker)

        return artists

    animation = FuncAnimation(
        fig,
        update,
        frames=range(0, len(trajectory), frame_stride),
        interval=90,
        blit=True,
        repeat=False,
    )

    if save_gif:
        try:
            animation.save(gif_filename, writer="pillow", fps=8, dpi=70)
            print(f"Анимация сохранена в файл: {gif_filename}")
        except Exception as error:
            print(f"Не удалось сохранить GIF-анимацию: {error}")

    plt.tight_layout(rect=[0.0, 0.0, 0.78, 1.0])
    plt.show(block=True)


def print_result(title: str, result: MotionResult, resolution: float) -> None:
    average_speed_cells = result.path_length / result.total_time if result.total_time > 0 else 0.0
    average_speed_ms = average_speed_cells * resolution

    print(f"\n{title}")
    print(f"Цель достигнута: {result.reached_goal}")
    print(f"Время движения: {result.total_time:.1f} с")
    print(f"Длина траектории: {result.path_length:.1f} ячеек")
    print(f"Средняя скорость: {average_speed_ms:.2f} м/с")
    print(f"Суммарное время остановок: {result.stop_time:.1f} с")
    print(f"Минимальный зазор до препятствия: {result.min_obstacle_distance:.2f} ячеек")


def main() -> None:
    warehouse_map = WarehouseMap.create()
    planner = AStarPlanner(warehouse_map, obstacle_clearance=GLOBAL_PATH_CLEARANCE_CELLS)

    # Дополнительная зона отгрузки в данной расчетной схеме не визуализируется.
    shipping_zone = None

    start = START_POINT
    goal = GOAL_POINT

    raw_path = planner.plan(start, goal)
    if raw_path is None:
        print("Маршрут не найден")
        return

    # Глобальный маршрут строится между заданными начальной и целевой точками.
    simplified_path = simplify_grid_path(raw_path, warehouse_map, clearance=GLOBAL_PATH_CLEARANCE_CELLS)
    path = densify_path(simplified_path, spacing=1.0)

    if not is_continuous_path_safe(path, warehouse_map, clearance=GLOBAL_PATH_CLEARANCE_CELLS):
        raise ValueError("Маршрут проходит слишком близко к стеллажам")

    # Динамические препятствия движутся по свободным складским проходам.
    # На каждой линии задана пара объектов, выходящих из одной начальной точки
    # с временным интервалом и движущихся в одном направлении.
    obstacles = [
        # Центральная вертикальная траектория: два объекта снизу вверх.
        DynamicObstacle(
            start_x=80.0,
            start_y=8.0,
            end_x=80.0,
            end_y=132.0,
            speed=2.2,
            radius=1.5,
            start_time=4.0,
            waypoints=[(80.0, 8.0), (80.0, 50.0), (80.0, 90.0), (80.0, 132.0)],
            speed_amplitude=0.10,
            speed_period=7.0,
            speed_phase=0.0,
        ),
        DynamicObstacle(
            start_x=80.0,
            start_y=8.0,
            end_x=80.0,
            end_y=132.0,
            speed=2.15,
            radius=1.5,
            start_time=15.0,
            waypoints=[(80.0, 8.0), (80.0, 50.0), (80.0, 90.0), (80.0, 132.0)],
            speed_amplitude=0.10,
            speed_period=8.0,
            speed_phase=1.4,
        ),

        # Нижний горизонтальный проход: два объекта движутся слева направо.
        DynamicObstacle(
            start_x=8.0,
            start_y=50.5,
            end_x=150.0,
            end_y=50.5,
            speed=2.7,
            radius=1.5,
            start_time=0.0,
            waypoints=[(8.0, 50.5), (80.0, 50.5), (150.0, 50.5)],
            speed_amplitude=0.08,
            speed_period=6.5,
            speed_phase=1.2,
        ),
        DynamicObstacle(
            start_x=8.0,
            start_y=50.5,
            end_x=150.0,
            end_y=50.5,
            speed=2.7,
            radius=1.5,
            start_time=11.0,
            waypoints=[(8.0, 50.5), (80.0, 50.5), (150.0, 50.5)],
            speed_amplitude=0.08,
            speed_period=6.0,
            speed_phase=2.0,
        ),

        # Правый боковой проход: два объекта снизу вверх.
        DynamicObstacle(
            start_x=147.0,
            start_y=8.0,
            end_x=147.0,
            end_y=132.0,
            speed=2.2,
            radius=1.5,
            start_time=12.0,
            waypoints=[(147.0, 8.0), (147.0, 50.0), (147.0, 90.0), (147.0, 132.0)],
            speed_amplitude=0.10,
            speed_period=8.0,
            speed_phase=2.1,
        ),

        # Верхний горизонтальный проход: два объекта справа налево.
        DynamicObstacle(
            start_x=150.0,
            start_y=89.5,
            end_x=8.0,
            end_y=89.5,
            speed=2.2,
            radius=1.5,
            start_time=5.0,
            waypoints=[(150.0, 89.5), (144.0, 89.5), (90.0, 89.5), (8.0, 89.5)],
            speed_amplitude=0.08,
            speed_period=5.5,
            speed_phase=0.7,
        ),
        DynamicObstacle(
            start_x=150.0,
            start_y=89.5,
            end_x=8.0,
            end_y=89.5,
            speed=2.1,
            radius=1.5,
            start_time=14.0,
            waypoints=[(150.0, 89.5), (144.0, 89.5), (90.0, 89.5), (8.0, 89.5)],
            speed_amplitude=0.08,
            speed_period=6.0,
            speed_phase=2.4,
        ),

        # Левый боковой проход: два объекта сверху вниз.
        DynamicObstacle(
            start_x=13.0,
            start_y=132.0,
            end_x=13.0,
            end_y=8.0,
            speed=2.1,
            radius=1.5,
            start_time=19.0,
            waypoints=[(13.0, 132.0), (13.0, 90.0), (13.0, 50.0), (13.0, 8.0)],
            speed_amplitude=0.10,
            speed_period=9.0,
            speed_phase=2.8,
        ),
        DynamicObstacle(
            start_x=13.0,
            start_y=132.0,
            end_x=13.0,
            end_y=8.0,
            speed=2.0,
            radius=1.5,
            start_time=36.0,
            waypoints=[(13.0, 132.0), (13.0, 90.0), (13.0, 50.0), (13.0, 8.0)],
            speed_amplitude=0.10,
            speed_period=9.5,
            speed_phase=1.1,
        ),
    ]

    # Габариты штабелера в масштабе карты:
    # l1 = 1987 мм, b1 = 800 мм, resolution = 0.2 м/ячейка.
    robot_geometry = RobotGeometry(length=9.935, width=4.0)

    # Параметры расчетной модели датчиков обнаружения препятствий.
    # Смещение x_offset соответствует расположению датчиков у передней части корпуса,
    # а near_field_margin задает ближнюю защитную область вокруг робота.
    sensor_model = SensorModel(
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

    # Оба алгоритма используют одно и то же ограничение линейной скорости.
    reactive_follower = ReactiveStopFollower(
        path=path,
        obstacles=obstacles,
        robot_geometry=robot_geometry,
        sensor_model=sensor_model,
        warehouse_map=warehouse_map,
        static_safety_margin=STATIC_SAFETY_MARGIN_CELLS,
        linear_speed=MODEL_SPEED_LIMIT_CELLS,
        safety_margin=2.2,
    )
    reactive_result = reactive_follower.simulate(max_time=150.0)

    predictive_follower = PredictiveDWAFollower(
        warehouse_map=warehouse_map,
        path=path,
        obstacles=obstacles,
        robot_geometry=robot_geometry,
        sensor_model=sensor_model,
        max_speed=MODEL_SPEED_LIMIT_CELLS,
        max_accel=4.2,
        safety_margin=6.0,
        hard_collision_margin=3.0,
        static_safety_margin=STATIC_SAFETY_MARGIN_CELLS,
        prediction_time=3.0,
        v_samples=5,
        omega_samples=9,
        obstacle_memory_time=10.0,
    )
    predictive_result = predictive_follower.simulate(max_time=150.0)

    print(
        f"Маршрут найден. Точек A*: {len(raw_path)}, "
        f"точек после упрощения: {len(simplified_path)}, "
        f"точек после интерполяции: {len(path)}"
    )
    print(f"Общее ограничение скорости алгоритмов: {MODEL_SPEED_LIMIT_CELLS:.2f} ячеек/с "
          f"({MODEL_SPEED_LIMIT_CELLS * warehouse_map.resolution:.2f} м/с)")
    print(f"Защитный отступ от стеллажей для маршрута: {GLOBAL_PATH_CLEARANCE_CELLS:.1f} ячеек "
          f"({GLOBAL_PATH_CLEARANCE_CELLS * warehouse_map.resolution:.2f} м)")
    print(f"Дополнительный защитный отступ габарита робота: {STATIC_SAFETY_MARGIN_CELLS:.1f} ячейки "
          f"({STATIC_SAFETY_MARGIN_CELLS * warehouse_map.resolution:.2f} м)")
    print_result("Реактивный алгоритм", reactive_result, warehouse_map.resolution)
    print_result("Предиктивный алгоритм", predictive_result, warehouse_map.resolution)

    plot_comparison(
        warehouse_map,
        path,
        start,
        goal,
        reactive_result,
        predictive_result,
        obstacles,
        shipping_zone=shipping_zone,
    )

    animate_robot_motion(
        warehouse_map,
        path,
        reactive_result.trajectory,
        start,
        goal,
        obstacles,
        reactive_follower.dt,
        save_gif=False,
        gif_filename="reactive_final.gif",
        title="Реактивный алгоритм",
        robot_geometry=robot_geometry,
        sensor_model=sensor_model,
        shipping_zone=shipping_zone,
    )

    animate_robot_motion(
        warehouse_map,
        path,
        predictive_result.trajectory,
        start,
        goal,
        obstacles,
        predictive_follower.dt,
        save_gif=False,
        gif_filename="predictive_final.gif",
        title="Предиктивный алгоритм",
        robot_geometry=robot_geometry,
        sensor_model=sensor_model,
        shipping_zone=shipping_zone,
    )


if __name__ == "__main__":
    main()
