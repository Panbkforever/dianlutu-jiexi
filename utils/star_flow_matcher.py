"""模块说明：star_flow_matcher相关处理逻辑。"""

from __future__ import annotations

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES)


import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import networkx as nx
import numpy as np

from .star_joint_semantics import consumes_value_slot, parse_text_features


ROLE_NAMES = ("reference", "value", "auxiliary")

# 端点也是可绑定的图形对象；导线连接点 line_connector 不在此集合中。
ENDPOINT_CATEGORIES = SYMBOL_ENDPOINT_CATEGORIES | {"arrow"}

TEXT_TO_COMPONENT = {
    "芯片型号": "chip",
    "电容": "capacitor",
    "电阻": "resistor",
    "接地": "ground",
    "电机": "motor",
    "二极管": "zener_diode",
    "压敏电阻": "mov",
    "电感": "inductor",
    "保险丝": "fuse",
}

REFERENCE_PREFIXES = {
    "capacitor": ("C",),
    "resistor": ("R",),
    "ground": ("GND", "VSS"),
    "motor": ("M",),
    "zener_diode": ("D", "ZD"),
    "mov": ("RV", "MOV"),
    "inductor": ("L",),
    "fuse": ("F", "FU"),
}

ANNOTATION_PHRASES = (
    "TOP VIEW",
    "BOTTOM VIEW",
    "THERMAL PAD",
    "PAD NOT VISIBLE",
    "PADS NOT VISIBLE",
    "PIN 1 INDICATOR",
    "PORT HOLE",
    "NOT TO SCALE",
)

COMPONENT_DIMENSIONS = {
    "capacitor": {"capacitance": 1.0},
    "resistor": {"resistance": 1.0},
    "inductor": {"inductance": 1.0},
    "ground": {"ground": 1.0},
    "motor": {"voltage": 0.65, "current": 0.65, "power": 0.65},
    "zener_diode": {"voltage": 0.75},
    "mov": {"voltage": 0.65, "resistance": 0.50},
    "fuse": {"current": 0.75},
}


def _ordered_box(box: Sequence[float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = map(float, box)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _box_center(box: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = _ordered_box(box)
    return np.asarray(((x1 + x2) * 0.5, (y1 + y2) * 0.5), dtype=np.float64)


def _box_diag(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = _ordered_box(box)
    return max(math.hypot(x2 - x1, y2 - y1), 1.0)


def _sigmoid(value: float) -> float:
    value = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-value))


class MaskBoundaryPotential:
    """类MaskBoundaryPotential：负责实现相关处理逻辑。"""

    @staticmethod
    def polygon(component: Dict) -> Optional[np.ndarray]:
        raw = component.get("segmentation")
        if raw is None:
            return None
        try:
            polygon = np.asarray(raw, dtype=np.float32).reshape(-1, 2)
        except (TypeError, ValueError):
            return None
        if len(polygon) < 3 or not np.isfinite(polygon).all():
            return None
        return polygon

    @staticmethod
    def _rectangle_points(box: Sequence[float]) -> np.ndarray:
        x1, y1, x2, y2 = _ordered_box(box)
        return np.asarray(
            [
                (x1, y1),
                (x2, y1),
                (x2, y2),
                (x1, y2),
                ((x1 + x2) * 0.5, (y1 + y2) * 0.5),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _point_to_rectangle(point: Sequence[float], box: Sequence[float]) -> float:
        x1, y1, x2, y2 = _ordered_box(box)
        px, py = map(float, point)
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        return math.hypot(dx, dy)

    def boundary_distance(self, text_box: Sequence[float], component: Dict) -> float:
        polygon = self.polygon(component)
        if polygon is not None:
            contour = polygon.reshape(-1, 1, 2)
            probes = self._rectangle_points(text_box)
            signed = [
                cv2.pointPolygonTest(contour, tuple(map(float, point)), True)
                for point in probes
            ]
            if max(signed) >= 0.0:
                return 0.0
            return float(
                min(
                    min(abs(distance) for distance in signed),
                    min(
                        self._point_to_rectangle(vertex, text_box)
                        for vertex in polygon
                    ),
                )
            )

        tx1, ty1, tx2, ty2 = _ordered_box(text_box)
        cx1, cy1, cx2, cy2 = _ordered_box(component["bbox"])
        dx = max(cx1 - tx2, tx1 - cx2, 0.0)
        dy = max(cy1 - ty2, ty1 - cy2, 0.0)
        return math.hypot(dx, dy)

    def principal_axis(self, component: Dict) -> np.ndarray:
        polygon = self.polygon(component)
        if polygon is not None and len(polygon) >= 3:
            centered = polygon.astype(np.float64) - polygon.mean(axis=0)
            values, vectors = np.linalg.eigh(centered.T @ centered)
            axis = vectors[:, int(np.argmax(values))]
            norm = float(np.linalg.norm(axis))
            if norm > 1e-9:
                return axis / norm
        x1, y1, x2, y2 = _ordered_box(component["bbox"])
        return (
            np.asarray((1.0, 0.0))
            if (x2 - x1) >= (y2 - y1)
            else np.asarray((0.0, 1.0))
        )

    def direction_score(self, text_box: Sequence[float], component: Dict) -> float:
        vector = _box_center(text_box) - _box_center(component["bbox"])
        norm = float(np.linalg.norm(vector))
        if norm < 1e-9:
            return 1.0
        vector /= norm
        axis = self.principal_axis(component)
        normal = np.asarray((-axis[1], axis[0]))
        return float(0.35 + 0.65 * abs(np.dot(vector, normal)))

    def contains_point(self, component: Dict, point: Sequence[float]) -> bool:
        polygon = self.polygon(component)
        if polygon is not None:
            return cv2.pointPolygonTest(
                polygon.reshape(-1, 1, 2), tuple(map(float, point)), False
            ) >= 0
        x1, y1, x2, y2 = _ordered_box(component["bbox"])
        return x1 <= point[0] <= x2 and y1 <= point[1] <= y2

    def visibility_occlusion(
        self,
        text_box: Sequence[float],
        target_index: int,
        components: Sequence[Dict],
        prepared_components=None,
    ) -> float:
        start = _box_center(text_box)
        end = _box_center(components[target_index]["bbox"])
        blocked = 0
        samples = 11
        for alpha in np.linspace(0.08, 0.92, samples):
            point = start * (1.0 - alpha) + end * alpha
            if prepared_components is None:
                intersects = any(index != target_index and self.contains_point(other, point)
                                 for index, other in enumerate(components))
            else:
                # 只缓存对象轮廓解析；11 个采样位置、边界包含规则和遮挡分数不变。
                intersects = any(index != target_index and
                    (cv2.pointPolygonTest(polygon, tuple(map(float, point)), False) >= 0
                     if polygon is not None else box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])
                    for index, (box, polygon) in enumerate(prepared_components))
            if intersects:
                blocked += 1
        return blocked / samples


class RolePotentialEncoder:
    """类RolePotentialEncoder：负责实现相关处理逻辑。"""

    _reference_pattern = re.compile(r"^[A-Z]{1,4}[-_]?\d+[A-Z]?$")
    _number_pattern = re.compile(r"[-+]?\d+(?:\.\d+)?")
    _assignment_pattern = re.compile(
        r"(?<![A-Z0-9])([A-Z]{1,4})[-_]?\d+[A-Z]?\s*="
    )
    _value_unit_pattern = re.compile(
        r"(?:OHM|[PNUMKMG]?(?:F|H|HZ|V|A|W)|VAC|VDC|AAC|ADC|°C|%)$",
        re.IGNORECASE,
    )

    @staticmethod
    def normalized(text: object) -> str:
        value = str(text or "").strip().upper()
        value = value.replace("Ω", "OHM").replace("Μ", "U").replace("µ", "U")
        return re.sub(r"\s+", " ", value)

    def is_annotation(self, text: object) -> bool:
        normalized = self.normalized(text)
        if any(phrase in normalized for phrase in ANNOTATION_PHRASES):
            return True
        # 返回当前处理结果
        # 返回当前处理结果
        return bool(re.match(r"^[A-Z]\s*=\s*[-+]?\d", normalized))

    def role_scores(self, text_item: Dict, component: Dict) -> Dict[str, float]:
        if component.get("category") == "arrow":
            from .star_joint_semantics import parse_text_features, arrow_terminal_support
            # 旧流内部沿用三槽结构，箭头仅借用辅助槽；输出角色映射为端点名称。
            return dict(reference=0.0, value=0.0,
                        auxiliary=arrow_terminal_support(parse_text_features(text_item)))
        text = self.normalized(text_item.get("text"))
        compact = re.sub(r"\s+", "", text)
        category = component.get("category", "")
        has_number = bool(re.search(r"\d", compact))
        has_letter = bool(re.search(r"[A-Z]", compact))
        is_reference = bool(self._reference_pattern.fullmatch(compact))
        prefix_match = any(
            compact.startswith(prefix)
            for prefix in REFERENCE_PREFIXES.get(category, ())
        )
        has_unit = bool(self._value_unit_pattern.search(compact))
        numeric_value = bool(self._number_pattern.search(compact)) and (
            has_unit or bool(re.fullmatch(r"\d+(?:\.\d+)?[KMG]", compact))
        )
        structured_assignment = bool(self._assignment_pattern.search(text))

        reference = 0.12 + 0.50 * is_reference + 0.28 * prefix_match
        if numeric_value:
            reference -= 0.30

        value = 0.18
        if numeric_value:
            value += 0.62
        elif has_number and has_letter and not is_reference:
            value += 0.20
        elif has_number:
            value += 0.12
        if structured_assignment:
            value += 0.28
        if category == "ground" and compact in {"GND", "VSS", "AGND", "DGND"}:
            value = 0.92

        auxiliary = 0.12 + 0.08 * (has_letter and not has_number)
        if self.is_annotation(text):
            reference *= 0.20
            value *= 0.20
            auxiliary = 0.08

        return {
            "reference": float(np.clip(reference, 0.0, 1.0)),
            "value": float(np.clip(value, 0.0, 1.0)),
            "auxiliary": float(np.clip(auxiliary, 0.0, 1.0)),
        }

    def dimension_score(self, text_item: Dict, component: Dict) -> float:
        """函数dimension_score：执行对应的数据处理逻辑。"""
        text = self.normalized(text_item.get("text"))
        compact = re.sub(r"\s+", "", text)
        dimension = None
        if re.search(r"\d(?:\.\d+)?(?:P|N|U|M)?F(?:$|[^A-Z])", compact):
            dimension = "capacitance"
        elif "HZ" in compact:
            dimension = "frequency"
        elif re.search(r"\d(?:\.\d+)?(?:P|N|U|M)?H(?:$|[^A-Z])", compact):
            dimension = "inductance"
        elif "OHM" in compact or re.search(
            r"\d(?:\.\d+)?(?:K|M|G)?R(?:$|[^A-Z])", compact
        ) or re.fullmatch(r"\d+(?:\.\d+)?(?:K|M|G)", compact):
            dimension = "resistance"
        elif re.search(r"\d(?:\.\d+)?V(?:AC|DC)?(?:$|[^A-Z])", compact):
            dimension = "voltage"
        elif re.search(r"\d(?:\.\d+)?A(?:AC|DC)?(?:$|[^A-Z])", compact):
            dimension = "current"
        elif re.search(r"\d(?:\.\d+)?W(?:$|[^A-Z])", compact):
            dimension = "power"
        elif compact in {"GND", "VSS", "AGND", "DGND"}:
            dimension = "ground"

        if dimension is None:
            return 0.0
        # T 形/圆形端点没有固定物理量，允许其绑定带单位的端点标签。
        if component.get("category") in ENDPOINT_CATEGORIES:
            return 0.5
        compatibility = COMPONENT_DIMENSIONS.get(
            component.get("category", ""), {}
        )
        if dimension in compatibility:
            return float(compatibility[dimension])

        # 处理OCR文本结果
        # 处理OCR文本结果
        assignment = self._assignment_pattern.search(text)
        predicted_type = TEXT_TO_COMPONENT.get(text_item.get("category"))
        predicted_dimensions = COMPONENT_DIMENSIONS.get(predicted_type, {})
        if assignment and dimension in predicted_dimensions:
            return float(0.75 * predicted_dimensions[dimension])
        return -1.0

    def type_score(self, text_item: Dict, component: Dict) -> float:
        if component.get("category") == "arrow":
            from .star_joint_semantics import parse_text_features, arrow_terminal_support
            f = parse_text_features(text_item)
            if not arrow_terminal_support(f):
                return -0.55
            return 0.0 if f.dimension in {"voltage", "current", "ground"} else 1.0
        predicted_type = TEXT_TO_COMPONENT.get(text_item.get("category"))
        if predicted_type is None:
            return 0.0
        if predicted_type == component.get("category"):
            return 1.0

        # 设置当前处理参数
        # 设置当前处理参数
        match = self._assignment_pattern.search(
            self.normalized(text_item.get("text"))
        )
        if match:
            prefix = match.group(1)
            if prefix in REFERENCE_PREFIXES.get(predicted_type, ()):
                return -0.05
        return -0.55


@dataclass(frozen=True)
class STARAssignment:
    text_index: int
    component_index: int
    role: str
    affinity: float
    cost: int


class AdaptiveCapacityFlowSolver:
    """类AdaptiveCapacityFlowSolver：负责实现相关处理逻辑。"""

    COST_SCALE = 1000
    ROLE_SLOPE = {"reference": 165, "value": 95, "auxiliary": 145}

    @staticmethod
    def _support(affinities: np.ndarray, component: int, role: int) -> float:
        values = affinities[:, component, role]
        return max(
            1.0,
            float(
                sum(
                    _sigmoid((float(value) - 0.62) / 0.07)
                    for value in values
                )
            ),
        )

    def solve(
        self,
        affinities: np.ndarray,
        annotation_flags: Sequence[bool],
        components: Optional[Sequence[Dict]] = None,
        features: Optional[Sequence] = None,
    ) -> Tuple[List[STARAssignment], List[int], int]:
        text_count, component_count, _ = affinities.shape
        if text_count == 0 or component_count == 0:
            return [], list(range(text_count)), 0

        graph = nx.DiGraph()
        source, sink, reject = "source", "sink", "reject"
        graph.add_node(source, demand=-text_count)
        graph.add_node(sink, demand=text_count)
        graph.add_node(reject, demand=0)
        graph.add_edge(reject, sink, capacity=text_count, weight=0)

        def uses_value(text_index, component_index, role_index):
            category = components[component_index].get("category") if components is not None else None
            feature = features[text_index] if features is not None else None
            return consumes_value_slot(feature, category, ROLE_NAMES[role_index])

        def candidate_node(text_index, component_index, role_index):
            return role_nodes[(component_index, role_index, uses_value(text_index, component_index, role_index))]

        role_nodes = {}
        for component_index in range(component_count):
            component_node = ("component", component_index)
            graph.add_node(component_node, demand=0)
            is_arrow = components is not None and components[component_index].get("category") == "arrow"
            # 限制对象总出口容量，确保多角色槽也无法绕过箭头的一条文本上限。
            graph.add_edge(component_node, sink, capacity=1 if is_arrow else text_count, weight=0)

            # 数值出口容量为1；数值文本即使选择reference/auxiliary也必须经过此出口。
            value_gate = ("value_capacity", component_index)
            graph.add_edge(value_gate, component_node, capacity=1, weight=0)
            for role_index, role in enumerate(ROLE_NAMES):
                for gated in (False, True):
                    role_node = ("role", component_index, role_index, gated)
                    role_nodes[(component_index, role_index, gated)] = role_node
                    graph.add_node(role_node, demand=0)
                    support = self._support(
                        affinities, component_index, role_index
                    )
                    max_slots = min(
                        1 if gated else text_count,
                        max(1, int(math.ceil(support)) + 1),
                    )
                    for slot in range(1, max_slots + 1):
                        slot_node = ("slot", component_index, role_index, slot, gated)
                        graph.add_node(slot_node, demand=0)
                        excess = max(0.0, slot - support)
                        marginal = (
                            self.ROLE_SLOPE[role] * (slot - 1)
                            + int(105.0 * excess * excess)
                        )
                        graph.add_edge(
                            role_node,
                            slot_node,
                            capacity=1,
                            weight=int(marginal),
                        )
                        graph.add_edge(
                            slot_node,
                            value_gate if gated else component_node,
                            capacity=1,
                            weight=0,
                        )

        for text_index in range(text_count):
            text_node = ("text", text_index)
            graph.add_node(text_node, demand=0)
            graph.add_edge(source, text_node, capacity=1, weight=0)
            best_affinity = float(np.max(affinities[text_index]))
            reject_cost = int(170 + 330 * best_affinity)
            if annotation_flags[text_index]:
                reject_cost = min(reject_cost, 285)
            graph.add_edge(text_node, reject, capacity=1, weight=reject_cost)

            for component_index in range(component_count):
                for role_index, _ in enumerate(ROLE_NAMES):
                    affinity = float(
                        affinities[text_index, component_index, role_index]
                    )
                    if components is not None and components[component_index].get("category") == "arrow":
                        if ROLE_NAMES[role_index] != "auxiliary" or affinity <= 0:
                            continue
                    graph.add_edge(
                        text_node,
                        candidate_node(text_index, component_index, role_index),
                        capacity=1,
                        weight=int((1.0 - affinity) * self.COST_SCALE),
                    )

        total_cost, flow = nx.network_simplex(graph)
        assignments = []
        rejected = []
        for text_index in range(text_count):
            text_node = ("text", text_index)
            if flow[text_node].get(reject, 0) > 0:
                rejected.append(text_index)
                continue

            matched = False
            for component_index in range(component_count):
                for role_index, role in enumerate(ROLE_NAMES):
                    role_node = candidate_node(text_index, component_index, role_index)
                    if flow[text_node].get(role_node, 0) <= 0:
                        continue
                    assignments.append(
                        STARAssignment(
                            text_index=text_index,
                            component_index=component_index,
                            role="terminal_name" if components is not None and components[component_index].get("category") == "arrow" else role,
                            affinity=float(
                                affinities[
                                    text_index, component_index, role_index
                                ]
                            ),
                            cost=int(graph[text_node][role_node]["weight"]),
                        )
                    )
                    matched = True
                    break
                if matched:
                    break
        return assignments, rejected, int(total_cost)

class STARFlowMatcher:
    """类STARFlowMatcher：负责实现相关处理逻辑。"""

    def __init__(self) -> None:
        self.geometry = MaskBoundaryPotential()
        self.roles = RolePotentialEncoder()
        self.flow = AdaptiveCapacityFlowSolver()

    def _distance_matrix(
        self,
        texts: Sequence[Dict],
        components: Sequence[Dict],
    ) -> np.ndarray:
        return np.asarray(
            [
                [
                    self.geometry.boundary_distance(text["coord"], component)
                    for component in components
                ]
                for text in texts
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _local_scales(
        distances: np.ndarray,
        components: Sequence[Dict],
    ) -> np.ndarray:
        scales = []
        for component_index, component in enumerate(components):
            ordered = np.sort(distances[:, component_index])
            local = ordered[: min(5, len(ordered))]
            median = float(np.median(local)) if len(local) else 0.0
            diagonal = _box_diag(component["bbox"])
            scales.append(
                max(
                    1.0,
                    0.22 * diagonal,
                    min(median + 0.08 * diagonal, 1.25 * diagonal),
                )
            )
        return np.asarray(scales, dtype=np.float64)

    def _affinities(
        self,
        texts: Sequence[Dict],
        components: Sequence[Dict],
        coherence: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        distances = self._distance_matrix(texts, components)
        scales = self._local_scales(distances, components)
        tensor = np.zeros(
            (len(texts), len(components), len(ROLE_NAMES)), dtype=np.float64
        )
        boundary_matrix = np.zeros_like(distances)
        competition_matrix = np.zeros_like(distances)
        occlusion_matrix = np.zeros_like(distances)

        for text_index, text in enumerate(texts):
            for component_index, component in enumerate(components):
                scale = scales[component_index]
                distance = distances[text_index, component_index]
                boundary = math.exp(-0.5 * (distance / scale) ** 2)
                boundary_matrix[text_index, component_index] = boundary

                if len(components) == 1:
                    competition = 0.72
                else:
                    other = np.delete(distances[text_index], component_index)
                    margin = float(np.min(other)) - distance
                    competition = _sigmoid(margin / max(scale, 1.0))
                competition_matrix[text_index, component_index] = competition

                direction = self.geometry.direction_score(
                    text["coord"], component
                )
                occlusion = self.geometry.visibility_occlusion(
                    text["coord"], component_index, components
                )
                occlusion_matrix[text_index, component_index] = occlusion
                role_scores = self.roles.role_scores(text, component)
                type_score = self.roles.type_score(text, component)
                dimension_score = self.roles.dimension_score(text, component)

                for role_index, role in enumerate(ROLE_NAMES):
                    if component.get("category") == "arrow" and (role != "auxiliary" or not role_scores[role]):
                        tensor[text_index, component_index, role_index] = 0.0
                        continue
                    coherence_bonus = 0.0
                    if coherence and (component_index, role_index) in coherence:
                        centroid = coherence[(component_index, role_index)]
                        delta = float(
                            np.linalg.norm(
                                _box_center(text["coord"]) - centroid
                            )
                        )
                        coherence_bonus = 0.08 * math.exp(
                            -0.5 * (delta / max(scale, 1.0)) ** 2
                        )
                    endpoint_bonus = 0.08 if component.get("category") in ENDPOINT_CATEGORIES else 0.0
                    affinity = (
                        0.30 * boundary
                        + 0.07 * direction
                        + 0.11 * competition
                        + 0.22 * role_scores[role]
                        + 0.18 * type_score
                        + 0.12 * dimension_score
                        - 0.18 * occlusion
                        + coherence_bonus
                        + endpoint_bonus
                    )
                    tensor[text_index, component_index, role_index] = np.clip(
                        affinity, 0.0, 1.0
                    )

        diagnostics = {
            "boundary_distance": distances,
            "local_scale": scales,
            "boundary_potential": boundary_matrix,
            "competition_potential": competition_matrix,
            "occlusion_potential": occlusion_matrix,
        }
        return tensor, diagnostics

    @staticmethod
    def _coherence_centroids(
        assignments: Iterable[STARAssignment],
        texts: Sequence[Dict],
    ) -> Dict[Tuple[int, int], np.ndarray]:
        role_index = {role: index for index, role in enumerate(ROLE_NAMES)}
        role_index["terminal_name"] = role_index["auxiliary"]
        groups: Dict[Tuple[int, int], List[np.ndarray]] = {}
        for assignment in assignments:
            key = (
                assignment.component_index,
                role_index[assignment.role],
            )
            groups.setdefault(key, []).append(
                _box_center(texts[assignment.text_index]["coord"])
            )
        return {
            key: np.mean(points, axis=0)
            for key, points in groups.items()
            if len(points) >= 2
        }

    def match(
        self,
        texts: Sequence[Dict],
        components: Sequence[Dict],
    ) -> Tuple[List[STARAssignment], List[int], Dict]:
        if not texts or not components:
            return [], list(range(len(texts))), {
                "solver": "network_simplex",
                "total_cost": 0,
                "pass_count": 0,
            }

        affinities, diagnostics = self._affinities(texts, components)
        annotation_flags = [
            self.roles.is_annotation(text.get("text")) for text in texts
        ]
        features = [parse_text_features(text) for text in texts]
        first, _, _ = self.flow.solve(affinities, annotation_flags, components, features)
        coherence = self._coherence_centroids(first, texts)

        pass_count = 1
        if coherence:
            affinities, diagnostics = self._affinities(
                texts, components, coherence=coherence
            )
            pass_count = 2
        assignments, rejected, total_cost = self.flow.solve(
            affinities, annotation_flags, components, features
        )
        diagnostics.update(
            {
                "solver": "network_simplex",
                "total_cost": total_cost,
                "pass_count": pass_count,
                "rejected_text_indices": rejected,
            }
        )
        return assignments, rejected, diagnostics
