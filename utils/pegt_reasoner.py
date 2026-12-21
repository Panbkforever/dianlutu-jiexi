"""模块说明：pegt_reasoner相关处理逻辑。"""

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES, CIRCLE_CATEGORIES)


from itertools import combinations
from math import hypot, sqrt
from typing import Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np

from .segment_tracer import SegmentTracer
from .chip_pin_ports import upstream_pin_ports, locate_upstream_port
from .pegt_local_repair import LocalEvidenceRepair, RepairConfig, exterior_witness, hollow_terminal_witness
from .wire_preserving_masks import build_wire_preserving_masks


def _point_in_polygon(point, polygon) -> bool:
    if not polygon or len(polygon) < 3:
        return False
    contour = np.asarray(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def _point_segment_projection(point, start, end):
    px, py = point
    ax, ay = start
    bx, by = end
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-9:
        projection = (float(ax), float(ay))
    else:
        t = ((px - ax) * vx + (py - ay) * vy) / denom
        t = max(0.0, min(1.0, t))
        projection = (ax + t * vx, ay + t * vy)
    distance = hypot(px - projection[0], py - projection[1])
    return distance, projection


def point_to_polygon_boundary(point, polygon):
    """返回点到真实多边形边界的距离、投影点和局部法向。"""
    if not polygon or len(polygon) < 2:
        return float("inf"), point, (0.0, 0.0)
    best = (float("inf"), point, (0.0, 0.0))
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        distance, projection = _point_segment_projection(point, start, end)
        if distance >= best[0]:
            continue
        edge_x, edge_y = end[0] - start[0], end[1] - start[1]
        length = hypot(edge_x, edge_y) or 1.0
        normal = (-edge_y / length, edge_x / length)
        best = (float(distance), projection, normal)
    return best


def bbox_polygon(bbox):
    x1, y1, x2, y2 = bbox
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


class EvidenceGuidedSkeletonRefiner:
    """类EvidenceGuidedSkeletonRefiner：负责实现相关处理逻辑。"""

    def __init__(self, component_margin=2, min_alignment=0.90,
                 min_recovery_score=0.62, local_repair=True, repair_config=None,
                 enable_gap_repair=True):
        self.component_margin = component_margin
        self.min_alignment = min_alignment
        self.min_recovery_score = min_recovery_score
        self.local_repair = local_repair
        # 默认开启全部补线；无修复消融在共同轮廓清理后退出，不只关闭局部 A*。
        self.enable_gap_repair = enable_gap_repair
        self.repair_config = repair_config or RepairConfig()

    @staticmethod
    def _component_mask(shape, components):
        mask = np.zeros(shape, dtype=np.uint8)
        for component in components or []:
            if component.get("category") in {"line", "line_connector"}:
                continue
            polygon = component.get("segmentation") or []
            if len(polygon) >= 3:
                contour = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [contour], 255)
            else:
                x1, y1, x2, y2 = map(int, component.get("bbox", (0, 0, 0, 0)))
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        return mask

    @staticmethod
    def _text_mask(shape, texts):
        mask = np.zeros(shape, dtype=np.uint8)
        for item in texts or []:
            polygon = item.get("segmentation") or item.get("polygon") or []
            if len(polygon) >= 3:
                contour = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [contour], 255)
                continue
            x1, y1, x2, y2 = map(int, item.get("coord", (0, 0, 0, 0)))
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        return mask

    @staticmethod
    def _endpoint_tangent(foreground, point, radius=10):
        x, y = point
        h, w = foreground.shape
        x1, x2 = max(0, x - radius), min(w, x + radius + 1)
        y1, y2 = max(0, y - radius), min(h, y + radius + 1)
        ys, xs = np.where(foreground[y1:y2, x1:x2])
        if len(xs) < 2:
            return np.zeros(2, dtype=np.float32)
        points = np.column_stack((xs + x1, ys + y1)).astype(np.float32)
        center = np.asarray(point, dtype=np.float32)
        delta = points - center
        distances = np.linalg.norm(delta, axis=1)
        points = points[(distances > 0.5) & (distances <= radius)]
        if len(points) < 2:
            return np.zeros(2, dtype=np.float32)
        vector = points.mean(axis=0) - center
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-6 else np.zeros(2, dtype=np.float32)

    @staticmethod
    def _line_samples(start, end):
        distance = max(2, int(round(hypot(end[0] - start[0], end[1] - start[1]))))
        xs = np.rint(np.linspace(start[0], end[0], distance + 1)).astype(int)
        ys = np.rint(np.linspace(start[1], end[1], distance + 1)).astype(int)
        return xs, ys

    def refine(self, skeleton, source_image=None, components=None, texts=None, protected_regions=None,
               repair_exclusions=None, verified_pin_pad_leads=None):
        foreground = (skeleton > 0).astype(np.uint8)
        h, w = foreground.shape
        text_mask = self._text_mask((h, w), texts)
        kernel = np.ones((2*self.component_margin+1, 2*self.component_margin+1), np.uint8)
        if source_image is not None:
            _, protected_component, _, mask_diagnostics = build_wire_preserving_masks(
                source_image, components, shape=(h,w),
                component_margin=self.component_margin, chip_margin=True)
        else:
            component_mask = self._component_mask((h,w), components)
            protected_component = cv2.dilate(component_mask, kernel)
            for component in components or []:
                if component.get('category') != 'chip':
                    continue
                bbox = component.get('bbox', (0,0,0,0))
                margin = min(8,max(3,int(round(hypot(bbox[2]-bbox[0],bbox[3]-bbox[1])*0.025))))
                local = self._component_mask((h,w), [component])
                protected_component = cv2.bitwise_or(protected_component,
                    cv2.dilate(local,np.ones((2*margin+1,2*margin+1),np.uint8)))
            mask_diagnostics = {'source': 'legacy_without_original_image'}
        # Unresolved symbol regions retain the original guard margin.
        for region in protected_regions or []:
            local = np.zeros((h,w), np.uint8)
            x1,y1,x2,y2 = map(int,region['bbox'])
            cv2.rectangle(local,(x1,y1),(x2,y2),255,-1)
            protected_component = cv2.bitwise_or(protected_component,cv2.dilate(local,kernel))
        # Measured pad leads must survive the same chip-mask guard that caused
        # their erasure. Open only original-ink pixels already in the skeleton;
        # the square perimeter and chip body remain closed.
        if source_image is not None:
            from .pegt_local_repair import source_ink as measured_ink
            original_ink = measured_ink(source_image)
            for pad in verified_pin_pad_leads or []:
                if pad.get('origin') != 'original_empty_chip_pin_pad' or not pad.get('lead_end'):
                    continue
                corridor = np.zeros((h,w),np.uint8)
                cv2.line(corridor,tuple(pad['lead_start']),tuple(pad['lead_end']),255,3)
                protected_component[(corridor>0)&(original_ink>0)&(foreground>0)] = 0
        cleaned = foreground.copy()
        suppressed_pixels = int(np.count_nonzero(cleaned[protected_component > 0]))
        cleaned[protected_component > 0] = 0

        if not self.enable_gap_repair:
            refined = (cleaned * 255).astype(np.uint8)
            return refined, {
                "suppressed_component_contour_pixels": suppressed_pixels,
                "candidate_gap_count": 0, "recovered_gap_count": 0,
                "recovered_gaps": [], "gap_repair_enabled": False,
                "before_refinement_betti": SegmentTracer.compute_betti_numbers(skeleton),
                "after_refinement_betti": SegmentTracer.compute_betti_numbers(refined),
                "local_repair": {"solver": "disabled_by_ablation", "candidates": [],
                                 "accepted": [], "rejected": []},
                "terminal_mask_preservation": mask_diagnostics,
            }

        neighbor_kernel = np.ones((3, 3), np.uint8)
        neighbor_kernel[1, 1] = 0
        degree = cv2.filter2D(cleaned, -1, neighbor_kernel,
                              borderType=cv2.BORDER_CONSTANT)
        endpoints_yx = np.argwhere((cleaned > 0) & (degree <= 1))
        endpoints = [(int(x), int(y)) for y, x in endpoints_yx]

        if source_image is not None:
            gray = (cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
                    if source_image.ndim == 3 else source_image)
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
            _, source_ink = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            source_ink = (source_ink > 0).astype(np.uint8)
        else:
            source_ink = cleaned.copy()

        image_diagonal = hypot(w, h)
        max_gap = max(32.0, min(64.0, image_diagonal * 0.060))
        candidates = []
        for first_index, first in enumerate(endpoints):
            first_inward = self._endpoint_tangent(cleaned, first)
            if not np.any(first_inward):
                continue
            for second_index in range(first_index + 1, len(endpoints)):
                second = endpoints[second_index]
                delta = np.asarray(second, dtype=np.float32) - np.asarray(first, dtype=np.float32)
                distance = float(np.linalg.norm(delta))
                if distance < 3.0 or distance > max_gap:
                    continue
                direction = delta / distance
                second_inward = self._endpoint_tangent(cleaned, second)
                if not np.any(second_inward):
                    continue
                first_alignment = float(np.dot(-first_inward, direction))
                second_alignment = float(np.dot(-second_inward, -direction))
                alignment = min(first_alignment, second_alignment)
                if alignment < self.min_alignment:
                    continue
                xs, ys = self._line_samples(first, second)
                valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                xs, ys = xs[valid], ys[valid]
                if len(xs) < 2:
                    continue
                component_crossing = float(np.mean(protected_component[ys, xs] > 0))
                if component_crossing > 0.08:
                    continue
                text_coverage = float(np.mean(text_mask[ys, xs] > 0))
                ink_support = float(np.mean(source_ink[ys, xs] > 0))
                # 文字覆盖只能解释擦除来源，不证明导线；移除其正向奖励。
                score = 0.70 * alignment + 0.30 * ink_support
                if score < self.min_recovery_score:
                    continue
                # 补线必须在原图上有连续墨迹支持；文字框本身不能证明导通。
                if ink_support < 0.72:
                    continue
                candidates.append({
                    "first": first_index, "second": second_index,
                    "start": first, "end": second, "distance": distance,
                    "alignment": alignment, "ink_support": ink_support,
                    "text_coverage": text_coverage, "score": score,
                })

        used = set()
        accepted = []
        for candidate in sorted(candidates, key=lambda item: (-item["score"], item["distance"])):
            if candidate["first"] in used or candidate["second"] in used:
                continue
            cv2.line(cleaned, candidate["start"], candidate["end"], 1, 1)
            used.update((candidate["first"], candidate["second"]))
            accepted.append(candidate)

        refined = (cleaned * 255).astype(np.uint8)
        local_diagnostics = {}
        if self.local_repair:
            refined, local_diagnostics = LocalEvidenceRepair(self.repair_config).refine(
                refined, source_image, components, texts,
                [*(repair_exclusions or []),*(protected_regions or [])],protected_component)
        diagnostics = {
            "suppressed_component_contour_pixels": suppressed_pixels,
            "candidate_gap_count": len(candidates),
            "recovered_gap_count": len(accepted),
            "recovered_gaps": accepted,
            "max_gap": float(max_gap),
            "before_refinement_betti": SegmentTracer.compute_betti_numbers(skeleton),
            "after_refinement_betti": SegmentTracer.compute_betti_numbers(refined),
            "local_repair": local_diagnostics,
            "terminal_mask_preservation": mask_diagnostics,
        }
        return refined, diagnostics


class JunctionTopologyReasoner:
    """从骨架原始图推断结点电气状态、半边分区和最终网络。"""

    def __init__(self, dot_threshold: float = 0.42,
                 bridge_threshold: float = 0.35):
        self.dot_threshold = dot_threshold
        self.bridge_threshold = bridge_threshold

    @staticmethod
    def _branch_tangent(node_id, branch):
        if branch["start_node"] == node_id:
            return branch["start_tangent"]
        return branch["end_tangent"]

    @staticmethod
    def _connector_evidence(center, components):
        matches = []
        for component in components or []:
            if component.get("category") != "line_connector":
                continue
            polygon = component.get("segmentation") or []
            bbox = component.get("bbox", (0, 0, 0, 0))
            inside = (_point_in_polygon(center, polygon) if polygon else
                      bbox[0] <= center[0] <= bbox[2] and
                      bbox[1] <= center[1] <= bbox[3])
            if inside:
                matches.append(component)
        if not matches:
            return {"score": 0.0, "subtypes": []}
        confidence = max(float(item.get("conf", 0.0)) for item in matches)
        subtypes = sorted({
            item.get("source_class_name", "line_connector")
            for item in matches
        })
        return {"score": confidence, "subtypes": subtypes}

    @staticmethod
    def _ink_evidence(source_image, center, degree, radius=14):
        if source_image is None:
            return {
                "dot_score": 0.0,
                "bridge_score": 0.0,
                "center_width_ratio": 1.0,
                "circularity": 0.0,
            }
        gray = (cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
                if source_image.ndim == 3 else source_image)
        h, w = gray.shape
        cx, cy = map(int, center)
        x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
        y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            return {
                "dot_score": 0.0, "bridge_score": 0.0,
                "center_width_ratio": 1.0, "circularity": 0.0,
            }

        blurred = cv2.GaussianBlur(patch, (3, 3), 0)
        _, ink = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        distance_map = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
        local_cx, local_cy = cx - x1, cy - y1
        yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        radial = np.sqrt((xx - local_cx) ** 2 + (yy - local_cy) ** 2)
        center_values = distance_map[radial <= 3.5]
        ring_values = distance_map[(radial >= 7) & (radial <= 12) & (distance_map > 0)]
        center_radius = float(np.max(center_values)) if center_values.size else 0.0
        wire_radius = float(np.median(ring_values)) if ring_values.size else 1.0
        wire_radius = max(wire_radius, 1.0)
        width_ratio = center_radius / wire_radius

        # 设置当前处理参数
        # 设置当前处理参数
        # 设置当前处理参数
        # 设置当前处理参数
        dx = xx - local_cx
        dy = yy - local_cy
        outer_radius = min(float(radius - 2), max(5.0, 6.0 * wire_radius))
        quadrant_region = (
            (radial >= max(2.0, 1.8 * wire_radius)) &
            (radial <= outer_radius) &
            (np.abs(dx) >= 1.8 * wire_radius) &
            (np.abs(dy) >= 1.8 * wire_radius)
        )
        quadrant_fill = (
            float(np.mean(ink[quadrant_region] > 0))
            if np.any(quadrant_region) else 0.0
        )

        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circularity = 0.0
        for contour in contours:
            if cv2.pointPolygonTest(contour, (float(local_cx), float(local_cy)), False) < 0:
                continue
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area > 0 and perimeter > 0:
                circularity = min(1.0, 4.0 * np.pi * area / (perimeter * perimeter))
            break

        ratio_term = max(0.0, min(1.0, (width_ratio - 1.25) / 2.25))
        quadrant_score = 0.68 * quadrant_fill + 0.20 * ratio_term + 0.12 * circularity
        compact_bulge_score = 0.75 * ratio_term * min(1.0, circularity / 0.30)
        dot_score = max(0.0, min(1.0, quadrant_score))
        dot_score = max(dot_score, compact_bulge_score)
        from .junction_dot_evidence import compact_filled_core
        core = compact_filled_core(patch, (local_cx, local_cy), wire_radius)
        if degree >= 4 and core['supported']:
            dot_score = max(dot_score, .95)

        # 设置当前处理参数
        edges = cv2.Canny(blurred, 50, 150)
        contour_curvatures = []
        edge_contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in edge_contours:
            if len(contour) < 8:
                continue
            arc = cv2.arcLength(contour, False)
            chord = np.linalg.norm(contour[0, 0].astype(float) - contour[-1, 0].astype(float))
            if arc > 1:
                contour_curvatures.append(max(0.0, min(1.0, 1.0 - chord / arc)))
        curvature = max(contour_curvatures, default=0.0)
        bridge_score = max(0.0, min(1.0, curvature * (1.0 - dot_score))) if degree >= 4 else 0.0
        return {
            "dot_score": float(dot_score),
            "bridge_score": float(bridge_score),
            "center_width_ratio": float(width_ratio),
            "circularity": float(circularity),
            "quadrant_fill": float(quadrant_fill),
            "compact_filled_core": core,
        }

    @staticmethod
    def _branch_curvature(node_id, branch):
        """函数_branch_curvature：执行对应的数据处理逻辑。"""
        path = list(branch.get("path", []))
        if branch.get("end_node") == node_id:
            path.reverse()
        if len(path) < 6:
            return 0.0
        center = np.asarray(path[0], dtype=np.float32)
        near = np.asarray(path[min(3, len(path) - 1)], dtype=np.float32) - center
        far = np.asarray(path[min(11, len(path) - 1)], dtype=np.float32) - center
        denominator = float(np.linalg.norm(near) * np.linalg.norm(far))
        if denominator <= 1e-8:
            return 0.0
        cosine = float(np.clip(np.dot(near, far) / denominator, -1.0, 1.0))
        return float(np.arccos(cosine) / (np.pi / 2.0))

    def _minimum_direction_pairing(self, node_id, half_edges, branch_map):
        tangents = {
            branch_id: np.asarray(
                self._branch_tangent(node_id, branch_map[branch_id]),
                dtype=np.float32
            )
            for branch_id in half_edges
        }

        def pair_cost(first, second):
            a, b = tangents[first], tangents[second]
            norm = float(np.linalg.norm(a) * np.linalg.norm(b))
            if norm <= 1e-8:
                return 1.0
            # 两条从结点向外的半边属于同一穿越线时应方向相反。
            cosine = float(np.dot(a, b) / norm)
            return 1.0 + cosine

        def solve(items):
            if not items:
                return 0.0, []
            first = items[0]
            best_cost, best_pairs = float("inf"), []
            for index in range(1, len(items)):
                second = items[index]
                remaining = items[1:index] + items[index + 1:]
                rest_cost, rest_pairs = solve(remaining)
                cost = pair_cost(first, second) + rest_cost
                if cost < best_cost:
                    best_cost = cost
                    best_pairs = [[first, second]] + rest_pairs
            return best_cost, best_pairs

        ordered = list(half_edges)
        if len(ordered) % 2 == 1:
            return [ordered]
        return solve(ordered)[1]

    def infer_node_states(self, primitive_graph, source_image=None,
                          components=None):
        nodes = primitive_graph["nodes"]
        branch_map = {branch["id"]: branch for branch in primitive_graph["branches"]}
        for node in nodes:
            half_edges = list(dict.fromkeys(node.get("half_edges", [])))
            closed = [b for b in half_edges if branch_map[b]['start_node'] == branch_map[b]['end_node']]
            degree = len(half_edges) + len(closed)
            ink = self._ink_evidence(source_image, node["center"], degree)
            connector = self._connector_evidence(node["center"], components)
            evidence = {
                **ink,
                "connector_score": connector["score"],
                "connector_subtypes": connector["subtypes"],
                "branch_count": degree,
            }
            verified_gap=next((gap for gap in primitive_graph.get('verified_gapped_crossings',[])
                              if hypot(node['center'][0]-gap['center'][0],
                                       node['center'][1]-gap['center'][1])<=3),None)

            if closed:
                state = 'closed_loop' if len(half_edges) == 1 else 'loop_junction'
                confidence = 1.0
                partition = [half_edges]
            elif degree == 4 and verified_gap:
                state='crossover'
                confidence=1.0
                partition=self._minimum_direction_pairing(node['id'],half_edges,branch_map)
                evidence['original_gapped_crossing']=verified_gap
            elif degree <= 1:
                state = "terminal"
                confidence = 1.0
                partition = [half_edges] if half_edges else []
            elif degree == 2:
                state = "corner"
                confidence = 1.0
                partition = [half_edges]
            elif degree == 3:
                state = "t_junction"
                confidence = 0.96
                partition = [half_edges]
            else:
                # 设置当前处理参数
                dot_support = min(
                    1.0, ink["dot_score"] + 0.12 * connector["score"]
                )
                if ink.get('compact_filled_core',{}).get('small_core_supported') and connector['score']>=.55:
                    dot_support=max(dot_support,.95)
                    evidence['detected_connector_and_compact_core_agree']=True
                if dot_support >= self.dot_threshold:
                    state = "dot_cross"
                    confidence = dot_support
                    partition = [half_edges]
                else:
                    partition = self._minimum_direction_pairing(
                        node["id"], half_edges, branch_map
                    )
                    geometry_bridge_score = max(
                        (self._branch_curvature(node["id"], branch_map[branch_id])
                         for branch_id in half_edges),
                        default=0.0,
                    )
                    evidence["geometry_bridge_score"] = geometry_bridge_score
                    if geometry_bridge_score >= self.bridge_threshold:
                        state = "bridge"
                        confidence = geometry_bridge_score
                    else:
                        state = "crossover"
                        confidence = max(0.55, 1.0 - dot_support)

            node["state"] = state
            node["confidence"] = float(confidence)
            node["partition"] = partition
            node["evidence"] = evidence
        return primitive_graph

    @staticmethod
    def _orient_branch_path(branch, from_node):
        if branch["start_node"] == from_node:
            return list(branch["path"])
        return list(reversed(branch["path"]))

    def build_nets(self, primitive_graph):
        nodes = primitive_graph["nodes"]
        branches = primitive_graph["branches"]
        # 多重图保留同顶点对的所有分支及自环；最短路径只用于路线展示。
        graph = nx.MultiGraph()
        branch_map = {branch['id']: branch for branch in branches}
        branch_to_vertex = {}

        for node in nodes:
            partitions = node.get("partition") or []
            covered = set()
            for group_index, group in enumerate(partitions):
                vertex = (node["id"], group_index)
                graph.add_node(vertex, node_id=node["id"], state=node.get("state"))
                for branch_id in group:
                    branch_to_vertex[(node["id"], branch_id)] = vertex
                    covered.add(branch_id)
            for branch_id in node.get("half_edges", []):
                if branch_id in covered:
                    continue
                vertex = (node["id"], len(partitions))
                graph.add_node(vertex, node_id=node["id"], state=node.get("state"))
                branch_to_vertex[(node["id"], branch_id)] = vertex
                partitions.append([branch_id])

        for branch in branches:
            start_vertex = branch_to_vertex.get((branch["start_node"], branch["id"]))
            end_vertex = branch_to_vertex.get((branch["end_node"], branch["id"]))
            if start_vertex is None or end_vertex is None:
                continue
            attrs = {
                "branch_id": branch["id"],
                "path": branch["path"],
                "weight": max(1, len(branch["path"])),
                "start_vertex": start_vertex,
                "end_vertex": end_vertex,
            }
            graph.add_edge(start_vertex, end_vertex, key=branch['id'], **attrs)

        terminal_by_vertex = {}
        terminals = []
        node_map = {node["id"]: node for node in nodes}
        for node in nodes:
            if node.get("state") != "terminal" or not node.get("half_edges"):
                continue
            branch_id = node["half_edges"][0]
            vertex = branch_to_vertex.get((node["id"], branch_id))
            if vertex is None:
                continue
            branch = branch_map[branch_id]
            tangent = self._branch_tangent(node["id"], branch)
            terminal = {
                "id": len(terminals),
                "node_id": node["id"],
                "vertex": vertex,
                "branch_id": branch_id,
                "point": tuple(node["center"]),
                "tangent": tangent,
            }
            terminals.append(terminal)
            terminal_by_vertex[vertex] = terminal

        nets = []
        connections = []
        for component in sorted(nx.connected_components(graph), key=lambda c: min(c)):
            subgraph = graph.subgraph(component)
            net_terminals = [terminal_by_vertex[v] for v in sorted(component) if v in terminal_by_vertex]
            net_id = len(nets)
            nets.append({
                "id": net_id,
                "branch_ids": sorted({
                    data["branch_id"] for _, _, data in subgraph.edges(data=True)
                }),
                "terminal_ids": [terminal["id"] for terminal in net_terminals],
            })
            if len(net_terminals) < 2:
                continue
            root = net_terminals[0]
            for target in net_terminals[1:]:
                try:
                    vertex_path = nx.shortest_path(
                        graph, root["vertex"], target["vertex"], weight="weight"
                    )
                except nx.NetworkXNoPath:
                    continue
                pixel_path = []
                route_branch_ids = []
                for start_vertex, end_vertex in zip(vertex_path, vertex_path[1:]):
                    data = min(graph[start_vertex][end_vertex].values(),
                               key=lambda edge: (edge['weight'], edge['branch_id']))
                    branch = branch_map[data["branch_id"]]
                    route_branch_ids.append(branch['id'])
                    branch_path = (list(branch["path"])
                                   if data["start_vertex"] == start_vertex
                                   else list(reversed(branch["path"])))
                    if pixel_path and branch_path and pixel_path[-1] == branch_path[0]:
                        branch_path = branch_path[1:]
                    pixel_path.extend(branch_path)
                connections.append({
                    "net_id": net_id,
                    "branch_ids": route_branch_ids,
                    "start_terminal_id": root["id"],
                    "end_terminal_id": target["id"],
                    "segment": (root["point"], target["point"], pixel_path),
                })

        primitive_graph['feature_points'] = [
            ('endpoint' if node.get('state')=='terminal' else 'junction',node['center'])
            for node in nodes if node.get('half_edges')]
        primitive_graph['feature_points'].extend(('corner',p) for b in branches for p in b.get('corners',[]))
        primitive_graph["logical_graph"] = graph
        primitive_graph["terminals"] = terminals
        primitive_graph["nets"] = nets
        primitive_graph["net_connections"] = connections
        primitive_graph["segments"] = [
            (branch["path"][0], branch["path"][-1], branch["path"])
            for branch in branches
        ]
        return primitive_graph

    def reconstruct(self, primitive_graph, source_image=None, components=None):
        self.infer_node_states(primitive_graph, source_image, components)
        return self.build_nets(primitive_graph)


class PinBoundaryAssigner:
    """使用真实掩膜边界和端部切向进行全局终端—元件接触分配。"""

    FIXED_TWO_PIN = {"resistor", "capacitor", "inductor", "diode", "zener_diode", "fuse", "motor", "varistor", "mov"}

    def __init__(self, max_distance: float = 60.0,
                 floating_cost: float = 5.0):
        self.max_distance = max_distance
        self.floating_cost = floating_cost

    @staticmethod
    def _capacity(component):
        category = component.get("category", "")
        if category in (SYMBOL_ENDPOINT_CATEGORIES | {"ground", "arrow"}):
            return 1
        if category in PinBoundaryAssigner.FIXED_TWO_PIN:
            return 2
        if category == "line_connector":
            return 8
        if category == "chip":
            return 128
        return 2

    @staticmethod
    def _terminal_tangent(connection, is_start):
        path = connection.get("segment", (None, None, []))[2] or []
        if len(path) < 2:
            return (0.0, 0.0)
        sample = path[:7] if is_start else list(reversed(path[-7:]))
        dx = sample[-1][0] - sample[0][0]
        dy = sample[-1][1] - sample[0][1]
        norm = hypot(dx, dy) or 1.0
        return (dx / norm, dy / norm)

    def _candidate_cost(self, point, tangent, component):
        # A detection mask may include the terminal stem itself. Use the same
        # measured entry that was retained by erasure/guard construction; an
        # old oversized bbox cannot subsequently reject that real contact.
        entries = component.get('wire_entry_candidates', [])
        if entries:
            bbox = component.get('bbox', (0,0,0,0))
            diagonal = hypot(bbox[2]-bbox[0], bbox[3]-bbox[1])
            allowed = min(self.max_distance, max(12.0, diagonal*0.18))
            choices = []
            normals = {'left':(-1,0),'right':(1,0),'up':(0,-1),'down':(0,1)}
            tangent_norm = hypot(*tangent)
            for entry in entries:
                anchor = entry['start']
                delta = (anchor[0]-point[0], anchor[1]-point[1])
                if entry.get('pin_pad_bbox'):
                    # A witnessed square belongs to its own pin row. It must
                    # not pull a neighboring, unrecognized/open port toward
                    # another pad merely because the chip bbox is large.
                    axis=1 if entry['side'] in ('left','right') else 0
                    pad_box=entry['pin_pad_bbox']
                    tolerance=max(3,min(10,(pad_box[axis+2]-pad_box[axis])*.35))
                    if abs(delta[axis])>tolerance:continue
                distance = hypot(*delta)
                normal = normals[entry.get('lead_side',entry['side'])]
                alignment = abs(tangent[0]*normal[0]+tangent[1]*normal[1])/tangent_norm if tangent_norm else 1.0
                if distance > allowed or alignment < 0.60:
                    continue
                # The terminal must be outside this entry's normal half-plane.
                # Otherwise an entry on the opposite plate can hide a valid
                # legacy contact and its ink corridor crosses the device body.
                if (point[0]-anchor[0])*normal[0]+(point[1]-anchor[1])*normal[1] < -1.5:
                    continue
                if distance > 1 and tangent_norm and (delta[0]*tangent[0]+delta[1]*tangent[1])/(distance*tangent_norm) > 0.25:
                    continue
                cost = distance/max(3.0, diagonal*0.03)+2.5*(1-alignment)
                choices.append(dict(cost=float(cost),distance=float(distance),anchor_point=tuple(anchor),
                    normal=normal,inside=False,boundary_source='original_wire_entry',
                    boundary_side=entry['side'],normal_alignment=float(alignment),
                    pin_pad_bbox=entry.get('pin_pad_bbox'),
                    measured_upstream_relation_index=entry.get('upstream_relation_index')))
            if choices:
                return min(choices,key=lambda item:item['cost'])
            if component.get('category') in (SYMBOL_ENDPOINT_CATEGORIES | {'ground'}):
                return None
        polygon = component.get("segmentation") or []
        boundary_source = "mask"
        if len(polygon) < 3:
            polygon = bbox_polygon(component.get("bbox", (0, 0, 0, 0)))
            boundary_source = "bbox_fallback"
        distance, projection, normal = point_to_polygon_boundary(point, polygon)
        bbox = component.get("bbox", (0, 0, 0, 0))
        diagonal = hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
        allowed = min(self.max_distance, max(12.0, diagonal * 0.18))
        inside = _point_in_polygon(point, polygon)
        if distance > allowed and not inside:
            return None
        tangent_norm = hypot(tangent[0], tangent[1])
        normal_norm = hypot(normal[0], normal[1])
        if tangent_norm > 0 and normal_norm > 0:
            alignment = abs(tangent[0] * normal[0] + tangent[1] * normal[1])
        else:
            alignment = 1.0
        # 芯片接触必须大致垂直于边界，拒绝沿外框走的切向伪端点。
        # 0.60 对应与法向夹角不超过约 53°，允许斜引线而阻止平行框边。
        if component.get('category') == 'chip' and tangent_norm > 0:
            if alignment < 0.60:
                return None
            delta=np.asarray(projection)-np.asarray(point)
            delta_norm=float(np.linalg.norm(delta))
            # 线尾朝器件延伸的方向应与向线内的切向相反，不能把一条短线
            # 朝外的另一端也分给同一芯片。0.25 允许边界/切向估计误差。
            if delta_norm>1 and float(np.dot(delta,np.asarray(tangent)))/(delta_norm*tangent_norm)>0.25:
                return None
        scale = max(3.0, diagonal * 0.03)
        cost = distance / scale + 2.5 * (1.0 - alignment)
        px, py = projection
        x1, y1, x2, y2 = bbox
        boundary_side = min({
            "left": abs(px - x1), "right": abs(px - x2),
            "up": abs(py - y1), "down": abs(py - y2),
        }, key=lambda side: {
            "left": abs(px - x1), "right": abs(px - x2),
            "up": abs(py - y1), "down": abs(py - y2),
        }[side])
        return {
            "cost": float(cost),
            "distance": float(distance),
            "anchor_point": (float(projection[0]), float(projection[1])),
            "normal": normal,
            "inside": bool(inside),
            "boundary_source": boundary_source,
            "boundary_side": boundary_side,
            "normal_alignment": float(alignment),
        }

    def assign(self, topology, components, source_image=None):
        entries = topology.get('input_diagnostics', {}).get('terminal_mask_preservation', {}).get('component_leads', [])
        by_component = {(item['category'], tuple(item['bbox'])): item['leads'] for item in entries}
        measured_pads = topology.get('input_diagnostics', {}).get('removed_pin_pad_rectangles', [])
        for pad in measured_pads:
            if pad.get('origin') not in {'original_empty_chip_pin_pad','original_numbered_pin_frame_entry'}:
                continue
            key = ('chip', tuple(pad['component_bbox']))
            by_component.setdefault(key, []).append(dict(start=pad['entry_point'], side=pad['side'],
                                                       origin=pad['origin'], pin_pad_bbox=pad['bbox'],
                                                       lead_side=pad.get('lead_side',pad['side']),
                                                       upstream_relation_index=pad.get('upstream_relation_index')))
        components = [dict(component, wire_entry_candidates=by_component.get(
            (component.get('category'), tuple(component.get('bbox', []))), [])) for component in components]
        connections = topology.get("net_connections", [])
        terminals = {terminal["id"]: terminal for terminal in topology.get("terminals", [])}
        # 网络只有一个端点也必须参与归属；连接符是交点证据，不是电气器件。
        active_terminal_ids = sorted(terminals)
        valid_components = [component for component in (components or [])
                            if component.get('category') not in {'line', 'line_connector'}]
        if not active_terminal_ids:
            topology["terminal_assignments"] = {}
            return []

        graph = nx.DiGraph()
        source, sink, floating = "source", "sink", "floating"
        graph.add_node(source, demand=-len(active_terminal_ids))
        graph.add_node(sink, demand=len(active_terminal_ids))
        graph.add_node(floating, demand=0)
        graph.add_edge(floating, sink, capacity=len(active_terminal_ids), weight=0)
        candidate_meta = {}
        # 前置匹配是编号/名称的唯一来源。优先以其芯片框确定权威对象，
        # 无框时仅单芯片应用，避免把端口分给其他检测框；缺少语义的接触
        # 仍可保留，但已知端口窗口内不再开无约束的未知端口。
        chips=[c for c in valid_components if c.get('category')=='chip']
        authority_box=topology.get('input_diagnostics',{}).get('pin_relation_chip_bbox')
        authoritative=[c for c in chips if tuple(c['bbox'])==tuple(authority_box)] if authority_box else chips
        chip_ports={i:upstream_pin_ports(topology.get('pin_relations',[]),c['bbox'],measured_pads)
                    for i,c in enumerate(valid_components)
                    if c.get('category')=='chip' and len(authoritative)==1 and c is authoritative[0]}
        branch_map={b['id']:b for b in topology.get('branches',[])}
        # 只计算一次原图深色通道，候选量大时避免反复整图扫描。
        source_signal=(np.min(source_image,axis=2) if source_image.ndim==3 else source_image) if source_image is not None else None
        rejected_contacts=[]

        for component_index, component in enumerate(valid_components):
            component_node = f"component:{component_index}"
            graph.add_node(component_node, demand=0)
            graph.add_edge(
                component_node, sink,
                capacity=self._capacity(component), weight=0
            )
            if component.get("category") in self.FIXED_TWO_PIN:
                for side in ("left", "right", "up", "down"):
                    slot_node = f"slot:{component_index}:{side}"
                    graph.add_node(slot_node, demand=0)
                    graph.add_edge(slot_node, component_node, capacity=1, weight=0)
            for port in chip_ports.get(component_index,[]):
                slot_node=f"pin_slot:{component_index}:{port['relation_index']}"
                graph.add_node(slot_node,demand=0)
                # 每个明确语义端口一个入口；分支仍由入口外的导线图承担，
                # 不按网络成员数限制连接的器件数，也不凭邻近距离并网。
                graph.add_edge(slot_node,component_node,capacity=1,weight=0)

        for terminal_id in active_terminal_ids:
            terminal_node = f"terminal:{terminal_id}"
            terminal = terminals[terminal_id]
            graph.add_node(terminal_node, demand=0)
            graph.add_edge(source, terminal_node, capacity=1, weight=0)
            graph.add_edge(
                terminal_node, floating, capacity=1,
                weight=int(round(self.floating_cost * 100))
            )
            tangent = terminal.get("tangent", (0.0, 0.0))
            repaired=[p for p in topology.get('verified_repair_contacts',[])
                      if hypot(p['point'][0]-terminal['point'][0],p['point'][1]-terminal['point'][1])<=2]
            repaired_keys={(p['category'],tuple(p['component_bbox'])) for p in repaired}
            for component_index, component in enumerate(valid_components):
                if len(repaired_keys)==1 and (component['category'],tuple(component['bbox'])) not in repaired_keys:
                    continue
                meta = self._candidate_cost(
                    terminal["point"], tangent, component
                )
                if meta is None:
                    continue
                port=locate_upstream_port(chip_ports.get(component_index,[]),
                                          meta['boundary_side'],meta['anchor_point'])
                if meta.get('measured_upstream_relation_index') is not None:
                    port=next((p for p in chip_ports.get(component_index,[])
                               if p['relation_index']==meta['measured_upstream_relation_index']
                               and p['side']==meta['boundary_side']),None)
                if port is not None:
                    meta['upstream_relation_index']=port['relation_index']
                    meta['upstream_port']=dict(port)
                    # 有框脚号的内部补线/数字残笔不能作为独立入口。只对
                    # 已有分支审核：通常至少三点在框外且有原图墨迹；紧贴
                    # Circle/arrow 的短引线允许少于三点，但必须有外线点
                    # 且另一端距该已检测符号边界 <=3px。无分支的历史接口
                    # 不强加此条件，不因短引线长度删除真实端子连接。
                    path=branch_map.get(terminal.get('branch_id'),{}).get('path',[])
                    relation=topology.get('pin_relations',[])[port['relation_index']]
                    regions=[p['bbox'] for p in topology.get('input_diagnostics',{}).get('removed_pin_pad_rectangles',[])]
                    # An OCR number box is not a physical terminal frame.
                    # Only observed source glyph/frame regions are transparent.
                    number_box=relation.get('pin_no_bbox')
                    if (path and not regions and number_box and source_signal is not None
                            and all(number_box[0]-1<=x<=number_box[2]+1
                                    and number_box[1]-1<=y<=number_box[3]+1 for x,y in path)):
                        from .chip_contact_evidence import original_corridor
                        witness=original_corridor(source_signal,terminal['point'],meta['anchor_point'],
                                                  measured_boundary=True)
                        if not witness['supported']:
                            rejected_contacts.append(dict(terminal_id=terminal_id,
                                component_bbox=component['bbox'],reason='number_text_fragment_without_original_chip_corridor',
                                upstream_relation_index=port['relation_index'],evidence=witness))
                            continue
                    if path and regions and source_signal is not None:
                        evidence=0
                        sh,sw=source_signal.shape
                        for x,y in path:
                            if any(b[0]-1<=x<=b[2]+1 and b[1]-1<=y<=b[3]+1 for b in regions):
                                continue
                            if 0<=x<sw and 0<=y<sh and source_signal[y,x]<180:
                                evidence+=1
                        symbol_entry=False
                        if 0<evidence<3:
                            for other in terminals.values():
                                if other['id']==terminal_id or other.get('branch_id')!=terminal.get('branch_id'):
                                    continue
                                for symbol in valid_components:
                                    if symbol.get('category') not in (CIRCLE_CATEGORIES | {'arrow'}):
                                        continue
                                    sm=self._candidate_cost(other['point'],other.get('tangent',(0,0)),symbol)
                                    if sm and sm['distance']<=3:
                                        symbol_entry=True
                        if evidence<3 and not symbol_entry:
                            rejected_contacts.append(dict(terminal_id=terminal_id,
                                component_bbox=component['bbox'],reason='pin_annotation_without_external_wire',
                                upstream_relation_index=port['relation_index'],external_wire_samples=evidence))
                            continue
                if (source_signal is not None and component.get('category') in self.FIXED_TWO_PIN|CIRCLE_CATEGORIES
                        and meta['distance']>=3):
                    # 距离/方向只生成候选，不能证明导通。普通器件和端子
                    # 跨越 >=3px 的投影走廊必须有原图墨迹，防止加号/文字
                    # 残留抢占单接触对象。1px 半径容忍细化偏移；>=90%
                    # 支持且不能连续缺两点。ground/arrow 的内部端子画法
                    # 不套用直线走廊，芯片数字端子另走其专用审核。
                    xs,ys=EvidenceGuidedSkeletonRefiner._line_samples(terminal['point'],meta['anchor_point'])
                    sh,sw=source_signal.shape
                    support=[]
                    bx1,by1,bx2,by2=component['bbox']
                    for x,y in zip(xs,ys):
                        if bx1<x<bx2 and by1<y<by2:
                            continue
                        if not (0<=x<sw and 0<=y<sh):
                            support.append(False)
                        else:
                            support.append(bool(np.any(source_signal[max(0,y-1):min(sh,y+2),max(0,x-1):min(sw,x+2)]<180)))
                    max_empty=current=0
                    for yes in support:
                        current=0 if yes else current+1
                        max_empty=max(max_empty,current)
                    if len(support)>=3 and (np.mean(support)<0.90 or max_empty>=2):
                        rejected_contacts.append(dict(terminal_id=terminal_id,component_bbox=component['bbox'],
                            category=component['category'],reason='unsupported_original_ink_corridor',
                            support=float(np.mean(support)),longest_empty_run_px=max_empty))
                        continue
                # 原图入口见证只供接触—语义关联纠偏使用；不凭其修改名称/编号。
                if source_image is not None:
                    signal=np.min(source_image,axis=2) if source_image.ndim==3 else source_image
                    xs,ys=EvidenceGuidedSkeletonRefiner._line_samples(terminal['point'],meta['anchor_point'])
                    outside=[]
                    bx1,by1,bx2,by2=component['bbox']
                    for x,y in zip(xs,ys):
                        if bx1<x<bx2 and by1<y<by2:
                            continue
                        sh,sw=signal.shape
                        if 0<=x<sw and 0<=y<sh:
                            outside.append(bool(signal[y,x]<180))
                    meta['wire_witness']={'outside_samples':len(outside),
                                          'ink_support':float(np.mean(outside)) if outside else 0.0,
                                          'normal_alignment':meta['normal_alignment'],
                                          'verified':len(outside)>=3 and all(outside)}
                branch_path=branch_map.get(terminal.get('branch_id'),{}).get('path',[])
                # 6px 是短残笔诊断范围，不是导线最小长度；长导线仍使用
                # 已有规则，避免严格近端走廊误伤被标注遮挡的真实引线。
                short_fragment=bool(branch_path and len(branch_path)<=6 and topology.get('pin_relations'))
                if (component.get('category')=='chip' and source_image is not None
                        and (meta['distance']>12 or (meta['distance']>=3 and short_fragment))):
                    # 近端孤立短片段也核查原图走廊，不能因距离近就放行
                    # 字符残笔。无语义的历史输入沿用 >12px 审核；半径
                    # 1px、阈值 180，至少 80% 支持。已确认空心端子区域
                    # 不要求内部有墨迹，也不把文字风险区当导通正证据。
                    signal=np.min(source_image,axis=2) if source_image.ndim==3 else source_image
                    xs,ys=EvidenceGuidedSkeletonRefiner._line_samples(terminal['point'],meta['anchor_point'])
                    sh,sw=signal.shape
                    pads=topology.get('input_diagnostics',{}).get('removed_pin_pad_rectangles',[])
                    support=[]
                    for x,y in zip(xs,ys):
                        # 已确认的引脚空心矩形视为标注/端子画法，只检查其
                        # 外侧真实线，避免要求电气线在空心矩形内部有墨迹。
                        if any(p['bbox'][0]<=x<=p['bbox'][2] and p['bbox'][1]<=y<=p['bbox'][3] for p in pads):
                            continue
                        annotations=topology.get('pin_relations',[])
                        if any(p.get('pin_no_bbox') and p.get('side')==meta['boundary_side']
                               and p['pin_no_bbox'][0]<=x<=p['pin_no_bbox'][2]
                               and p['pin_no_bbox'][1]<=y<=p['pin_no_bbox'][3]
                               for p in annotations):
                            continue
                        support.append(np.any(signal[max(0,y-1):min(sh,y+2),max(0,x-1):min(sw,x+2)]<180))
                    transparent=bool(port is not None and any(
                        b.get('pin_no')==topology['pin_relations'][port['relation_index']].get('pin_no')
                        and b.get('side')==meta['boundary_side'] and b.get('arm_ink_support',0)>=0.72
                        for b in topology.get('input_diagnostics',{}).get('pin_annotation_bridges',[])))
                    # 极短接触全部位于已验证透明框内时，外线已由上面的
                    # 分支见证审核；不能再次要求框内部存在原图实体导线。
                    if not support and (transparent or (port is None and meta['distance']<=12)):
                        pass
                    elif not support or np.mean(support)<0.80:
                        rejected_contacts.append(dict(terminal_id=terminal_id,
                            component_bbox=component['bbox'],reason='unsupported_chip_entry_corridor',
                            support=float(np.mean(support)) if support else 0.0))
                        continue
                if port is not None:
                    # 已知端口竞争以语义行对齐为主，几何投影距离为辅。
                    # 行偏差按容差归一化，权重 3；旧几何代价权重 0.25。
                    # 防止离芯片更近的字符残笔抢走一条行位置正确的真线；
                    # 最大正常代价仍低于浮空代价 5，允许缺线时保守拒绝。
                    axis=port['axis']
                    row_cost=abs(meta['anchor_point'][axis]-port['center'])/port['tolerance_px']
                    meta['cost']=0.25*meta['cost']+3.0*row_cost
                    target_node=f"pin_slot:{component_index}:{port['relation_index']}"
                elif component.get("category") in self.FIXED_TWO_PIN:
                    target_node = (
                        f"slot:{component_index}:{meta['boundary_side']}"
                    )
                else:
                    target_node = f"component:{component_index}"
                graph.add_edge(
                    terminal_node, target_node, capacity=1,
                    weight=int(round(meta["cost"] * 100))
                )
                candidate_meta[(terminal_id, component_index)] = meta

        flow = nx.min_cost_flow(graph)
        assignments = {}
        for terminal_id in active_terminal_ids:
            terminal_node = f"terminal:{terminal_id}"
            selected = None
            for target, amount in flow.get(terminal_node, {}).items():
                if amount != 1 or not (
                    target.startswith("component:") or target.startswith("slot:")
                    or target.startswith("pin_slot:")
                ):
                    continue
                component_index = int(target.split(":")[1])
                component = valid_components[component_index]
                meta = candidate_meta[(terminal_id, component_index)]
                selected = {
                    "type": "component",
                    "data": component,
                    "distance": meta["distance"],
                    "anchor_point": meta["anchor_point"],
                    "boundary_source": meta["boundary_source"],
                    "boundary_side": meta["boundary_side"],
                    "assignment_cost": meta["cost"],
                    "wire_witness": meta.get('wire_witness', {}),
                }
                if meta.get('pin_pad_bbox'):
                    selected['pin_pad_bbox']=meta['pin_pad_bbox']
                if 'upstream_relation_index' in meta:
                    selected['upstream_relation_index']=meta['upstream_relation_index']
                    selected['upstream_port']=meta['upstream_port']
                break
            assignments[terminal_id] = selected

        # 保留被拒绝的导线，不把冲突候选静默转成芯片未知引脚。记录原
        # 端点和占用关系，供审计；不把不同网络因同一文字行自动短接。
        for (terminal_id,component_index),meta in candidate_meta.items():
            if ('upstream_relation_index' in meta and not assignments.get(terminal_id)
                    and any(a and a.get('upstream_relation_index')==meta['upstream_relation_index']
                            and tuple(a['data']['bbox'])==tuple(valid_components[component_index]['bbox'])
                            for a in assignments.values())):
                rejected_contacts.append(dict(terminal_id=terminal_id,
                    component_bbox=valid_components[component_index]['bbox'],
                    reason='upstream_pin_port_already_occupied',
                    upstream_relation_index=meta['upstream_relation_index']))

        # A hollow terminal body (or a mistaken detection of a digit) is
        # not an outgoing wire. A singly contacted branch wholly within its
        # glyph cannot constitute an external Circle terminal connection.
        for net in topology.get('nets',[]):
            owned=[tid for tid in net['terminal_ids'] if assignments.get(tid)]
            if len(owned)!=1:continue
            tid=owned[0];a=assignments[tid]
            if a['data'].get('category') not in CIRCLE_CATEGORIES:continue
            box=a['data']['bbox']
            points=[q for bid in net.get('branch_ids',[]) for q in branch_map.get(bid,{}).get('path',[])]
            ring=False
            if source_signal is not None:
                x1,y1,x2,y2=map(int,box);patch=(source_signal[max(0,y1-2):y2+3,max(0,x1-2):x2+3]<180).astype(np.uint8)
                contours,hierarchy=cv2.findContours(patch,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
                ring=hierarchy is not None and any(h[3]>=0 and cv2.contourArea(c)>=4 for c,h in zip(contours,hierarchy[0]))
            if not ring and points and all(box[0]-2<=x<=box[2]+2 and box[1]-2<=y<=box[3]+2 for x,y in points):
                assignments[tid]=None
                rejected_contacts.append(dict(terminal_id=tid,component_bbox=box,
                    reason='terminal_glyph_without_external_wire'))

        # An unlabelled chip contact needs a physical anchor or a continuous
        # original corridor. Otherwise isolated OCR remnants can be assigned
        # as new chip pins and produce spurious singleton networks.
        if source_signal is not None:
            from .chip_contact_evidence import original_corridor
            for net in topology.get('nets',[]):
                for tid in net['terminal_ids']:
                    assignment=assignments.get(tid)
                    if (not assignment or assignment['data'].get('category')!='chip'
                            or assignment.get('upstream_relation_index') is not None
                            or assignment['distance']<3):continue
                    point=terminals[tid]['point']
                    text_risk=any(r['bbox'][0]-2<=point[0]<=r['bbox'][2]+2
                                  and r['bbox'][1]-2<=point[1]<=r['bbox'][3]+2
                                  for r in topology.get('input_diagnostics',{}).get('cleanup_damage_regions',[]))
                    anchored=any((other:=assignments.get(peer)) and peer!=tid
                                 and (other['data'].get('category')!='chip'
                                      or other.get('upstream_relation_index') is not None)
                                 for peer in net['terminal_ids'])
                    if anchored and not text_risk:continue
                    transparent=[p['bbox'] for p in measured_pads
                                 if p.get('origin') in {'original_empty_chip_pin_pad','original_numbered_pin_frame_entry'}]
                    witness=original_corridor(source_signal,point,assignment['anchor_point'],transparent,measured_boundary=True)
                    if not witness['supported']:
                        assignments[tid]=None
                        rejected_contacts.append(dict(terminal_id=tid,component_bbox=assignment['data']['bbox'],
                            reason='unanchored_unknown_chip_contact_without_continuous_ink',evidence=witness))

        self._attach_shared_symbol_contacts(topology, assignments, valid_components, source_image)
        resolved = []
        for index, connection in enumerate(connections, 1):
            start_id = connection["start_terminal_id"]
            end_id = connection["end_terminal_id"]
            resolved.append({
                "segment_id": index,
                "branch_ids": list(connection.get("branch_ids", [])),
                "net_id": connection["net_id"],
                "segment": connection["segment"],
                "start_connected": assignments.get(start_id),
                "end_connected": assignments.get(end_id),
                "start_terminal_id": start_id,
                "end_terminal_id": end_id,
            })
        topology["terminal_assignments"] = assignments
        topology['contact_evidence_rejections']=rejected_contacts
        return resolved

    def _attach_shared_symbol_contacts(self, topology, assignments, components, source_image):
        """箭头紧贴芯片且原图存在连续导线时，记录同网的额外边界接触。

        不修改箭头文本归属。最大符号—芯片框间隙 6px、原图走廊墨迹比例
        至少 0.85，限制近邻符号情况；每个接触保留原端点和像素证据。
        空心 Circle 同样按端口处理，内部不要求墨迹；外侧至少三点有证据。
        通道最小值阈值 180 用于黑色和彩色深线，走廊半径 1px 容忍抗锯齿。
        额外要求独立外侧窄线迹；3px 内的尖端画法可由完整外线干证明，
        4px 情况还需已有语义行。重叠空心端子要求真实孔洞和语义行共同支持。
        """
        if source_image is None:
            return
        signal = np.min(source_image,axis=2) if source_image.ndim==3 else source_image
        h,w = signal.shape
        terminal_by_id = {t['id']:t for t in topology.get('terminals',[])}
        additions=[]
        next_id=max(terminal_by_id,default=-1)+1
        for terminal_id, assignment in list(assignments.items()):
            if not assignment or assignment['data'].get('category') not in (CIRCLE_CATEGORIES | {'arrow'}):
                continue
            terminal=terminal_by_id[terminal_id]
            ax1,ay1,ax2,ay2=assignment['data']['bbox']
            for component in components:
                if component.get('category')!='chip':
                    continue
                x1,y1,x2,y2=component['bbox']
                gap=hypot(max(x1-ax2,ax1-x2,0),max(y1-ay2,ay1-y2,0))
                if gap>6:
                    continue
                # 空心端口的内部是符号画法；先从面向芯片的符号边界求
                # 接触候选，再核查符号外侧原图线，不跨空白连接远处器件。
                px,py=terminal['point']
                near=(min(max(px,x1),x2),min(max(py,y1),y2))
                bx=min(max(near[0],ax1),ax2);by=min(max(near[1],ay1),ay2)
                meta=self._candidate_cost((bx,by),terminal.get('tangent',(0,0)),component)
                if not meta or meta['cost']>=self.floating_cost or meta['distance']>40:
                    continue
                axis=1 if meta['boundary_side'] in ('left','right') else 0
                row_verified=False
                for relation in topology.get('pin_relations',[]):
                    box=relation.get('pin_no_bbox') or relation.get('pin_name_bbox')
                    same_side=relation.get('side')==meta['boundary_side']
                    if box and not relation.get('side') and assignment['data']['category'] in CIRCLE_CATEGORIES:
                        normal_axis=0 if axis==1 else 1
                        edge=meta['anchor_point'][normal_axis]
                        normal_distance=max(box[normal_axis]-edge,edge-box[normal_axis+2],0)
                        same_side=normal_distance<=max(4,(box[normal_axis+2]-box[normal_axis])*0.6)
                    if box and same_side:
                        center=(box[axis]+box[axis+2])/2
                        if abs(meta['anchor_point'][axis]-center)<=max(3,(box[axis+2]-box[axis])*0.5+2):
                            row_verified=True
                            break
                marker_witness=next((m for m in topology.get('input_diagnostics',{}).get(
                    'terminal_mask_preservation',{}).get('inline_markers',[]) if
                    m.get('evidence')=='continuous_original_arrow_wire_at_existing_chip_boundary'
                    and tuple(m.get('bbox',()))==tuple(assignment['data']['bbox'])
                    and tuple(m.get('component_bbox',()))==tuple(component['bbox'])
                    and m.get('contact_side')==meta['boundary_side']),None)
                witness=exterior_witness(source_image,assignment['data']['bbox'],component['bbox'],
                                         meta['boundary_side'],meta['anchor_point'],
                                         semantic_row_verified=row_verified)
                if marker_witness:
                    # This stronger witness includes the entire original path
                    # from chip edge through the glyph and eight exterior stem
                    # pixels. The ordinary inter-box corridor can be empty
                    # when the arrow tip touches the chip edge exactly.
                    witness.update(accepted=True, original_boundary_marker=marker_witness)
                # 空心端子位于芯片边界上，检测框可能重叠；必须同时有孔洞、
                # 原语义行和符号外侧真实引线，不能仅凭 Circle 类别共享接触。
                if (not witness['accepted'] and assignment['data']['category'] in CIRCLE_CATEGORIES
                        and gap==0 and row_verified and witness['external_stem_samples']>=4
                        and hollow_terminal_witness(source_image,meta['anchor_point'])):
                    witness['accepted']=True
                    witness['hollow_terminal_rendering']=True
                if not witness['accepted']:
                    topology.setdefault('shared_contact_rejections',[]).append(
                        dict(terminal_id=terminal_id,component_bbox=component['bbox'],
                             reason='no_independent_exterior_wire',evidence=witness))
                    continue
                start=np.asarray(terminal['point'],float)
                end=np.asarray(meta['anchor_point'],float)
                inward=np.asarray(terminal.get('tangent',(0,0)),float)
                delta=end-start
                # 芯片应在线尾外侧；不能跨越或穿过另一侧的导线主体。
                if np.linalg.norm(delta)>1 and float(np.dot(delta,inward))>0:
                    continue
                xs,ys=EvidenceGuidedSkeletonRefiner._line_samples(start,end)
                support=[]
                for px,py in zip(xs,ys):
                    if ax1<=px<=ax2 and ay1<=py<=ay2:
                        continue
                    patch=signal[max(0,py-1):min(h,py+2),max(0,px-1):min(w,px+2)]
                    support.append(bool(patch.size and np.min(patch)<180))
                ratio=float(np.mean(support)) if support else (1.0 if marker_witness else 0)
                if ratio<0.85 or (len(support)<3 and not marker_witness):
                    continue
                net=next((n for n in topology['nets'] if terminal_id in n['terminal_ids']),None)
                if net is None:
                    continue
                duplicate=any(a and a['data'].get('category')=='chip' and
                              tuple(a['data'].get('bbox',()))==tuple(component['bbox']) and
                              self._anchor_distance_local(a.get('anchor_point'),meta['anchor_point'])<3
                              for t,a in assignments.items() if t in net['terminal_ids'])
                if duplicate:
                    continue
                chips=[c for c in components if c.get('category')=='chip']
                authority_box=topology.get('input_diagnostics',{}).get('pin_relation_chip_bbox')
                authoritative=[c for c in chips if tuple(c['bbox'])==tuple(authority_box)] if authority_box else chips
                ports=upstream_pin_ports(topology.get('pin_relations',[]),component['bbox']) if (
                    len(authoritative)==1 and component is authoritative[0]) else []
                port=locate_upstream_port(ports,meta['boundary_side'],meta['anchor_point'])
                if port is not None and any(a and a['data'].get('category')=='chip'
                        and tuple(a['data']['bbox'])==tuple(component['bbox'])
                        and a.get('upstream_relation_index')==port['relation_index']
                        for a in assignments.values()):
                    topology.setdefault('shared_contact_rejections',[]).append(dict(
                        terminal_id=terminal_id,component_bbox=component['bbox'],
                        reason='upstream_pin_port_already_occupied',
                        upstream_relation_index=port['relation_index']))
                    continue
                extra=dict(terminal,id=next_id,point=tuple(meta['anchor_point']),
                           contact_origin='shared_symbol_boundary',source_terminal_id=terminal_id,
                           contact_evidence=dict(ink_support=ratio,bbox_gap_px=gap,
                                                 outside_wire_witness=witness,
                                                 source_point=terminal['point'],symbol_boundary_point=(bx,by),
                                                 symbol_category=assignment['data']['category'],anchor_point=meta['anchor_point']))
                extra_assignment=dict(type='component',data=component,distance=meta['distance'],
                                      anchor_point=meta['anchor_point'],boundary_source=meta['boundary_source'],
                                      boundary_side=meta['boundary_side'],assignment_cost=meta['cost'],
                                      contact_origin='shared_symbol_boundary',contact_evidence=extra['contact_evidence'])
                if port is not None:
                    extra_assignment['upstream_relation_index']=port['relation_index']
                    extra_assignment['upstream_port']=dict(port)
                additions.append(extra);assignments[next_id]=extra_assignment
                net['terminal_ids'].append(next_id);next_id+=1
        topology['terminals'].extend(additions)

    @staticmethod
    def _anchor_distance_local(first,second):
        return hypot(first[0]-second[0],first[1]-second[1]) if first and second else float('inf')


class TopologyConsistencyFeedback:
    """类TopologyConsistencyFeedback：负责实现相关处理逻辑。"""

    def __init__(self, max_assignment_cost=5.0, contour_overlap_threshold=0.55,
                 reasoner=None, assigner=None):
        self.max_assignment_cost = max_assignment_cost
        self.contour_overlap_threshold = contour_overlap_threshold
        # 反馈复用主流程配置，不能重新实例化默认对象导致规则漂移。
        self.reasoner = reasoner or JunctionTopologyReasoner()
        self.assigner = assigner or PinBoundaryAssigner()

    @staticmethod
    def _component_key(assignment):
        if not assignment or assignment.get("type") != "component":
            return None
        data = assignment.get("data", {})
        return (data.get("category"), tuple(data.get("bbox", ())))

    @staticmethod
    def _inside_fraction(path, bbox, margin=3):
        if not path or not bbox:
            return 0.0
        x1, y1, x2, y2 = bbox
        inside = sum(
            x1 - margin <= point[0] <= x2 + margin and
            y1 - margin <= point[1] <= y2 + margin
            for point in path
        )
        return inside / max(1, len(path))

    @staticmethod
    def _anchor_distance(first, second):
        if not first or not second:
            return float("inf")
        return hypot(first[0] - second[0], first[1] - second[1])

    def correct(self, topology, connections, components=None, source_image=None):
        """将轮廓误线的拒绝落实到分支图，再重建网络、端点和归属。

        只删除已拒绝路线中、位于同一器件框内的分支，不整条删除共享路径。
        无法定位到分支的拒绝保留待审证据；重复路线仅按端点 ID 去重，
        不因锚点相距 5px 就合并不同引脚。最多三轮避免异常输入无限反馈。
        """
        issues=[]
        rejected=list(topology.get('rejected_branches',[]))
        for iteration in range(3):
            assignments=topology.get('terminal_assignments',{})
            for terminal_id,assignment in list(assignments.items()):
                if assignment and float(assignment.get('assignment_cost',float('inf')))>self.max_assignment_cost:
                    assignments[terminal_id]=None
                    issues.append(dict(type='low_evidence_assignment_rejected',terminal_id=terminal_id,
                                       cost=assignment.get('assignment_cost')))
            branch_map={b['id']:b for b in topology.get('branches',[])}
            remove=set()
            kept=[];signatures=set()
            for connection in connections:
                start_id,end_id=connection['start_terminal_id'],connection['end_terminal_id']
                first,second=assignments.get(start_id),assignments.get(end_id)
                connection['start_connected']=first;connection['end_connected']=second
                first_key,second_key=self._component_key(first),self._component_key(second)
                path=connection.get('segment',(None,None,[]))[2] or []
                if first_key is not None and first_key==second_key:
                    bbox=first['data'].get('bbox',())
                    overlap=self._inside_fraction(path,bbox)
                    if overlap>=self.contour_overlap_threshold:
                        candidates=[b for b in connection.get('branch_ids',[])
                                    if b in branch_map and self._inside_fraction(branch_map[b]['path'],bbox)>=self.contour_overlap_threshold]
                        remove.update(candidates)
                        issues.append(dict(type='component_contour_self_connection_rejected',
                                           segment_id=connection.get('segment_id'),net_id=connection.get('net_id'),
                                           component=first_key,path_overlap=overlap,
                                           removed_branch_ids=candidates,structure_corrected=bool(candidates),
                                           source_terminal_ids=[start_id,end_id],iteration=iteration))
                        continue
                signature=(connection.get('net_id'),tuple(sorted((start_id,end_id))))
                if signature in signatures:
                    issues.append(dict(type='duplicate_connection_rejected',segment_id=connection.get('segment_id'),
                                       net_id=connection.get('net_id'),terminal_ids=[start_id,end_id]))
                    continue
                signatures.add(signature);kept.append(connection)
            if not remove:
                connections=kept
                break
            rejected.extend(dict(branch_map[b],rejection='component_contour') for b in sorted(remove))
            topology['branches']=[b for b in topology['branches'] if b['id'] not in remove]
            for node in topology['nodes']:
                node['half_edges']=[b for b in node.get('half_edges',[]) if b not in remove]
            # 网络必须依据修正后的图重新构建，禁止仅删 route 而保留原导通成员。
            topology=self.reasoner.reconstruct(topology,source_image,components)
            connections=self.assigner.assign(topology,components or [],source_image)
        else:
            issues.append(dict(type='feedback_iteration_limit',requires_review=True))
        for index,connection in enumerate(connections,1):
            connection['segment_id']=index
        topology['net_connections']=connections
        topology['rejected_branches']=rejected
        topology['consistency_issues']=issues
        return connections,issues
