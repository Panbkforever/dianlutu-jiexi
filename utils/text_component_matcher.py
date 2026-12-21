from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES)

import numpy as np
import cv2
from typing import List, Dict, Tuple
import os
import re
from pathlib import Path
import platform
import json
from .star_flow_matcher import STARFlowMatcher
from .star_joint_matcher import JointConfig, STARJointMatcher
from .star_joint_semantics import parse_text_features, resolved_text_parts
from .chip_text_policy import is_collection_only, mark_chip_collected_text

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# 类别映射表
CATEGORY_MAP = {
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

# 箭头参与直接文本归属；端点名称角色及单文本容量由绑定后端共同约束。
ENDPOINT_CATEGORIES = SYMBOL_ENDPOINT_CATEGORIES | {"arrow"}
# 可视化颜色配置
COLOR_MAP = {
    "chip": (0, 128, 255), "capacitor": (0, 255, 0), "resistor": (255, 0, 0),
    "ground": (255, 255, 0), "line_connector": (128, 0, 128), "text": (0, 0, 255),
    "match_line": (255, 0, 255)
}

# 特殊字符替换字典
CHAR_REPLACE = {"μ": "u", "Ω": "ohm"}

# ====================== 新增：跨平台字体配置 ======================
def get_available_font_path():
    """函数get_available_font_path：执行对应的数据处理逻辑。"""
    system = platform.system()
    font_paths = []
    
    # IOU特征权重提升
    if system == "Windows":
        font_paths = [
            "C:/Windows/Fonts/simhei.ttf",      # 黑体
            "C:/Windows/Fonts/simsun.ttc",      # 宋体
            "C:/Windows/Fonts/msyh.ttc",        # 微软雅黑
            "C:/Windows/Fonts/arial.ttf"        # 备选英文
        ]
    
    # Windows 系统常见中文字体路径
    elif system == "Darwin":
        font_paths = [
            "/Library/Fonts/SimHei.ttf",        # 黑体
            "/System/Library/Fonts/PingFang.ttc", # 苹方
            "/Library/Fonts/Arial.ttf"          # 备选英文
        ]
    
    # macOS 系统常见中文字体路径
    elif system == "Linux":
        font_paths = [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",  # 开源中文字体
            "/usr/share/fonts/truetype/arphic/ukai.ttc",              # 文鼎楷体
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf"         # 备选
        ]
    
    # 检查字体文件是否存在
    for font_path in font_paths:
        if os.path.exists(font_path):
            return font_path
    
    # Linux 系统常见中文字体路径
    return None

# 获取全局可用字体路径
AVAILABLE_FONT_PATH = get_available_font_path()


class TextComponentMatcher:
    """
    文本与元件匹配器
    用于将检测到的文本与元件进行匹配关联
    """
    
    def __init__(self, backend=None, joint_config=None):
        """默认使用联合绑定；环境开关保留旧 STARFlow 供固定输入对照。"""
        self.backend = backend or os.environ.get("PCB_TEXT_MATCHER", "star_joint")
        if self.backend not in {"star_joint", "star_flow"}:
            raise ValueError("文本绑定后端必须是 star_joint 或 star_flow")
        self.star_flow_matcher = STARFlowMatcher()
        self.joint_matcher = STARJointMatcher(joint_config or JointConfig.from_json(
            os.environ.get("PCB_STAR_JOINT_CONFIG")))
        self.last_star_diagnostics = {}
        self.last_explanatory_texts = []
        self.last_lack_component_texts = []
    
    @staticmethod
    def get_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """计算原始像素坐标的中心"""
        x1, y1, x2, y2 = bbox
        return (x1+x2)/2, (y1+y2)/2

    @staticmethod
    def calc_original_distance(pt1: Tuple[float, float], pt2: Tuple[float, float]) -> float:
        """计算原始像素欧氏距离"""
        return np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)

    @staticmethod
    def is_numeric_unit_annotation(text: str) -> bool:
        """判断是否为数值/范围加物理单位的注释，避免其被芯片优先绑定截走。"""
        normalized = str(text).strip()
        normalized = normalized.replace("μ", "u").replace("µ", "u")
        normalized = normalized.replace("Ω", "ohm")
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized:
            return False

        number = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
        si_prefix = r"[pnumkKMGT]?"
        unit = r"(?:ohm|[fFhH]|Hz|V(?:AC|DC)?|A(?:AC|DC)?|W|°C|%)"
        boundary = r"(?:^|[\s,;:=()\[\]])"
        value_with_unit = re.compile(
            rf"{boundary}{number}\s*{si_prefix}\s*{unit}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        resistor_short_value = re.compile(
            rf"{boundary}{number}\s*[kKmM](?![A-Za-z0-9])"
        )
        ranged_value_with_unit = re.compile(
            rf"{boundary}{number}\s*(?:-|~|to)\s*"
            rf"{number}\s*{si_prefix}\s*{unit}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        return bool(
            value_with_unit.search(normalized) or
            resistor_short_value.search(normalized) or
            ranged_value_with_unit.search(normalized)
        )

    @staticmethod
    def build_tolerant_chip_mask(chip_comp: Dict):
        """函数build_tolerant_chip_mask：执行对应的数据处理逻辑。"""
        segmentation = chip_comp.get("segmentation") or []
        if len(segmentation) < 3:
            return None

        try:
            points = np.asarray(segmentation, dtype=np.float32).reshape(-1, 2)
        except (TypeError, ValueError):
            return None
        if len(points) < 3 or not np.isfinite(points).all():
            return None

        cx1, cy1, cx2, cy2 = map(float, chip_comp["bbox"])
        cx1, cx2 = min(cx1, cx2), max(cx1, cx2)
        cy1, cy2 = min(cy1, cy2), max(cy1, cy2)
        origin_x = int(np.floor(cx1))
        origin_y = int(np.floor(cy1))
        mask_w = max(1, int(np.ceil(cx2)) - origin_x + 1)
        mask_h = max(1, int(np.ceil(cy2)) - origin_y + 1)

        local_points = np.rint(points - np.array([origin_x, origin_y])).astype(np.int32)
        local_points[:, 0] = np.clip(local_points[:, 0], 0, mask_w - 1)
        local_points[:, 1] = np.clip(local_points[:, 1], 0, mask_h - 1)
        mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
        cv2.fillPoly(mask, [local_points], 255)
        if cv2.countNonZero(mask) == 0:
            return None

        # 掩膜边界容差为局部掩膜对角线的 1%，限制在 1～8 像素；
        # 闭运算与膨胀用于容忍分割边缘偏差，不修改检测框或 OCR 来源坐标。
        tolerance = max(1, min(8, int(round(np.hypot(mask_w, mask_h) * 0.01))))
        kernel_size = tolerance * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)
        return origin_x, origin_y, mask

    @staticmethod
    def text_coverage_in_mask(text_box, mask_data) -> Tuple[float, bool]:
        """函数text_coverage_in_mask：执行对应的数据处理逻辑。"""
        origin_x, origin_y, mask = mask_data
        tx1, ty1, tx2, ty2 = map(float, text_box)
        tx1, tx2 = min(tx1, tx2), max(tx1, tx2)
        ty1, ty2 = min(ty1, ty2), max(ty1, ty2)

        px1, py1 = int(np.floor(tx1)), int(np.floor(ty1))
        px2, py2 = int(np.ceil(tx2)), int(np.ceil(ty2))
        full_area = max((px2 - px1) * (py2 - py1), 1)
        mx1 = max(0, px1 - origin_x)
        my1 = max(0, py1 - origin_y)
        mx2 = min(mask.shape[1], px2 - origin_x)
        my2 = min(mask.shape[0], py2 - origin_y)

        covered = 0
        if mx2 > mx1 and my2 > my1:
            covered = cv2.countNonZero(mask[my1:my2, mx1:mx2])
        coverage_ratio = covered / full_area

        center_x = int(round((tx1 + tx2) / 2.0)) - origin_x
        center_y = int(round((ty1 + ty2) / 2.0)) - origin_y
        center_in_mask = (
            0 <= center_x < mask.shape[1] and
            0 <= center_y < mask.shape[0] and
            mask[center_y, center_x] > 0
        )
        return coverage_ratio, center_in_mask

    @staticmethod
    def replace_special_chars(text: str) -> str:
        for old, new in CHAR_REPLACE.items():
            text = text.replace(old, new)
        return text

    def visualize_matching_result(
        self,
        matches: List[Dict],
        text_data: List[Dict],
        img_w: int,
        img_h: int,
        save_path: str = "matching_result.png"
    ) -> None:
        """可视化匹配结果"""
        # 创建一个更大的画布，为图例预留空间
        legend_width = 150  # 为图例预留宽度
        canvas_w = img_w + legend_width
        canvas = np.ones((img_h, canvas_w, 3), dtype=np.uint8) * 255
        # 在主图区域绘制芯片分割轮廓（偏移到右侧，为图例留出空间）
        for item in matches:
            comp = item["component"]
            if comp["category"] == "chip" and "segmentation" in comp and comp["segmentation"]:
                # 偏移所有坐标，为左侧图例腾出空间
                offset_x = legend_width
                seg_points = np.array(comp["segmentation"], dtype=np.int32)
                seg_points[:, 0] += offset_x  # 如果都找不到，返回None使用默认字体
                cv2.polylines(canvas, [seg_points], isClosed=True, color=COLOR_MAP["chip"], thickness=3)
                comp_center = self.get_center(comp["bbox"])
                comp_center_with_offset = (comp_center[0] + offset_x, comp_center[1])
                cv2.putText(canvas, "芯片(chip)", (int(comp_center_with_offset[0]-30), int(comp_center_with_offset[1])), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_MAP["chip"], 2)

        # 在主图区域绘制元件检测框（偏移到右侧，为图例留出空间）
        for item in matches:
            comp = item["component"]
            c_x1, c_y1, c_x2, c_y2 = comp["bbox"]
            # 偏移所有坐标，为左侧图例腾出空间
            offset_x = legend_width
            c_x1 += offset_x
            c_x2 += offset_x
            color = COLOR_MAP.get(comp["category"], (100, 100, 100))
            cv2.rectangle(canvas, (c_x1, c_y1), (c_x2, c_y2), color, 2)
            # 使用英文标签确保正常显示
            english_categories = {
                "chip": "Chip",
                "capacitor": "Capacitor",
                "resistor": "Resistor",
                "ground": "Ground",
                "line_connector": "Line Connector"
            }
            category_name = english_categories.get(comp['category'], comp['category'])
            comp_label = f"{category_name} {comp['conf']:.2f}"
            cv2.putText(canvas, comp_label, (c_x1, c_y1-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # 在主图区域绘制文本（偏移到右侧，为图例留出空间）
        for text in text_data:
            t_x1, t_y1, t_x2, t_y2 = text["coord"]
            # 偏移所有坐标，为左侧图例腾出空间
            offset_x = legend_width
            t_x1 += offset_x
            t_x2 += offset_x
            cv2.rectangle(canvas, (t_x1, t_y1), (t_x2, t_y2), COLOR_MAP["text"], 2)
            display_text = self.replace_special_chars(text["text"])
            text_center = self.get_center(text["coord"])
            text_center_with_offset = (text_center[0] + offset_x, text_center[1])
            # [消融] 3T-PSAM: 移除多级空间锚定，退化为单一中心点距离阈值
            if PIL_AVAILABLE:
                img_pil = Image.fromarray(canvas)
                draw = ImageDraw.Draw(img_pil)
                try:
                    if AVAILABLE_FONT_PATH:
                        font = ImageFont.truetype(AVAILABLE_FONT_PATH, 12)
                    else:
                        font = ImageFont.load_default()
                except (IOError, Exception):
                    font = ImageFont.load_default()
                draw.text((int(text_center_with_offset[0]-10), int(text_center_with_offset[1])), display_text, font=font, fill=(0, 0, 255))
                canvas = np.array(img_pil)
            else:
                cv2.putText(canvas, display_text, (int(text_center_with_offset[0]-10), int(text_center_with_offset[1])), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_MAP["text"], 1)
            cv2.putText(canvas, f"{text['conf']:.2f}", (t_x1, t_y1-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLOR_MAP["text"], 1)

        # 在主图区域绘制匹配连线（偏移到右侧，为图例留出空间）
        for item in matches:
            comp = item["component"]
            matched_texts = item["matched_texts"]
            if not matched_texts:
                continue
            # 应用偏移量到元件中心
            offset_x = legend_width
            comp_bbox = list(comp["bbox"])
            comp_bbox[0] += offset_x  # 只使用中心点距离计算得分，不使用IOU、方位、尺寸比等多级特征
            comp_bbox[2] += offset_x  # 只偏移x坐标
            comp_center = self.get_center(comp_bbox)
            for text in matched_texts:
                text_coord = text.get("coord")
                if not text_coord:
                    continue
                text_center = self.get_center(text_coord)
                text_center_with_offset = (
                    text_center[0] + offset_x,
                    text_center[1]
                )
                cv2.line(canvas, (int(comp_center[0]), int(comp_center[1])),
                         (int(text_center_with_offset[0]), int(text_center_with_offset[1])),
                         COLOR_MAP["match_line"], 2, lineType=cv2.LINE_AA)

        # 在最左边绘制图例，上下居中
        total_legend_items = len(COLOR_MAP)
        legend_height_needed = total_legend_items * 20
        # 使用PIL绘制中文文本
        start_y = max(20, (img_h - legend_height_needed) // 2)
        
        for idx, (cat, color) in enumerate(COLOR_MAP.items()):
            # 统一使用英文标签
            english_labels = {
                "chip": "Chip",
                "capacitor": "Capacitor",
                "resistor": "Resistor",
                "ground": "Ground",
                "line_connector": "Line Connector",
                "match_line": "Match Line",
                "text": "Text"
            }
            label = english_labels.get(cat, cat)
            
            legend_y = start_y + idx * 20
            
            # 绘制颜色块
            cv2.rectangle(canvas, (10, legend_y-8), (25, legend_y+8), color, -1)
            
            # 处理OCR文本结果
            cv2.putText(canvas, label, (30, legend_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        cv2.imwrite(save_path, canvas)
        print(f"✅ 可视化结果已保存到： {save_path}")

    def optimal_text_component_matching(
        self,
        texts: List[Dict],
        comps: List[Dict]
    ) -> Tuple[List[Dict], int, int]:
        """保留芯片几何收纳，将其余文本交给所选归属后端，完整返回所有器件。"""
        # 每张图清空诊断，防止复用实例时将上一张图的说明性文本写入本图。
        self.last_star_diagnostics = {}
        self.last_explanatory_texts = []
        self.last_lack_component_texts = []
        # 自动推断图片尺寸
        all_x = []
        all_y = []
        for t in texts:
            x1, y1, x2, y2 = t["coord"]
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])
        for c in comps:
            x1, y1, x2, y2 = c["bbox"]
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])
        img_w = max(all_x) + 10 if all_x else 500
        img_h = max(all_y) + 10 if all_y else 500
        print(f"✅ 自动推断图片尺寸：{img_w}x{img_h}")
        
        # 步骤1：过滤低置信度元件。文本分类置信度只用于后续普通元件匹配；
        # 芯片内部文本先按几何关系绑定，不受文本类别及分类置信度影响。
        # 仅置信度至少 0.4 的芯片检测参与几何收纳；此处不按相同门槛过滤普通器件。
        CHIP_CONF_THRESH = 0.4
        valid_comps = [
            c for c in comps
            if (c["category"] != "chip" or
                float(c.get("conf", 0.0)) >= CHIP_CONF_THRESH)
        ]
        
        # 步骤2：分离芯片和普通元件
        chip_comps = [c for c in valid_comps if c["category"] == "chip"]
        normal_comps = [c for c in valid_comps if c["category"] != "chip"]
        
        # 步骤3：初始化匹配结果
        matched_text_indices = set()
        match_result = []
        for c in valid_comps:
            match_result.append({
                "component": c,
                "matched_texts": [],
                "match_type": "chip_contain" if c["category"] == "chip" else "star_flow_pending"
            })
        
        # 独立 DNI 标记优先绑定最近的电容或电阻，避免被芯片或其他器件截走。
        # 距离为文本框与器件框之间的最短欧氏距离（像素）；重叠或同距时按框中心
        # 距离、器件原始顺序依次打破平局。不设距离上限；没有电容或电阻时保留原流程。
        dni_candidates = [c for c in normal_comps if c.get("category") in {"capacitor", "resistor"}]
        for text_idx, text in enumerate(texts):
            if (str(text.get("text", "")).strip().upper() != "DNI" or
                    not dni_candidates or is_collection_only(text)):
                continue
            tx1, ty1, tx2, ty2 = map(float, text["coord"])
            tx1, tx2 = sorted((tx1, tx2))
            ty1, ty2 = sorted((ty1, ty2))
            def distance_key(component):
                cx1, cy1, cx2, cy2 = map(float, component["bbox"])
                cx1, cx2 = sorted((cx1, cx2))
                cy1, cy2 = sorted((cy1, cy2))
                gap = np.hypot(max(cx1 - tx2, tx1 - cx2, 0.0),
                               max(cy1 - ty2, ty1 - cy2, 0.0))
                center = np.hypot((cx1 + cx2 - tx1 - tx2) / 2,
                                  (cy1 + cy2 - ty1 - ty2) / 2)
                return gap, center
            component = min(dni_candidates, key=distance_key)
            features = parse_text_features(text)
            roles, parts = resolved_text_parts(text, features, component["category"], "attribute")
            bound = dict(text, star_role="attribute", star_roles=roles, text_parts=parts,
                         parsed_attributes=features.attributes, semantic_features=features.as_dict(),
                         binding_rule="dni_nearest_capacitor_or_resistor")
            for result in match_result:
                if result["component"] is component:
                    result["matched_texts"].append(bound)
                    result["match_type"] = "dni_nearest_capacitor_or_resistor"
                    break
            matched_text_indices.add(text_idx)

        # 步骤4：芯片一对多几何绑定。
        # 数值+物理单位文本不进入芯片分支，继续留给后续普通元件匹配。
        # 处理检测框坐标和空间位置
        # 下列覆盖率均以文本框面积为分母，不是芯片面积，也不是分类置信度。
        CHIP_PARTIAL_BBOX_OVERLAP = 0.60  # 有掩膜时，先要求检测框覆盖文本至少 60%。
        CHIP_MASK_BOUNDARY_COVERAGE = 0.35  # 再要求中心在掩膜内，或掩膜覆盖文本至少 35%。
        CHIP_BBOX_CORE_INSET_RATIO = 0.15  # 无掩膜时，芯片框四边各向内缩该方向尺寸的 15%。
        CHIP_BBOX_STRONG_OVERLAP = 0.95  # 检测框覆盖文本至少 95% 时可直接收纳，不依赖掩膜。
        CHIP_BBOX_CORE_OVERLAP = 0.75  # 无掩膜须同时满足中心在核心区、覆盖率至少 75%。
        chip_mask_data = {
            id(chip_comp): self.build_tolerant_chip_mask(chip_comp)
            for chip_comp in chip_comps
        }

        for text_idx, text in enumerate(texts):
            if text_idx in matched_text_indices:
                continue
            if not str(text.get("text", "")).strip():
                continue
            if self.is_numeric_unit_annotation(text.get("text", "")):
                continue

            tx1, ty1, tx2, ty2 = map(float, text["coord"])
            tx1, tx2 = min(tx1, tx2), max(tx1, tx2)
            ty1, ty2 = min(ty1, ty2), max(ty1, ty2)
            text_area = max((tx2 - tx1) * (ty2 - ty1), 1e-6)
            text_center = ((tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0)

            best_chip = None
            best_chip_score = -1.0
            for chip_comp in chip_comps:
                cx1, cy1, cx2, cy2 = map(float, chip_comp["bbox"])
                cx1, cx2 = min(cx1, cx2), max(cx1, cx2)
                cy1, cy2 = min(cy1, cy2), max(cy1, cy2)
                chip_w = max(cx2 - cx1, 1e-6)
                chip_h = max(cy2 - cy1, 1e-6)

                inter_w = max(0.0, min(tx2, cx2) - max(tx1, cx1))
                inter_h = max(0.0, min(ty2, cy2) - max(ty1, cy1))
                bbox_overlap_ratio = (inter_w * inter_h) / text_area
                overlap_ratio = bbox_overlap_ratio

                # 强覆盖路径不依赖掩膜；不足时再依次检查掩膜支持或无掩膜核心区。
                if bbox_overlap_ratio >= CHIP_BBOX_STRONG_OVERLAP:
                    is_candidate = True
                else:
                    mask_data = chip_mask_data[id(chip_comp)]
                    if (bbox_overlap_ratio >= CHIP_PARTIAL_BBOX_OVERLAP and
                            mask_data is not None):
                        mask_overlap_ratio, center_in_mask = self.text_coverage_in_mask(
                            text["coord"], mask_data
                        )
                        overlap_ratio = max(bbox_overlap_ratio, mask_overlap_ratio)
                        is_candidate = (
                            center_in_mask or
                            mask_overlap_ratio >= CHIP_MASK_BOUNDARY_COVERAGE
                        )
                    elif mask_data is None:
                        # 无有效掩膜时，使用内缩核心区及较强覆盖率作为保守替代。
                        inset_x = chip_w * CHIP_BBOX_CORE_INSET_RATIO
                        inset_y = chip_h * CHIP_BBOX_CORE_INSET_RATIO
                        center_in_region = (
                            cx1 + inset_x <= text_center[0] <= cx2 - inset_x and
                            cy1 + inset_y <= text_center[1] <= cy2 - inset_y
                        )
                        is_candidate = (
                            center_in_region and
                            bbox_overlap_ratio >= CHIP_BBOX_CORE_OVERLAP
                        )
                    else:
                        is_candidate = False

                if not is_candidate:
                    continue

                chip_center = ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0)
                normalized_dist = self.calc_original_distance(
                    text_center, chip_center
                ) / max(np.hypot(chip_w, chip_h) / 2.0, 1e-6)
                centrality = max(0.0, 1.0 - normalized_dist)
                # 几何归属排序：覆盖证据占 75%，芯片中心接近程度占 25%。
                # 该排序不确认型号或引脚语义，“仅收纳”文本仍须保持下游禁用标记。
                chip_score = 0.75 * overlap_ratio + 0.25 * centrality

                if chip_score > best_chip_score:
                    best_chip_score = chip_score
                    best_chip = chip_comp

            if best_chip is not None:
                for res in match_result:
                    if res["component"] is best_chip:
                        res["matched_texts"].append(mark_chip_collected_text(text))
                        break
                matched_text_indices.add(text_idx)

        # 芯片几何绑定完成后，所有剩余文本直接进入普通元件候选集。
        valid_text_items = [
            (text_idx, text)
            for text_idx, text in enumerate(texts)
            if text_idx not in matched_text_indices and not is_collection_only(text)
        ]
        valid_texts = [text for _, text in valid_text_items]
        valid_text_indices = [text_idx for text_idx, _ in valid_text_items]
        
        # 文本类别只作为软语义势；每条文本均可选择空归属。
        # 普通器件、两类端点和箭头参与统一绑定，芯片与连接点不参与。
        attribute_categories = (set(CATEGORY_MAP.values()) - {"chip"}) | ENDPOINT_CATEGORIES
        star_comps = [
            comp for comp in normal_comps
            if comp.get("category") in attribute_categories
        ]
        active_matcher = self.joint_matcher if self.backend == "star_joint" else self.star_flow_matcher
        star_assignments, rejected_local_indices, diagnostics = active_matcher.match(valid_texts, star_comps)
        self.last_star_diagnostics = diagnostics

        for assignment in star_assignments:
            original_text_index = valid_text_indices[assignment.text_index]
            component = star_comps[assignment.component_index]
            matched_text = dict(valid_texts[assignment.text_index])
            matched_text["star_role"] = assignment.role
            matched_text["star_affinity"] = round(assignment.affinity, 6)
            matched_text["star_cost"] = assignment.cost
            if self.backend == "star_joint":
                detail = diagnostics.get("assignment_details", {}).get(assignment.text_index, {})
                matched_text["joint_group_id"] = detail.get("group_id")
                matched_text["parsed_attributes"] = detail.get("parsed_attributes", {})
                # roles与text_parts是完整语义结果；star_role保留为求解主角色兼容字段。
                matched_text['star_roles'] = detail.get('roles', [assignment.role])
                matched_text['text_parts'] = detail.get('text_parts', [])
                # 保留单位量纲、规范化文本等已算出的解析信息；最终选中角色仍以 star_role 为准。
                matched_text["semantic_features"] = detail.get("semantic_features", {})
                matched_text["decision_audit"] = detail.get("decision_audit")
                matched_text["joint_cost_semantics"] = "负的相对空归属增益；不含组奖励和冲突惩罚"

            for result in match_result:
                if result["component"] is component:
                    result["matched_texts"].append(matched_text)
                    result["match_type"] = self.backend
                    matched_text_indices.add(original_text_index)
                    break

        self.last_star_diagnostics["rejected_original_text_indices"] = [
            valid_text_indices[index] for index in rejected_local_indices
        ]
        rows = {row["text_index"]: row for row in diagnostics.get("rows", [])}
        for local_index in rejected_local_indices:
            row = rows.get(local_index, {})
            record = dict(valid_texts[local_index])
            record.update(owner_id=None, original_text_index=valid_text_indices[local_index],
                          processing_status="explanatory", exclude_from_semantic_binding=True,
                          decision_reason="无候选器件" if not star_comps else "空归属在当前模型中被选中",
                          ambiguous=row.get("ambiguous", True), candidates=row.get("candidates", []),
                          null_score=row.get("null_score"), decision_audit=row.get("audit"))
            if row.get('semantic') is not None:
                record['semantic_features'] = row['semantic']
            if row.get('decision') == 'lack component':
                record.update(processing_status='lack component',
                              expected_component_type=row.get('expected_component_type'),
                              decision_reason='缺少对应类型的检测器件')
                self.last_lack_component_texts.append(record)
            else:
                self.last_explanatory_texts.append(record)

        # 步骤7：补充所有原始元件的结果
        final_result = []
        valid_comp_map = {}
        for item in match_result:
            # 使用输入对象身份而非检测框作键，避免同框不同器件覆盖彼此。
            valid_comp_map[id(item["component"])] = item
        
        for c in comps:
            if id(c) in valid_comp_map:
                final_result.append(valid_comp_map[id(c)])
            else:
                final_result.append({
                    "component": c,
                    "matched_texts": [],
                    "match_type": "no_match"
                })
        
        for item in final_result:
            item["text_binding_backend"] = self.backend
        return final_result, img_w, img_h

    @staticmethod
    def _source_key(record):
        """用坐标与原文共同关联 OCR 来源，避免误删其它位置的同名文本。"""
        box = record.get("coord", record.get("bbox_coords", record.get("bbox")))
        try:
            box = tuple(round(float(v), 6) for v in box)
        except (TypeError, ValueError):
            return None
        text = record.get("text", record.get("extracted_content", str(record.get("data", ""))))
        return box, str(text).strip()

    def filter_explanatory_texts(self, records):
        """仅过滤下游语义视图；原始 OCR 和导线图像屏蔽仍使用完整文字。"""
        excluded = {self._source_key(t) for t in [*self.last_explanatory_texts, *self.last_lack_component_texts]}
        excluded.discard(None)
        return [record for record in records if self._source_key(record) not in excluded]
    
    def format_match_results(self, matches: List[Dict]) -> str:
        """函数format_match_results：执行对应的数据处理逻辑。"""
        result_lines = []
        result_lines.append("\n元件与文本匹配结果:")
        result_lines.append("-" * 50)
        
        for idx, item in enumerate(matches):
            comp = item["component"]
            texts = item["matched_texts"]
            comp_info = f"[{idx+1}] 元件：{comp['category']} | 检测框：{comp['bbox']}"
            text_list = [t["text"] + (
                " [processing_status=collection_only, exclude_from_downstream=true]"
                if is_collection_only(t) else "") for t in texts] if texts else ["无匹配文本"]
            result_lines.append(f"{comp_info} | 匹配文本：{', '.join(text_list)}")
        
        return "\n".join(result_lines)
    
    def save_component_text_match_artifacts(
        self,
        matches: List[Dict],
        text_data: List[Dict],
        output_dir: str,
        background_image=None,
    ) -> Tuple[str, str]:
        """在输出目录的 match 子目录保存绑定明细和成对配色可视化。"""
        match_dir = Path(output_dir) / "match"
        match_dir.mkdir(parents=True, exist_ok=True)
        text_path = match_dir / "componentText-match.txt"
        image_path = match_dir / "componentText-match_visualization.png"
        # 新增结构化产物，保留所有器件、全部文字归属与空归属记录。
        def json_default(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"无法序列化 {type(value).__name__}")
        payload = {"backend": self.backend, "components": matches,
                   "explanatory_texts": self.last_explanatory_texts,
                   "lack_component_texts": self.last_lack_component_texts}
        (match_dir / "text_binding_result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
        (match_dir / "explanatory_texts.json").write_text(
            json.dumps(self.last_explanatory_texts, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
        (match_dir / 'lack_component_texts.json').write_text(
            json.dumps(self.last_lack_component_texts, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')
        (match_dir / "text_binding_diagnostics.json").write_text(
            json.dumps(self.last_star_diagnostics, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")

        lines = ["器件与文本绑定结果", "=" * 80]
        pair_rows = []
        row_index = 0
        for component_index, item in enumerate(matches, 1):
            component = item.get("component", {})
            category = component.get("category", "unknown")
            bbox = component.get("bbox", "")
            for text in item.get("matched_texts", []):
                row_index += 1
                status = "collection_only" if is_collection_only(text) else "bound"
                role = '+'.join(text.get('star_roles', [])) or text.get("star_role", "")
                affinity = text.get("star_affinity", "")
                display_text = str(text.get("text", "")).replace("\n", " ")
                lines.append(
                    f"[{row_index}] status={status} component_index={component_index} "
                    f"component={category} component_bbox={bbox} text={display_text} "
                    f"text_bbox={text.get('coord', '')} role={role} affinity={affinity}"
                )
                pair_rows.append((component, text, status, row_index))
        if not pair_rows:
            lines.append("无器件与文本绑定")
        text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        self._visualize_component_text_pairs(
            matches,
            text_data,
            str(image_path),
            background_image,
        )
        return str(text_path), str(image_path)

    def _visualize_component_text_pairs(
        self,
        matches: List[Dict],
        text_data: List[Dict],
        save_path: str,
        background_image=None,
    ) -> None:
        """将每个器件—文本绑定对用同一种颜色的框和连线标出。"""
        if background_image is not None and getattr(background_image, "ndim", 0) in (2, 3):
            canvas = background_image.copy()
            if canvas.ndim == 2:
                canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
            elif canvas.shape[2] == 4:
                canvas = cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)
            canvas_h, canvas_w = canvas.shape[:2]
            shift_x = shift_y = 0.0
        else:
            boxes = []
            for text in text_data:
                if text.get("coord"):
                    boxes.append(text["coord"])
            for item in matches:
                if item.get("component", {}).get("bbox"):
                    boxes.append(item["component"]["bbox"])
            if boxes:
                min_x = min(float(box[0]) for box in boxes)
                min_y = min(float(box[1]) for box in boxes)
                max_x = max(float(box[2]) for box in boxes)
                max_y = max(float(box[3]) for box in boxes)
            else:
                min_x = min_y = 0.0
                max_x = max_y = 500.0
            margin = 60
            shift_x = margin - min_x
            shift_y = margin - min_y
            canvas_w = max(int(round(max_x - min_x + 2 * margin)), 200)
            canvas_h = max(int(round(max_y - min_y + 2 * margin)), 200)
            canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

        # BGR 颜色表；同一绑定对的器件框、文本框和连线使用同一颜色。
        palette = [
            (0, 90, 255), (0, 170, 0), (210, 70, 0), (190, 0, 190),
            (0, 160, 190), (0, 130, 230), (130, 0, 180), (30, 120, 30),
            (180, 80, 0), (80, 0, 180),
        ]

        def shifted_box(box):
            x1, y1, x2, y2 = map(float, box)
            return (
                int(round(min(x1, x2) + shift_x)),
                int(round(min(y1, y2) + shift_y)),
                int(round(max(x1, x2) + shift_x)),
                int(round(max(y1, y2) + shift_y)),
            )

        def center(box):
            x1, y1, x2, y2 = shifted_box(box)
            return ((x1 + x2) // 2, (y1 + y2) // 2)

        pair_index = 0
        bound_text_keys = set()
        bound_component_keys = set()
        for item in matches:
            component = item.get("component", {})
            component_box = component.get("bbox")
            for text in item.get("matched_texts", []):
                text_box = text.get("coord")
                if not component_box or not text_box:
                    continue
                pair_index += 1
                color = (
                    (150, 150, 150)
                    if is_collection_only(text)
                    else palette[(pair_index - 1) % len(palette)]
                )
                cbox = shifted_box(component_box)
                tbox = shifted_box(text_box)
                thickness = 2 if is_collection_only(text) else 3
                cv2.rectangle(canvas, cbox[:2], cbox[2:], color, thickness)
                cv2.rectangle(canvas, tbox[:2], tbox[2:], color, 2)
                cv2.line(canvas, center(component_box), center(text_box), color, 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"#{pair_index} {component.get('category', 'component')}",
                    (cbox[0], max(16, cbox[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                bound_text_keys.add(tuple(round(float(v), 6) for v in text_box))
                bound_component_keys.add(tuple(round(float(v), 6) for v in component_box))

        # 未绑定对象用灰色细框保留，便于判断是没有候选还是被拒识。
        for item in matches:
            component = item.get("component", {})
            component_box = component.get("bbox")
            if not component_box:
                continue
            key = tuple(round(float(v), 6) for v in component_box)
            if key in bound_component_keys:
                continue
            box = shifted_box(component_box)
            cv2.rectangle(canvas, box[:2], box[2:], (185, 185, 185), 1)
            cv2.putText(
                canvas,
                f"unbound {component.get('category', 'component')}",
                (box[0], max(16, box[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (120, 120, 120),
                1,
                cv2.LINE_AA,
            )
        for text in text_data:
            text_box = text.get("coord")
            if not text_box:
                continue
            key = tuple(round(float(v), 6) for v in text_box)
            if key in bound_text_keys:
                continue
            box = shifted_box(text_box)
            cv2.rectangle(canvas, box[:2], box[2:], (205, 205, 205), 1)

        cv2.putText(
            canvas,
            "same color = one component-text binding",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(save_path, canvas)

    def save_visualization(self, matches: List[Dict], text_data: List[Dict], output_dir: str) -> str:
        """保存可视化结果到指定目录"""
        # 自动推断图片尺寸
        all_x = []
        all_y = []
        for t in text_data:
            x1, y1, x2, y2 = t["coord"]
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])
        for c in matches:
            comp = c["component"]
            x1, y1, x2, y2 = comp["bbox"]
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])
        img_w = max(all_x) + 10 if all_x else 500
        img_h = max(all_y) + 10 if all_y else 500
        
        # 保存可视化结果
        # 确保输出目录存在
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        output_path = output_dir_path / "matching_result.png"
        self.visualize_matching_result(matches, text_data, img_w, img_h, str(output_path))
        
        return str(output_path)
