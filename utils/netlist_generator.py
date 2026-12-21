"""将前置语义结果写入网表，接触点、引脚几何和导线路径仍沿用现有逻辑。

主流程直接传入芯片型号和编号—名称关系，不在网表阶段重新选择型号。
旧调用方未提供前置型号结果时保留兼容回退，并明确记录来源。
仅收纳文本保留在归属记录中，但不能作为任何语义字段的生成证据。
"""

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES)


from copy import deepcopy
import json
import re
from math import sqrt
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict, Counter
import cv2
import numpy as np
from .chip_text_policy import filter_processing_texts, prepare_downstream_text_inputs

from .netlist_generator_Newmerge import (
    infer_component_direction,
    optimize_path_safely,
)
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


# ============================================================
#  常量
# ============================================================

# 固定引脚数的元件类别
FIXED_TWO_PIN = {'resistor', 'capacitor', 'inductor', 'zener_diode',
                 'fuse', 'mov', 'motor'}
SINGLE_PIN = {'ground'}  # 固定 1 pin 的元件

# 几何接触点合并半径，单位为像素；小于 25 像素的重复接触点视为同一候选。
# 此参数不用于判断编号—名称文本关系，且不能代替前置匹配的语义来源约束。
CHIP_PIN_MERGE_RADIUS = 25

# 元件类别 → 中文名 / ref 前缀
CATEGORY_INFO = {
    'chip':           {'type': 'IC芯片(核心器件)', 'prefix': 'U'},
    'capacitor':      {'type': '电容',           'prefix': 'C'},
    'resistor':       {'type': '电阻',           'prefix': 'R'},
    'inductor':       {'type': '电感',           'prefix': 'L'},
    'ground':         {'type': '接地符号',        'prefix': '#PWR'},
    'line_connector': {'type': '连接节点',        'prefix': 'JD'},
    'zener_diode':    {'type': '齐纳二极管',      'prefix': 'D'},
    'motor':          {'type': '马达',           'prefix': 'M'},
    'fuse':           {'type': '保险丝',          'prefix': 'F'},
    'mov':            {'type': '压敏电阻',        'prefix': 'RV'},
    'arrow':          {'type': '箭头',           'prefix': 'AR'},
    'T-shape':        {'type': 'T形端点',        'prefix': 'T'},
    'Circle':         {'type': 'T形端点',        'prefix': 'T'},
}

# ref 正则：1-3个大写字母 + 数字 + 可选字母后缀
REF_PATTERN = re.compile(r'^[A-Z]{1,3}\d+[A-Z]?$')

# value 中常见的单位关键词
VALUE_UNITS = ['Ω', 'ω', 'ohm', 'μf', 'nf', 'pf', 'mh', 'μh', 'nh',
               'kω', 'mω', 'farad', 'henry']

# 电源关键词
POWER_KEYWORDS = {'VDD', 'VCC', 'VCC3.3', 'VCC5', 'VDDIO', 'AVCC', 'DVCC',
                  'V+', '3V3', '5V', '12V', '3.3V', '1.8V'}

# 接地关键词
GND_KEYWORDS = {'GND', 'GNDA', 'GNDD', 'AGND', 'DGND', 'VSS', 'AVSS'}


def _euclidean(p1, p2) -> float:
    return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _bbox_key(bbox) -> str:
    """按数值关联同一来源框，避免整数 10 与浮点数 10.0 被当成不同器件。

    保留六位小数，仅消除表示误差，不进行近邻器件合并或像素级坐标取整。
    """
    return '_'.join(f'{float(value):.6f}' for value in bbox[:4])


# ============================================================
# 功能一、二：几何引脚推断与引脚极性方向
# ============================================================

class PinInferrer:
    """从导线端点推断元件引脚"""

    @staticmethod
    def collect_contact_points(
        connections: List[Dict],
        segments: List[Tuple]
    ) -> Dict[str, List[Dict]]:
        """函数collect_contact_points：执行对应的数据处理逻辑。"""
        comp_contacts: Dict[str, List[Dict]] = defaultdict(list)

        for conn in connections:
            seg = conn.get('segment', (None, None, None))
            if seg[0] is None:
                continue
            start_pt, end_pt, path = seg
            seg_idx = conn.get('segment_id', 0)

            # 处理 start 端
            start_obj = conn.get('start_connected')
            if start_obj and start_obj.get('type') == 'component':
                comp_data = start_obj['data']
                cat = comp_data.get('category', '')
                if cat != 'line':
                    key = _bbox_key(comp_data['bbox'])
                    comp_contacts[key].append({
                        'point': start_obj.get('anchor_point', start_pt),
                        'segment_idx': seg_idx,
                        'is_start': True,
                        'path': path,
                        'comp_data': comp_data,
                    })

            # 处理 end 端
            end_obj = conn.get('end_connected')
            if end_obj and end_obj.get('type') == 'component':
                comp_data = end_obj['data']
                cat = comp_data.get('category', '')
                if cat != 'line':
                    key = _bbox_key(comp_data['bbox'])
                    comp_contacts[key].append({
                        'point': end_obj.get('anchor_point', end_pt),
                        'segment_idx': seg_idx,
                        'is_start': False,
                        'path': path,
                        'comp_data': comp_data,
                    })

        return dict(comp_contacts)

    @staticmethod
    def classify_edge(point: Tuple, bbox: Tuple) -> str:
        """函数classify_edge：执行对应的数据处理逻辑。"""
        x, y = point
        x1, y1, x2, y2 = bbox
        dist_top = abs(y - y1)
        dist_bottom = abs(y - y2)
        dist_left = abs(x - x1)
        dist_right = abs(x - x2)
        min_dist = min(dist_top, dist_bottom, dist_left, dist_right)
        if min_dist == dist_top:
            return 'up'
        elif min_dist == dist_bottom:
            return 'down'
        elif min_dist == dist_left:
            return 'left'
        else:
            return 'right'

    @staticmethod
    def determine_pole(contact: Dict) -> str:
        """函数determine_pole：执行对应的数据处理逻辑。"""
        path = contact.get('path', [])
        pt = contact['point']
        if not path or len(path) < 2:
            return ''

        # 确定从哪端开始取点
        if contact['is_start']:
            sample = path[:min(10, len(path))]
        else:
            sample = path[-min(10, len(path)):]
            sample = list(reversed(sample))

        if len(sample) < 2:
            return ''

        first = sample[0]
        last = sample[-1]
        dx = abs(last[0] - first[0])
        dy = abs(last[1] - first[1])
        return 'H' if dx >= dy else 'V'

    def infer_pins(
        self,
        comp_contacts: Dict[str, List[Dict]],
        chip_matched_texts: Optional[Dict[str, List[Dict]]] = None,
        original_image=None
    ) -> Dict[str, List[Dict]]:
        """函数infer_pins：执行对应的数据处理逻辑。"""
        result: Dict[str, List[Dict]] = {}

        for bbox_key, contacts in comp_contacts.items():
            if not contacts:
                result[bbox_key] = []
                continue

            bbox = contacts[0]['comp_data']['bbox']
            category = contacts[0]['comp_data'].get('category', '')

            if category in SINGLE_PIN:
                pins = self._infer_single_pin(bbox, contacts)
            elif category in FIXED_TWO_PIN:
                pins = self._infer_two_pins(
                    bbox, contacts, category, original_image)
            elif category == 'chip':
                pin_texts = (chip_matched_texts or {}).get(bbox_key, [])
                pins = self._infer_chip_pins(bbox, contacts, pin_texts,
                                             original_image=original_image)
            else:
                # line_connector 等：每条导线 = 一个 pin
                pins = self._infer_variable_pins(bbox, contacts)

            result[bbox_key] = pins

        return result

    # ---------- 单引脚元件 (ground) ----------
    def _infer_single_pin(self, bbox, contacts) -> List[Dict]:
        """函数_infer_single_pin：执行对应的数据处理逻辑。"""
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)

        if contacts:
            # 用所有接触点的平均位置作为 pin 坐标
            avg_x = int(sum(c['point'][0] for c in contacts) / len(contacts))
            avg_y = int(sum(c['point'][1] for c in contacts) / len(contacts))
            first_c = contacts[0]
            return [{
                'number': '1', 'sequence': '', 'name': '', 'pole': 'V',
                'position': 'up_1',
                'x_y': f'{avg_x},{avg_y}',
                '_point': (avg_x, avg_y),
                '_segment_idx': first_c['segment_idx'],
                '_is_start': first_c['is_start'],
            }]
        else:
            return [{
                'number': '1', 'sequence': '', 'name': '', 'pole': 'V',
                'position': 'up_1',
                'x_y': f'{cx},{y1}',
                '_point': (cx, y1),
                '_segment_idx': -1,
                '_is_start': True,
            }]

    # ---------- 两端元件 (R/C/L/D 等) ----------
    def _infer_two_pins(self, bbox, contacts, category='',
                        original_image=None) -> List[Dict]:
        """函数_infer_two_pins：执行对应的数据处理逻辑。"""
        x1, y1, x2, y2 = bbox
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        w, h = x2 - x1, y2 - y1
        direction = infer_component_direction(category, bbox, original_image)

        if direction == 'V' or (direction not in ('H', 'V') and h >= w):
            p1_default = (cx, y1)  # 上
            p2_default = (cx, y2)  # 下
            edge1, edge2 = 'up', 'down'
            pole = 'V'
        else:       # 水平
            p1_default = (x1, cy)  # 左
            p2_default = (x2, cy)  # 右
            edge1, edge2 = 'left', 'right'
            pole = 'H'

        # 将接触点就近分配到 pin1 / pin2
        p1_contacts, p2_contacts = [], []
        for c in contacts:
            d1 = _euclidean(c['point'], p1_default)
            d2 = _euclidean(c['point'], p2_default)
            if d1 <= d2:
                p1_contacts.append(c)
            else:
                p2_contacts.append(c)

        pins = []
        # 根据条件进行判断
        if p1_contacts:
            ax = int(sum(c['point'][0] for c in p1_contacts) / len(p1_contacts))
            ay = int(sum(c['point'][1] for c in p1_contacts) / len(p1_contacts))
            fc = p1_contacts[0]
            pins.append({
                'number': '1', 'sequence': '', 'name': '', 'pole': pole,
                'position': f'{edge1}_1',
                'x_y': f'{ax},{ay}',
                '_point': (ax, ay),
                '_segment_idx': fc['segment_idx'],
                '_is_start': fc['is_start'],
            })
        else:
            pins.append({
                'number': '1', 'sequence': '', 'name': '', 'pole': pole,
                'position': f'{edge1}_1',
                'x_y': f'{p1_default[0]},{p1_default[1]}',
                '_point': p1_default,
                '_segment_idx': -1, '_is_start': True,
            })
        # 根据条件进行判断
        if p2_contacts:
            ax = int(sum(c['point'][0] for c in p2_contacts) / len(p2_contacts))
            ay = int(sum(c['point'][1] for c in p2_contacts) / len(p2_contacts))
            fc = p2_contacts[0]
            pins.append({
                'number': '2', 'sequence': '', 'name': '', 'pole': pole,
                'position': f'{edge2}_1',
                'x_y': f'{ax},{ay}',
                '_point': (ax, ay),
                '_segment_idx': fc['segment_idx'],
                '_is_start': fc['is_start'],
            })
        else:
            pins.append({
                'number': '2', 'sequence': '', 'name': '', 'pole': pole,
                'position': f'{edge2}_1',
                'x_y': f'{p2_default[0]},{p2_default[1]}',
                '_point': p2_default,
                '_segment_idx': -1, '_is_start': True,
            })
        return pins

    # ---------- 芯片：优先用文本位置定义引脚 ----------
    # 同一边上的文本沿切向轴聚类时，相邻记录偏差须小于 80 像素。
    # 这是现有网表文本推断的像素阈值，不是前置解析器的间距归一化容差。
    PIN_CLUSTER_THRESHOLD = 80

    @staticmethod
    def _tesseract_digit_ocr(original_image, text_bbox) -> str:
        """函数_tesseract_digit_ocr：执行对应的数据处理逻辑。"""
        if not TESSERACT_AVAILABLE or original_image is None:
            return ''
        bx1, by1, bx2, by2 = text_bbox
        h_img, w_img = original_image.shape[:2]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w_img, bx2), min(h_img, by2)
        if bx2 <= bx1 or by2 <= by1:
            return ''
        crop = original_image[by1:by2, bx1:bx2]
        pad = 20
        padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad,
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for scale in [6, 4]:
            big = cv2.resize(padded,
                             (padded.shape[1] * scale, padded.shape[0] * scale),
                             interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY) if len(big.shape) == 3 else big
            _, binary = cv2.threshold(gray, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            for psm in [10, 7]:
                cfg = f'--psm {psm} -c tessedit_char_whitelist=0123456789'
                text = pytesseract.image_to_string(binary, config=cfg).strip()
                if text and text.isdigit():
                    return text
        return ''

    def _infer_chip_pins(self, bbox, contacts, pin_texts=None,
                         original_image=None) -> List[Dict]:
        """函数_infer_chip_pins：执行对应的数据处理逻辑。"""
        unique_contacts = []
        for contact in contacts:
            if any(_euclidean(contact['point'], old['point']) < CHIP_PIN_MERGE_RADIUS
                   for old in unique_contacts):
                continue
            unique_contacts.append(contact)

        text_pins = []
        pin_texts = filter_processing_texts(pin_texts or [])
        if pin_texts and len(pin_texts) >= 2:
            text_pins = self._infer_chip_pins_from_texts(
                bbox, pin_texts, original_image=original_image
            )
        if not text_pins:
            return self._assign_pins_by_edge(bbox, unique_contacts)

        x1, y1, x2, y2 = bbox
        # 几何接触点与文本驱动引脚的融合半径：至少 16 像素，或芯片短边的 20%。
        match_radius = max(16.0, min(x2 - x1, y2 - y1) * 0.20)
        matched_contacts = set()
        for pin in text_pins:
            pin_point = pin.get('_point')
            available_contacts = [
                index for index in range(len(unique_contacts))
                if index not in matched_contacts
            ]
            if not pin_point or not available_contacts:
                continue
            nearest_index = min(
                available_contacts,
                key=lambda index: _euclidean(pin_point, unique_contacts[index]['point'])
            )
            contact = unique_contacts[nearest_index]
            if _euclidean(pin_point, contact['point']) > match_radius:
                continue
            matched_contacts.add(nearest_index)
            pin['_point'] = contact['point']
            pin['x_y'] = f"{int(contact['point'][0])},{int(contact['point'][1])}"
            pin['_segment_idx'] = contact['segment_idx']
            pin['_is_start'] = contact['is_start']
            pin['source'] = 'text_contact_fusion'

        unmatched = [
            contact for index, contact in enumerate(unique_contacts)
            if index not in matched_contacts
        ]
        geometric_pins = self._assign_pins_by_edge(bbox, unmatched)
        used_numbers = {pin.get('number') for pin in text_pins}
        next_number = 1
        for pin in geometric_pins:
            while str(next_number) in used_numbers:
                next_number += 1
            pin['number'] = str(next_number)
            pin['source'] = 'geometric_contact'
            used_numbers.add(str(next_number))
            next_number += 1
        return text_pins + geometric_pins

    def _infer_chip_pins_from_texts(self, bbox, pin_texts,
                                        original_image=None) -> List[Dict]:
        """函数_infer_chip_pins_from_texts：执行对应的数据处理逻辑。"""
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1

        # 本函数尝试文本驱动推断；失败时由调用方回退到按导线接触点确定几何引脚。
        pin_related = []
        for t in pin_texts:
            coord = t.get('coord', (0, 0, 0, 0))
            t_cx = (coord[0] + coord[2]) / 2
            t_cy = (coord[1] + coord[3]) / 2
            # 1) 过滤：只保留中心在 bbox 内且非 ref/value 的文本
            if not (x1 <= t_cx <= x2 and y1 <= t_cy <= y2):
                continue
            boundary_distance = min(t_cx - x1, x2 - t_cx, t_cy - y1, y2 - t_cy)
            # 现有网表推断仅使用距最近边深度不超过芯片短边 36% 的内部文本，
            # 不把深处的芯片标题或说明直接当作边缘引脚。
            if boundary_distance > 0.36 * min(w, h):
                continue
            text = t.get('text', '').strip()
            label = TextClassifier.classify_text(text)
            if label in ('ref', 'value'):
                continue
            pin_related.append({
                'text': text, 'cx': t_cx, 'cy': t_cy, 'coord': coord,
            })

        if not pin_related:
            return []

        # 2) 按文本中心到芯片四条边的距离分配方向。
        side_texts: Dict[str, list] = defaultdict(list)
        for pr in pin_related:
            distances = {
                'left': pr['cx'] - x1,
                'right': x2 - pr['cx'],
                'up': pr['cy'] - y1,
                'down': y2 - pr['cy'],
            }
            side = min(distances, key=distances.get)
            side_texts[side].append(pr)

        # 3) 每边按位置聚类 → 每个聚类 = 一个引脚
        pin_slots = []

        for side in ['up', 'right', 'down', 'left']:
            texts = side_texts.get(side, [])
            if not texts:
                continue

            # 严格过滤：文本中心必须在芯片 bbox 内
            if side in ('up', 'down'):
                texts.sort(key=lambda t: t['cx'])
                key_fn = lambda t: t['cx']
            else:
                texts.sort(key=lambda t: t['cy'])
                key_fn = lambda t: t['cy']
            threshold = self.PIN_CLUSTER_THRESHOLD

            clusters: List[list] = []
            for item in texts:
                if (clusters and
                        abs(key_fn(item) - key_fn(clusters[-1][-1])) < threshold):
                    clusters[-1].append(item)
                else:
                    clusters.append([item])

            for cluster in clusters:
                # 引脚位置：投射到芯片边缘
                if side in ('up', 'down'):
                    avg_coord = sum(t['cx'] for t in cluster) / len(cluster)
                    pin_point = (int(avg_coord), y1 if side == 'up' else y2)
                else:
                    avg_coord = sum(t['cy'] for t in cluster) / len(cluster)
                    pin_point = (x1 if side == 'left' else x2, int(avg_coord))

                # 引脚名：取最长的非空、非纯数字文本
                name = ''
                sequence = ''  # 2) 区域分侧：左 40% → left，右 40% → right，中间看上下
                for t in cluster:
                    txt = t['text']
                    if txt and txt.isdigit():
                        sequence = txt  # 纯数字 → 引脚序号
                    elif txt and len(txt) > len(name):
                        name = txt      # 非数字 → 引脚功能名

                # 上/下边按 x 排序聚类，左/右边按 y 排序聚类
                if not sequence and original_image is not None:
                    for t in cluster:
                        if not t['text']:
                            seq = self._tesseract_digit_ocr(
                                original_image, t['coord'])
                            if seq:
                                sequence = seq
                                break

                pin_slots.append({
                    'side': side,
                    'point': pin_point,
                    'name': name,
                    'sequence': sequence,
                })

        if not pin_slots:
            return []

        # datasheet 真实引脚编号
        pins = []
        next_number = 1
        used_numbers = set()
        side_counter: Dict[str, int] = defaultdict(int)

        for slot in pin_slots:
            side = slot['side']
            side_counter[side] += 1
            pole = 'V' if side in ('up', 'down') else 'H'
            sequence = slot.get('sequence', '')
            if sequence and sequence not in used_numbers:
                number = sequence
            else:
                while str(next_number) in used_numbers:
                    next_number += 1
                number = str(next_number)
                next_number += 1
            used_numbers.add(number)
            pin = {
                'number': number,
                'sequence': sequence,
                'name': slot['name'],
                'pole': pole,
                'position': f'{side}_{side_counter[side]}',
                'x_y': f'{slot["point"][0]},{slot["point"][1]}',
                '_point': slot['point'],
                '_segment_idx': 0,
                '_is_start': False,
                'source': 'text_only',
            }
            pins.append(pin)

        return pins

    # 网表阶段保留的 Tesseract 回退：对没有文本的引脚编号区域再次识别。
    def _infer_variable_pins(self, bbox, contacts) -> List[Dict]:
        """函数_infer_variable_pins：执行对应的数据处理逻辑。"""
        unique_contacts = []
        for c in contacts:
            is_dup = False
            for uc in unique_contacts:
                if _euclidean(c['point'], uc['point']) < 5:
                    is_dup = True
                    break
            if not is_dup:
                unique_contacts.append(c)
        return self._assign_pins_by_edge(bbox, unique_contacts)

    # ---------- 按边分配编号（芯片 / 可变引脚通用） ----------
    def _assign_pins_by_edge(self, bbox, unique_contacts) -> List[Dict]:
        """函数_assign_pins_by_edge：执行对应的数据处理逻辑。"""
        edge_groups: Dict[str, List[Dict]] = defaultdict(list)
        for c in unique_contacts:
            edge = self.classify_edge(c['point'], bbox)
            c['_edge'] = edge
            edge_groups[edge].append(c)

        for edge, group in edge_groups.items():
            if edge in ('up', 'down'):
                group.sort(key=lambda c: c['point'][0])
            else:
                group.sort(key=lambda c: c['point'][1])

        pins = []
        global_num = 1
        for edge in ['up', 'right', 'down', 'left']:
            group = edge_groups.get(edge, [])
            for idx, c in enumerate(group, 1):
                pole = self.determine_pole(c)
                pin = {
                    'number': str(global_num),
                    'sequence': '',
                    'name': '',
                    'pole': pole,
                    'position': f'{edge}_{idx}',
                    'x_y': f'{c["point"][0]},{c["point"][1]}',
                    '_point': c['point'],
                    '_segment_idx': c['segment_idx'],
                    '_is_start': c['is_start'],
                }
                pins.append(pin)
                global_num += 1
        return pins


# ============================================================
# 4) 构建 pin 列表（编号按 up → right → down → left）
# ============================================================

class TextClassifier:
    """类TextClassifier：负责实现相关处理逻辑。"""

    @staticmethod
    def classify_text(text: str, category: str = '') -> str:
        """函数classify_text：执行对应的数据处理逻辑。"""
        text_stripped = text.strip()
        if not text_stripped:
            return 'unknown'

        text_lower = text_stripped.lower()

        # ---------- 可变引脚元件 (line_connector 等) ----------
        if REF_PATTERN.match(text_stripped):
            return 'ref'

        # 功能三：网表阶段的文本语义分类
        for unit in VALUE_UNITS:
            if unit in text_lower:
                return 'value'
        # 1) ref 模式检测
        if re.match(r'^\d+(\.\d+)?k$', text_lower):
            return 'value'
        # 2) value 模式检测 —— 包含单位
        if '-' in text_stripped and len(text_stripped) > 6:
            return 'value'

        # 纯数字+k 也是 value（如 100k）
        if text_stripped.isupper() and len(text_stripped) <= 8:
            return 'pin_name'

        # 4) 如果看起来像型号/描述（较长文本）
        if len(text_stripped) > 8:
            return 'value'

        return 'unknown'

    def classify_component_texts(
        self,
        matched_texts: List[Dict],
        category: str
    ) -> Dict[str, Any]:
        """函数classify_component_texts：执行对应的数据处理逻辑。"""
        ref = ''
        value = ''
        pin_names = []

        for t in filter_processing_texts(matched_texts):
            text_content = t.get('text', '')
            star_role = t.get('star_role')
            parsed = t.get('parsed_attributes') or {}
            if t.get('text_parts'):
                # 优先使用绑定阶段的语义子项，避免把复合整串再次作为参数或引脚名。
                for part in t['text_parts']:
                    if part.get('role') == 'reference' and not ref:
                        ref = part.get('text', '')
                    elif part.get('role') in {'value', 'terminal_name'} and not value:
                        value = part.get('text', '')
                continue
            # 一个真实 OCR 框可能同时包含位号与数值；复用两个已解析视图，
            # 不能因为联合求解只选了一个主角色就丢掉同框的另一项信息。
            if star_role in ('reference', 'value'):
                if not ref and parsed.get('reference'):
                    ref = parsed['reference']
                if not value and parsed.get('value'):
                    value = parsed['value']
            if star_role == 'reference':
                label = 'ref'
                text_content = parsed.get('reference', text_content)
            elif star_role == 'value':
                label = 'value'
                text_content = parsed.get('value', text_content)
            elif star_role == 'terminal_name':
                label = 'value'
            elif star_role in ('auxiliary', 'attribute'):
                # 含有连字符的长型号（如 EVALZ-ADPD2212）
                # 3) pin_name —— 短大写文本
                fallback_label = self.classify_text(text_content, category)
                label = (
                    'pin_name'
                    if fallback_label in ('pin_name', 'unknown')
                    else 'unknown'
                )
            else:
                label = self.classify_text(text_content, category)

            if label == 'ref' and not ref:
                ref = text_content
            elif label == 'value' and not value:
                value = text_content
            elif label == 'pin_name':
                pin_names.append({
                    'text': text_content,
                    'coord': t.get('coord', (0, 0, 0, 0)),
                })
            elif label == 'value' and value:
                # 多个 value 时，短的可能是 ref
                if len(text_content) < len(value) and REF_PATTERN.match(text_content):
                    ref = text_content
            elif label == 'unknown':
                # 尝试作为 pin_name
                if text_content.strip() and len(text_content.strip()) <= 8:
                    pin_names.append({
                        'text': text_content,
                        'coord': t.get('coord', (0, 0, 0, 0)),
                    })

        return {'ref': ref, 'value': value, 'pin_names': pin_names}


# ============================================================
# 功能四：将引脚名称绑定到已有几何位置
# ============================================================

class ChipModelSelector:
    """网表阶段现有的型号选择器；与前置联合解析器分开运行，不共享评分阈值。"""

    MODEL_THRESHOLD = 0.55  # 本阶段型号候选准入分；不是 OCR 置信度，也不是前置 0.66 门槛。
    UNIQUE_MARGIN = 0.10  # 有效的不同型号若与首选分差不足此值，则报告歧义。
    CANDIDATE_BAND = 0.20  # 同族型号与首选分差不超过 0.20 时仍保留，并可使结果报告歧义。
    ANNOTATIONS = (
        'topview', 'bottomview', 'sideview', 'padsnotvisible',
        'thermalpad', 'exposedpad', 'porthole', 'pin1indicator',
        'notvisible', 'viewfromtop', 'viewfrombottom', 'centerpad',
        'device', 'sensor', 'module', 'die', 'diepad', 'electrodes',
        'resetoutput', 'dryelectrodes', 'pad')
    PIN_TOKEN_RE = re.compile(
        r'^(?:\d+)?(?:A?VDD\w*|D?VCC\w*|A?VSS\w*|A?GND\w*|PGND\w*|'
        r'NC\d*|GPIO\d*|GP[I0O]\d*|IN\d*|OUT\d*|INT\w*|'
        r'SCL\d*|SDA\d*|MOSI\d*|MISO\d*|CLK\d*|CS\d*|'
        r'RXD\d*|TXD\d*|SDI\d*|SDO\d*|PPS\d*|FLAG\d*|BS\d*|PROG\d*|'
        r'RESV\d*|ACOK\d*|CHG\d*|VOUT\d*|VS\d*|V[0O]{1,2}|'
        r'LED\d*(?:_?DRV)?|I2C_?SEL|PD\d+_?IN|EXT_?\w*|'
        r'RESET\w*|FAULT\w*|ENABLE\w*|EN\d*|PWDN\w*)$', re.I)
    INSTANCE_REF_RE = re.compile(r'^U\d+[A-Z]?$', re.I)
    NUMERIC_UNIT_RE = re.compile(
        r'(?i)^\s*(?:[RCL]\d+\s*[,=:]\s*)?[-+]?\d+(?:\.\d+)?'
        r'(?:\s*[-~–—]\s*[-+]?\d+(?:\.\d+)?)?\s*'
        r'(?:[fpnumkMGT]?(?:ohm|[FVHAW])|[kMGT]?Hz|°?C|%)\s*$')

    @staticmethod
    def _compact(text):
        return re.sub(r'[^A-Za-z0-9]+', '', text).upper()

    @classmethod
    def _is_annotation(cls, text):
        compact = cls._compact(text).lower()
        return (compact in {'view', 'top', 'bottom', 'hostap'} or
                'acdc' in compact or re.search(r'pin\d+', compact) is not None or
                any(item in compact for item in cls.ANNOTATIONS))

    @classmethod
    def _is_numeric_unit(cls, text):
        normalized = (text.replace('µ', 'u').replace('μ', 'u')
                          .replace('Ω', 'ohm'))
        return bool(cls.NUMERIC_UNIT_RE.search(normalized))

    @staticmethod
    def _box(coord):
        x1, y1, x2, y2 = map(float, coord)
        x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        return {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'cx': (x1+x2)/2, 'cy': (y1+y2)/2,
                'w': max(x2-x1, 1.0), 'h': max(y2-y1, 1.0)}

    @classmethod
    def _can_merge(cls, left, right):
        if right['x1'] < left['x1']:
            left, right = right, left
        gap = right['x1'] - left['x2']
        if gap < -0.25 * min(left['w'], right['w']):
            return False
        height_ratio = min(left['h'], right['h']) / max(left['h'], right['h'])
        overlap = max(0.0, min(left['y2'], right['y2']) - max(left['y1'], right['y1']))
        vertical_overlap = overlap / max(min(left['h'], right['h']), 1.0)
        center_aligned = abs(left['cy']-right['cy']) <= 0.35*max(left['h'], right['h'])
        max_gap = max(8.0, 1.25*(left['h']+right['h'])/2.0)
        return (height_ratio >= 0.45 and
                (vertical_overlap >= 0.45 or center_aligned) and gap <= max_gap)

    @classmethod
    def _mergeable_fragments(cls, parts):
        """函数_mergeable_fragments：执行对应的数据处理逻辑。"""
        compact_parts = [cls._compact(part['text']) for part in parts]
        numeric_parts = [part for part in compact_parts if part.isdigit()]
        if not numeric_parts:
            return False
        non_numeric = [part for part in compact_parts if not part.isdigit()]
        if not non_numeric or any(len(part) > 4 for part in non_numeric):
            return False
        return not any(cls.PIN_TOKEN_RE.fullmatch(part) for part in non_numeric)

    @staticmethod
    def _join(parts):
        result = parts[0].strip()
        for raw in parts[1:]:
            part = raw.strip()
            previous = re.sub(r'\s+', '', result.split()[-1]) if result else ''
            no_space = (part.isdigit() or previous.isdigit() or
                        (len(part) <= 2 and part.isalnum()) or
                        result.endswith(('-', '_', '/', '+')) or
                        part.startswith(('-', '_', '/', '+')))
            result += ('' if no_space else ' ') + part
        return result

    def _candidates(self, matched_texts):
        raw = []
        for index, item in enumerate(matched_texts):
            text, coord = str(item.get('text', '')).strip(), item.get('coord', ())
            if not text or not isinstance(coord, (list, tuple)) or len(coord) < 4:
                continue
            candidate = self._box(coord)
            candidate.update(text=text, members=(index,), merged=False)
            raw.append(candidate)
        candidates = list(raw)
        ordered = sorted(raw, key=lambda item: (item['cy'], item['x1']))
        for start in range(len(ordered)):
            chain = [ordered[start]]
            for nxt in ordered[start+1:]:
                proposed = chain + [nxt]
                if (len(chain) >= 4 or not self._can_merge(chain[-1], nxt) or
                        not self._mergeable_fragments(proposed)):
                    continue
                chain.append(nxt)
                horizontal = sorted(chain, key=lambda item: item['x1'])
                merged = self._box((min(x['x1'] for x in chain), min(x['y1'] for x in chain),
                                    max(x['x2'] for x in chain), max(x['y2'] for x in chain)))
                merged.update(text=self._join([x['text'] for x in horizontal]),
                              members=tuple(sorted(x['members'][0] for x in chain)),
                              merged=True)
                candidates.append(merged)
        unique = {}
        for candidate in candidates:
            unique[(candidate['text'].casefold(), candidate['members'])] = candidate
        return list(unique.values())

    @classmethod
    def _same_family(cls, first, second):
        a, b = cls._compact(first), cls._compact(second)
        if min(len(a), len(b)) < 5:
            return False
        common = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                break
            common += 1
        return common >= 4 and common/max(len(a), len(b)) >= 0.55

    def _score(self, candidate, bbox, pins, frequencies, family_frequencies):
        text = candidate['text'].strip()
        compact = re.sub(r'\s+', '', text)
        alnum = re.sub(r'[^A-Za-z0-9]', '', compact)
        upper = compact.upper()
        if (not alnum or alnum.isdigit() or self._is_numeric_unit(text) or
                self.INSTANCE_REF_RE.fullmatch(compact)):
            return None
        has_alpha = any(x.isalpha() for x in alnum)
        has_digit = any(x.isdigit() for x in alnum)
        char = 1.0 if has_alpha and has_digit else (
            0.30 if has_alpha and compact.isupper() and 4 <= len(alnum) <= 18 else 0.15)
        if re.search(r'[^A-Za-z0-9_.+\-/()\s]', text):
            char *= 0.65

        bx1, by1, bx2, by2 = map(float, bbox)
        bw, bh = max(abs(bx2-bx1), 1.0), max(abs(by2-by1), 1.0)
        left, top = min(bx1, bx2), min(by1, by2)
        nx = min(1.0, max(0.0, (candidate['cx']-left)/bw))
        ny = min(1.0, max(0.0, (candidate['cy']-top)/bh))
        edge_depth = min(nx, 1-nx, ny, 1-ny)
        position = (0.75*max(0.0, 1-2*abs(nx-0.5)) +
                    0.25*min(1.0, max(0.0, edge_depth/0.35)))
        length = len(alnum)
        length_score = (0.0 if length < 4 else 0.55 if length <= 5 else
                        1.0 if length <= 18 else 0.65 if length <= 24 else 0.20)
        unique = 1.0/max(frequencies.get(self._compact(text), 1), 1)
        family_match = re.match(r'^([A-Z]{2,5})', self._compact(text))
        family_count = (family_frequencies.get(family_match.group(1), 0)
                        if family_match else 0)

        edge_near = max(0.0, 1-edge_depth/0.22)
        nearest = float('inf')
        for pin in pins or []:
            point = pin.get('_point')
            if point is not None:
                nearest = min(nearest, _euclidean((candidate['cx'], candidate['cy']), point))
        radius = max(10.0, 0.22*min(bw, bh))
        pin_near = max(0.0, 1-nearest/radius) if nearest != float('inf') else 0.0
        pin_penalty = 0.60*edge_near + 0.40*pin_near
        short_pin_shape = bool(
            len(alnum) <= 5 and has_alpha and has_digit and
            re.fullmatch(r'[A-Za-z_]{1,4}\d{1,2}', alnum))
        leading_pin_shape = bool(
            len(alnum) <= 7 and re.fullmatch(r'\d{1,2}[A-Za-z_]{1,5}', alnum))
        slash_pin_shape = bool(
            '/' in upper and re.search(r'(?:IN|OUT|EN|PH|SCL|SDA)', upper))
        aligned_pin_family = bool(
            len(alnum) <= 7 and has_digit and edge_depth <= 0.30 and
            family_count >= 2)
        structural_pin = (short_pin_shape or leading_pin_shape or
                          slash_pin_shape or aligned_pin_family)
        # 现有网表型号评分：字符形式 50%、相对位置 20%、长度 15%、唯一性 15%。
        # 再扣除靠近引脚、匹配引脚词、具有引脚结构和说明文本的惩罚；最终裁剪到 [0, 1]。
        # 虽然输出字段叫 model_confidence，该数值仍是启发式排序分，不是校准概率。
        score = (0.50*char + 0.20*position + 0.15*length_score + 0.15*unique -
                 0.30*pin_penalty - 0.45*bool(self.PIN_TOKEN_RE.fullmatch(upper)) -
                 0.28*structural_pin - 0.45*self._is_annotation(text))
        result = dict(candidate)
        result['score'] = min(1.0, max(0.0, score))
        return result

    def select(self, bbox, matched_texts, pins=None, chip_mask=None):
        del chip_mask  # 此选择器当前不使用掩膜；保留参数以兼容调用接口。
        matched_texts = filter_processing_texts(matched_texts)
        empty = {'primary_model': '', 'model_candidates': [],
                 'model_confidence': 0.0, 'model_status': 'unknown'}
        if not bbox or len(bbox) < 4 or not matched_texts:
            return empty
        frequencies = Counter(
            self._compact(str(item.get('text', ''))) for item in matched_texts)
        family_frequencies = Counter()
        for item in matched_texts:
            match = re.match(r'^([A-Z]{2,5})',
                             self._compact(str(item.get('text', ''))))
            if match:
                family_frequencies[match.group(1)] += 1
        confirmed_pin_tokens = {
            self._compact(str(pin.get('name', '')))
            for pin in (pins or []) if pin.get('name')
        }
        candidate_pool = []
        for candidate in self._candidates(matched_texts):
            raw_candidate = re.sub(r'\s+', '', candidate['text'])
            compact_candidate = self._compact(candidate['text'])
            if (re.fullmatch(r"[A-Za-z][A-Za-z0-9_+\-/]*\(\d{1,3}\)", raw_candidate)
                    or re.fullmatch(r"\d{1,3}[A-Za-z][A-Za-z0-9_+\-/]*", raw_candidate)):
                continue
            member_tokens = {
                self._compact(str(matched_texts[index].get('text', '')))
                for index in candidate.get('members', ())
                if index < len(matched_texts)
            }
            if (self._compact(candidate['text']) in confirmed_pin_tokens or
                    member_tokens.intersection(confirmed_pin_tokens)):
                continue
            candidate_pool.append(candidate)
        scored = [
            self._score(candidate, bbox, pins or [], frequencies,
                        family_frequencies)
            for candidate in candidate_pool
        ]
        scored = sorted((x for x in scored if x is not None),
                        key=lambda x: (x['score'], len(self._compact(x['text']))), reverse=True)
        if not scored or scored[0]['score'] < self.MODEL_THRESHOLD:
            return empty
        top = scored[0]
        candidates, seen = [], set()
        for item in scored:
            key = self._compact(item['text'])
            if key in seen or item['score'] < self.MODEL_THRESHOLD:
                continue
            close_competitor = top['score']-item['score'] < self.UNIQUE_MARGIN
            same_family = (self._same_family(top['text'], item['text']) and
                           top['score']-item['score'] <= self.CANDIDATE_BAND)
            if item is top or close_competitor or same_family:
                candidates.append(item['text'])
                seen.add(key)
        second = next((x for x in scored if self._compact(x['text']) != self._compact(top['text'])
                       and x['score'] >= self.MODEL_THRESHOLD), None)
        ambiguous = bool(second and (top['score']-second['score'] < self.UNIQUE_MARGIN or
                         (self._same_family(top['text'], second['text']) and
                          top['score']-second['score'] <= self.CANDIDATE_BAND)))
        return {'primary_model': top['text'],
                'model_candidates': candidates or [top['text']],
                'model_confidence': round(float(top['score']), 4),
                'model_status': 'ambiguous' if ambiguous else 'unique'}


# ============================================================
# 功能六：连接关系重构
# ============================================================

class PinNameMatcher:
    """类PinNameMatcher：负责实现相关处理逻辑。"""

    @staticmethod
    def match_pin_names(
        pins: List[Dict],
        pin_name_texts: List[Dict]
    ) -> List[Dict]:
        """函数match_pin_names：执行对应的数据处理逻辑。"""
        if not pin_name_texts or not pins:
            return pins

        used_text_indices = set()

        for pin in pins:
            pin_pt = pin.get('_point')
            if not pin_pt:
                continue

            best_dist = float('inf')
            best_idx = -1

            for i, pnt in enumerate(pin_name_texts):
                if i in used_text_indices:
                    continue
                coord = pnt['coord']
                text_cx = (coord[0] + coord[2]) / 2
                text_cy = (coord[1] + coord[3]) / 2
                dist = _euclidean(pin_pt, (text_cx, text_cy))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i

            if best_idx >= 0:
                pin['name'] = pin_name_texts[best_idx]['text']
                used_text_indices.add(best_idx)

        return pins


# ============================================================
# 第一步：构建原始方向段
# ============================================================

class SpecialSymbolHandler:
    """类SpecialSymbolHandler：负责实现相关处理逻辑。"""

    def __init__(self):
        self._pwr_counter = 0
        self._jd_counter = 0

    def next_pwr_ref(self) -> str:
        self._pwr_counter += 1
        return f'#PWR{self._pwr_counter:02d}'

    def next_jd_ref(self) -> str:
        self._jd_counter += 1
        return f'JD{self._jd_counter}'

    @staticmethod
    def find_unmatched_power_texts(
        text_results: List[Dict],
        matched_text_contents: set
    ) -> List[Dict]:
        """找到未被匹配的电源/接地文本"""
        power_texts = []
        for t in text_results:
            if not t.get('success', False):
                continue
            content = t.get('extracted_content', '').strip().upper()
            if content in POWER_KEYWORDS and content not in matched_text_contents:
                power_texts.append({
                    'text': content,
                    'coord': t.get('bbox_coords', (0, 0, 0, 0)),
                    'symbol_type': 'power',
                })
            elif content in GND_KEYWORDS and content not in matched_text_contents:
                power_texts.append({
                    'text': content,
                    'coord': t.get('bbox_coords', (0, 0, 0, 0)),
                    'symbol_type': 'ground',
                })
        return power_texts

    @staticmethod
    def find_global_labels(
        text_results: List[Dict],
        matched_text_contents: set,
        power_gnd_contents: set
    ) -> List[Dict]:
        """函数find_global_labels：执行对应的数据处理逻辑。"""
        labels = []
        for t in text_results:
            if not t.get('success', False):
                continue
            content = t.get('extracted_content', '').strip()
            content_upper = content.upper()
            if (content not in matched_text_contents
                    and content_upper not in POWER_KEYWORDS
                    and content_upper not in GND_KEYWORDS
                    and content):
                labels.append({
                    'text': content,
                    'coord': t.get('bbox_coords', (0, 0, 0, 0)),
                })
        return labels


# ============================================================
# 继续执行后续处理
# ============================================================

class ConnectionBuilder:
    """类ConnectionBuilder：负责实现相关处理逻辑。"""

    # 路径简化阈值：小于此像素距离的段视为噪声
    ROUTE_MIN_SEG = 5  # 路径去噪的最短内部方向段长度，单位像素；首尾段仍予以保留。

    @staticmethod
    def build_route(path: List[Tuple]) -> List[str]:
        """函数build_route：执行对应的数据处理逻辑。"""
        if not path or len(path) < 2:
            return []

        # 第二步：去噪，移除短内部段并合并相邻同方向段。
        raw: List[Tuple[str, float]] = []  # 2a) 移除短于阈值的段（首尾段保留）
        prev = path[0]
        cur_dir = None
        cur_dist = 0.0

        for pt in path[1:]:
            dx = pt[0] - prev[0]
            dy = pt[1] - prev[1]

            if abs(dx) >= abs(dy):
                direction = 'right' if dx >= 0 else 'left'
            else:
                direction = 'down' if dy >= 0 else 'up'

            step_dist = _euclidean(prev, pt)

            if direction == cur_dir:
                cur_dist += step_dist
            else:
                if cur_dir is not None and cur_dist > 0:
                    raw.append((cur_dir, cur_dist))
                cur_dir = direction
                cur_dist = step_dist

            prev = pt

        if cur_dir is not None and cur_dist > 0:
            raw.append((cur_dir, cur_dist))

        # 2b) 合并相邻同方向段
        min_seg = ConnectionBuilder.ROUTE_MIN_SEG
        for _ in range(3):  # 迭代几轮直至稳定
            # line_connector → JD 引用
            filtered = []
            for i, (d, dist) in enumerate(raw):
                if dist >= min_seg or i == 0 or i == len(raw) - 1:
                    filtered.append((d, dist))
            # 查找 pin
            merged: List[Tuple[str, float]] = []
            for d, dist in filtered:
                if merged and merged[-1][0] == d:
                    merged[-1] = (d, merged[-1][1] + dist)
                else:
                    merged.append((d, dist))
            if merged == raw:
                break  # 已稳定
            raw = merged

        return [f'{d} {int(dist)}' for d, dist in raw if int(dist) > 0]

    @staticmethod
    def resolve_endpoint(
        point: Tuple,
        connected_obj: Optional[Dict],
        pin_map: Dict[str, List[Dict]],
        comp_ref_map: Dict[str, str],
        jd_ref_map: Dict[str, str],
        is_start: bool,
        segment_idx: int
    ) -> str:
        """函数resolve_endpoint：执行对应的数据处理逻辑。"""
        if not connected_obj:
            return ''

        point = connected_obj.get('anchor_point', point)
        obj_type = connected_obj.get('type', '')
        data = connected_obj.get('data', {})

        if obj_type == 'component':
            category = data.get('category', '')
            bbox = data.get('bbox', (0, 0, 0, 0))
            bk = _bbox_key(bbox)

            # 找最近的 pin
            if category == 'line_connector':
                return jd_ref_map.get(bk, '')

            # 没有可用引脚信息时，按现有规则回退解析。
            pins = pin_map.get(bk, [])
            if pins:
                # 功能七：元件方向推断
                best_pin = None
                best_dist = float('inf')
                for p in pins:
                    pp = p.get('_point')
                    if pp:
                        d = _euclidean(point, pp)
                        if d < best_dist:
                            best_dist = d
                            best_pin = p

                if best_pin:
                    number = best_pin.get('number', '')
                    comp_ref = comp_ref_map.get(bk, category)
                    return f'{comp_ref}.{number}'

            #  主类：NetlistGenerator
            comp_ref = comp_ref_map.get(bk, category)
            return comp_ref

        elif obj_type == 'text':
            text_content = data.get('text', '')
            return text_content

        return ''


# ============================================================
# 第一步：收集每个元件的导线接触点
# ============================================================

def infer_direction(category: str, bbox: Tuple, original_image=None) -> str:
    """函数infer_direction：执行对应的数据处理逻辑。"""
    return infer_component_direction(category, bbox, original_image)


# ============================================================
# 提取芯片匹配文本，用于现有的文本驱动引脚定义。
# ============================================================

class NetlistGenerator:
    """类NetlistGenerator：负责实现相关处理逻辑。"""

    @staticmethod
    def _box_center(box):
        """计算文本框中心点。"""
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            return None
        try:
            return ((float(box[0]) + float(box[2])) / 2.0,
                    (float(box[1]) + float(box[3])) / 2.0)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _binding_metadata(match):
        """导出真实归属和已解析属性，不重新分类，也不覆盖多值属性。

        matched_texts 保留来源框、角色、审计和仅收纳标记；attributes 只汇总
        可处理记录的解析结果。同一属性有不同取值时返回列表，来源对应关系
        仍可在逐条 matched_texts 中追溯；空归属文本由顶层单独保存。
        """
        records = deepcopy(match.get('matched_texts', []))
        values = defaultdict(list)
        terminal_names = []
        for record in filter_processing_texts(records):
            for key, value in (record.get('parsed_attributes') or {}).items():
                # 限定词等本身是列表，展开后去重；不将矛盾取值强行合并为字符串。
                items = value if isinstance(value, list) else [value]
                for item in items:
                    if item is not None and item != '' and item not in values[key]:
                        values[key].append(deepcopy(item))
            if record.get('star_role') == 'terminal_name':
                name = str(record.get('text', '')).strip()
                if name and name not in terminal_names:
                    terminal_names.append(name)
        attributes = {
            key: items if key == 'qualifiers' or len(items) > 1 else items[0]
            for key, items in values.items() if items
        }
        result = {'matched_texts': records, 'attributes': attributes}
        if match.get('text_binding_backend'):
            result['text_binding_backend'] = match['text_binding_backend']
        if terminal_names:
            result.update(terminal_name=terminal_names[0], terminal_names=terminal_names)
        return result

    @staticmethod
    def _upstream_chip_model(model_info, matched_texts, bindings, chip_bbox):
        """返回前置型号结果；显式 unknown 同样具有权威性，不再从文本猜型号。

        model_info=None 才表示旧调用方未传结果；此时优先读取绑定记录中的
        confirmed_model。model_score 是前置启发式分，不是校准概率；为兼容
        旧格式同时映射到 model_confidence，完整证据放在 model_evidence。
        """
        source = 'chip_text_resolver'
        if model_info is None:
            target = _bbox_key(chip_bbox)
            confirmed = []
            candidates = list(matched_texts)
            candidates.extend(binding for binding in bindings or []
                              if binding.get('binding_type') == 'chip_model' and
                              (binding.get('chip_bbox') is None or
                               _bbox_key(binding['chip_bbox']) == target))
            for item in filter_processing_texts(candidates):
                if item.get('binding_type') == 'chip_model' and item.get('confirmed_model'):
                    name = item['confirmed_model']
                    if name not in confirmed:
                        confirmed.append(name)
            if not confirmed:
                return None
            model_info = dict(primary_model=confirmed[0], model_candidates=confirmed,
                              model_status='unique' if len(confirmed) == 1 else 'ambiguous',
                              model_score=None)
            source = 'confirmed_chip_binding'
        evidence = deepcopy(model_info)
        score = evidence.get('model_score', evidence.get('model_confidence'))
        return {
            'primary_model': evidence.get('primary_model', ''),
            'model_candidates': deepcopy(evidence.get('model_candidates', [])),
            'model_status': evidence.get('model_status', 'unknown'),
            'model_score': score,
            'model_confidence': score,
            'model_source': source,
            'model_evidence': evidence,
        }

    def _apply_chip_pin_bindings(self, pins, chip_bbox, bindings):
        """替换已完成的 number/name 并保留来源证据，不重算其它几何字段。"""
        relevant = []
        target_bbox = _bbox_key(chip_bbox)
        for binding in bindings or []:
            if binding.get('binding_type') != 'chip_pin':
                continue
            binding_bbox = binding.get('chip_bbox')
            if binding_bbox is None or _bbox_key(binding_bbox) == target_bbox:
                relevant.append(binding)
        if not relevant:
            return [dict(pin) for pin in (pins or [])]

        result = [dict(pin) for pin in (pins or [])]
        used = set()
        # 已有引脚按“编号一致优先、文本框中心距离其次”进行一对一关联。
        for binding in relevant:
            number = binding.get('pin_no')
            name = binding.get('pin_name', '')
            name_center = self._box_center(binding.get('pin_name_bbox'))
            if name_center is None:
                for source_box in binding.get('pin_name_source_bboxes') or []:
                    name_center = self._box_center(source_box)
                    if name_center is not None:
                        break
            no_center = self._box_center(binding.get('pin_no_bbox'))
            reference = name_center or no_center

            candidates = []
            for index, pin in enumerate(result):
                if index in used:
                    continue
                point = pin.get('_point')
                if isinstance(point, (list, tuple)) and len(point) >= 2 and reference is not None:
                    distance = _euclidean((float(point[0]), float(point[1])), reference)
                else:
                    distance = float('inf')
                same_number = str(pin.get('number', '')) == str(number)
                candidates.append((0 if same_number else 1, distance, index))

            if candidates:
                _, _, index = min(candidates)
                result[index]['number'] = number
                result[index]['name'] = name
                result[index]['text_binding'] = deepcopy(binding)
                used.add(index)
            else:
                # 现有几何引脚不足时，补充匹配结果；其它字段使用原有网表默认值。
                result.append({
                    'number': number,
                    'sequence': '',
                    'name': name,
                    'pole': '',
                    'position': '',
                    'x_y': [],
                    'text_binding': deepcopy(binding),
                })
                # 新增的语义引脚已经对应当前绑定，不能被下一条绑定重复占用覆盖。
                used.add(len(result) - 1)
        return result

    def __init__(self):
        self._pin_inferrer = PinInferrer()
        self._text_classifier = TextClassifier()
        self._chip_model_selector = ChipModelSelector()
        self._pin_name_matcher = PinNameMatcher()
        self._symbol_handler = SpecialSymbolHandler()
        self._conn_builder = ConnectionBuilder()

    def generate(
        self,
        segmentation_info: List[Dict],
        text_results: List[Dict],
        matches: List[Dict],
        connections: List[Dict],
        segments: List[Tuple],
        output_dir: str = '',
        filename: str = 'netlist.json',
        image_path: str = '',
        endpoint_data: List[Dict] = None,
        chip_pin_bindings: List[Dict] = None,
        explanatory_texts: List[Dict] = None,
        chip_model_info: Optional[Dict] = None,
        lack_component_texts: List[Dict] = None
    ) -> Dict:
        """组装网表，前置语义优先，导线和接触点只用于既有几何字段。

        chip_model_info 是单主芯片的前置型号结果，包括 unknown/ambiguous；
        None 表示旧接口未传入，只有这时允许兼容选择器回退。
        chip_pin_bindings 包含已确认编号、名称及 OCR 来源框；来源框坐标
        与物理引脚 x_y 分开保存，不将文字中心当作真实导线接触点。
        """
        # 网表入口再次过滤，兼容调用方仍传入完整原始 OCR 的情况。
        # 调用方用于保存/展示的芯片归属记录保持不变。
        joint_mode = any(m.get('text_binding_backend') == 'star_joint' for m in matches)
        explanatory_texts = explanatory_texts or []
        lack_component_texts = lack_component_texts or []
        # 保存展示/追溯视图；后面的过滤只影响证据，不删除已经确定的芯片收纳归属。
        original_matches = {
            (_bbox_key(m['component']['bbox']), m['component'].get('category')): m
            for m in matches if m.get('component', {}).get('bbox') is not None
        }
        chip_matches = [m for m in matches if m.get('component', {}).get('category') == 'chip']
        primary_chip = max(chip_matches, key=lambda m: m['component'].get('conf', 0), default=None)
        primary_chip_key = _bbox_key(primary_chip['component']['bbox']) if primary_chip else None
        if primary_chip_key is None:
            primary_segment = max(
                (s for s in segmentation_info if s.get('class_name') == 'chip'),
                key=lambda s: s.get('confidence', 0), default=None)
            if primary_segment is not None:
                primary_chip_key = _bbox_key(primary_segment['bbox_coords'])
        # 防止外部调用方把说明性文字重新送入端点/全局标签的语义回退。
        def source_key(record):
            box = record.get('coord', record.get('bbox_coords', record.get('bbox')))
            try:
                box = tuple(round(float(v), 6) for v in box)
            except (TypeError, ValueError):
                return None
            text = record.get('text', record.get('extracted_content', str(record.get('data', ''))))
            return box, str(text).strip()
        # 缺少对应器件的特定文本也不能在下游回退中被重新解释成端点名。
        excluded_sources = {source_key(t) for t in [*explanatory_texts, *lack_component_texts]}
        excluded_sources.discard(None)
        text_results = [t for t in text_results if source_key(t) not in excluded_sources]
        text_results, matches = prepare_downstream_text_inputs(text_results, matches)
        endpoint_matches = {
            (_bbox_key(m['component']['bbox']), m['component'].get('category')): m.get('matched_texts', [])
            for m in matches if m.get('component', {}).get('category') in SYMBOL_ENDPOINT_CATEGORIES
        }
        if endpoint_data is None:
            endpoint_data = []
        if chip_pin_bindings is None:
            chip_pin_bindings = []
        # 准备原图及接触点，供现有的 Tesseract 编号回退逻辑使用。
        comp_contacts = self._pin_inferrer.collect_contact_points(
            connections, segments)

        # 第二步：准备芯片文本与推断引脚。
        chip_matched_texts: Dict[str, List[Dict]] = {}
        for m in matches:
            comp = m.get('component', {})
            if comp.get('category') == 'chip':
                bk = _bbox_key(comp.get('bbox', (0, 0, 0, 0)))
                chip_matched_texts[bk] = m.get('matched_texts', [])

        # 第三步：文本语义分类。
        original_image = None
        if image_path:
            original_image = cv2.imread(image_path)
            if original_image is not None:
                print(f"  已加载原始图像用于引脚编号识别: {image_path}")

        # 处理芯片、引脚或端点信息
        pin_map = self._pin_inferrer.infer_pins(
            comp_contacts, chip_matched_texts,
            original_image=original_image)

        # 第四步：匹配名称，仅处理未由文本驱动定义名称的芯片。
        comp_text_info = {}  # 收集文本语义，供后续元件列表构建使用。
        chip_models_by_bbox = {}  # 前置型号直接复用；旧接口缺少结果时才使用兼容选择器。
        all_matched_text_contents = set()

        # 型号已知但没有 matched_texts 时也必须保留；不能以是否有文字归属
        # 记录作为前置型号结果是否有效的判断条件。
        for seg_info in segmentation_info:
            if seg_info.get('class_name') != 'chip':
                continue
            bbox = seg_info['bbox_coords']
            bk = _bbox_key(bbox)
            model_info = self._upstream_chip_model(
                chip_model_info if bk == primary_chip_key else None, [], chip_pin_bindings, bbox)
            if model_info is not None:
                chip_models_by_bbox[bk] = model_info
                comp_text_info[bk] = dict(ref='', pin_names=[], value=(
                    model_info['primary_model'] if model_info['model_status'] != 'unknown' else ''))

        for m in matches:
            comp = m.get('component', {})
            bk = _bbox_key(comp.get('bbox', (0, 0, 0, 0)))
            category = comp.get('category', '')
            matched_texts = m.get('matched_texts', [])

            text_info = self._text_classifier.classify_component_texts(
                matched_texts, category)
            if category == 'chip':
                model_info = self._upstream_chip_model(
                    chip_model_info if bk == primary_chip_key else None,
                    matched_texts, chip_pin_bindings, comp.get('bbox', (0, 0, 0, 0)))
                if model_info is None:
                    model_info = self._chip_model_selector.select(
                        comp.get('bbox', (0, 0, 0, 0)), matched_texts,
                        pin_map.get(bk, []), comp.get('segmentation'))
                    model_info['model_source'] = 'legacy_netlist_selector'
                chip_models_by_bbox[bk] = model_info
                # 处理OCR文本结果
                text_info['ref'] = ''
                text_info['value'] = (model_info['primary_model']
                                      if model_info['model_status'] != 'unknown' else '')
            comp_text_info[bk] = text_info

            for t in matched_texts:
                all_matched_text_contents.add(t.get('text', ''))

        # 遍历当前数据
        for m in matches:
            comp = m.get('component', {})
            bk = _bbox_key(comp.get('bbox', (0, 0, 0, 0)))
            category = comp.get('category', '')

            if category == 'chip':
                pins = pin_map.get(bk, [])
                # 如果引脚已有名称（文本驱动），跳过重复匹配
                has_names = any(p.get('name') for p in pins)
                if has_names:
                    continue
                pin_names = comp_text_info.get(bk, {}).get('pin_names', [])
                if pins and pin_names:
                    self._pin_name_matcher.match_pin_names(pins, pin_names)

        # 5a. 处理 YOLO 检测到的元件
        components_json = []
        comp_ref_map = {}   # 跳过 line 类别
        jd_ref_map = {}     # ref 和 value
        ref_counters = {}   # 如果 OCR 没有识别到 ref，自动生成

        # 处理分割掩膜和分割结果
        for seg_info in segmentation_info:
            category = seg_info.get('class_name', '')
            bbox = seg_info.get('bbox_coords', (0, 0, 0, 0))
            bk = _bbox_key(bbox)

            # 连接节点 pin 置空
            if category == 'line':
                continue

            info = CATEGORY_INFO.get(category, {'type': category, 'prefix': 'X'})
            comp_type = info['type']
            prefix = info['prefix']
            direction = infer_direction(category, bbox, original_image)

            # 仅芯片保留 x_y
            text_info = comp_text_info.get(bk, {})
            ref = text_info.get('ref', '')
            value = text_info.get('value', '')

            # 连接节点 pin 置空
            if not ref:
                if category == 'ground':
                    ref = self._symbol_handler.next_pwr_ref()
                    value = value or 'GND'
                elif category == 'line_connector':
                    ref = self._symbol_handler.next_jd_ref()
                else:
                    if prefix not in ref_counters:
                        ref_counters[prefix] = 0
                    ref_counters[prefix] += 1
                    ref = f'{prefix}{ref_counters[prefix]}'

            comp_ref_map[bk] = ref

            if category == 'line_connector':
                jd_ref_map[bk] = ref

            # 5a2. 处理端点检测结果 (T-shape / Circle) —— 直接空间匹配
            if category == 'line_connector':
                # 获取文本的 bbox（可能是 'bbox_coords' 或 'coord'）
                pins_json = []
            else:
                pins = pin_map.get(bk, [])
                is_chip = (category == 'chip')
                if is_chip:
                    pins = self._apply_chip_pin_bindings(
                        pins, bbox, chip_pin_bindings)
                    # 器件引脚列表和连接端点必须读取同一份已替换编号的引脚表。
                    # 仅同步语义及其来源，既有接触点、几何字段和路径不在这里重算。
                    pin_map[bk] = pins
                pins_json = []
                for p in pins:
                    pj = {
                        'number': p['number'],
                        'name': p['name'],
                        'pole': '',
                        'sequence': p.get('sequence', ''),
                        'position': p.get('position', '') if is_chip else '',
                        'x_y': [],
                    }
                    # 也可能是 coord 格式
                    if is_chip:
                        xy_raw = p.get('x_y', '')
                        if isinstance(xy_raw, str) and xy_raw:
                            parts = xy_raw.split(',')
                            pj['x_y'] = [int(round(float(parts[0]))), int(round(float(parts[1])))] if len(parts) == 2 else []
                        elif isinstance(xy_raw, (list, tuple)):
                            pj['x_y'] = [int(round(float(xy_raw[0]))), int(round(float(xy_raw[1])))] if len(xy_raw) >= 2 else []
                    if p.get('text_binding') is not None:
                        pj['text_binding'] = deepcopy(p['text_binding'])
                    pins_json.append(pj)

            # 特殊元件默认引脚
            if not pins_json:
                if category == 'ground':
                    pins_json = [{'number': '1', 'name': '', 'pole': '', 'sequence': '', 'position': '', 'x_y': []}]
                elif category == 'line_connector':
                    # 检查文本bbox是否与搜索区域有交集
                    pins_json = []

            comp_json = {
                'ref': ref,
                'type': comp_type,
                'value': value,
                'direction': direction,
                'pins': pins_json,
                'position': list(bbox),
            }
            if category == 'chip':
                comp_json.update(chip_models_by_bbox.get(bk, {
                    'primary_model': '', 'model_candidates': [],
                    'model_confidence': 0.0, 'model_status': 'unknown'}))
            comp_json.update(self._binding_metadata(original_matches.get((bk, category), {})))
            components_json.append(comp_json)

        # 若搜索框无交集，兜底：距离阈值匹配（对齐 TextComponentMatcher 端点策略）
        for ep in endpoint_data:
            category = ep.get('category', '')
            bbox = ep.get('bbox', (0, 0, 0, 0))
            bk = _bbox_key(bbox)
            conf = ep.get('conf', 0)

            # 计算端点框的宽和高
            ep_w = bbox[2] - bbox[0]
            ep_h = bbox[3] - bbox[1]
            ep_cx = (bbox[0] + bbox[2]) / 2
            ep_cy = (bbox[1] + bbox[3]) / 2

            # 文本在端点框的短边一侧（沿长边方向），沿长边扩展搜文本
            # 使用远距离扩展 + 距离兜底，确保不遗漏沿长边方向的近文本
            if ep_w < ep_h:
                # 高度是长边，文本大概率在上方或下方 → 上下大幅扩展，左右适当放宽
                expand_along = max(ep_h * 4.0, 150)   # 沿长边方向大幅扩展
                expand_across = max(ep_w * 1.5, 40)   # 短边方向也放宽，避免文本略微偏移被漏
                search_box = (
                    max(0, bbox[0] - expand_across),
                    max(0, bbox[1] - expand_along),
                    min(9999, bbox[2] + expand_across),
                    min(9999, bbox[3] + expand_along)
                )
            else:
                # 宽度是长边，文本大概率在左边或右边 → 左右大幅扩展，上下适当放宽
                expand_along = max(ep_w * 4.0, 150)   # 沿长边方向大幅扩展
                expand_across = max(ep_h * 1.5, 40)   # 短边方向也放宽
                search_box = (
                    max(0, bbox[0] - expand_along),
                    max(0, bbox[1] - expand_across),
                    min(9999, bbox[2] + expand_along),
                    min(9999, bbox[3] + expand_across)
                )

            # 遍历所有文本，找在搜索区域内且距离最近的
            best_text = None
            best_dist = float('inf')
            matched_texts = []
            # 端点对角线长度，用于距离兜底
            ep_diag = sqrt(ep_w ** 2 + ep_h ** 2)

            for tr in ([] if joint_mode else text_results):
                if not tr.get('success'):
                    continue
                # 从 matched_texts 构建兼容格式
                text_bbox = tr.get('bbox_coords', None)
                if text_bbox is None:
                    # 获取 ref 和 value
                    coord = tr.get('coord', None)
                    if coord:
                        text_bbox = coord
                    else:
                        continue

                if len(text_bbox) < 4:
                    continue

                tx1, ty1, tx2, ty2 = text_bbox[:4]
                text_content = tr.get('extracted_content', str(tr.get('data', '')))
                if not text_content or not text_content.strip():
                    continue

                # T形/圆形末端 统一使用 电源符号/接地符号 命名
                sx1, sy1, sx2, sy2 = search_box
                if tx2 < sx1 or tx1 > sx2 or ty2 < sy1 or ty1 > sy2:
                    continue  # 无交集

                # 文本在搜索区域内，计算中心距离
                tcx = (tx1 + tx2) / 2
                tcy = (ty1 + ty2) / 2
                d = _euclidean((ep_cx, ep_cy), (tcx, tcy))

                matched_texts.append({
                    'text': text_content,
                    'bbox': text_bbox,
                    'dist': d
                })

            # 生成 ref：T形/圆形末端统一使用 #PWR 格式
            if not matched_texts:
                max_dist = max(ep_diag * 4.0, 150)
                for tr in ([] if joint_mode else text_results):
                    if not tr.get('success'):
                        continue
                    text_bbox = tr.get('bbox_coords', None)
                    if text_bbox is None:
                        coord = tr.get('coord', None)
                        if coord:
                            text_bbox = coord
                        else:
                            continue
                    if len(text_bbox) < 4:
                        continue
                    tx1, ty1, tx2, ty2 = text_bbox[:4]
                    text_content = tr.get('extracted_content', str(tr.get('data', '')))
                    if not text_content or not text_content.strip():
                        continue
                    tcx = (tx1 + tx2) / 2
                    tcy = (ty1 + ty2) / 2
                    d = _euclidean((ep_cx, ep_cy), (tcx, tcy))
                    if d <= max_dist:
                        matched_texts.append({
                            'text': text_content,
                            'bbox': text_bbox,
                            'dist': d
                        })

            if joint_mode:
                # 联合模式沿用真实归属；不按距离把另一个端点或器件的文字抢过来。
                matched_texts = [dict(t, bbox=t.get('coord', (0, 0, 0, 0)),
                                     dist=_euclidean((ep_cx, ep_cy), (
                                         (t['coord'][0]+t['coord'][2])/2,
                                         (t['coord'][1]+t['coord'][3])/2)))
                                 for t in filter_processing_texts(endpoint_matches.get((bk, category), []))]
            # 取最近的一个文本
            if matched_texts:
                matched_texts.sort(key=lambda x: x['dist'])
                best_text = matched_texts[0]
                endpoint_texts = matched_texts  # 用于后续处理
            else:
                endpoint_texts = []

            # 端点方向推断：必须有方向，不能输出 NULL
            endpoint_texts_for_classify = [
                dict(mt, coord=mt['bbox'], conf=mt.get('conf', 0.8))
                for mt in endpoint_texts
            ]

            if endpoint_texts_for_classify:
                text_info = self._text_classifier.classify_component_texts(
                    endpoint_texts_for_classify, category)
                comp_text_info[bk] = text_info
                for mt in endpoint_texts:
                    all_matched_text_contents.add(mt['text'])

            info = CATEGORY_INFO.get(category, {'type': category, 'prefix': 'X'})
            prefix = info['prefix']

            # 宽高接近时取较长边，避免输出 NULL
            text_info = comp_text_info.get(bk, {})
            ref = text_info.get('ref', '')
            value = text_info.get('value', '')

            # 检查是否有电源/接地文本
            _texts_content = [mt['text'] for mt in endpoint_texts]
            _all_text = ' '.join(_texts_content).upper()

            # 端点的引脚（非芯片，position/x_y置空）
            comp_type = '电源符号'  # 默认
            if not value:
                for kw in sorted(POWER_KEYWORDS | GND_KEYWORDS, key=len, reverse=True):
                    if kw.upper() in _all_text:
                        value = kw
                        break
            # 判断是否为接地
            if value and value.upper() in GND_KEYWORDS:
                comp_type = '接地符号'

            # 5b. 处理未匹配的电源符号
            if not ref:
                ref = self._symbol_handler.next_pwr_ref()

            comp_ref_map[bk] = ref

            # 5c. 处理全局标签
            ep_w = bbox[2] - bbox[0]
            ep_h = bbox[3] - bbox[1]
            if ep_w > ep_h * 1.2:
                direction = 'H'
            elif ep_h > ep_w * 1.2:
                direction = 'V'
            else:
                # 第六步：准备连接关系列表。
                direction = 'H' if ep_w >= ep_h else 'V'

            # 处理芯片、引脚或端点信息
            pins = pin_map.get(bk, [])
            pins_json = []
            for p in pins:
                pj = {
                    'number': p['number'],
                    'name': p['name'],
                    'pole': '',
                    'sequence': '',
                    'position': '',
                    'x_y': [],
                }
                pins_json.append(pj)

            if not pins_json:
                pins_json = []

            comp_json = {
                'ref': ref,
                'type': comp_type,
                'value': value,
                'direction': direction,
                'pins': pins_json,
                'position': list(bbox),
            }
            comp_json.update(self._binding_metadata(original_matches.get((bk, category), {})))
            components_json.append(comp_json)

        # 过滤 line 类别
        power_texts = [] if joint_mode else self._symbol_handler.find_unmatched_power_texts(
            text_results, all_matched_text_contents)
        for pt in power_texts:
            if pt['symbol_type'] == 'power':
                ref = self._symbol_handler.next_pwr_ref()
                comp_json = {
                    'ref': ref,
                    'type': '电源符号',
                    'value': pt['text'],
                    'direction': 'V',
                    'pins': [{'number': '1', 'name': '', 'pole': '', 'sequence': '', 'position': '', 'x_y': []}],
                    'position': list(pt['coord']),
                }
                components_json.append(comp_json)
            elif pt['symbol_type'] == 'ground':
                ref = self._symbol_handler.next_pwr_ref()
                comp_json = {
                    'ref': ref,
                    'type': '接地符号',
                    'value': pt['text'],
                    'direction': 'V',
                    'pins': [{'number': '1', 'name': '', 'pole': '', 'sequence': '', 'position': '', 'x_y': []}],
                    'position': list(pt['coord']),
                }
                components_json.append(comp_json)

        # 过滤自连接（同一 ref 的自连接仍保留，因为可能是不同引脚）
        power_gnd_set = POWER_KEYWORDS | GND_KEYWORDS
        global_labels = [] if joint_mode else self._symbol_handler.find_global_labels(
            text_results, all_matched_text_contents, power_gnd_set)
        for gl in global_labels:
            coord = gl['coord']
            gl_w = coord[2] - coord[0]
            gl_h = coord[3] - coord[1]
            if gl_w > gl_h * 1.2:
                gl_dir = 'H'
            elif gl_h > gl_w * 1.2:
                gl_dir = 'V'
            else:
                gl_dir = 'H' if gl_w >= gl_h else 'V'
            comp_json = {
                'ref': gl['text'],
                'type': '全局标签',
                'value': gl['text'],
                'direction': gl_dir,
                'pins': [],
                'position': list(coord),
            }
            components_json.append(comp_json)

        # 但完全相同的 start==end 才过滤
        connections_json = []
        seg_id_map: Dict[int, Dict] = {}  # 标注 detail 可视化图
        semantic_connections: Dict[Tuple[str, str], Dict] = {}
        semantic_lengths: Dict[Tuple[str, str], float] = {}

        for conn in connections:
            seg = conn.get('segment', (None, None, None))
            if seg[0] is None:
                continue
            start_pt, end_pt, path = seg
            seg_idx = conn.get('segment_id', 0)

            start_obj = conn.get('start_connected')
            end_obj = conn.get('end_connected')

            # 两端都需要有连接对象
            if not start_obj or not end_obj:
                continue

            #  在 connection detail 图上标注网表信息（红色文本）
            for obj in (start_obj, end_obj):
                if (obj.get('type') == 'component'
                        and obj.get('data', {}).get('category') == 'line'):
                    continue

            start_str = self._conn_builder.resolve_endpoint(
                start_pt, start_obj, pin_map, comp_ref_map,
                jd_ref_map, True, seg_idx)
            end_str = self._conn_builder.resolve_endpoint(
                end_pt, end_obj, pin_map, comp_ref_map,
                jd_ref_map, False, seg_idx)

            if not start_str or not end_str:
                continue

            # 根据条件进行判断
            # ── route（可能较长，分行显示）──
            if start_str == end_str:
                continue

            path = optimize_path_safely(path, start_pt, end_pt)
            route = self._conn_builder.build_route(path)

            conn_info = {
                'start': start_str,
                'end': end_str,
                'route': route,
            }
            semantic_key = tuple(sorted((start_str, end_str)))
            path_length = sum(
                _euclidean(first, second)
                for first, second in zip(path, path[1:])
            )
            if semantic_key in semantic_connections:
                canonical = semantic_connections[semantic_key]
                if path_length < semantic_lengths[semantic_key]:
                    canonical.clear()
                    canonical.update(conn_info)
                    semantic_lengths[semantic_key] = path_length
                seg_id_map[seg_idx] = canonical
                continue
            connections_json.append(conn_info)
            semantic_connections[semantic_key] = conn_info
            semantic_lengths[semantic_key] = path_length
            seg_id_map[seg_idx] = conn_info

        # ── 组装最终结果 ──
        netlist = {
            'components': components_json,
            'connections': connections_json,
        }
        if joint_mode or explanatory_texts:
            # 无器件归属的原文单独保存，不生成虚拟器件或重新绑定端点。
            netlist['explanatory_texts'] = explanatory_texts
            netlist['text_binding_backend'] = 'star_joint' if joint_mode else 'star_flow'
        if joint_mode or lack_component_texts:
            netlist['lack_component_texts'] = lack_component_texts

        # 保存文件
        if output_dir:
            out_path = Path(output_dir) / filename
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(netlist, f, ensure_ascii=False, indent=4)
            print(f"netlist JSON 已保存: {out_path}")

            # 处理分割掩膜和分割结果
            self._annotate_detail_images(seg_id_map, output_dir)

        return netlist

    # ----------------------------------------------------------------
    # 继续执行后续处理
    # ----------------------------------------------------------------
    @staticmethod
    def _annotate_detail_images(
        seg_id_map: Dict[int, Dict],
        output_dir: str
    ):
        """函数_annotate_detail_images：执行对应的数据处理逻辑。"""
        try:
            import cv2
        except ImportError:
            print('  [annotate] cv2 不可用，跳过 detail 标注')
            return

        details_dir = Path(output_dir) / 'connect_process' / 'details'
        if not details_dir.exists():
            return

        RED = (0, 0, 255)  # 设置当前处理参数
        FONT = cv2.FONT_HERSHEY_SIMPLEX

        for seg_id, info in seg_id_map.items():
            img_path = details_dir / f'connection_{seg_id}.jpg'
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            start_str = info['start']
            end_str = info['end']
            route = info['route']

            # ── 左上角：连接两端 ──
            y0 = 30
            cv2.putText(img, f'start: {start_str}', (10, y0),
                        FONT, 0.7, RED, 2, cv2.LINE_AA)
            cv2.putText(img, f'end:   {end_str}', (10, y0 + 30),
                        FONT, 0.7, RED, 2, cv2.LINE_AA)

            # 设置当前处理参数
            route_str = ' -> '.join(route) if route else '(empty)'
            # 每 60 个字符一行
            max_chars = 60
            lines = [route_str[i:i+max_chars]
                     for i in range(0, len(route_str), max_chars)]
            for li, line in enumerate(lines):
                cv2.putText(img, f'route: {line}' if li == 0 else f'       {line}',
                            (10, y0 + 60 + li * 25),
                            FONT, 0.55, RED, 1, cv2.LINE_AA)

            cv2.imwrite(str(img_path), img)

        annotated = len([s for s in seg_id_map if
                         (details_dir / f'connection_{s}.jpg').exists()])
        print(f'  detail 图已标注网表信息: {annotated}/{len(seg_id_map)} 张')
