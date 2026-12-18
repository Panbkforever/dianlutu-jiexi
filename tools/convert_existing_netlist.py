#!/usr/bin/env python3
"""仅转换已有识别结果；不导入主流程、不加载模型、不修改输入文件。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

# 用户指定的完整关键词集合；按整条文本匹配，忽略大小写，不作子串推断。
POWER_KEYWORDS = {
    'VDD', 'VCC', 'VCC3.3', 'VCC5', 'VDDIO', 'AVCC', 'DVCC', 'PWDN',
    'VM', 'VS', 'VDC', 'ACL', 'ACN', 'VIN', 'VOUT', '+VOUT',
    'VBUS', 'SUPPLY', 'V+', '3V3', '5V', '12V', '3.3V', '1.8V',
}
GND_KEYWORDS = {'GND', 'GNDA', 'GNDD', 'AGND', 'DGND', 'VSS', 'AVSS'}
POWER_TEXT_RULES = frozenset({'power_keyword', 'voltage_text', 'supply_text'})
ENDPOINT_CATEGORIES = frozenset({'Circle', 'T-shape'})
FIXED_TWO_PIN = frozenset({'resistor', 'capacitor', 'inductor', 'zener_diode', 'fuse', 'mov', 'motor'})
SPATIAL_TWO_PIN = FIXED_TWO_PIN | {'diode'}
SINGLE_PIN = frozenset({'ground', 'Circle', 'T-shape'})
# 仅单向、双引脚二极管需要正负极；双向击穿二极管及整流桥不按此规则填写。
POLARIZED_DIODES = frozenset({'diode', 'zener_diode', 'breakdown_diode',
                             'light_diode', 'photo-diode', 'tunnel_diode'})

# 数字后必须出现 V、VDC 或 ADC（按用户指定文本处理），单位忽略大小写。
# 区间支持 -、to、~、～，左端可省略单位；保留单值和 12V ~ 的既有格式。
# 完整匹配避免把带电压片段的任意说明文字误判为电源；supply 另按包含规则处理。
_VOLTAGE_NUMBER = r'[+-]?\s*(?:\d+(?:\.\d+)?|\.\d+)'
_VOLTAGE_UNIT = r'(?:VDC|ADC|V)'
_VOLTAGE_VALUE = rf'{_VOLTAGE_NUMBER}\s*{_VOLTAGE_UNIT}'
_VOLTAGE_TEXT = re.compile(
    rf'(?:{_VOLTAGE_NUMBER}\s*(?:{_VOLTAGE_UNIT})?\s*(?:to|~|-)\s*{_VOLTAGE_VALUE}'
    rf'|{_VOLTAGE_VALUE}(?:\s*~)?)', re.IGNORECASE)
_DNI = re.compile(r'(?<![A-Za-z0-9_])DNI(?![A-Za-z0-9_])', re.IGNORECASE)


def endpoint_text_rule(text):
    """输入已有端点文本，返回命中依据；仅规范化匹配，不改写导出的原文。"""
    normalized = unicodedata.normalize('NFKC', str(text)).strip().replace('−', '-')
    if normalized.startswith('(') and normalized.endswith(')'):
        normalized = normalized[1:-1].strip()
    if 'SUPPLY' in normalized.upper():
        return 'supply_text'
    if normalized.upper() in POWER_KEYWORDS:
        return 'power_keyword'
    if normalized.upper() in GND_KEYWORDS:
        return 'ground_keyword'
    if _VOLTAGE_TEXT.fullmatch(normalized):
        return 'voltage_text'
    return 'network_name'


def endpoint_network_name(component):
    """Circle 或 T-shape 有文本且未命中电源/接地/电压时，转为网络名称。

    多条绑定文本沿用已有输出顺序，以空格连接；任一独立文本命中即保留原类型。
    arrow 使用独立的原网表名称继承规则，不走此处的端点判类。
    """
    if component.get('category') not in ENDPOINT_CATEGORIES:
        return None
    texts = list(dict.fromkeys(str(a['content']) for a in component.get('text_attributes', [])
                               if a.get('content') and str(a['content']).strip()))
    if not texts or any(endpoint_text_rule(t) != 'network_name' for t in texts):
        return None
    return ' '.join(texts)

# 中文类型与组织位号只负责序列化，不能据此前缀推断器件真实电气功能。
STRAIGHT_ENDPOINT_JITTER_PX = 2
ARROW_CATEGORIES = frozenset({'arrow', 'double_arrow'})


def straight_chip_pin_candidates(source, debug, terminal, candidates):
    """从无文本端点沿源半边分区直行，返回可直达的芯片引脚及分支证据。

    只用于同一物理网络存在多个芯片引脚时的选择。输入为源终端和候选引脚，
    输出按候选索引保存的源分支路径；不按目标编号、距离或同名电气网络选取。
    分叉允许沿直线继续，不跨交叉分区；缺少一致的源节点证据时返回空集合。
    """
    physical = terminal.get('physical_net_id')
    nets = {n['id']: n for n in (source.get('wire_geometry') or {}).get('physical_nets', [])}
    net = nets.get(physical, {})
    branch_ids = {p['branch_id'] for p in net.get('paths', [])}
    branches = {b['id']: b for b in debug.get('wire_branches', [])}
    nodes = {n['id']: n for n in debug.get('junction_nodes', [])}
    debug_terminals = {t['id']: t for t in debug.get('terminals', [])}
    partitions = {}
    for node in nodes.values():
        groups = deepcopy(node.get('partition') or [])
        covered = {bid for group in groups for bid in group}
        groups.extend([bid] for bid in node.get('half_edges', []) if bid not in covered)
        for index, group in enumerate(groups):
            for bid in group:
                key = (node['id'], bid)
                if key in partitions:
                    return {}
                partitions[key] = (node['id'], index)

    def terminal_vertex(t):
        frozen = debug_terminals.get(t['id'], {})
        wire = frozen.get('source_terminal') or {}
        bid, nid = wire.get('branch_id'), wire.get('node_id')
        branch = branches.get(bid, {})
        path = branch.get('path') or []
        if (t.get('physical_net_id') != physical or frozen.get('physical_net_id') != physical
                or t['id'] not in net.get('terminal_ids', []) or bid not in branch_ids
                or any(frozen.get(k) != t.get(k) for k in ('component_id', 'pin_id', 'point'))
                or wire.get('point') != t.get('point') or len(path) < 2
                or nid not in (branch.get('start_node'), branch.get('end_node'))
                or point(t['point']) != point(path[0 if nid == branch.get('start_node') else -1])):
            return None
        return partitions.get((nid, bid))

    start = terminal_vertex(terminal)
    wire = debug_terminals.get(terminal['id'], {}).get('source_terminal') or {}
    tangent = wire.get('tangent')
    if start is None or not isinstance(tangent, (list, tuple)) or len(tangent) != 2:
        return {}
    tx, ty = map(float, tangent)
    length = math.hypot(tx, ty)
    if not math.isfinite(length) or length == 0 or max(abs(tx), abs(ty)) / length < 0.9:
        return {}
    axis = 0 if abs(tx) > abs(ty) else 1
    sign = 1 if (tx, ty)[axis] > 0 else -1
    origin, tolerance = point(terminal['point']), STRAIGHT_ENDPOINT_JITTER_PX
    adjacency = defaultdict(list)
    for bid in sorted(branch_ids):
        branch = branches.get(bid, {})
        ends = [partitions.get((branch.get(k), bid)) for k in ('start_node', 'end_node')]
        path = list(map(point, branch.get('path', [])))
        if None in ends or not path:
            continue
        for reverse in (False, True):
            points = path[::-1] if reverse else path
            a, b = ends[::-1] if reverse else ends
            points = [point(nodes[a[0]]['center']), *points, point(nodes[b[0]]['center'])]
            progress = [(p[axis] - origin[axis]) * sign for p in points]
            if (any(abs(p[1-axis] - origin[1-axis]) > tolerance for p in points)
                    or min(progress) < -tolerance):
                continue
            furthest = progress[0]
            for value in progress[1:]:
                if value < furthest - tolerance:
                    break
                furthest = max(furthest, value)
            else:
                adjacency[a].append((b, bid))

    previous, queue = {start: None}, deque([start])
    while queue:
        key = queue.popleft()
        for neighbour, bid in adjacency[key]:
            if neighbour not in previous:
                previous[neighbour] = (key, bid)
                queue.append(neighbour)
    found = {}
    for index, candidate in enumerate(candidates):
        for t in candidate['terminals']:
            key = terminal_vertex(t)
            if key not in previous:
                continue
            path, cursor = [], key
            while previous[cursor] is not None:
                cursor, bid = previous[cursor]
                path.append(bid)
            found[index] = path[::-1]
            break
    return found


def unnamed_endpoint_network_names(source, debug):
    """将无文本 Circle/T-shape 命名为源芯片引脚名称，缺名称用明确上游编号。

    单一芯片引脚直接继承；多个引脚只选沿原导线直线可达的唯一引脚。
    不借用其他端点文本、不穿过器件、不跨物理网络；缺失或歧义统一 unknown。
    """
    components = {c['id']: c for c in source.get('components', [])}
    terminals = {t['id']: t for t in source.get('terminals', [])}
    groups = defaultdict(list)
    for t in terminals.values():
        if t.get('physical_net_id'):
            groups[t['physical_net_id']].append(t)
    result = {}
    for cid, c in components.items():
        if c.get('category') not in ENDPOINT_CATEGORIES or any(
                str(a.get('content') or '').strip() for a in c.get('text_attributes', [])):
            continue
        info = {'name': 'unknown', 'basis': 'missing_or_ambiguous_contact', 'candidates': []}
        result[cid] = info
        pins = c.get('pins', [])
        if len(pins) != 1 or len(pins[0].get('contacts', [])) != 1:
            continue
        contact = pins[0]['contacts'][0]
        terminal = terminals.get(contact.get('terminal_id'), {})
        if (terminal.get('component_id') != cid or terminal.get('pin_id') != pins[0].get('id')
                or not terminal.get('physical_net_id') or terminal.get('point') != contact.get('point')):
            continue
        candidates = {}
        for t in groups[terminal['physical_net_id']]:
            chip = components.get(t.get('component_id'), {})
            if chip.get('category') != 'chip':
                continue
            pin = next((p for p in chip.get('pins', []) if p.get('id') == t.get('pin_id')), None)
            if pin is None or not any(q.get('terminal_id') == t['id'] and q.get('point') == t['point']
                                      for q in pin.get('contacts', [])):
                continue
            key = (chip['id'], pin['id'])
            if key not in candidates:
                candidates[key] = {'component_id': chip['id'], 'pin_id': pin['id'],
                    'name': str(pin.get('name') or '').strip(), 'number': pin.get('number'),
                    'number_kind': pin.get('number_kind'), 'terminals': []}
            candidates[key]['terminals'].append(t)
        candidates = list(candidates.values())
        info.update({'physical_net_id': terminal['physical_net_id'], 'terminal_id': terminal['id'],
                     'candidates': [{k: v for k, v in p.items() if k != 'terminals'} for p in candidates]})
        if not candidates:
            info['basis'] = 'no_connected_chip_pin'
            continue
        selected = 0
        info['basis'] = 'single_chip_pin'
        if len(candidates) > 1:
            straight = straight_chip_pin_candidates(source, debug, terminal, candidates)
            info.update({'straight_candidates': [{'candidate_index': i, 'branch_ids': bids}
                                                 for i, bids in straight.items()],
                         'straight_wire_jitter_px': STRAIGHT_ENDPOINT_JITTER_PX})
            if len(straight) != 1:
                info['basis'] = 'no_unique_straight_chip_pin'
                continue
            selected = next(iter(straight))
            info['basis'] = 'straight_chip_pin'
        pin = candidates[selected]
        info['selected_pin'] = info['candidates'][selected]
        if pin['name']:
            info.update({'name': pin['name'], 'text_basis': 'pin_name'})
        elif pin['number_kind'] == 'upstream' and pin['number'] is not None and str(pin['number']).strip():
            info.update({'name': str(pin['number']).strip(), 'text_basis': 'upstream_pin_number'})
        else:
            info.update({'basis': 'selected_pin_has_no_name_or_upstream_number'})
    return result


def arrow_network_names(source):
    """按源物理网络获取箭头名称，不按同名文本合并网络。

    优先使用自身文本；缺文本时使用同一物理网络上唯一的其他箭头文本，
    再使用唯一的芯片引脚名称或明确上游引脚号。缺失或候选冲突时返回
    unknown，避免用电气归并网络、自动组织号或任意候选虚构名称。
    """
    components = {c['id']: c for c in source.get('components', [])}
    arrows = {cid: c for cid, c in components.items() if c.get('category') in ARROW_CATEGORIES}
    own = {cid: list(dict.fromkeys(str(a['content']).strip()
                                   for a in c.get('text_attributes', [])
                                   if a.get('content') and str(a['content']).strip()))
           for cid, c in arrows.items()}
    terminals = {t['id']: t for t in source.get('terminals', [])}
    groups, arrow_groups = defaultdict(list), defaultdict(set)
    for t in terminals.values():
        physical = t.get('physical_net_id')
        if not physical:
            continue
        groups[physical].append(t)
        if t.get('component_id') in arrows:
            arrow_groups[t['component_id']].add(physical)
    result = {}
    for cid, component in arrows.items():
        if own[cid]:
            result[cid] = {'name': ' '.join(own[cid]), 'basis': 'own_text'}
            continue
        others, chip_names = set(), set()
        for physical in arrow_groups[cid]:
            for t in groups[physical]:
                other = t.get('component_id')
                if other in arrows and other != cid and own[other]:
                    others.add(' '.join(own[other]))
                c = components.get(other, {})
                if c.get('category') != 'chip':
                    continue
                pin = next((p for p in c.get('pins', []) if p.get('id') == t.get('pin_id')), None)
                if not pin:
                    continue
                name = str(pin.get('name') or '').strip()
                if not name and pin.get('number_kind') == 'upstream' and pin.get('number') is not None:
                    name = str(pin['number']).strip()
                if name:
                    chip_names.add(name)
        if len(others) == 1:
            name, basis = next(iter(others)), 'other_arrow_text'
        elif not others and len(chip_names) == 1:
            name, basis = next(iter(chip_names)), 'chip_pin'
        else:
            name, basis = 'unknown', 'missing_or_ambiguous_source'
        result[cid] = {'name': name, 'basis': basis, 'physical_net_ids': sorted(arrow_groups[cid]),
                       'other_arrow_names': sorted(others), 'chip_pin_names': sorted(chip_names)}
    return result


def arrow_direction_from_image(image, bbox):
    """分析箭头框内的原图形状，返回方向及可审计的判断依据。

    bbox 与图像使用同一原图像素坐标；使用实心截面渐变或封闭空心尖头证据。
    方向未知返回空串；纹理、对称菱形、低分辨率及轴向冲突不猜测。
    阈值为已有结果中的保守经验值，不能替代新数据上的人工核验。
    """
    if image is None:
        return '', {'reason': 'original_image_unavailable'}
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return '', {'reason': 'invalid_bbox'}
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.width - 1, x2), min(image.height - 1, y2)
    width, height = x2 - x1 + 1, y2 - y1 + 1
    # 短边少于 6 像素时无法可靠区分前景和线宽。
    if min(width, height) < 6:
        return '', {'reason': 'crop_too_small', 'size': [width, height]}
    if width * height > 1000000:
        return '', {'reason': 'crop_too_large', 'size': [width, height]}
    crop = image.crop((x1, y1, x2 + 1, y2 + 1))
    pix = crop.load()
    # 灰度 0～255，低于 150 视为前景；原图为浅色背景时的保守取值。
    mask = [[pix[x, y] < 150 for x in range(width)] for y in range(height)]

    def correlation(values):
        n = len(values)
        mx, my = (n - 1) / 2, sum(values) / n
        numerator = sum((i - mx) * (v - my) for i, v in enumerate(values))
        dx = sum((i - mx) ** 2 for i in range(n))
        dy = sum((v - my) ** 2 for v in values)
        return numerator / math.sqrt(dx * dy) if dx and dy else None

    def percentile20(values):
        values = sorted(values)
        at = .2 * (len(values) - 1)
        lo, hi = math.floor(at), math.ceil(at)
        return values[lo] * (hi - at) + values[hi] * (at - lo) if lo != hi else values[lo]

    tests, pairs = [], []
    for axis in ('H', 'V'):
        # 水平扫描统计每列黑色像素；竖直扫描转置后按同样方式处理。
        matrix = mask if axis == 'H' else [list(column) for column in zip(*mask)]
        cross, length = len(matrix), len(matrix[0])
        profile = [sum(row[i] for row in matrix) for i in range(length)]
        nonzero = [v for v in profile if v]
        if not nonzero:
            continue
        peak, baseline = max(profile), percentile20(nonzero)
        # 截面计数单位为像素；取非零截面第 20 百分位估计线宽，额外排除峰值的 12%。
        # 比例来自本批样例的保守调试；增大可抑制噪声，但会漏掉较小箭头。
        threshold = max(2., baseline + max(1., peak * .12))
        runs, start = [], None
        for i, selected in enumerate([v >= threshold for v in profile] + [False]):
            if selected and start is None:
                start = i
            elif not selected and start is not None:
                runs.append((start, i))
                start = None
        heads = []
        for lo, hi in runs:
            values, span = profile[lo:hi], hi - lo
            if span < max(3, int(length * .12)) or max(values) - min(values) < 1:
                continue
            corr = correlation(values)
            # 相关系数范围 [-1,1]；绝对值至少 0.58 才视为可辨的截面渐变。
            # 提高该阈值可降低噪声误判，也会使模糊箭头更容易留空。
            if corr is None or abs(corr) < .58:
                continue
            occupied_rows = [j for j, row in enumerate(matrix) if any(row[lo:hi])]
            if not occupied_rows:
                continue
            area = span * (occupied_rows[-1] - occupied_rows[0] + 1)
            density = sum(values) / area
            # 空心轮廓不能按实心三角判向；低于 0.49 不输出单向。
            if density < .49:
                continue
            score = abs(corr) * (max(values) - min(values)) / peak * density
            # 综合分数无量纲，0.18 为本批样例的保守下限；弱峰值留空。
            if score >= .18:
                heads.append({'range': [lo, hi], 'correlation': corr,
                              'density': density, 'score': score})
        if len(runs) == 2 and length >= cross * 1.4:
            (a1, b1), (a2, b2) = runs
            if b1 - a1 >= 3 and b2 - a2 >= 3 and a2 - b1 >= 2:
                r1, r2 = correlation(profile[a1:b1]), correlation(profile[a2:b2])
                densities = []
                for lo, hi in runs:
                    occupied = [j for j, row in enumerate(matrix) if any(row[lo:hi])]
                    area = (hi - lo) * (occupied[-1] - occupied[0] + 1) if occupied else 0
                    densities.append(sum(profile[lo:hi]) / area if area else 0)
                # 两端均须有实心区域、相反的截面趋势及相近峰高；避免双向退化为单向。
                if (r1 is not None and r2 is not None and r1 >= .4 and r2 <= -.2
                        and min(densities) >= .49
                        and min(max(profile[a1:b1]), max(profile[a2:b2])) >= peak * .65):
                    pairs.append({'axis': axis, 'ranges': [[a1, b1], [a2, b2]],
                                  'correlations': [r1, r2], 'densities': densities})
            # 两个明显峰值不能仅凭其中一侧判断为单向。
            continue
        if heads:
            tests.append({'axis': axis, 'heads': heads,
                          'score': max(h['score'] for h in heads)})
    if len(pairs) == 1:
        return 'IO', {'reason': 'two_opposing_filled_heads', **pairs[0]}
    if len(pairs) > 1:
        return '', {'reason': 'multiple_axes_with_head_pairs', 'candidates': pairs}

    # 低分辨率双箭头的单个尖端可能仅有两列像素；两侧同时满足渐变和面积条件才接受。
    small_pairs = []
    for axis in ('H', 'V'):
        matrix = mask if axis == 'H' else [list(column) for column in zip(*mask)]
        cross, length = len(matrix), len(matrix[0])
        if not (12 <= length <= 32 and length >= cross * 1.4):
            continue
        profile = [sum(row[i] for row in matrix) for i in range(length)]
        nonzero = [v for v in profile if v]
        if len(nonzero) < 5:
            continue
        peak, baseline = max(profile), percentile20(nonzero)
        threshold = max(2., baseline + max(1., peak * .12))
        runs, start = [], None
        for i, selected in enumerate([v >= threshold for v in profile] + [False]):
            if selected and start is None:
                start = i
            elif not selected and start is not None:
                runs.append((start, i))
                start = None
        if len(runs) != 2:
            continue
        (a1, b1), (a2, b2) = runs
        if b1 - a1 < 2 or b2 - a2 < 2 or a2 - b1 < 2:
            continue
        r1 = correlation(profile[max(0, a1 - 2):b1])
        r2 = correlation(profile[a2:min(length, b2 + 2)])
        if (r1 is None or r2 is None or r1 < .4 or r2 > -.4
                or min(max(profile[a1:b1]), max(profile[a2:b2])) < peak * .65):
            continue
        densities = []
        for lo, hi in runs:
            occupied = [j for j, row in enumerate(matrix) if any(row[lo:hi])]
            area = (hi - lo) * (occupied[-1] - occupied[0] + 1) if occupied else 0
            densities.append(sum(profile[lo:hi]) / area if area else 0)
        if min(densities) >= .49:
            small_pairs.append({'axis': axis, 'ranges': [[a1, b1], [a2, b2]],
                                'correlations': [r1, r2], 'densities': densities})
    if len(small_pairs) == 1:
        return 'IO', {'reason': 'small_opposing_filled_heads', **small_pairs[0]}
    if small_pairs:
        return '', {'reason': 'multiple_axes_with_head_pairs', 'candidates': small_pairs}
    # 单向判断仍要求短边至少 7 像素，避免单个像素左右波动改变方向。
    if min(width, height) < 7:
        return '', {'reason': 'crop_too_small', 'size': [width, height]}

    def narrow_head_fallback():
        """用连续笔画和宽度衰减识别截面噪声较大的单向实心箭头。

        两轴最长连续墨迹长度必须相差至少 25%，且截面只能有一个主要峰；
        此分支不适用于双峰、文字主导的框或方向无法区分的图形。
        """
        def longest(values):
            best = current = 0
            for value in values:
                current = current + 1 if value else 0
                best = max(best, current)
            return best
        hrun = max(longest(row) for row in mask)
        vrun = max(longest(col) for col in zip(*mask))
        if max(hrun, vrun) < 6 or max(hrun, vrun) < min(hrun, vrun) * 1.25:
            return '', None
        axis = 'H' if hrun > vrun else 'V'
        matrix = mask if axis == 'H' else [list(column) for column in zip(*mask)]
        cross, length = len(matrix), len(matrix[0])
        if length < cross * .65:
            return '', None
        profile = [sum(row[i] for row in matrix) for i in range(length)]
        nonzero = [v for v in profile if v]
        if len(nonzero) < 6:
            return '', None
        peak, baseline = max(profile), percentile20(nonzero)
        threshold = max(2., baseline + max(1., peak * .12))
        runs, start = [], None
        for i, selected in enumerate([v >= threshold for v in profile] + [False]):
            if selected and start is None:
                start = i
            elif not selected and start is not None:
                runs.append((start, i))
                start = None
        if len(runs) != 1 or peak / cross < .4:
            return '', None
        peak_index = profile.index(peak)
        first = next(i for i, v in enumerate(profile) if v)
        last = max(i for i, v in enumerate(profile) if v)
        positive = peak_index < (first + last) / 2
        values = profile[peak_index:last + 1] if positive else profile[first:peak_index + 1]
        if len(values) < 5 or max(values) - min(values) < 3:
            return '', None
        corr = correlation(values)
        if corr is None or abs(corr) < .72 or (corr > 0) == positive:
            return '', None
        result = ('right' if positive else 'left') if axis == 'H' else ('down' if positive else 'up')
        return result, {'reason': 'filled_head_stroke_fallback', 'axis': axis,
                        'correlation': corr, 'horizontal_run': hrun, 'vertical_run': vrun}

    def hollow_head_fallback():
        """识别封闭空心端点的单侧尖头；对称菱形及残缺轮廓不判方向。"""
        if width * height > 40000:
            return '', None
        seen, holes = set(), []
        for y in range(height):
            for x in range(width):
                if mask[y][x] or (x, y) in seen:
                    continue
                queue, pixels, touches_edge = deque([(x, y)]), [], False
                seen.add((x, y))
                while queue:
                    px, py = queue.popleft()
                    pixels.append((px, py))
                    touches_edge |= px == 0 or py == 0 or px == width - 1 or py == height - 1
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = px + dx, py + dy
                        if (0 <= nx < width and 0 <= ny < height and not mask[ny][nx]
                                and (nx, ny) not in seen):
                            seen.add((nx, ny))
                            queue.append((nx, ny))
                if not touches_edge and len(pixels) >= width * height * .15:
                    holes.append(pixels)
        if len(holes) != 1:
            return '', None
        choices = []
        for axis in ('H', 'V'):
            points = holes[0] if axis == 'H' else [(y, x) for x, y in holes[0]]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            length, cross = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
            if length < cross * 1.2 or cross < 6:
                continue
            rows = defaultdict(list)
            for px, py in points:
                rows[py].append(px)
            spans = [(min(rows[y]), max(rows[y])) for y in sorted(rows)]
            quarter = max(1, len(spans) // 4)
            edge = spans[:quarter] + spans[-quarter:]
            middle = spans[len(spans) // 3:len(spans) - len(spans) // 3]
            left = sum(x[0] for x in edge) / len(edge) - sum(x[0] for x in middle) / len(middle)
            right = sum(x[1] for x in middle) / len(middle) - sum(x[1] for x in edge) / len(edge)
            threshold = max(2., cross * .15)
            if right >= threshold and right > max(1., left * 3):
                choices.append(('right' if axis == 'H' else 'down', axis, left, right))
            elif left >= threshold and left > max(1., right * 3):
                choices.append(('left' if axis == 'H' else 'up', axis, left, right))
        if len(choices) != 1:
            return '', None
        direction, axis, left, right = choices[0]
        return direction, {'reason': 'enclosed_hollow_single_tip', 'axis': axis,
                           'negative_tip_extent': left, 'positive_tip_extent': right}

    tests.sort(key=lambda v: -v['score'])
    if not tests:
        direction, evidence = narrow_head_fallback()
        if direction:
            return direction, evidence
        direction, evidence = hollow_head_fallback()
        if direction:
            return direction, evidence
        return '', {'reason': 'no_reliable_filled_head'}
    if len(tests) > 1 and tests[1]['score'] > tests[0]['score'] * .8:
        direction, evidence = narrow_head_fallback()
        if direction:
            return direction, evidence
        direction, evidence = hollow_head_fallback()
        if direction:
            return direction, evidence
        return '', {'reason': 'ambiguous_axis', 'candidates': tests}
    best = tests[0]
    if len(best['heads']) != 1:
        return '', {'reason': 'ambiguous_heads', 'candidates': tests}
    head = best['heads'][0]
    negative = head['correlation'] > 0
    direction = ('left' if negative else 'right') if best['axis'] == 'H' else ('up' if negative else 'down')
    return direction, {'reason': 'filled_head_profile', 'axis': best['axis'], **head}


def load_arrow_source_image(source_path):
    """读取同图唯一灰度原图，供箭头和二极管判形；缺图时返回失败原因。"""
    original_dir = Path(source_path).parent / 'original'
    candidates = sorted(p for p in original_dir.glob('*_original.*')
                        if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
    if len(candidates) != 1:
        return None, {'reason': 'original_image_missing_or_ambiguous', 'candidates': len(candidates)}
    try:
        from PIL import Image
        with Image.open(candidates[0]) as image:
            return image.convert('L'), {'reason': 'loaded', 'path': str(candidates[0]),
                                       'sha256': digest(candidates[0])}
    except (ImportError, OSError, ValueError) as exc:
        return None, {'reason': 'original_image_read_failed', 'error_type': type(exc).__name__}


def diode_poles_from_image(component, image):
    """返回源引脚ID到正负极的映射及证据，不修改引脚编号、接触点或接线。

    输入是单向二极管、两个唯一源接触及同图灰度原图。沿两接触确定的轴线
    采样两侧成对笔画，拟合实心/空心三角形的宽度渐变，收敛的一端为负极。
    成对采样限制在器件框内的对称区域，避免LED/光电二极管侧旁小箭头主导。
    对称双尖端、残缺、尺寸不足等情况不猜测；图像无法判断时仅接受源中
    已明确给出的一正一负，否则返回空映射和原因，调用方记录警告。
    """
    if component.get('category') not in POLARIZED_DIODES:
        return {}, {'reason': 'excluded_category'}
    pins = component.get('pins', [])
    if len(pins) != 2 or any(not p.get('id') for p in pins) or pins[0]['id'] == pins[1]['id']:
        return {}, {'reason': 'missing_or_nonunique_two_pins'}
    explicit = {p['id']: p.get('pole') for p in pins}

    def unresolved(reason, **evidence):
        if set(explicit.values()) == {'+', '-'}:
            return explicit, {'reason': 'source_explicit_poles', 'image_reason': reason, **evidence}
        return {}, {'reason': reason, **evidence}

    if image is None:
        return unresolved('original_image_unavailable')
    points = []
    for pin in pins:
        try:
            contacts = {point(q['point']) for q in pin.get('contacts', []) if q.get('point') is not None}
        except (TypeError, ValueError, OverflowError):
            return unresolved('invalid_source_contacts')
        if len(contacts) != 1:
            return unresolved('missing_or_multiple_source_contacts')
        points.append(next(iter(contacts)))
    p, q = points
    dx, dy = q[0] - p[0], q[1] - p[1]
    length = math.hypot(dx, dy)
    # 接触间距单位为原图像素；小于5像素无法提供足够的轴向采样点。
    if length < 5:
        return unresolved('contacts_too_close', contact_points=list(map(xy, points)))
    ux, uy = dx / length, dy / length
    vx, vy = -uy, ux
    cx, cy = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    box = component.get('bbox', [])
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(math.isfinite(v) for v in box):
        return unresolved('invalid_bbox')
    corners = [(x - cx, y - cy) for x in (box[0], box[2]) for y in (box[1], box[3])]
    along = [x * ux + y * uy for x, y in corners]
    across = [x * vx + y * vy for x, y in corners]
    start = math.ceil(max(min(along), -length / 2))
    end = math.floor(min(max(along), length / 2))
    radius = math.floor(min(max(across), -min(across)))
    # 对称半宽至少3像素、轴向至少6个采样；任一尺度超过512像素保守留空，
    # 防止错误大框将文字/其它器件纳入判形，同时限制采样和拟合开销。
    if radius < 3 or end - start < 5 or max(radius, end - start) > 512:
        return unresolved('crop_too_small_or_large', axial_span=end-start, symmetric_radius=radius)
    pixels = image.load()

    def ink(a, r):
        x, y = round(cx + a * ux + r * vx), round(cy + a * uy + r * vy)
        # 灰度阈值150适用于本项目浅色背景；横向±1像素容忍栅格抖动及线宽差。
        return (0 <= x < image.width and 0 <= y < image.height
                and box[0] <= x <= box[2] and box[1] <= y <= box[3]
                and pixels[x, y] < 150)

    profile = []
    for a in range(start, end + 1):
        paired = [r for r in range(1, radius + 1)
                  if any(ink(a, -r + d) for d in (-1, 0, 1))
                  and any(ink(a, r + d) for d in (-1, 0, 1))]
        profile.append(max(paired, default=0))
    # 拟合区间至少5点及可用尺度的20%，宽度变化至少3像素及峰值的20%；
    # 排除中心细导线和阴极横杠的短突变，不将某一引脚编号固定视为负极。
    minimum = max(5, math.ceil(min(len(profile), 2 * radius) * .2))
    amplitude = max(3, max(profile) * .2)
    sums, squares, weighted = [0], [0], [0]
    for i, value in enumerate(profile):
        sums.append(sums[-1] + value)
        squares.append(squares[-1] + value * value)
        weighted.append(weighted[-1] + i * value)
    best = {}
    for lo in range(len(profile) - minimum + 1):
        low, high = float('inf'), 0
        for hi in range(lo + 1, len(profile) + 1):
            value = profile[hi - 1]
            low, high = min(low, value), max(high, value)
            if low <= 2:
                break
            n = hi - lo
            if n < minimum or high - low < amplitude:
                continue
            total = sums[hi] - sums[lo]
            sxx = n * (n * n - 1) / 12
            syy = squares[hi] - squares[lo] - total * total / n
            sxy = weighted[hi] - weighted[lo] - (lo + hi - 1) / 2 * total
            r2 = sxy * sxy / (sxx * syy) if syy > 0 else 0
            slope = sxy / sxx
            # R²>=0.88要求稳定的三角侧边渐变；斜率单位为像素/像素，
            # 0.15～3排除近乎平行笔画及突跳。阈值为本批图像验证的保守初值。
            if r2 < .88 or not .15 <= abs(slope) <= 3:
                continue
            tip = start + (lo + hi - 1) / 2 - total / n / slope
            if not start - radius * .2 <= tip <= end + radius * .2:
                continue
            negative = 0 if slope > 0 else 1
            candidate = {'negative_pin_id': pins[negative]['id'], 'range': [start+lo, start+hi-1],
                         'slope': slope, 'r2': r2, 'score': n * (high-low) * r2,
                         'estimated_tip_point': [cx+tip*ux, cy+tip*uy]}
            if negative not in best or candidate['score'] > best[negative]['score']:
                best[negative] = candidate
    candidates = sorted(best.values(), key=lambda c: -c['score'])
    evidence = {'contact_points': list(map(xy, points)), 'axis_unit': [ux, uy],
                'profile_start': start, 'paired_radius_profile': profile, 'candidates': candidates}
    if not candidates:
        return unresolved('no_triangle_taper', **evidence)
    # 两个相反尖端得分接近（次高>=最高的65%）时不任取一端，防止双向图形误填。
    if len(candidates) > 1 and candidates[1]['score'] >= candidates[0]['score'] * .65:
        return unresolved('conflicting_triangle_tapers', **evidence)
    negative_id = candidates[0]['negative_pin_id']
    return {pin['id']: '-' if pin['id'] == negative_id else '+' for pin in pins}, {
        'reason': 'paired_triangle_edges', **evidence}


def network_endpoint_wire_axis(component, source_terminals, debug_terminals, physical_nets,
                               debug_nodes, debug_branches):
    """用源网络名称唯一端点附近的导线切向，返回 H/V 和可追溯依据。

    接触点须属于该对象及其物理网络，并对应唯一终端节点和同一源分支；
    分叉、多接触、缺少分支或方向不明确时保留 NULL，不按框形状猜测。
    """
    pins = component.get('pins', [])
    if len(pins) != 1 or len(pins[0].get('contacts', [])) != 1:
        return 'NULL', {'reason': 'missing_or_multiple_contacts'}
    pin = pins[0]
    contact = pin['contacts'][0]
    return terminal_wire_axis(contact, component['id'], pin.get('id'), source_terminals,
                              debug_terminals, physical_nets, debug_nodes, debug_branches)


def terminal_wire_axis(contact, component_id, pin_id, source_terminals, debug_terminals,
                       physical_nets, debug_nodes, debug_branches):
    """验证源终端和唯一导线分支的一致性，依据端点切向返回 H/V 或未知。"""
    tid = contact.get('terminal_id')
    source = source_terminals.get(tid, {})
    debug = debug_terminals.get(tid, {})
    wire = debug.get('source_terminal') or {}
    if contact.get('point') is None or source.get('point') is None or wire.get('point') is None:
        return 'NULL', {'reason': 'missing_contact_point', 'terminal_id': tid}
    coord = point(contact['point'])
    if (source.get('component_id') != component_id or source.get('pin_id') != pin_id
            or debug.get('component_id') != component_id or debug.get('pin_id') != pin_id
            or point(source['point']) != coord or point(wire['point']) != coord):
        return 'NULL', {'reason': 'wire_terminal_mismatch', 'terminal_id': tid}
    net_id, branch_id, node_id = source.get('physical_net_id'), wire.get('branch_id'), wire.get('node_id')
    group, node, branch = physical_nets.get(net_id, {}), debug_nodes.get(node_id, {}), debug_branches.get(branch_id, {})
    path = branch.get('path') or []
    if (not net_id or debug.get('physical_net_id') != net_id or tid not in group.get('terminal_ids', [])
            or not any(p.get('branch_id') == branch_id for p in group.get('paths', []))
            or node.get('state') != 'terminal' or node.get('half_edges') != [branch_id]
            or node_id not in (branch.get('start_node'), branch.get('end_node'))
            or len(path) < 2 or coord not in (point(path[0]), point(path[-1]))):
        return 'NULL', {'reason': 'wire_branch_unverified', 'terminal_id': tid,
                        'physical_net_id': net_id, 'branch_id': branch_id, 'node_id': node_id}
    tangent = wire.get('tangent')
    if not isinstance(tangent, (list, tuple)) or len(tangent) != 2:
        return 'NULL', {'reason': 'wire_tangent_missing', 'terminal_id': tid}
    try:
        tx, ty = map(float, tangent)
    except (TypeError, ValueError):
        return 'NULL', {'reason': 'wire_tangent_invalid', 'terminal_id': tid}
    length = math.hypot(tx, ty)
    # 无量纲轴向占比至少 0.9（约偏离主轴 25.8 度以内）；斜线和零向量留空。
    # 保守阈值避免接近对角线时被微小噪声翻转；严格程度可按实际数据调整。
    if not math.isfinite(length) or length == 0 or max(abs(tx), abs(ty)) / length < 0.9:
        return 'NULL', {'reason': 'wire_tangent_ambiguous', 'terminal_id': tid}
    return ('H' if abs(tx) > abs(ty) else 'V'), {
        'reason': 'source_wire_tangent', 'terminal_id': tid, 'physical_net_id': net_id,
        'branch_id': branch_id, 'node_id': node_id, 'point': xy(coord), 'tangent': [tx, ty]}


TYPE_MAP = {
    'chip': ('IC芯片(核心器件)', 'U'), 'resistor': ('电阻', 'R'),
    'capacitor': ('电容', 'C'), 'ground': ('接地符号', '#PWR'),
    'T-shape': ('电源符号', '#PWR'), 'Circle': ('电源符号', '#PWR'),
    'arrow': ('箭头', 'AR'), 'zener_diode': ('齐纳二极管', 'D'),
    'diode': ('二极管', 'D'), 'inductor': ('电感', 'L'),
    'motor': ('马达', 'M'), 'mov': ('压敏电阻', 'RV'), 'fuse': ('保险丝', 'F'),
    # class_stat.xlsx: output labels and fallback references only. Pin/contact
    # handling remains unchanged; no new fixed pin counts or terminal semantics.
    'ac_voltage': ('交流电压源', 'V'),
    'antenna': ('天线', 'ANT'),
    'battery': ('电池', 'BT'),
    'brace': ('大括号', 'BR'),
    'breakdown_diode': ('单向击穿二极管', 'D'),
    'brushed_motor': ('直流有刷电机', 'M'),
    'buzzer': ('蜂鸣器', 'BZ'),
    'coax_connector': ('同轴射频连接器', 'J'),
    'coaxial_choke_inductor': ('磁芯同轴扼流圈', 'L'),
    'connector_ point': ('连接点', 'J'),
    'connector_jumper': ('跳线', 'JP'),
    'cored_inductor': ('带磁芯电感', 'L'),
    'crystal': ('晶振', 'Y'),
    'dc_motor': ('直流电机', 'M'),
    'dc_voltage': ('直流电源', 'V'),
    'diac_diode': ('双向击穿二极管', 'D'),
    'double_arrow': ('双向箭头', 'AR'),
    'dpdt_switch': ('双刀开关', 'SW'),
    'inverter': ('反相器', 'U'),
    'li_battery': ('锂电池', 'BT'),
    'light_diode': ('发光二极管', 'D'),
    'npn_transistor': ('NPN型三极管', 'Q'),
    'opamp': ('运算放大器', 'U'),
    'oscillator': ('振荡器', 'Y'),
    'photo-diode': ('光电二极管', 'D'),
    'pnp_transistor': ('PNP型三极管', 'Q'),
    'polarized_capacitor': ('极性电容', 'C'),
    'potentiometer': ('可变电阻', 'RV'),
    'speaker': ('扬声器', 'LS'),
    'spst_switch': ('单刀开关', 'SW'),
    'three_connector': ('三连接器', 'J'),
    'transmission_line': ('传输线', 'TL'),
    'tunnel_diode': ('隧道二极管', 'D'),
    'two_connector': ('两连接器', 'J'),
    'variable_capacitor': ('可变电容', 'C'),
    'nmos': ('N沟道MOS管', 'Q'),
    'optocoupler': ('光耦', 'U'),
    'diode_bridge': ('整流桥', 'BR'),
    'bridge_rectifier': ('桥式整流器', 'BR'),
    'drmos': ('集成功率模块', 'U'),
    'pmos': ('P沟道MOS管', 'Q'),
    'emi_filter': ('电源滤波器', 'FL'),
    # Deferred: ntc_voltage_resistor needs text disambiguation;
    # pulse_transformer includes separately annotated parts requiring merging.
}


def text_symbol_type(text):
    """按已有文本的完整关键词、数字格式和 supply 包含规则判类，不推断新接线。"""
    rule = endpoint_text_rule(text)
    return ('接地符号' if rule == 'ground_keyword' else
            '电源符号' if rule in POWER_TEXT_RULES else '网络名称'), rule


def terminal_note_target(annotation, terminals, source_components, component_map,
                         pin_map, target_components, anchors):
    """核实补充说明所属的已有单脚电源/接地，返回目标对象、引脚引用和原因。

    只接受源主终端、网络、绑定名称来源、源引脚接触及目标锚点全部一致的证据。
    坐标单位为原图像素，使用精确源坐标对应，不按同名、邻近或候选终端合并。
    证据不足返回失败原因，调用方保留审计并待复核，不能改建成独立电源。
    """
    terminal = terminals.get(annotation.get('terminal_id'), {})
    if (annotation.get('status') != 'geometry_supported' or not terminal.get('net_id')
            or annotation.get('net_id') != terminal['net_id']):
        return None, None, 'terminal_or_network_mismatch'
    owners = [m for m in annotation.get('source_text_members', [])
              if m.get('role') == 'bound_terminal_name']
    if len(owners) != 1 or owners[0].get('component_id') != terminal.get('component_id'):
        return None, None, 'bound_name_owner_not_unique_or_mismatched'
    owner = owners[0]
    component = source_components.get(terminal.get('component_id'), {})
    if component.get('category') not in ENDPOINT_CATEGORIES | {'ground'}:
        return None, None, 'unsupported_source_component'
    if not any(a.get('role') == 'terminal_name' and a.get('content') == owner.get('text')
               and a.get('content') for a in component.get('text_attributes', [])):
        return None, None, 'bound_name_not_in_source_component'
    target = target_components.get(component_map.get(component.get('id')))
    if target is None or target.get('type') not in {'电源符号', '接地符号'} or len(target['pins']) != 1:
        return None, None, 'target_not_single_pin_power_or_ground'
    pins = component.get('pins', [])
    if len(pins) != 1 or pins[0].get('id') != terminal.get('pin_id'):
        return None, None, 'source_pin_mismatch'
    endpoint = pin_map.get(terminal.get('pin_id'))
    try:
        coord = point(terminal.get('point'))
        contact_points = {point(q.get('point')) for q in pins[0].get('contacts', [])
                          if q.get('terminal_id') == terminal.get('id')}
    except (TypeError, ValueError, OverflowError):
        return None, None, 'invalid_source_contact_point'
    if (anchors.get(endpoint) != coord or contact_points != {coord}
            or endpoint != f"{target['ref']}.{target['pins'][0]['number']}"):
        return None, None, 'source_contact_or_target_anchor_mismatch'
    box = annotation.get('bbox')
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            or box[0] > box[2] or box[1] > box[3]):
        return None, None, 'invalid_note_bbox'
    return target, endpoint, None


def component_value(component, ground_references):
    """沿用已绑定参数/型号；DNI 独立标记统一移到末尾，不重复追加。"""
    attrs = component.get('text_attributes', [])
    marked = any(_DNI.search(str(a.get('content') or '')) for a in attrs)
    values = []
    for a in attrs:
        if a.get('role') == 'reference' or not a.get('content'):
            continue
        raw = str(a['content'])
        # 仅清理与 DNI 紧邻的括号，保留其余参数和括号原文。
        raw = re.sub(r'\(\s*DNI\s*\)', '', raw, flags=re.IGNORECASE)
        raw = _DNI.sub('', raw).strip()
        if raw and raw not in values:
            values.append(raw)
    model = component.get('chip_model', {}).get('primary_model')
    if model and model not in values:
        values.insert(0, str(model))
    if component['category'] == 'ground' and not values:
        values = list(dict.fromkeys(g['name'] for g in ground_references
                                   if g.get('component_id') == component['id'] and g.get('name')))
        if not values:
            values = ['GND']
    value = ' '.join(values)
    return value + ('(DNI)' if marked else '')


def project_to_box(coord, bbox, preferred_side=None):
    """输入冻结接触/OCR 坐标，投射至检测框最近边；显式侧别存在时优先。

    输出投射点和侧别；坐标单位为原图像素。此处只组织芯片引脚展示位置，
    不移动导线，不把投射点当成新的电气接触证据。
    """
    x, y = point(coord)
    x1, y1, x2, y2 = bbox
    side = {'top': 'up', 'bottom': 'down'}.get(preferred_side, preferred_side)
    edges = {'left': abs(x-x1), 'right': abs(x-x2), 'up': abs(y-y1), 'down': abs(y-y2)}
    if side not in edges:
        side = min(edges, key=edges.get)
    projected = {'left': (x1, min(y2, max(y1, y))), 'right': (x2, min(y2, max(y1, y))),
                 'up': (min(x2, max(x1, x)), y1), 'down': (min(x2, max(x1, x)), y2)}[side]
    return point(projected), side



def ground_contact_side(coord, bbox):
    """将冻结接触点映射为符号引脚所在侧；坐标单位为原图像素。

    以检测框中心至接触点的向量确定侧别，按框的半宽、半高归一化，
    适配横长/竖长符号框。返回 up/down/left/right；符号主体朝相反方向。
    接触点在中心、归一化向量恰落在对角线或框退化时返回 None，不能猜方向。
    1e-9 为无量纲浮点并列容差，不是像素吸附距离；原坐标不投影、不移动。
    """
    x, y = point(coord)
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    dx = (x-(x1+x2)/2)/((x2-x1)/2)
    dy = (y-(y1+y2)/2)/((y2-y1)/2)
    if math.isclose(abs(dx), abs(dy), rel_tol=0, abs_tol=1e-9):
        return None
    if abs(dx) > abs(dy):
        return 'right' if dx > 0 else 'left'
    return 'down' if dy > 0 else 'up'


# 横向和纵向原图偏移均不超过 4 像素时，框中心附近的位置差不足以稳定区分侧别。
# 门槛按用户要求固定，单位为原图像素；只切换方向证据，不改变对象归属和连接。
ENDPOINT_CENTER_WIRE_THRESHOLD_PX = 4


def endpoint_power_ground_side(coord, bbox, contacts, component_id, pin_id,
                               source_terminals, debug_terminals, physical_nets):
    """由唯一接触点判断电源/地引脚侧别，并返回侧别和证据来源。

    中心附近使用该对象已归属接触点的源导线切向；必须能核对正式终端、
    物理网络及其导线分支，缺失或矛盾时返回未知，不借用相邻对象的导线。
    其他位置完全沿用原来的框中心归一化方法；不移动原坐标或改变网络。
    """
    if coord is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None, 'missing_contact_or_bbox'
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None, 'invalid_bbox'
    x, y = point(coord)
    if (abs(x-(x1+x2)/2) > ENDPOINT_CENTER_WIRE_THRESHOLD_PX or
            abs(y-(y1+y2)/2) > ENDPOINT_CENTER_WIRE_THRESHOLD_PX):
        side = ground_contact_side(coord, bbox)
        return side, 'source_box_contact' if side else 'ambiguous_source_geometry'

    sides = set()
    matching = [c for c in contacts if c.get('point') is not None and point(c['point']) == (x, y)]
    for contact in matching:
        tid = contact.get('terminal_id')
        source = source_terminals.get(tid, {})
        debug = debug_terminals.get(tid, {})
        wire = debug.get('source_terminal') or {}
        if (source.get('component_id') != component_id or source.get('pin_id') != pin_id or
                debug.get('component_id') != component_id or debug.get('pin_id') != pin_id or
                source.get('point') is None or point(source['point']) != (x, y) or
                wire.get('point') is None or point(wire['point']) != (x, y)):
            return None, 'wire_terminal_mismatch'
        net_id = source.get('physical_net_id')
        group = physical_nets.get(net_id, {})
        branch_id = wire.get('branch_id')
        if (not net_id or debug.get('physical_net_id') != net_id or
                tid not in group.get('terminal_ids', []) or branch_id is None or
                not any(path.get('branch_id') == branch_id for path in group.get('paths', []))):
            return None, 'wire_branch_unverified'
        tangent = wire.get('tangent')
        if not isinstance(tangent, (list, tuple)) or len(tangent) != 2:
            return None, 'wire_tangent_missing'
        try:
            tx, ty = map(float, tangent)
        except (TypeError, ValueError):
            return None, 'wire_tangent_invalid'
        if not math.isfinite(tx) or not math.isfinite(ty) or math.isclose(abs(tx), abs(ty), rel_tol=0, abs_tol=1e-9):
            return None, 'wire_tangent_ambiguous'
        sides.add(('right' if tx > 0 else 'left') if abs(tx) > abs(ty)
                  else ('down' if ty > 0 else 'up'))
    if len(sides) != 1:
        return None, 'wire_tangent_missing_or_conflicting'
    return sides.pop(), 'source_wire_tangent'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'缺少有效二维坐标: {value!r}')
    result = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in result):
        raise ValueError('坐标不是有限数值')
    return result


def clean_number(n):
    n = float(n)
    return int(n) if n.is_integer() else n


def xy(p):
    return [clean_number(v) for v in p]


def fmt(n):
    return str(clean_number(n))


def compress_path(points):
    """仅删除重复点及同向严格共线中点；不使用拟合容差，不改变原折线。"""
    result = []
    for p in map(point, points):
        if result and p == result[-1]:
            continue
        while len(result) >= 2:
            a, b = result[-2:]
            u, v = (b[0]-a[0], b[1]-a[1]), (p[0]-b[0], p[1]-b[1])
            if u[0]*v[1] != u[1]*v[0] or u[0]*v[0]+u[1]*v[1] <= 0:
                break
            result.pop()
        result.append(p)
    return result


def encode_route(points):
    """输出四方向相对指令；斜段按至多 1 像素步长生成正交阶梯。

    route 仅供四方向接收器回放；原始线迹以核查记录中的 connection_geometry 为准。
    1 像素是原图采样单位；不使用简化后的长斜段直接画一个大直角。
    """
    pts = list(map(point, points))
    if not pts:
        raise ValueError('不能编码空路径')
    steps = []

    def append_step(op, distance):
        if distance <= 0:
            return
        if steps and steps[-1][0] == op:
            steps[-1][1] += distance
        else:
            steps.append([op, distance])

    for a, b in zip(pts, pts[1:]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        if dx == 0 or dy == 0:
            append_step('right' if dx > 0 else 'left', abs(dx))
            append_step('down' if dy > 0 else 'up', abs(dy))
        else:
            count = max(1, math.ceil(max(abs(dx), abs(dy))))
            previous = a
            for i in range(1, count+1):
                following = b if i == count else (a[0]+dx*i/count, a[1]+dy*i/count)
                append_step('right' if dx > 0 else 'left', abs(following[0]-previous[0]))
                append_step('down' if dy > 0 else 'up', abs(following[1]-previous[1]))
                previous = following
    return [f'{op} {fmt(distance)}' for op, distance in steps]


def decode_route(commands, start=None):
    """从独立绝对起点回放四方向 route；空起点只允许没有几何的空指令。"""
    pts = [point(start)] if start else []
    for command in commands:
        parts = command.split()
        op, args = parts[0], [float(v) for v in parts[1:]]
        if not pts:
            raise ValueError('缺少 route_start 绝对起点')
        elif op in ('right', 'left', 'up', 'down') and len(args) == 1 and args[0] > 0:
            dx, dy = {'right': (1,0), 'left': (-1,0), 'up': (0,-1), 'down': (0,1)}[op]
            pts.append((pts[-1][0]+dx*args[0], pts[-1][1]+dy*args[0]))
        else:
            raise ValueError(f'不支持的路线指令: {command}')
    return pts


def filter_unit_route_steps(commands):
    """只在最终导出时删除长度恰为 1 像素的四方向指令，其余指令保持原顺序。"""
    return [command for command in commands if float(command.split()[1]) != 1.0]


# 仅适用于同一冻结半边分区内的路径衔接，单位为原图像素。
# 默认 5 覆盖本批已核查的 1～4.13 像素坐标差；超限不自动推断新连接。
MAX_SOURCE_GAP_PX = 5.0


def _segments_intersect(a, b, c, d):
    """判断两条闭线段是否相交；共享端点也视为碰撞。"""
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])

    def on_segment(p, q, r):
        return (min(p[0], q[0])-1e-9 <= r[0] <= max(p[0], q[0])+1e-9
                and min(p[1], q[1])-1e-9 <= r[1] <= max(p[1], q[1])+1e-9)

    x1, x2, x3, x4 = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
    if ((x1 > 1e-9 and x2 < -1e-9 or x1 < -1e-9 and x2 > 1e-9)
            and (x3 > 1e-9 and x4 < -1e-9 or x3 < -1e-9 and x4 > 1e-9)):
        return True
    return any(abs(v) <= 1e-9 and on_segment(p, q, r) for v, p, q, r in (
        (x1, a, b, c), (x2, a, b, d), (x3, c, d, a), (x4, c, d, b)))


def choose_source_gap_bridge(start, end, allowed_branch_ids, branch_paths,
                             branch_bounds, max_gap_px=MAX_SOURCE_GAP_PX,
                             crossing_exemption=None):
    """为已证明属于同一源顶点的线端选择短正交衔接。

    输入线端、当前顶点半边分区内的原分支 ID 和所有接受的原分支几何；
    输出包含首尾的点列及拒绝原因。距离使用原图像素欧氏距离，默认上限
    5 像素；只排除该源顶点分区所属分支。明确的不导通交叉点可提供
    其他分区的分支及交叉区域，仅在候选线完全位于该区域时豁免这些分支；
    其他碰撞仍拒绝，不更改原网表或原有线段。
    """
    start, end = point(start), point(end)
    if start == end:
        return [start], None
    if math.dist(start, end) > max_gap_px:
        return None, 'gap_exceeds_limit'
    bends = [(end[0], start[1]), (start[0], end[1])]
    candidates = []
    for bend in bends:
        candidate = [start]
        if bend != start and bend != end:
            candidate.append(bend)
        candidate.append(end)
        if candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        # 仅允许交叉点检测区域内的衔接穿过已确认的其他分区。
        region = crossing_exemption.get('region') if crossing_exemption else None
        inside = bool(region) and all(region[0] <= p[0] <= region[2]
                                      and region[1] <= p[1] <= region[3] for p in candidate)
        exempt = crossing_exemption['other_branch_ids'] if inside else set()
        blocked = False
        for p, q in zip(candidate, candidate[1:]):
            xlo, xhi = sorted((p[0], q[0]))
            ylo, yhi = sorted((p[1], q[1]))
            for bid, path in branch_paths.items():
                if bid in allowed_branch_ids or bid in exempt:
                    continue
                bx1, by1, bx2, by2 = branch_bounds[bid]
                if bx2 < xlo or bx1 > xhi or by2 < ylo or by1 > yhi:
                    continue
                pairs = zip(path, path[1:]) if len(path) > 1 else [(path[0], path[0])]
                if any(_segments_intersect(p, q, a, b) for a, b in pairs):
                    blocked = True
                    break
            if blocked:
                break
        if not blocked:
            return candidate, None
    return None, 'other_partition_geometry_intersection'


def connection(start, end, points):
    """连接引用、四方向近似与原始点列同时输出；空点列表示不绘线的接触。"""
    pts = list(map(point, points))
    return {'start': start, 'end': end, 'route': encode_route(pts) if pts else [],
            'route_start': xy(pts[0]) if pts else [], 'route_points': list(map(xy, pts))}


class DSU:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def drawing_contact_witness(terminal, debug_terminal, component, debug_component,
                            ports, physical_members):
    """核实冻结绘图端口证据，返回可在原分支中精确查找的点集。

    输入仅为同图已保存结果；实测芯片端口要求明确语义脚号关系、已验证
    导线证据及不合并网络的声明；线内标记要求连续原图点列包含接触点。
    终端必须同时属于正式物理网络和同号绘图端口；不按距离猜归属。
    证据缺失或矛盾时拒绝适配，不能将任意离线端点自动吸附到附近导线。
    """
    tid = terminal['id']
    records = [p for p in ports if p.get('terminal_id') == tid
               and p.get('kind') in ('measured_chip_port', 'inline_marker')]
    if not records:
        return None
    if len(records) != 1:
        raise ValueError('同一终端存在多个绘图端口证据')
    port = records[0]
    physical = terminal.get('physical_net_id', terminal.get('net_id'))
    if (port.get('physical_net_id', port.get('net_id')) != physical
            or tid not in physical_members.get(physical, set())
            or point(port.get('point')) != point(terminal['point'])):
        raise ValueError('绘图端口与正式终端的坐标或物理网络归属不一致')
    assignment = debug_terminal.get('assignment') or {}
    if point(assignment.get('anchor_point')) != point(terminal['point']):
        raise ValueError('绘图接触点与源器件接触锚点不一致')
    evidence = port.get('evidence') or {}
    st = debug_terminal.get('source_terminal') or {}
    kind = port['kind']
    if kind == 'measured_chip_port':
        relation = evidence.get('upstream_relation_index')
        pin = next((p for p in debug_component.get('pins', [])
                    if p.get('id') == terminal.get('pin_id')), {})
        if (component.get('category') != 'chip'
                or st.get('contact_origin') != kind
                or st.get('contact_evidence') != evidence
                or evidence.get('source') != 'original_measured_chip_lead_on_existing_net'
                or evidence.get('joins_separate_nets') is not False
                or relation is None or pin.get('source_relation_index') != relation
                or assignment.get('upstream_relation_index') != relation
                or assignment.get('boundary_source') != 'original_measured_chip_lead'
                or assignment.get('wire_witness', {}).get('verified') is not True):
            raise ValueError('实测芯片端口缺少一致的语义引脚或导线验证证据')
        points = list(map(point, evidence.get('matched_path_points', [])))
    else:
        if (component.get('category') not in (ARROW_CATEGORIES | ENDPOINT_CATEGORIES)
                or assignment.get('boundary_source') != 'inline_original_wire'
                or evidence.get('kind') != 'inline_marker'
                or point(evidence.get('point')) != point(terminal['point'])):
            raise ValueError('线内标记缺少明确的器件和原图线迹证据')
        points = list(map(point, evidence.get('path', [])))
        if point(terminal['point']) not in points or any(
                max(abs(a[0]-b[0]), abs(a[1]-b[1])) > 1
                for a, b in zip(points, points[1:])):
            raise ValueError('线内标记原始线迹不连续或未经过接触点')
    if not points:
        raise ValueError('绘图端口没有可核实的原分支匹配点')
    return {'kind': kind, 'source_port_id': port.get('id'),
            'witness_points': list(map(xy, points)), 'source_evidence': deepcopy(evidence)}


def select_witness_vertex(witness, coord, physical, branch_paths, accepted,
                          debug_terminal):
    """将已验证证据点与同物理网络的原分支做精确交集，选定局部接触顶点。

    单分支只在证据交集中按与接触点的距离选显示锚点；多分支必须在证据
    范围内共享同一半边分区顶点。不同分区即使最终同网也不能凭坐标短接。
    已有 node_id/branch_id 时优先使用该明确来源，并核对对应原节点点位。
    """
    supported = set(map(point, witness['witness_points']))
    hits = defaultdict(list)
    for bid, path in branch_paths.items():
        if accepted[bid]['physical_net_id'] != physical:
            continue
        for index, p in enumerate(path):
            if p not in supported:
                continue
            key = (accepted[bid]['vertices'][0] if index == 0 else
                   accepted[bid]['vertices'][1] if index == len(path)-1 else ('split', bid, index))
            hits[bid].append((index, p, key))
    if not hits:
        raise ValueError('证据点未命中正式物理网络的任何已接受分支')
    st = debug_terminal.get('source_terminal') or {}
    bid = st.get('branch_id')
    if st.get('node_id') is not None and bid is not None:
        choices = [(bid, *h) for h in hits.get(bid, [])
                   if h[2][0] == 'node' and h[2][1] == st['node_id']]
        if len({h[3] for h in choices}) != 1:
            raise ValueError('端口的原节点/分支引用未被原图线迹证据支持')
    elif len(hits) == 1:
        bid = next(iter(hits))
        choices = [(bid, *h) for h in hits[bid]]
    else:
        shared = set.intersection(*({h[2] for h in values} for values in hits.values()))
        if len(shared) != 1:
            raise ValueError('端口证据涉及多个分支但没有唯一共同半边分区顶点')
        key = next(iter(shared))
        choices = [(b, *h) for b, values in hits.items() for h in values if h[2] == key]
    bid, index, p, key = min(choices, key=lambda h: (
        (h[2][0]-coord[0])**2+(h[2][1]-coord[1])**2, h[0], h[1]))
    return key, p, {'selected_branch_id': bid, 'selected_branch_index': index,
                    'supported_branch_ids': sorted(hits), 'selected_wire_point': xy(p)}


def convert(source_path):
    """输入正式网表及同图完整调试结果，输出目标网表和可追溯核查记录。"""
    source_path = Path(source_path)
    debug_path = source_path.with_name('new_netlist_debug.json')
    if not debug_path.exists():
        raise ValueError('缺少同图 new_netlist_debug.json，无法核实完整分支和源终端')
    source, debug = load(source_path), load(debug_path)
    # Use the base category internally while preserving the predicted subtype.
    for component in source.get('components', []):
        category = component.get('category')
        if isinstance(category, str):
            component['_source_category'] = category
            component['category'] = re.sub(r'_?[0-9]+$', '', category)
    if source.get('schema_version') != 'new_netlist.v2':
        raise ValueError('本脚本只接受 new_netlist.v2 正式结果，拒绝混用历史格式')
    hashes = {str(p): digest(p) for p in (source_path, debug_path)}
    warnings, errors = [], []
    audit = {'source_files_sha256': hashes, 'warnings': warnings, 'errors': errors,
             'conversion_rules_version': '20261218.v24_diode_polarity',
             'pending_policy_decisions': [],
             'circle_power_reference_policy': '电源/接地 Circle 的连接端点统一使用 #PWRxx.1，与对象 ref 和单引脚 number 对应',
             'junction_policy': '仅将源 topology_objects 中的连接点逐一映射为 JD；分区、自由端点和闭环不生成对象',
             'route_format': 'axis_route.unit_steps_preserved.v5',
             'receiver_compatibility': '未验证接收程序；主网表连接仅含 start、end、route；核查用的精确线迹保存在 connection_geometry',
             'reference_policy': '同名 ref 使用唯一数字后缀；connections 使用 ref 或 ref.number；value 保留原文',
             'empty_route_policy': '同位引用允许空路径；短间隙超限或与未经豁免的分区几何冲突时保留空路径并记录原因',
             'electrical_network_policy': '只导出物理线路；不按同名文本或地符号自动合网',
             'source_nets': source.get('nets', []), 'source_ground_references': source.get('ground_references', []),
             'source_crossings': source.get('wire_geometry', {}).get('crossings', []),
             'component_mapping': [], 'terminal_mapping': [], 'node_mapping': [],
             'evidenced_contact_mappings': [], 'rejected_contact_evidence': [],
             'connection_mapping': [], 'label_mapping': [], 'endpoint_reclassifications': [],
             'terminal_note_policy': '同一源端点的补充说明合并到已有单脚电源/接地；核实归属及锚点，不新增对象或连接，证据不足待复核',
             'terminal_note_merges': [],
             'diode_polarity_policy': '单向双引脚二极管按原图三角尖端为负极、另一端为正极；按源引脚ID映射，不改编号和连接；排除diac_diode及整流桥',
             'diode_polarity_mappings': [],
             'endpoint_text_policy': 'Circle 与 T-shape 有文本按文本判类；无文本转网络名称，继承源芯片引脚名称或明确上游编号，多引脚选择唯一直线连接，否则 unknown；arrow 规则不变',
             'unnamed_endpoint_name_mappings': [],
             'arrow_direction_policy': '原图尖头判断左右上下及双向写入 value；可靠轴向写入 direction，position 保存源箭头框；证据不足时方向留空',
             'arrow_direction_mappings': [],
             'chip_pin_coordinate_policy': '仅用冻结接触/anchor_point、源引脚关系的 OCR 框投射检测边框；不重新运行 CV 或引脚匹配',
             'ground_orientation_policy': '接地单引脚中心偏移横纵均不超过4像素时使用已归属源导线切向，其余沿用源框接触几何；未知保持 NULL',
             'ground_orientation_mappings': [],
             'circle_power_orientation_policy': 'Circle 和 T-shape 电源中心偏移横纵均不超过4像素时使用已归属源导线切向，其余沿用源框接触几何；未知保持 NULL',
             'circle_power_orientation_mappings': [],
             'pin_number_policy': '普通双脚按接触点左上为1、右下为2；其他类别保留明确印刷号，缺号分配未占用正整数；sequence 保存明确印刷号',
             'excluded_raw_branches': [],
             'unresolved_terminals': []}
    components, connections = [], []
    refs, counts = set(), Counter()
    anchors, pin_map, component_map = {}, {}, {}
    # 所有源名称提前预留，后缀引用不能占用其他对象的原名称；value 保留原文。
    label_counts = Counter(a.get('text') for a in source.get('terminal_annotations', [])
                           if a.get('role') != 'terminal_note' and a.get('text')
                           and text_symbol_type(a['text'])[0] == '网络名称')
    label_names = set(label_counts)
    explicit_refs = {str(a.get('content')) for c in source['components']
                     for a in c.get('text_attributes', []) if a.get('role') == 'reference' and a.get('content')}
    reference_counts = label_counts.copy()
    endpoint_relabels = {c['id']: name for c in source['components']
                         if (name := endpoint_network_name(c)) is not None}
    unnamed_endpoint_names = unnamed_endpoint_network_names(source, debug)
    endpoint_relabels.update({cid: info['name'] for cid, info in unnamed_endpoint_names.items()})
    arrow_names = arrow_network_names(source)
    if arrow_names:
        arrow_image, arrow_image_info = load_arrow_source_image(source_path)
    else:
        arrow_image, arrow_image_info = None, {'reason': 'no_arrows'}
    audit['arrow_direction_image'] = arrow_image_info
    diode_components = [c for c in source['components'] if c['category'] in POLARIZED_DIODES]
    if diode_components:
        diode_image, diode_image_info = ((arrow_image, arrow_image_info) if arrow_names
                                        else load_arrow_source_image(source_path))
    else:
        diode_image, diode_image_info = None, {'reason': 'no_polarized_diodes'}
    audit['diode_polarity_image'] = diode_image_info
    arrow_counts = Counter(v['name'] for v in arrow_names.values())
    # 箭头同名时使用后缀区分引用，value 始终保留最终文本，不改变物理连接。
    occupied = label_names | explicit_refs | set(endpoint_relabels.values()) | set(arrow_counts)
    arrow_refs, suffixes = {}, Counter()
    for cid, info in arrow_names.items():
        base = info['name']
        if arrow_counts[base] == 1 and base not in label_names | explicit_refs | set(endpoint_relabels.values()):
            ref = base
        else:
            while True:
                suffixes[base] += 1
                ref = f'{base}_{suffixes[base]}'
                if ref not in occupied:
                    break
        occupied.add(ref)
        arrow_refs[cid] = ref
    for c in source['components']:
        if c['id'] in arrow_names:
            continue
        if c['id'] in endpoint_relabels:
            # 每个源对象预留一个目标引用；同名对象由 ref 后缀区分。
            reference_counts[endpoint_relabels[c['id']]] += 1
        else:
            names = {str(a['content']) for a in c.get('text_attributes', []) if a.get('role') == 'reference' and a.get('content')}
            reference_counts.update(names)
    reserved = label_names | explicit_refs | set(endpoint_relabels.values()) | set(arrow_refs.values())
    duplicate_suffixes = Counter()
    debug_components = {c['id']: c for c in debug.get('components', [])}
    direction_source_terminals = {t['id']: t for t in source.get('terminals', [])}
    direction_debug_terminals = {t['id']: t for t in debug.get('terminals', [])}
    direction_physical_nets = {n['id']: n for n in (source.get('wire_geometry') or {}).get('physical_nets', [])}
    direction_debug_nodes = {n['id']: n for n in debug.get('junction_nodes', [])}
    direction_debug_branches = {b['id']: b for b in debug.get('wire_branches', [])}
    def generated(prefix):
        while True:
            counts[prefix] += 1
            ref = f'{prefix}{counts[prefix]:02d}' if prefix == '#PWR' else f'{prefix}{counts[prefix]}'
            if ref not in refs and ref not in reserved:
                return ref

    def add_component(ref, typ, value, bbox, pins=None, direction='NULL'):
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f'{ref} 缺少包围框')
        if not all(math.isfinite(float(v)) for v in bbox) or bbox[0] > bbox[2] or bbox[1] > bbox[3]:
            raise ValueError(f'{ref} 包围框无效')
        if reference_counts[ref] > 1:
            base = ref
            # 保留所有重复对象，跳过源名称及已有引用，防止名称本身含后缀时发生覆盖。
            while True:
                duplicate_suffixes[base] += 1
                ref = f'{base}_{duplicate_suffixes[base]}'
                if ref not in refs and ref not in reserved:
                    break
        refs.add(ref)
        obj = {'ref': ref, 'type': typ, 'value': value, 'direction': direction,
               'pins': pins or [], 'position': list(bbox)}
        components.append(obj)
        return obj

    for c in source['components']:
        attrs = c.get('text_attributes', [])
        if c['id'] in arrow_names:
            info, ref = arrow_names[c['id']], arrow_refs[c['id']]
            arrow_direction, direction_evidence = arrow_direction_from_image(arrow_image, c['bbox'])
            # direction 表达箭头的水平/垂直轴向；双向箭头复用图形检测的轴向证据。
            # 方向不可靠或双向缺少唯一轴向时保持空值，不从检测框长宽猜测。
            axis = ('H' if arrow_direction in ('left', 'right') else
                    'V' if arrow_direction in ('up', 'down') else
                    direction_evidence.get('axis') if arrow_direction == 'IO' else '')
            axis = axis if axis in ('H', 'V') else ''
            audit['arrow_direction_mappings'].append({'source_id': c['id'], 'ref': ref,
                'source_bbox': c['bbox'], 'direction': arrow_direction, 'axis': axis, 'evidence': direction_evidence})
            value = info['name'] + (f'({arrow_direction})' if arrow_direction else '')
            # 网络名称无引脚；内部锚点仍来自源箭头接触，维持原路径与连通关系。
            obj = add_component(ref, '网络名称', value, c['bbox'], direction=axis)
            obj['category'] = c['_source_category']
            source_pins = c.get('pins', [])
            contacts = [q for pin in source_pins for q in pin.get('contacts', [])]
            coords = list(dict.fromkeys(point(q['point']) for q in contacts if q.get('point') is not None))
            if len(coords) > 1:
                errors.append({'type': 'network_label_multiple_anchors', 'component_id': c['id'],
                               'points': list(map(xy, coords)), 'detail': '箭头存在多个不同接触位置，不猜测合并'})
            if coords:
                anchors[ref] = coords[0]
            for source_pin in source_pins:
                pin_map[source_pin['id']] = ref
            component_map[c['id']] = ref
            entry = {'source_id': c['id'], 'source_category': c['category'],
                     'source_pin_ids': [p['id'] for p in source_pins],
                     'source_text_attributes': attrs, 'ref': ref, 'id': None,
                     'connection_reference': ref, 'type': '网络名称',
                     'source_contacts': contacts, 'name_resolution': info}
            audit['endpoint_reclassifications'].append(entry)
            audit['component_mapping'].append({**entry, 'ref_source': info['basis']})
            continue
        if c['id'] in endpoint_relabels:
            # 一个源对象仅生成一个目标对象；所有源引脚映射有记录，不按接触数复制器件。
            name = endpoint_relabels[c['id']]
            axis, axis_evidence = network_endpoint_wire_axis(
                c, direction_source_terminals, direction_debug_terminals, direction_physical_nets,
                direction_debug_nodes, direction_debug_branches)
            obj = add_component(name, '网络名称', name, c['bbox'], direction=axis)
            endpoint = obj['ref']
            audit.setdefault('network_name_orientation_mappings', []).append({
                'source_id': c['id'], 'ref': endpoint, 'direction': axis, 'evidence': axis_evidence})
            source_pins = c.get('pins', [])
            contacts = [q for pin in source_pins for q in pin.get('contacts', [])]
            coords = list(dict.fromkeys(point(q['point']) for q in contacts if q.get('point') is not None))
            if len(coords) > 1:
                errors.append({'type': 'network_label_multiple_anchors', 'component_id': c['id'],
                               'points': list(map(xy, coords)), 'detail': '目标无引脚标签不能无损表达多个不同接触位置，不猜测合并'})
            if coords:
                anchors[endpoint] = coords[0]
            for source_pin in source_pins:
                pin_map[source_pin['id']] = endpoint
            component_map[c['id']] = endpoint
            entry = {'source_id': c['id'], 'source_category': c['category'],
                     'source_pin_ids': [pin['id'] for pin in source_pins],
                     'source_text_attributes': attrs, 'ref': obj['ref'], 'original_ref': name,
                     'connection_reference': endpoint, 'type': '网络名称', 'source_contacts': contacts}
            if c['id'] in unnamed_endpoint_names:
                entry['name_resolution'] = unnamed_endpoint_names[c['id']]
                audit['unnamed_endpoint_name_mappings'].append({
                    'source_id': c['id'], 'ref': endpoint, **unnamed_endpoint_names[c['id']]})
            audit['endpoint_reclassifications'].append(entry)
            audit['component_mapping'].append({**entry, 'ref_source': (
                'source_chip_pin_or_unknown' if c['id'] in unnamed_endpoint_names else 'bound_endpoint_text')})
            continue
        names = list(dict.fromkeys(str(a['content']) for a in attrs if a.get('role') == 'reference' and a.get('content')))
        if len(names) > 1:
            errors.append({'type': 'multiple_component_references', 'component_id': c['id'], 'values': names})
        typ, prefix = TYPE_MAP.get(c['category'], (c['category'], 'X'))
        if c['category'] in ENDPOINT_CATEGORIES:
            bound_texts = [str(a['content']) for a in attrs if a.get('content')]
            rules = {endpoint_text_rule(t) for t in bound_texts}
            typ = '接地符号' if 'ground_keyword' in rules else '电源符号'
            if 'ground_keyword' in rules and rules & POWER_TEXT_RULES:
                errors.append({'type': 'mixed_ground_power_texts', 'component_id': c['id'], 'texts': bound_texts,
                               'detail': '同一端点同时命中接地和电源，保留文本并输出待复核结果'})
        if c['category'] not in TYPE_MAP:
            warnings.append({'type': 'unknown_component_type', 'component_id': c['id'], 'category': c['category']})
        # 电源与地统一进入 #PWR 编号，不把电压/地名称冒充普通器件位号。
        ref = generated(prefix) if prefix == '#PWR' else names[0] if names else generated(prefix)
        value = component_value(c, source.get('ground_references', []))
        bbox = c['bbox']
        if typ == '电源符号':
            text_boxes = [a.get('coord') for a in debug_components.get(c['id'], {}).get('matched_texts', [])
                          if a.get('text') and endpoint_text_rule(a['text']) in POWER_TEXT_RULES
                          and isinstance(a.get('coord'), list) and len(a['coord']) == 4]
            if text_boxes:
                bbox = [min(b[0] for b in text_boxes), min(b[1] for b in text_boxes),
                        max(b[2] for b in text_boxes), max(b[3] for b in text_boxes)]
        obj = add_component(ref, typ, value, bbox)
        if c.get('category') == 'chip':
            obj['category'] = 'chip'
        elif (c.get('_source_category') != c.get('category')
              or (c.get('category') in TYPE_MAP
                  and c.get('category') not in ENDPOINT_CATEGORIES)):
            obj['category'] = c['_source_category']
        original_ref, ref = ref, obj['ref']
        endpoint_ref = ref
        component_map[c['id']] = endpoint_ref
        audit['component_mapping'].append({'source_id': c['id'], 'ref': ref, 'original_ref': original_ref,
                                            'ref_source': 'bound_reference' if names and prefix != '#PWR' else 'generated', 'connection_reference': endpoint_ref,
                                            'source_category': c['category'], 'source_text_attributes': attrs})
        source_pins = list(c.get('pins', []))
        diode_poles, polarity_record = {}, None
        if c['category'] in POLARIZED_DIODES:
            diode_poles, polarity_evidence = diode_poles_from_image(c, diode_image)
            polarity_record = {'source_id': c['id'], 'source_category': c['_source_category'],
                               'ref': ref, 'source_bbox': list(c['bbox']), 'evidence': polarity_evidence,
                               'status': 'mapped' if diode_poles else 'unresolved', 'pin_mappings': []}
            audit['diode_polarity_mappings'].append(polarity_record)
            if not diode_poles:
                warnings.append({'type': 'diode_polarity_unresolved', 'component_id': c['id'],
                                 'ref': ref, 'reason': polarity_evidence['reason'],
                                 'detail': '缺少可靠的源极性或三角尖端证据，不按编号猜测正负极'})
        required = 2 if c['category'] in FIXED_TWO_PIN else 1 if c['category'] in SINGLE_PIN else None
        if required is not None:
            if len(source_pins) > required:
                errors.append({'type': 'fixed_pin_count_exceeded', 'component_id': c['id'],
                               'expected': required, 'observed': len(source_pins)})
            # 类别给出脚位个数；缺失脚位只有空属性，不虚构坐标或接线。
            while len(source_pins) < required:
                source_pins.append({'number': None, 'number_kind': 'unknown', 'contacts': [],
                                    '_placeholder': True})
        spatial_numbers = {}
        if c['category'] in SPATIAL_TWO_PIN and len(source_pins) == 2:
            # 双脚器件按原图像素接触点分配端点号：横向从左到右，纵向从上到下。
            # 两点必须各自唯一且主轴明确；缺点或对角线平局不虚构侧别。
            pin_points = []
            for source_pin in source_pins:
                points = list(dict.fromkeys(point(q['point']) for q in source_pin.get('contacts', [])
                                            if q.get('point') is not None))
                pin_points.append(points[0] if len(points) == 1 else None)
            if all(q is not None for q in pin_points):
                dx = abs(pin_points[0][0] - pin_points[1][0])
                dy = abs(pin_points[0][1] - pin_points[1][1])
                if dx != dy:
                    axis = 0 if dx > dy else 1
                    order = sorted(range(2), key=lambda i: pin_points[i][axis])
                    spatial_numbers = {id(source_pins[i]): str(rank) for rank, i in enumerate(order, 1)}
            if not spatial_numbers:
                warnings.append({'type': 'ordinary_pin_side_unresolved', 'component_id': c['id'],
                                 'points': [xy(q) if q is not None else [] for q in pin_points],
                                 'detail': '缺少唯一接触点或横纵偏移相等，无法确定左右或上下；沿用原编号规则'})
        used = {str(p['number']) for p in c.get('pins', [])
                if p.get('number') is not None and p.get('number_kind') == 'upstream'}
        emitted, side_items, next_number = set(), defaultdict(list), 1
        for p in source_pins:
            printed = p.get('number') is not None and p.get('number_kind') == 'upstream'
            if spatial_numbers:
                number = spatial_numbers[id(p)]
            elif printed:
                number = str(p['number'])
            else:
                while str(next_number) in used:
                    next_number += 1
                number = str(next_number)
                used.add(number)
                next_number += 1
            if number in emitted:
                errors.append({'type': 'duplicate_pin_number', 'component_id': c['id'], 'number': number})
            emitted.add(number)
            contacts = p.get('contacts', [])
            ps = list(dict.fromkeys(point(q['point']) for q in contacts if q.get('point') is not None))
            if len(ps) > 1:
                errors.append({'type': 'multiple_pin_anchors', 'pin_id': p['id'], 'points': list(map(xy, ps))})
            coord = ps[0] if ps else None
            pole = diode_poles.get(p.get('id'), p.get('pole') or '')
            if c['category'] in POLARIZED_DIODES and pole not in {'+', '-'}:
                pole = ''
            if p.get('pole') in {'+', '-'} and pole != p['pole']:
                warnings.append({'type': 'diode_source_polarity_conflict', 'source_pin_id': p.get('id'),
                                 'source_pole': p['pole'], 'target_pole': pole,
                                 'detail': '原图三角尖端证据与已有源极性冲突，按原图填写并记录差异'})
            target_pin = {'number': number, 'name': str(p.get('name') or ''), 'pole': str(pole),
                          'sequence': str(p['number']) if printed else '', 'position': '', 'x_y': []}
            obj['pins'].append(target_pin)
            endpoint = f'{endpoint_ref}.{number}'
            if polarity_record is not None:
                polarity_record['pin_mappings'].append({'source_pin_id': p.get('id'),
                                                       'target_endpoint': endpoint, 'pole': str(pole)})
            if not p.get('_placeholder'):
                pin_map[p['id']] = endpoint
            if coord:
                anchors[endpoint] = coord
            if c['category'] == 'chip':
                frozen_pin = next((q for q in debug_components.get(c['id'], {}).get('pins', [])
                                   if q.get('id') == p.get('id')), {})
                relation = frozen_pin.get('source_relation', {})
                preferred_side = next((q.get('assignment', {}).get('boundary_side')
                                       for q in frozen_pin.get('contacts', [])
                                       if q.get('assignment', {}).get('boundary_side')), None) or relation.get('side')
                display_coord = next((point(q['anchor_point']) for q in contacts if q.get('anchor_point') is not None), coord)
                if display_coord is None:
                    text_box = relation.get('pin_name_bbox') or relation.get('pin_no_bbox')
                    if text_box:
                        display_coord = ((text_box[0]+text_box[2])/2, (text_box[1]+text_box[3])/2)
                if display_coord is not None:
                    projected, side = project_to_box(display_coord, c['bbox'], preferred_side)
                    target_pin['x_y'] = xy(projected)
                    side_items[side].append((projected, target_pin))
            elif typ == '接地符号':
                # 接地需要同时保存轴向与引脚侧别，H/V 单独不能区分上下或左右。
                # 仅采用源结果唯一的单引脚接触；缺失、多接触或歧义不补造方向。
                side, basis = (endpoint_power_ground_side(coord, c['bbox'], contacts, c['id'], p.get('id'),
                               direction_source_terminals, direction_debug_terminals, direction_physical_nets)
                               if coord is not None and len(ps) == 1 and len(source_pins) == 1
                               else (None, 'missing_or_multiple_contacts'))
                if coord is not None and len(ps) == 1:
                    target_pin['x_y'] = xy(coord)
                if side is not None:
                    obj['direction'] = 'V' if side in ('up', 'down') else 'H'
                    target_pin['position'] = f'{side}_1'
                orientation = {'source_id': c['id'], 'source_pin_id': p.get('id'),
                               'target_endpoint': endpoint, 'source_bbox': list(c['bbox']),
                               'contact_point': xy(coord) if coord is not None and len(ps) == 1 else [],
                               'direction': obj['direction'], 'pin_side': side, 'basis': basis,
                               'symbol_facing': {'up': 'down', 'down': 'up', 'left': 'right', 'right': 'left'}.get(side),
                               'status': 'mapped' if side is not None else 'unresolved'}
                audit['ground_orientation_mappings'].append(orientation)
                if side is None:
                    warnings.append({'type': 'ground_orientation_unresolved', **orientation,
                                     'detail': '源结果缺少唯一、可判定的接触侧，保留已知坐标，不默认符号朝向'})
            elif c['category'] in ENDPOINT_CATEGORIES and typ == '电源符号':
                # 处理原 Circle 和 T-shape 电源；使用源符号框而非转换时可能替换的文本框。
                # 唯一接触点单位为原图像素；中心、对角线或退化框无法确定侧别时不猜测。
                side, basis = (endpoint_power_ground_side(coord, c['bbox'], contacts, c['id'], p.get('id'),
                               direction_source_terminals, direction_debug_terminals, direction_physical_nets)
                               if coord is not None and len(ps) == 1 and len(source_pins) == 1
                               else (None, 'missing_or_multiple_contacts'))
                if coord is not None and len(ps) == 1:
                    target_pin['x_y'] = xy(coord)
                if side is not None:
                    obj['direction'] = 'V' if side in ('up', 'down') else 'H'
                    target_pin['position'] = f'{side}_1'
                orientation = {'source_id': c['id'], 'source_pin_id': p.get('id'),
                               'target_endpoint': endpoint, 'source_bbox': list(c['bbox']),
                               'contact_point': xy(coord) if coord is not None and len(ps) == 1 else [],
                               'direction': obj['direction'], 'pin_side': side, 'basis': basis,
                               'symbol_facing': {'up': 'down', 'down': 'up', 'left': 'right', 'right': 'left'}.get(side),
                               'status': 'mapped' if side is not None else 'unresolved'}
                audit['circle_power_orientation_mappings'].append(orientation)
                if side is None:
                    warnings.append({'type': 'circle_power_orientation_unresolved', **orientation,
                                     'detail': '源结果缺少唯一、可判定的接触侧，保留已知坐标，不默认符号朝向'})
            audit['component_mapping'][-1].setdefault('pins', []).append({
                'source_pin_id': p.get('id'), 'target_endpoint': endpoint, 'printed_number': printed,
                'source_number': p.get('number'), 'source_number_kind': p.get('number_kind'),
                'placeholder': bool(p.get('_placeholder')), 'display_point': target_pin['x_y'],
                'source_contacts': contacts})
        for side, items in side_items.items():
            for i, (_, p) in enumerate(sorted(items, key=lambda v: (v[0][1],v[0][0]) if side in ('left','right') else (v[0][0],v[0][1])), 1):
                p['position'] = f'{side}_{i}'
        if c['category'] == 'chip':
            display_points = Counter(tuple(p['x_y']) for p in obj['pins'] if p['x_y'])
            duplicates = [list(q) for q, count in display_points.items() if count > 1]
            if duplicates:
                # 冻结结果未提供独立 CV 引脚位置时，不靠等间距排布伪造校正点。
                warnings.append({'type': 'duplicate_chip_display_coordinates', 'component_id': c['id'],
                                 'points': duplicates, 'detail': '保留冻结定位结果；没有可核实的独立 CV 坐标，未虚构分离点位'})
        coords = [anchors[f'{endpoint_ref}.{p["number"]}'] for p in obj['pins'] if f'{endpoint_ref}.{p["number"]}' in anchors]
        if c['category'] != 'chip' and typ != '接地符号' and len(coords) == 2:
            dx, dy = abs(coords[0][0]-coords[1][0]), abs(coords[0][1]-coords[1][1])
            if dx != dy:
                obj['direction'] = 'H' if dx > dy else 'V'

    nodes = {n['id']: n for n in debug.get('junction_nodes', [])}
    raw_branches = {b['id']: b for b in debug.get('wire_branches', [])}
    geom = source.get('wire_geometry') or {}
    accepted = {}
    if 'physical_nets' not in geom:
        # 部分冻结结果早于几何字段；使用同期调试网络的明确分支成员，不重新推理网络。
        frozen_nets = debug.get('physical_nets') or debug.get('nets', [])
        electric_for_physical = {pid:n['id'] for n in source.get('nets', []) for pid in n.get('physical_net_ids',[n['id']])}
        for net in frozen_nets:
            if net['id'] not in electric_for_physical:
                raise ValueError('旧结果的调试网络与正式网络不能对应')
            for bid in net.get('source_branch_ids', []):
                if bid in accepted:
                    raise ValueError('旧结果中原始分支重复归属网络')
                accepted[bid] = {'physical_net_id':net['id'], 'net_id':electric_for_physical[net['id']]}
        warnings.append({'type':'legacy_geometry_from_frozen_debug', 'detail':'正式结果未保存 wire_geometry，使用同期调试网络的 source_branch_ids 和完整原始路径'})
    for net in geom.get('physical_nets', []):
        for path in net.get('paths', []):
            bid = path['branch_id']
            if bid in accepted:
                raise ValueError(f'正式几何分支重复归属: {bid}')
            accepted[bid] = {'physical_net_id': net['id'], 'net_id': net.get('net_id')}
    for bid in raw_branches.keys() - accepted.keys():
        audit['excluded_raw_branches'].append({'branch_id': bid, 'reason': '未进入正式 wire_geometry，保留记录但不复活上游已排除分支'})
    if accepted.keys() - raw_branches.keys():
        raise ValueError('正式几何引用的原始分支不存在')

    vertices, branch_paths, incident, partition_map = {}, {}, defaultdict(list), {}
    for node in nodes.values():
        groups = deepcopy(node.get('partition') or [])
        covered = {bid for g in groups for bid in g}
        groups.extend([bid] for bid in node.get('half_edges', []) if bid not in covered)
        for i,g in enumerate(groups):
            for bid in g:
                if (node['id'], bid) in partition_map:
                    raise ValueError('同一节点分支重复进入半边分区')
                partition_map[(node['id'], bid)] = ('node',node['id'],i)
    for bid in sorted(accepted):
        b = raw_branches[bid]
        path = list(map(point, b.get('path', [])))
        if not path:
            raise ValueError(f'完整分支路径为空: {bid}')
        keys = []
        for field in ('start_node','end_node'):
            n = nodes[b[field]]
            key = partition_map.get((n['id'],bid))
            if key is None:
                raise ValueError(f'分支 {bid} 缺少端点半边分区')
            vertices[key] = point(n['center'])
            keys.append(key)
        # 保留冻结分支本身的点列。节点中心与线端存在像素差时，不在 region 内补线。
        branch_paths[bid] = path
        incident[keys[0]].append(bid)
        incident[keys[1]].append(bid)
        accepted[bid]['vertices'] = keys

    debug_terminals = {t['id']: t for t in debug.get('terminals', [])}
    terminals = {t['id']: t for t in source.get('terminals', [])}
    source_components = {c['id']: c for c in source['components']}
    physical_members = {}
    for net in geom.get('physical_nets', []) if 'physical_nets' in geom else (
            debug.get('physical_nets') or debug.get('nets', [])):
        physical_members[net['id']] = set(net.get('terminal_ids', [])) | {
            m['terminal_id'] for m in net.get('members', []) if m.get('terminal_id')}
    # 亚像素接触点只在精确共线的已有线段内部插入，不产生新的导线几何。
    for bid,path in branch_paths.items():
        candidates = {point(t['point']) for t in terminals.values() if t.get('physical_net_id',t.get('net_id'))==accepted[bid]['physical_net_id']} - set(path)
        expanded = []
        for a,b in zip(path,path[1:]):
            expanded.append(a)
            dx,dy=b[0]-a[0],b[1]-a[1]
            between = [q for q in candidates if (q[0]-a[0])*dy==(q[1]-a[1])*dx and 0<(q[0]-a[0])*dx+(q[1]-a[1])*dy<dx*dx+dy*dy]
            expanded.extend(sorted(between,key=lambda q:(q[0]-a[0])*dx+(q[1]-a[1])*dy))
        expanded.append(path[-1])
        if len(expanded)!=len(path):
            audit.setdefault('collinear_contact_insertions',[]).append({'branch_id':bid,'points':list(map(xy,set(expanded)-set(path)))})
        branch_paths[bid]=expanded
    terminal_vertex, splits = {}, defaultdict(dict)
    labels_by_tid = defaultdict(list)
    target_components = {c['ref']: c for c in components}
    merged_notes = {}
    for a in source.get('terminal_annotations', []):
        text, tid = a.get('text'), a.get('terminal_id')
        t = terminals.get(tid)
        if a.get('role') == 'terminal_note':
            # 补充说明不是新的端点标签；在对象/引脚生成后合并，保持原方向与接线。
            obj, endpoint, reason = terminal_note_target(
                a, terminals, source_components, component_map, pin_map, target_components, anchors)
            if not text or reason is not None:
                errors.append({'type': 'terminal_note_merge_invalid', 'reason': reason or 'empty_note',
                               'annotation': a})
                continue
            if obj['ref'] in merged_notes and merged_notes[obj['ref']] != text:
                errors.append({'type': 'terminal_note_merge_conflict', 'ref': obj['ref'],
                               'previous_text': merged_notes[obj['ref']], 'annotation': a})
                continue
            before = {'value': obj['value'], 'position': list(obj['position']),
                      'pin_name': obj['pins'][0]['name']}
            obj['value'] = text
            obj['position'] = list(a['bbox'])
            # 已有引脚名称引用原标签时同步完整文本，保留其它引脚属性与内部线路锚点。
            bound_name = next(m['text'] for m in a['source_text_members']
                              if m.get('role') == 'bound_terminal_name')
            if obj['pins'][0]['name'] == bound_name:
                obj['pins'][0]['name'] = text
            merged_notes[obj['ref']] = text
            audit['terminal_note_merges'].append({'source_annotation': a, 'ref': obj['ref'],
                'connection_reference': endpoint, 'anchor': xy(anchors[endpoint]),
                'before': before, 'value': text, 'position': list(obj['position']),
                'direction': obj['direction'], 'pin': deepcopy(obj['pins'][0])})
            continue
        if not text or not t or not t.get('net_id') or a.get('status') != 'geometry_supported':
            errors.append({'type': 'label_connection_evidence_invalid', 'annotation': a})
            continue
        # 只使用源标注的主终端作为标签锚点；terminal_ids 是证据集合，不能全部强连。
        coord = point(t['point'])
        typ, rule = text_symbol_type(text)
        ref = text if typ == '网络名称' else generated('#PWR')
        pins = [] if typ == '网络名称' else [
            {'number': '1', 'name': '', 'pole': '', 'sequence': '', 'position': '', 'x_y': []}]
        axis, axis_evidence = 'NULL', None
        if typ == '网络名称':
            # 标注沿用主终端的导线证据；终端可能属于器件，也可能是无器件自由端。
            # 不使用文本框位置或整个网络的其他分支推断方向。
            if a.get('net_id') != t.get('net_id'):
                axis_evidence = {'reason': 'annotation_net_mismatch', 'terminal_id': tid}
            else:
                axis, axis_evidence = terminal_wire_axis(
                    {'terminal_id': tid, 'point': t.get('point')}, t.get('component_id'), t.get('pin_id'),
                    direction_source_terminals, direction_debug_terminals, direction_physical_nets,
                    direction_debug_nodes, direction_debug_branches)
        obj = add_component(ref, typ, text, a.get('bbox'), pins=pins, direction=axis)
        original_ref, ref = ref, obj['ref']
        if typ == '网络名称':
            audit.setdefault('network_annotation_orientation_mappings', []).append({
                'source_annotation_id': a.get('id'), 'ref': ref, 'direction': axis, 'evidence': axis_evidence})
        endpoint = ref + ('.1' if pins else '')
        anchors[endpoint] = coord
        labels_by_tid[tid].append(endpoint)
        audit['label_mapping'].append({'source_annotation': a, 'ref': ref, 'original_ref': original_ref,
                                       'type': typ, 'classification_rule': rule,
                                       'connection_reference': endpoint, 'anchor': xy(coord)})

    semantic_alias_endpoints = set()
    evidenced_endpoints = set()
    for tid,t in terminals.items():
        contact_witness = None
        ambiguous_geometry = False
        st = debug_terminals.get(tid, {}).get('source_terminal', {})
        coord = point(t['point'])
        key = partition_map.get((st.get('node_id'), st.get('branch_id')))
        shared_alias = st.get('contact_origin')=='shared_symbol_boundary' and st.get('contact_evidence',{}).get('outside_wire_witness',{}).get('accepted') is True
        if key not in incident or (vertices.get(key)!=coord and not shared_alias):
            key = None
        if key is None:
            # 无源节点的闭环端口/别名仅在其权威物理网络内作精确像素匹配，不按距离吸附。
            candidates = []
            for bid,path in branch_paths.items():
                if accepted[bid]['physical_net_id'] != t.get('physical_net_id',t.get('net_id')):
                    continue
                for idx,p in enumerate(path):
                    if p == coord:
                        k = accepted[bid]['vertices'][0] if idx == 0 else accepted[bid]['vertices'][1] if idx == len(path)-1 else ('split',bid,idx)
                        candidates.append((bid,idx,k))
            keys = {k for _,_,k in candidates}
            if len(keys) == 1:
                key = next(iter(keys))
                if key[0] == 'split':
                    vertices[key] = coord
                    splits[key[1]][key[2]] = key
            elif len(keys) > 1:
                ambiguous_geometry = True
                errors.append({'type': 'terminal_vertex_ambiguous', 'terminal_id': tid, 'candidates': [list(k) for k in sorted(keys)]})
        if key is None and not ambiguous_geometry:
            try:
                contact_witness = drawing_contact_witness(
                    t, debug_terminals.get(tid, {}), source_components.get(t.get('component_id'), {}),
                    debug_components.get(t.get('component_id'), {}), debug.get('external_ports', []),
                    physical_members)
                if contact_witness is not None:
                    key, wire_point, selection = select_witness_vertex(
                        contact_witness, coord, t.get('physical_net_id', t.get('net_id')),
                        branch_paths, accepted, debug_terminals.get(tid, {}))
                    if key[0] == 'split':
                        vertices[key] = wire_point
                        splits[key[1]][key[2]] = key
                    audit['evidenced_contact_mappings'].append({
                        'terminal_id': tid, 'physical_net_id': t.get('physical_net_id', t.get('net_id')),
                        'source_vertex': list(key), 'contact_point': xy(coord),
                        **contact_witness, **selection})
            except (ValueError, TypeError, KeyError) as exc:
                contact_witness = None
                key = None
                audit['rejected_contact_evidence'].append({'terminal_id': tid, 'reason': str(exc)})
        if key is None:
            entry = {'terminal_id': tid, 'point': xy(coord), 'component_id': t.get('component_id'), 'pin_id': t.get('pin_id'), 'physical_net_id': t.get('physical_net_id')}
            audit['unresolved_terminals'].append(entry)
            if t.get('physical_net_id') and (t.get('pin_id') or labels_by_tid[tid]):
                errors.append({'type': 'connected_terminal_not_on_exported_geometry', **entry})
            continue
        if vertices[key] != coord:
            if shared_alias or contact_witness is not None:
                if t.get('pin_id') in pin_map:
                    semantic_alias_endpoints.add(pin_map[t['pin_id']])
                semantic_alias_endpoints.update(labels_by_tid[tid])
                if contact_witness is not None:
                    if t.get('pin_id') in pin_map:
                        evidenced_endpoints.add(pin_map[t['pin_id']])
                    evidenced_endpoints.update(labels_by_tid[tid])
                else:
                    warnings.append({'type':'existing_shared_symbol_contact_without_branch', 'terminal_id':tid, 'source_vertex':list(key), 'contact_point':xy(coord), 'source_evidence':st.get('contact_evidence')})
            else:
                errors.append({'type': 'terminal_anchor_mismatch', 'terminal_id': tid, 'vertex': list(key)})
        terminal_vertex[tid] = key

    endpoints = defaultdict(list)
    for tid,key in terminal_vertex.items():
        t = terminals[tid]
        endpoint = pin_map.get(t.get('pin_id'))
        if endpoint:
            endpoints[key].append(endpoint)
        endpoints[key].extend(labels_by_tid[tid])
        audit['terminal_mapping'].append({'terminal_id': tid, 'vertex': list(key), 'pin_endpoint': endpoint,
                                          'label_refs': labels_by_tid[tid], 'point': xy(vertices[key]),
                                          'physical_net_id': t.get('physical_net_id'), 'net_id': t.get('net_id')})
    # JD 只能来自正式网表已有的连接点对象，不能从导线骨架或未归属端点创建。
    junction_sources = [obj for obj in source.get('topology_objects', [])
                        if obj.get('category') in ('line_connector', 'line_connection')
                        and obj.get('role') != 'chip_pin_alias']
    junction_refs = defaultdict(list)
    for obj in junction_sources:
        box = obj['bbox']
        ref = generated('JD')
        target = add_component(ref, '连接节点', '', box)
        endpoint = target.get('id', ref)
        # 只对应框内唯一的已决连通分区；不使用最近距离，不连接不导通交叉的多个分区。
        candidates = [key for key, coord in vertices.items() if key[0] == 'node'
                      and nodes[key[1]].get('state') not in ('terminal', 'crossover', 'bridge')
                      and box[0] <= coord[0] <= box[2] and box[1] <= coord[1] <= box[3]]
        mapping = {'source_id': obj['id'], 'source_bbox': box, 'ref': ref,
                   'vertices': [list(key) for key in candidates]}
        if len(candidates) == 1:
            key = candidates[0]
            junction_refs[key].append(endpoint)
            anchors[endpoint] = vertices[key]
            mapping['status'] = 'mapped'
        else:
            anchors[endpoint] = ((box[0]+box[2])/2, (box[1]+box[3])/2)
            mapping['status'] = 'isolated_no_unique_source_partition'
            audit.setdefault('isolated_detected_junctions', []).append(mapping)
            warnings.append({'type': 'source_junction_partition_unresolved', **mapping})
        audit.setdefault('detected_junction_mapping', []).append(mapping)
    audit['pin_alias_objects'] = [obj for obj in source.get('topology_objects', [])
                                 if obj.get('role') == 'chip_pin_alias']

    vertex_ref = {}
    for key, coord in vertices.items():
        candidates = list(dict.fromkeys(junction_refs[key] + endpoints[key]))
        matching = [name for name in candidates if anchors.get(name) == coord]
        # 已有的共享符号/测量端口接触可作为语义引用；没有证据时不移动端点。
        proven = [name for name in candidates if name in semantic_alias_endpoints]
        if matching or proven:
            vertex_ref[key] = (matching or proven)[0]
        audit['node_mapping'].append({'source_vertex': list(key), 'ref': vertex_ref.get(key),
                                     'point': xy(coord), 'aliases': candidates})

    source_dsu, target_dsu = DSU(), DSU()
    for key in vertices:
        source_dsu.find(key)
    for key, ref in vertex_ref.items():
        target_dsu.find(ref)
        for name in dict.fromkeys(junction_refs[key] + endpoints[key]):
            if name == ref:
                continue
            same_point = anchors.get(name) == vertices[key] == anchors.get(ref)
            if not same_point and not (name in semantic_alias_endpoints or ref in semantic_alias_endpoints):
                errors.append({'type': 'unproven_non_geometric_contact', 'endpoint': name, 'source_vertex': list(key)})
                continue
            connections.append(connection(ref, name, [vertices[key]] if same_point else []))
            audit['connection_mapping'].append({'connection_index': len(connections)-1,
                'kind': '源终端或连接点的同位引用', 'source_vertex': list(key)})
            target_dsu.union(ref, name)

    # 只序列化冻结分支的既有连通分区，不求解新拓扑。
    # 同一源顶点的短坐标差可补充衔接并审计；自由端/独立环保留在核查记录。
    segments, adjacency = [], defaultdict(list)
    for bid, path in branch_paths.items():
        start, end = accepted[bid]['vertices']
        cuts = {0: start, len(path)-1: end, **splits[bid]}
        indices = sorted(cuts)
        intervals = list(zip(indices, indices[1:])) if len(path) > 1 else [(0, 0)]
        for left, right in intervals:
            k1, k2 = (cuts[left], cuts[right]) if len(path) > 1 else (start, end)
            index = len(segments)
            segments.append({'branch_id': bid, 'source_point_interval': [left, right],
                             'start': k1, 'end': k2, 'points': path[left:right+1]})
            adjacency[k1].append((index, k2, False))
            adjacency[k2].append((index, k1, True))
            source_dsu.union(k1, k2)

    used_segments = set()
    branch_bounds = {
        bid: (min(p[0] for p in path), min(p[1] for p in path),
              max(p[0] for p in path), max(p[1] for p in path))
        for bid, path in branch_paths.items()
    }
    audit['source_gap_bridge_policy'] = {
        'max_distance_px': MAX_SOURCE_GAP_PX,
        'metric': '原图像素欧氏距离',
        'constraint': '仅同一源半边分区或已验证源顶点；明确不导通交叉的检测区域内可穿过该交叉其他分区，其余分支仍禁止相交',
        'other_geometry_scope': '冻结结果中的已接受分支；不覆盖未保存的原图像素',
    }
    audit['source_gap_bridges'] = []
    crossings_by_node = defaultdict(list)
    for crossing in geom.get('crossings', []):
        if crossing.get('electrically_connected_at_crossing') is False:
            crossings_by_node[crossing.get('source_node_id')].append(crossing)

    def crossing_exemption_for(key):
        """核实正式交叉记录与调试半边分区一致，返回限定在检测区域的豁免。"""
        if key[0] != 'node':
            return None
        node = nodes[key[1]]
        crossings = crossings_by_node.get(key[1], [])
        groups = node.get('partition') or []
        region = node.get('region') or []
        if node.get('state') != 'crossover' or len(crossings) != 1 or len(groups) < 2 or not region:
            return None
        if crossings[0].get('point') is None or point(crossings[0]['point']) != point(node['center']):
            return None
        if key[2] >= len(groups) or any(not group for group in groups):
            return None
        # 每个分区的全部分支必须进入正式网表，且各分区各自对应唯一物理网络。
        # 两分区可以经其他路径属于同一网络，但本交叉处仍须遵守源结果的不导通分区。
        group_nets = []
        for group in groups:
            if any(bid not in accepted for bid in group):
                return None
            ids = {accepted[bid]['physical_net_id'] for bid in group}
            if len(ids) != 1:
                return None
            group_nets.append(next(iter(ids)))
        declared = [part.get('physical_net_id') for part in crossings[0].get('partitions', [])]
        if (not all(isinstance(net, str) and net for net in group_nets + declared)
                or sorted(group_nets) != sorted(declared)):
            return None
        coords = [point(p) for p in region]
        box = (min(p[0] for p in coords), min(p[1] for p in coords),
               max(p[0] for p in coords), max(p[1] for p in coords))
        return {'node_id': key[1], 'region': box, 'physical_net_id': group_nets[key[2]],
                'other_branch_ids': {bid for i, group in enumerate(groups) if i != key[2] for bid in group}}

    def emit_path(start, end, traversal):
        paths, provenance = [], []
        for index, reverse in traversal:
            segment = segments[index]
            pts = segment['points'][::-1] if reverse else segment['points']
            paths.append(pts)
            provenance.append({k: v for k, v in segment.items() if k in ('branch_id', 'source_point_interval')})
        # 目标接收格式不接受自引用；不能为环路擅自构造中间 JD。
        if start == end:
            return
        def traversal_vertex(item, at_start):
            index, reverse = item
            key = 'start' if at_start != reverse else 'end'
            return segments[index][key]

        def allowed_at_vertex(key):
            return ({key[1]} if key[0] == 'split' else set(incident.get(key, [])))

        points, bridges, failure = [], [], None
        physical_ids = {accepted[segments[index]['branch_id']]['physical_net_id']
                        for index, _ in traversal}
        if len(physical_ids) != 1:
            failure = {'reason': 'source_physical_net_mismatch',
                       'physical_net_ids': sorted(physical_ids)}

        def connect_gap(a, b, key, kind):
            nonlocal failure
            if failure or a == b:
                return
            exemption = crossing_exemption_for(key)
            candidate, reason = choose_source_gap_bridge(
                a, b, allowed_at_vertex(key), branch_paths, branch_bounds, crossing_exemption=exemption)
            if candidate is None:
                failure = {'reason': reason, 'kind': kind, 'source_vertex': list(key),
                           'from': xy(a), 'to': xy(b),
                           'distance_px': math.dist(a, b)}
                return
            points.extend(candidate[1:])
            bridges.append({'kind': kind, 'source_vertex': list(key),
                            'from': xy(a), 'to': xy(b),
                            'distance_px': math.dist(a, b),
                            'points': list(map(xy, candidate)),
                            'crossing_exemption': ({'node_id': exemption['node_id'],
                                'region': list(exemption['region']), 'physical_net_id': exemption['physical_net_id'],
                                'other_branch_ids': sorted(exemption['other_branch_ids'])}
                                if exemption and all(exemption['region'][0] <= p[0] <= exemption['region'][2]
                                    and exemption['region'][1] <= p[1] <= exemption['region'][3] for p in candidate)
                                else None)})

        first_vertex = traversal_vertex(traversal[0], True)
        if start not in anchors or end not in anchors:
            failure = {'reason': 'missing_endpoint_anchor'}
        else:
            points = [anchors[start]]
            connect_gap(points[-1], paths[0][0], first_vertex, 'start_anchor')
            if not failure:
                points.extend(paths[0][1:])
            for position in range(1, len(paths)):
                previous_vertex = traversal_vertex(traversal[position-1], False)
                next_vertex = traversal_vertex(traversal[position], True)
                if previous_vertex != next_vertex:
                    failure = {'reason': 'source_vertex_mismatch'}
                    break
                if failure:
                    break
                connect_gap(points[-1], paths[position][0], next_vertex, 'fragment_join')
                if not failure:
                    points.extend(paths[position][1:])
            if not failure:
                connect_gap(points[-1], anchors[end],
                            traversal_vertex(traversal[-1], False), 'end_anchor')
        if failure:
            record = connection(start, end, [])
            audit.setdefault('semantic_route_geometry', []).append({
                'connection_index': len(connections), 'paths': [list(map(xy, pts)) for pts in paths],
                'reason': '源路径无法安全衔接，保留连接引用及原分支片段，不猜测线路',
                'bridge_rejection': failure})
        else:
            record = connection(start, end, points)
            if bridges:
                audit['source_gap_bridges'].append({
                    'connection_index': len(connections), 'start': start, 'end': end,
                    'physical_net_id': next(iter(physical_ids)), 'bridges': bridges})
        used_segments.update(index for index, _ in traversal)
        connections.append(record)
        audit['connection_mapping'].append({'connection_index': len(connections)-1,
            'kind': '冻结分支格式映射', 'source_segments': provenance,
            'physical_net_id': accepted[segments[traversal[0][0]]['branch_id']]['physical_net_id']})
        target_dsu.union(start, end)

    # 两端均有源对象的分支直接输出，平行分支也保留，不按连通性删线。
    for index, segment in enumerate(segments):
        a, b = segment['start'], segment['end']
        if a in vertex_ref and b in vertex_ref:
            emit_path(vertex_ref[a], vertex_ref[b], [(index, False)])
    # 只沿既有分区遍历无对象的内部点，将已知对象之间的原路径拼接为接收格式。
    # 同一隐藏区域采用已有路径的生成树表达连通关系，未表达线迹另存，不伪造对象。
    for root, start_ref in vertex_ref.items():
        queue, previous = deque([root]), {root: None}
        while queue:
            key = queue.popleft()
            for index, neighbour, reverse in adjacency[key]:
                if neighbour in previous:
                    continue
                previous[neighbour] = (key, index, reverse)
                if neighbour in vertex_ref:
                    end_ref = vertex_ref[neighbour]
                    if target_dsu.find(start_ref) != target_dsu.find(end_ref):
                        traversal, cursor = [], neighbour
                        while cursor != root:
                            parent, edge, rev = previous[cursor]
                            traversal.append((edge, rev))
                            cursor = parent
                        emit_path(start_ref, end_ref, traversal[::-1])
                else:
                    queue.append(neighbour)

    unrepresented = [dict(segment, start=list(segment['start']), end=list(segment['end']),
                          points=list(map(xy, segment['points'])),
                          reason='目标格式缺少可引用对象或禁止自引用；不创建辅助节点、不猜测连接')
                     for index, segment in enumerate(segments) if index not in used_segments]
    audit['unrepresented_source_geometry'] = unrepresented
    if unrepresented:
        warnings.append({'type': 'source_geometry_not_expressible_without_extra_objects',
                         'segments': len(unrepresented), 'detail': '线迹完整保留在核查记录；主网表不新增自由端点或环路辅助对象'})
    covered = {segments[i]['branch_id'] for i in used_segments}
    main = {'components': components, 'connections': connections}
    # 只比较有源对象引用的分区；没有目标对象的骨架点不能冒充器件参与核查。
    source_to_target, target_to_source = defaultdict(set), defaultdict(set)
    for key, ref in vertex_ref.items():
        source_to_target[source_dsu.find(key)].add(target_dsu.find(ref))
        target_to_source[target_dsu.find(ref)].add(source_dsu.find(key))
    partition_ok = all(len(v) == 1 for v in source_to_target.values()) and all(len(v) == 1 for v in target_to_source.values())
    if not partition_ok:
        errors.append({'type': 'physical_connectivity_partition_changed'})
    junction_ok = len(junction_sources) == sum(c['type'] == '连接节点' for c in components)
    if not junction_ok:
        errors.append({'type': 'source_target_junction_count_changed'})
    object_ok = Counter(m['source_id'] for m in audit['component_mapping']) == Counter(c['id'] for c in source['components'])
    if not object_ok:
        errors.append({'type': 'source_target_component_mapping_not_one_to_one'})
    audit['conversion_scope'] = '仅对已有器件、终端、连接点及冻结分区进行格式映射；不修复上游识别或拓扑'
    audit['geometry_coverage'] = 'complete' if not unrepresented and not audit.get('semantic_route_geometry') else 'partial_target_geometry_source_fragments_retained_in_audit'
    endpoint_counts = Counter()
    for c in components:
        endpoint_counts[c.get('id',c['ref'])] += 1
        for p in c['pins']:
            endpoint_counts[f'{c.get("id",c["ref"])}.{p["number"]}'] += 1
    for i,c in enumerate(connections):
        pts = list(map(point, c['route_points']))
        replay = decode_route(c['route'], c['route_start'])
        if pts and (not replay or any(not math.isclose(a,b,rel_tol=0,abs_tol=1e-8) for a,b in zip(replay[-1],pts[-1]))):
            errors.append({'type': 'axis_route_endpoint_mismatch', 'connection_index': i})
        if (pts and c['route_start'] != xy(pts[0])) or (not pts and (c['route'] or c['route_start'])):
            errors.append({'type': 'route_geometry_inconsistent', 'connection_index': i})
        if c['start'] == c['end']:
            errors.append({'type': 'unfiltered_self_loop', 'connection_index': i})
        for key,coord in (('start',pts[0] if pts else None),('end',pts[-1] if pts else None)):
            name = c[key]
            if endpoint_counts[name] != 1:
                errors.append({'type': 'endpoint_reference_not_unique', 'connection_index': i, 'endpoint': name})
            if coord is not None and (name not in anchors or anchors[name] != coord):
                errors.append({'type': 'endpoint_anchor_inconsistent', 'connection_index': i, 'endpoint': name, 'point': xy(coord)})
    unchanged = all(digest(p)==h for p,h in hashes.items())
    if not unchanged:
        raise ValueError('转换期间输入发生变化')
    if audit['unresolved_terminals']:
        warnings.append({'type': 'unresolved_source_terminals', 'count': len(audit['unresolved_terminals'])})
    if audit['excluded_raw_branches']:
        warnings.append({'type': 'excluded_raw_branches', 'count': len(audit['excluded_raw_branches'])})
    if audit.get('semantic_route_geometry'):
        warnings.append({'type': 'source_gap_bridge_needs_review',
                         'count': len(audit['semantic_route_geometry']),
                         'detail': '部分已有连接无法安全输出线路，保留空 route 与原分支，需人工核查'})
    if any(v>1 for v in reference_counts.values()):
        warnings.append({'type':'duplicate_refs_use_suffixes', 'names':{k:v for k,v in reference_counts.items() if v>1}, 'detail':'同名对象 ref 使用不冲突的数字后缀；value 保留原文，不自动合网'})
    if source.get('nets') and any(len(n.get('physical_net_ids',[]))>1 for n in source['nets']):
        warnings.append({'type': 'electrical_merge_requires_receiver_policy', 'detail': '分开的同名地保持物理分离；源电气归并保存在 source_nets'})
    audit['anchors'] = {name:xy(p) for name,p in anchors.items()}
    audit['checks'] = {'source_unchanged': unchanged, 'all_accepted_branches_exported': covered==set(accepted),
                       'source_geometry_preserved_in_audit': True, 'all_geometry_in_target_connections': not unrepresented and not audit.get('semantic_route_geometry'),
                       'junction_objects_one_to_one': junction_ok, 'component_objects_one_to_one': object_ok, 'axis_route_endpoint_preserved_before_filter': not any(e['type'] == 'axis_route_endpoint_mismatch' for e in errors),
                       'physical_partition_preserved': partition_ok,
                       'unique_reference_and_anchor_consistency': not any(e['type'] in ('duplicate_ref','duplicate_pin_number','endpoint_reference_not_unique','endpoint_anchor_inconsistent') for e in errors)}
    audit['counts'] = {'components': len(components), 'source_components': len(source['components']),
        'network_labels': sum(c['type'] == '网络名称' for c in components),
        'terminal_annotation_objects': len(audit['label_mapping']),
        'merged_terminal_notes': len(audit['terminal_note_merges']),
        'diodes_with_mapped_polarity': sum(m['status'] == 'mapped' for m in audit['diode_polarity_mappings']),
        'diodes_with_unresolved_polarity': sum(m['status'] == 'unresolved' for m in audit['diode_polarity_mappings']),
        'terminal_annotation_labels': sum(m['type'] == '网络名称' for m in audit['label_mapping']),
        'reclassified_endpoint_labels': len(audit['endpoint_reclassifications']),
        'evidenced_contacts': len(audit['evidenced_contact_mappings']),
        'pins': sum(len(c['pins']) for c in components), 'source_pins_mapped': len(pin_map), 'connections': len(connections),
        'source_junction_objects': len(junction_sources),
        'target_junction_objects': sum(c['type'] == '连接节点' for c in components),
        'unrepresented_segments': len(unrepresented),
        'raw_branches': len(raw_branches), 'accepted_branches': len(accepted),
        'exported_branches': len(covered), 'source_physical_groups': len(source_to_target),
        'target_physical_groups': len(target_to_source), 'warnings': len(warnings), 'errors': len(errors)}
    # 短衔接和全部几何覆盖分别记录；结构校验通过不表示线路完整。
    audit['source_gap_bridge_status'] = ('needs_review' if audit.get('semantic_route_geometry') else 'passed')
    audit['route_geometry_status'] = ('needs_review' if unrepresented or audit.get('semantic_route_geometry') else 'passed')
    audit['status'] = 'passed' if not errors else 'needs_review'
    # 原始点列只供内部核查和预览，最终 connections 按用户要求只保留三个字段。
    audit['connection_geometry'] = [
        {'connection_index': i, 'start_point': c.pop('route_start'), 'points': c.pop('route_points')}
        for i, c in enumerate(connections)
    ]
    # 按用户要求暂时停用 1 像素过滤；保留原代码供以后明确要求时恢复。
    # removed_count = 0
    # for c in connections:
    #     filtered = filter_unit_route_steps(c['route'])
    #     removed_count += len(c['route'])-len(filtered)
    #     c['route'] = filtered
    # 路径核查针对实际导出的指令，1 像素步骤不会被删除。
    audit['route_filter'] = {'policy': '已停用 1 像素指令过滤',
                             'removed_commands': 0,
                             'geometry_checks_use_unfiltered_route': False}
    return main,audit


def render_svg(main, audit, path):
    """读取核查记录中的原始点列绘图，不向正式网表添加几何辅助字段。"""
    from html import escape
    geometry = {record['connection_index']: record for record in audit['connection_geometry']}
    pts = [point(p) for record in geometry.values() for p in record['points']]
    boxes = [c['position'] for c in main['components'] if len(c['position']) == 4]
    xs = [p[0] for p in pts]+[v for b in boxes for v in (b[0],b[2])]
    ys = [p[1] for p in pts]+[v for b in boxes for v in (b[1],b[3])]
    x0,y0,x1,y1 = min(xs,default=0)-20,min(ys,default=0)-20,max(xs,default=100)+20,max(ys,default=100)+20
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1-x0} {y1-y0}">', '<rect x="-100000" y="-100000" width="200000" height="200000" fill="white"/>']
    for i, c in enumerate(main['connections']):
        points = ' '.join(f'{fmt(p[0])},{fmt(p[1])}' for p in geometry[i]['points'])
        out.append(f'<polyline points="{points}" fill="none" stroke="#2463a0" stroke-width="1"/>')
    for c in main['components']:
        if len(c['position']) != 4:
            continue
        x,y,x2,y2 = c['position']
        if c['type']=='连接节点':
            continue
        color = '#b9531d' if c['type']=='网络名称' else '#2c735e'
        out.append(f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" fill="none" stroke="{color}" stroke-width="1"/>')
        label = escape(c['ref']+(' '+c['value'] if c['value'] and c['value']!=c['ref'] else ''))
        out.append(f'<text x="{x}" y="{y-3}" font-size="9" fill="{color}">{label}</text>')
        for p in c['pins']:
            if p['x_y']:
                px,py = p['x_y']
                out.append(f'<circle cx="{px}" cy="{py}" r="2" fill="#a33245"/>')
    out.append('</svg>')
    Path(path).write_text('\n'.join(out),encoding='utf-8')


def export_netlist(source_path, output_dir, *, svg=False):
    """将已有正式/调试结果转换并写盘，供主流程和独立命令共用。

    output_dir 可以是主流程当前单图目录；不允许输出覆盖两个源 JSON。
    返回目标对象、核查记录、实际目标文件路径；待复核结果只写候选文件，
    由主流程调用方决定报错。转换异常写明原因并抛出，不保留旧正式结果。
    """
    source_path = Path(source_path).resolve()
    output_dir = Path(output_dir).resolve()
    if source_path.is_dir():
        source_path /= 'new_netlist.json'
    outputs = {name: output_dir / name for name in (
        'netlist.json', 'netlist.needs_review.json', 'conversion_audit.json',
        'conversion_error.json', 'route_preview.svg')}
    source_files = {source_path, source_path.with_name('new_netlist_debug.json')}
    if source_files & {p.resolve() for p in outputs.values()}:
        raise ValueError('转换输出不能覆盖源正式网表或调试文件')
    output_dir.mkdir(parents=True, exist_ok=True)
    # 单图目录重跑时清理本转换器的旧产物，避免失败后仍展示上次成功的网表。
    for path in outputs.values():
        if path.exists():
            path.unlink()
    try:
        converted, audit = convert(source_path)
        filename = 'netlist.json' if audit['status'] == 'passed' else 'netlist.needs_review.json'
        write(outputs['conversion_audit.json'], audit)
        write(outputs[filename], converted)
        if svg:
            render_svg(converted, audit, outputs['route_preview.svg'])
        return converted, audit, outputs[filename]
    except Exception as exc:
        for name in ('netlist.json', 'netlist.needs_review.json', 'route_preview.svg'):
            if outputs[name].exists():
                outputs[name].unlink()
        write(outputs['conversion_error.json'], {
            'input': str(source_path), 'error_type': type(exc).__name__, 'error': str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path,help='单图 new_netlist.json 或该文件所在目录')
    group.add_argument('--input-root',type=Path,help='批量查找已有 new_netlist.json，保持相对目录')
    parser.add_argument('--output',type=Path,required=True,help='必须是新的独立输出目录')
    parser.add_argument('--svg',action='store_true',help='额外保存目标 route 回放 SVG')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('输出目录已存在；请换一个目录以保护已有结果')
    if args.input:
        files = [args.input/'new_netlist.json' if args.input.is_dir() else args.input]
        base = files[0].parent
    else:
        base = args.input_root.resolve()
        files = sorted(base.rglob('new_netlist.json'))
    if not files:
        parser.error('没有找到已有正式网表')
    # 输出必须独立于每图输入目录，避免新文件混入冻结结果。
    output = args.output.resolve()
    for f in files:
        if f.parent.resolve() == output or f.parent.resolve() in output.parents:
            parser.error('输出目录不能位于任一单图输入目录内')
    output.mkdir(parents=True)
    rows = []
    for f in files:
        target = output/f.parent.relative_to(base)
        target.mkdir(parents=True,exist_ok=True)
        try:
            converted,audit,path = export_netlist(f,target,svg=args.svg)
            rows.append({'image': f.parent.name,'input': str(f),'output': str(path),
                         'status': audit['status'], **audit['counts']})
        except Exception as exc:
            if not (target/'conversion_error.json').exists():
                write(target/'conversion_error.json',{'input':str(f),'error':str(exc)})
            rows.append({'image':f.parent.name,'input':str(f),'status':'failed','error':str(exc)})
    summary = {'input_root':str(base),'output_root':str(output),'count':len(rows),
               'status_counts':dict(Counter(r['status'] for r in rows)), 'results':rows}
    write(output/'conversion_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False))
    return 0 if all(r['status']=='passed' for r in rows) else 2


if __name__ == '__main__':
    sys.exit(main())
