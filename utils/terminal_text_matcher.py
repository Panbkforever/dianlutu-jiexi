"""在导线拓扑完成后，为未归属文本补充端点标注，不修改电气成员关系。"""
from __future__ import annotations

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES)


import hashlib
import math
import re
import unicodedata


def _numbers(value, count):
    try:
        result = tuple(float(x) for x in value)
    except (TypeError, ValueError):
        return None
    return result if len(result) == count and all(math.isfinite(x) for x in result) else None


def _text(record):
    return str(record.get('text', record.get('extracted_content', record.get('data', '')))).strip()


def _box(record):
    return _numbers(record.get('coord', record.get('bbox', record.get('bbox_coords'))), 4)


def _key(record):
    box = _box(record)
    return (tuple(round(x, 4) for x in box), _text(record)) if box else None


class TerminalTextMatcher:
    """输入完整新网表和前阶段未归属文本，输出独立端点标注及决策审计。

    只利用现有端点、原文框和末端方向生成候选；同网且位置非常接近的双
    尖端合成一个局部候选，不合并真实端点。用带拒绝列的全局一对一分配
    防止一个文字或局部端口被重复占用；异网/异位置歧义拒绝。标签名称
    不参与电气网络推断，既有器件属性、引脚语义和网络成员全部保持不变。
    """

    PORT_CATEGORIES = SYMBOL_ENDPOINT_CATEGORIES | {'arrow'}

    @staticmethod
    def _voltage_qualifier(content):
        """只识别电压值/范围，不把任意括号图注提升为端口标注。"""
        content = content.strip()
        if content.startswith('(') and content.endswith(')'):
            content = content[1:-1].strip()
        number = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
        return bool(re.fullmatch(number+r'\s*V(?:DC)?', content, re.I)
                    or re.fullmatch(number+r'\s*(?:V(?:DC)?)?\s*(?:[-–—~～]|to)\s*'
                                    +number+r'\s*V(?:DC)?', content, re.I))

    @staticmethod
    def _bound_name_context(record, component):
        """附加电压说明需与已绑定名称构成相邻且水平对齐的文字行。"""
        labels = [a for a in component.get('text_attributes', [])
                  if a.get('role') == 'terminal_name' and a.get('content')]
        if len(labels) != 1:
            return None
        label = labels[0]
        texts = component.get('matched_texts', [])
        index = label.get('source_text_index')
        source = texts[index] if isinstance(index, int) and 0 <= index < len(texts) else next(
            (t for t in texts if _text(t) == label['content']), None)
        bound_box, box = _box(source or {}), _box(record)
        if not bound_box or not box:
            return None
        width = min(bound_box[2]-bound_box[0], box[2]-box[0])
        heights = (bound_box[3]-bound_box[1], box[3]-box[1])
        overlap = min(bound_box[2], box[2])-max(bound_box[0], box[0])
        gap = max(box[1]-bound_box[3], bound_box[1]-box[3], 0)
        if (width <= 0 or min(heights) <= 0 or overlap < width*0.5
                or gap > max(heights)*0.75):
            return None
        return {'text': label['content'], 'bbox': list(bound_box),
                'role': 'bound_terminal_name', 'component_id': component['id']}

    def __init__(self, max_gap_px=40.0, height_factor=2.5, ambiguity_margin=0.18,
                 acceptance_cost=1.1):
        # max_gap_px：文字框到线端的最大距离（原图像素），默认 40，防止跨行抢标注。
        # height_factor：实际距离门限取字高的 2.5 倍，至少 12px，并受 40px 上限限制。
        # ambiguity_margin：异网/异位置候选归一化代价差需 >=0.18，否则保留未匹配。
        # acceptance_cost：全局拒绝代价，默认 1.1；小于此值的候选才可能被选中。
        # 密集图可降低距离门限；这些参数只影响标注归属，不改变导线连通性。
        self.max_gap_px = max_gap_px
        self.height_factor = height_factor
        self.ambiguity_margin = ambiguity_margin
        self.acceptance_cost = acceptance_cost
        if not all(math.isfinite(x) and x > 0 for x in (max_gap_px, height_factor, acceptance_cost)) or ambiguity_margin < 0:
            raise ValueError('距离/尺度/接受代价必须为正数，歧义差不得为负')

    @staticmethod
    def _exclusion(record):
        if (record.get('exclude_from_downstream') or record.get('chip_collection_only')
                or record.get('processing_status') == 'collection_only'):
            return 'explicit_downstream_exclusion'
        if record.get('processing_status') == 'lack component' or record.get('expected_component_type'):
            return 'lack_component'
        if record.get('owner_id') is not None or record.get('binding_type'):
            return 'already_owned'
        content = _text(record)
        if not content or not any(c.isalnum() for c in content):
            return 'empty_or_symbol_only'
        # 单字符残留很容易来自二极管等图形，缺少可靠语义时默认不补端口名。
        # 真实单字母信号会保留未匹配，不删除原 OCR，也不影响已经绑定的名称。
        if len(content) == 1:
            return 'single_character_insufficient_evidence'
        # 不沿用 FastText 类别作硬拒绝：例如电压端口可能被误分类为“电机”。
        # 仅剔除明确说明词、纯数字和典型器件位号/非电压参数，防止图注/阻值抢端点。
        normalized = re.sub(r'\s+', ' ', content).casefold()
        if re.search(r'\b(top view|bottom view|pads? not visible|pin\s*1\s*indicator|'
                     r'indicator|device|note|typical|figure|wire spi|li[- ]?[il1]on|single|cell|battery)\b', normalized):
            return 'explicit_note'
        if (normalized.startswith('(') and normalized.endswith(')')
                and not TerminalTextMatcher._voltage_qualifier(content)):
            return 'parenthetical_explanation'
        if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', content):
            return 'number_only'
        # 位号判别容忍 OCR 意外重音；只归一化判别输入，保存的原文不变。
        reference_content = ''.join(c for c in unicodedata.normalize('NFKD', content)
                                    if not unicodedata.combining(c))
        if (re.fullmatch(r'(?:R|C|L|D|Q|U|F|RV|MOV|LED)\d+[A-Z]?', reference_content, re.I)
                or re.match(r'^(?:R|C|L|D|Q|U|F|RV|MOV|LED)\d+[.,:=_ -]', reference_content, re.I)):
            return 'component_reference'
        # 分离的正整数与名称组合更可能是芯片引脚标识；芯片框漏检时也不能
        # 把这类文本重新当自由端口。整数电压（例如 3 V）不受该规则限制。
        if (re.fullmatch(r'(?:[1-9]\d*\s+\S+|\S+\s+[1-9]\d*)', content)
                and not re.fullmatch(r'\d+\s+V(?:DC)?', content, re.I)):
            return 'numbered_pin_like_text'
        features = record.get('semantic_features') or {}
        if features.get('dimension') not in (None, '', 'voltage'):
            return 'non_voltage_component_value'
        if re.fullmatch(r'\s*[\d.]+\s*(?:[pnuµμmkM]?(?:F|H|A|Ω|ohm)|[kKM])\s*', content, re.I):
            return 'component_value'
        if len(content) > 100 or len(content.split()) > 8:
            return 'long_explanation'
        return None

    @staticmethod
    def _overlap(box, component_box):
        area = max(0, min(box[2], component_box[2])-max(box[0], component_box[0])) * \
               max(0, min(box[3], component_box[3])-max(box[1], component_box[1]))
        return area/max(1, (box[2]-box[0])*(box[3]-box[1]))

    @staticmethod
    def _same_local_port(a, b, height):
        # 仅合并同网、相距 <=0.8 字高（至少 4px）的显示候选；端点 ID 原样保留。
        return a['net_id'] == b['net_id'] and math.dist(a['point'], b['point']) <= max(4, 0.8*height)

    def _candidate(self, record, terminal, components):
        box, p = _box(record), _numbers(terminal.get('point'), 2)
        tangent = _numbers((terminal.get('source_terminal') or {}).get('tangent'), 2)
        if p is None or tangent is None or math.hypot(*tangent) < 0.1 or not terminal.get('net_id'):
            return None
        assigned = components.get(terminal.get('component_id'))
        bound_context = None
        if assigned:
            if assigned.get('category') in self.PORT_CATEGORIES:
                # 已有名称不接收竞争名称，但允许相邻对齐的电压说明独立附着。
                if any(a.get('role') == 'terminal_name' and a.get('content')
                       for a in assigned.get('text_attributes', [])):
                    if not self._voltage_qualifier(_text(record)):
                        return None
                    bound_context = self._bound_name_context(record, assigned)
                    if bound_context is None:
                        return None
            else:
                # 普通器件入口不是自由端口。只接受框外的明确电源/地/电压标注，
                # 避免将 C1、RLED 等器件题注误解释成其引脚的端口名称。
                content = _text(record)
                power_label = (bool(re.match(r'^[+-]?\s*V[A-Z0-9_]*(?:\b|\s*=)', content, re.I))
                               or bool(re.search(r'\b(?:[ADSP]?GND|POWER SUPPLY)\b', content, re.I))
                               or (record.get('semantic_features') or {}).get('dimension') == 'voltage'
                               or bool(re.search(r'\d\s*V(?:DC)?\b', content, re.I)))
                if not power_label:
                    return None
                # 普通器件近旁阻值/位号不是端口标注；只有真实线端在框外、
                # 文本也沿该端外侧时允许补充，避免芯片内部引脚文字重新归属。
                boundary = _numbers(assigned.get('bbox'), 4)
                if not boundary or boundary[0] <= p[0] <= boundary[2] and boundary[1] <= p[1] <= boundary[3]:
                    return None
                cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                outward = (p[0] < boundary[0] and cx < boundary[0]
                            or p[0] > boundary[2] and cx > boundary[2]
                            or p[1] < boundary[1] and cy < boundary[1]
                            or p[1] > boundary[3] and cy > boundary[3])
                if not outward:
                    return None
        height = max(4.0, box[3]-box[1])
        gap_limit = min(self.max_gap_px, max(12, height*self.height_factor))
        dx = max(box[0]-p[0], p[0]-box[2], 0)
        dy = max(box[1]-p[1], p[1]-box[3], 0)
        distance = math.hypot(dx, dy)
        if distance > gap_limit:
            return None
        norm = math.hypot(*tangent)
        outward = (-tangent[0]/norm, -tangent[1]/norm)
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        axial = (cx-p[0])*outward[0]+(cy-p[1])*outward[1]
        horizontal = abs(outward[0]) >= abs(outward[1])
        transverse = dy if horizontal else dx
        axis_extent = box[2]-box[0] if horizontal else box[3]-box[1]
        # 标注可位于线端上方或稍偏线内，但不能沿着长导线跨到远处端点。
        if transverse > max(6, height*1.6) or axial < -(axis_extent*0.75+height*0.5):
            return None
        cost = (distance/gap_limit + 0.25*transverse/height
                + 0.2*max(0, -axial)/max(height, axis_extent))
        if cost >= self.acceptance_cost:
            return None
        candidate = {'terminal_id': terminal['id'], 'net_id': terminal['net_id'], 'point': p,
                'cost': cost, 'distance_px': distance, 'transverse_gap_px': transverse,
                'outward_projection_px': axial}
        if bound_context:
            candidate['bound_text_context'] = bound_context
        return candidate

    def match(self, document, records):
        """只返回新增标注和审计，不就地改写任何输入或前阶段的空归属判定。"""
        from scipy.optimize import linear_sum_assignment
        import numpy as np

        components = {c['id']: c for c in document.get('components', [])}
        terminals = {t['id']: t for t in document.get('terminals', [])}
        nets = {n['id']: n for n in document.get('nets', [])}
        branches = {str(b['id']): b for b in document.get('wire_branches', [])}
        owned_keys = {_key(t) for c in components.values() for t in c.get('matched_texts', [])}
        owned_keys.discard(None)
        rows, seen, accepted_rows = [], set(), []
        for source_index, record in enumerate(records or []):
            box, key = _box(record), _key(record)
            row = {'source_index': source_index, 'text': _text(record), 'bbox': box,
                   'status': 'rejected', 'reason': None, 'candidates': []}
            rows.append(row)
            reason = self._exclusion(record)
            if box is None or box[2] <= box[0] or box[3] <= box[1]:
                reason = 'invalid_text_bbox'
            elif key in owned_keys:
                reason = 'already_owned'
            elif key in seen:
                reason = 'duplicate_source_text'
            seen.add(key)
            if reason:
                row['reason'] = reason
                continue
            if any(self._overlap(box, b) >= 0.35 for c in components.values()
                   if c.get('category') not in self.PORT_CATEGORIES and (b := _numbers(c.get('bbox'), 4))):
                row['reason'] = 'inside_component_body'
                continue
            candidates = []
            for terminal in terminals.values():
                net = nets.get(terminal.get('net_id'), {})
                known_members = any(m.get('component_id') in components for m in net.get('members', []))
                # ON/OFF 常标注控制波形的高低状态；无器件支持的孤立折线不当电气端口。
                # 有真实器件网络支持时仍允许 ON/OFF 作为已有线端的信号名。
                if not known_members and _text(record).upper() in {'ON', 'OFF'}:
                    continue
                branch = branches.get(str((terminal.get('source_terminal') or {}).get('branch_id')))
                if not known_members and branch is not None:
                    path = branch.get('path', [])
                    length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
                    # 无任何器件接触的网络，末端分支必须至少 16px 或一个字高。
                    # 这只剔除短字形/括号碎片；已有器件支持的短真实入口不套此限制。
                    if length < max(16, box[3]-box[1]):
                        continue
                candidate = self._candidate(record, terminal, components)
                if candidate:
                    candidates.append(candidate)
            candidates.sort(key=lambda c: (c['cost'], c['terminal_id']))
            row['candidates'] = candidates
            groups = []
            for candidate in candidates:
                group = next((g for g in groups if self._same_local_port(candidate, g[0], box[3]-box[1])), None)
                if group is None:
                    groups.append([candidate])
                else:
                    group.append(candidate)
            if not groups:
                row['reason'] = 'no_supported_terminal'
                continue
            if len(groups) > 1 and groups[1][0]['cost']-groups[0][0]['cost'] < self.ambiguity_margin:
                row['reason'] = 'ambiguous_terminal_or_network'
                continue
            # 通过独立几何歧义检查后只提交最佳局部组，不能因竞争失败退绑到远端。
            row['best_group'] = groups[0]
            accepted_rows.append((row, record))
        # 把相邻同网双尖端在所有文字之间统一为一个资源，避免不同文字各抢一个尖端。
        resources = []
        for row, _ in accepted_rows:
            group = row['best_group']
            identity = next((r for r in resources if set(r) & {c['terminal_id'] for c in group}), None)
            if identity is None:
                resources.append(sorted(c['terminal_id'] for c in group))
            else:
                identity[:] = sorted(set(identity) | {c['terminal_id'] for c in group})
        # 间接重叠组也必须合并资源，但从不改写真实 terminals 或 nets。
        changed = True
        while changed:
            changed = False
            for i in range(len(resources)):
                for j in range(i+1, len(resources)):
                    if set(resources[i]) & set(resources[j]):
                        resources[i] = sorted(set(resources[i]) | set(resources[j]))
                        resources.pop(j)
                        changed = True
                        break
                if changed:
                    break
        matrix = np.full((len(accepted_rows), len(resources)+len(accepted_rows)), 1e6)
        for i, (row, _) in enumerate(accepted_rows):
            matrix[i, len(resources)+i] = self.acceptance_cost
            j = next(j for j, r in enumerate(resources) if row['best_group'][0]['terminal_id'] in r)
            matrix[i, j] = row['best_group'][0]['cost']
        assignments = dict(zip(*linear_sum_assignment(matrix))) if accepted_rows else {}
        annotations = []
        for i, (row, record) in enumerate(accepted_rows):
            j = assignments[i]
            if j >= len(resources) or matrix[i, j] >= self.acceptance_cost:
                row['reason'] = 'terminal_label_capacity_conflict'
                continue
            best = row['best_group'][0]
            content, box = _text(record), _box(record)
            identity = repr((box, content)).encode('utf-8')
            annotation = {'id': 'TA'+hashlib.sha256(identity).hexdigest()[:16], 'text': content,
                          'bbox': list(box), 'role': 'terminal_label', 'terminal_id': best['terminal_id'],
                          'terminal_ids': resources[j], 'net_id': best['net_id'],
                          'status': 'geometry_supported', 'method': 'unowned_text_terminal_assignment',
                          'source_original_text_index': record.get('original_text_index'),
                          'source_text_id': record.get('id', record.get('text_id')),
                          'original_terminal_point': list(terminals[best['terminal_id']]['point']),
                          'geometry_cost': best['cost']}
            annotations.append(annotation)
            if record.get('source_text_members'):
                from copy import deepcopy
                annotation['source_text_members']=deepcopy(record['source_text_members'])
            if best.get('bound_text_context'):
                from copy import deepcopy
                bound = deepcopy(best['bound_text_context'])
                bound_box = bound['bbox']
                annotation.update(role='terminal_note', text=bound['text']+' '+content,
                    bbox=[min(box[0], bound_box[0]), min(box[1], bound_box[1]),
                          max(box[2], bound_box[2]), max(box[3], bound_box[3])],
                    source_text_members=[bound, {'text': content, 'bbox': list(box),
                        'original_text_index': record.get('original_text_index')}])
                annotation['source_text_members'].sort(key=lambda member: (member['bbox'][1], member['bbox'][0]))
            row.update(status='matched', reason='geometry_supported', annotation_id=annotation['id'])
        # A nearby supply qualifier and a port name can be two OCR lines of
        # one label (e.g. a voltage/source line above an Input line). Keep the
        # name's capacity constraint, then supplement that same local endpoint.
        # Competing signal names and other endpoints still cannot share a slot.
        for row,record in accepted_rows:
            if row.get('reason')!='terminal_label_capacity_conflict':continue
            content,box=_text(record),_box(record)
            voltage=((record.get('semantic_features') or {}).get('dimension')=='voltage'
                     or bool(re.match(r'^[+-]?\d+(?:\.\d+)?\s*V(?:\b|DC\b)',content,re.I)))
            if not voltage or len(content.split())>3:continue
            ids={c['terminal_id'] for c in row['best_group']}
            labels=[a for a in annotations if ids & set(a['terminal_ids'])]
            if len(labels)!=1:continue
            annotation=labels[0];other=annotation['bbox']
            overlap=min(box[2],other[2])-max(box[0],other[0])
            width=min(box[2]-box[0],other[2]-other[0])
            gap=max(box[1]-other[3],other[1]-box[3],0)
            # Independent vertically stacked lines, not overlapping alternative
            # OCR readings of the same text, provide the layout evidence.
            if (width<=0 or overlap<width*.6 or gap>min(box[3]-box[1],other[3]-other[1])*.5
                    or min(box[3],other[3])-max(box[1],other[1])>2):continue
            members=annotation.setdefault('source_text_members',[dict(text=annotation['text'],bbox=list(other),
                original_text_index=annotation.get('source_original_text_index'))])
            members.append(dict(text=content,bbox=list(box),original_text_index=record.get('original_text_index')))
            members.sort(key=lambda item:(item['bbox'][1],item['bbox'][0]))
            annotation['text']='\n'.join(member['text'] for member in members)
            annotation['bbox']=[min(box[0],other[0]),min(box[1],other[1]),max(box[2],other[2]),max(box[3],other[3])]
            annotation['method']='adjacent_supply_qualifier_same_terminal'
            row.update(status='matched',reason='adjacent_supply_qualifier_same_terminal',annotation_id=annotation['id'])
        return annotations, {'algorithm': 'unowned_text_terminal_assignment', 'rows': rows,
                             'matched_count': sum(row['status']=='matched' for row in rows),
                             'unmatched_count': sum(row['status']!='matched' for row in rows),
                             'network_members_changed': False,
                             'parameters': {'max_gap_px': self.max_gap_px,
                                            'height_factor': self.height_factor,
                                            'ambiguity_margin': self.ambiguity_margin,
                                            'acceptance_cost': self.acceptance_cost}}
