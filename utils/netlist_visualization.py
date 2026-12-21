"""从正式网表独立重绘白底电路图，不读取原图、GT 或调试网表。

命令行：python utils/netlist_visualization.py /path/new_netlist.json
网表决定电气成员关系；wire_geometry 保存原图坐标下的独立导线区域。
优先保持原始路径，缺少几何的旧文件才使用显示层正交规划。
"""
from __future__ import annotations

import sys as _endpoint_sys
from pathlib import Path as _EndpointPath
_endpoint_root = str(_EndpointPath(__file__).resolve().parents[1])
if _endpoint_root not in _endpoint_sys.path:
    _endpoint_sys.path.insert(0, _endpoint_root)
from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES, CIRCLE_CATEGORIES)


import argparse
import heapq
from html import escape
import json
import math
import os
from pathlib import Path
import tempfile


COLORS = ('#2563eb', '#c2410c', '#15803d', '#9333ea', '#be123c', '#0e7490',
          '#854d0e', '#4338ca', '#a21caf', '#047857', '#b45309', '#334155')


def _coordinates(value, length):
    """只接受有限数值坐标，异常坐标保留为警告，不猜测真实位置。"""
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    try:
        numbers = tuple(float(x) for x in value)
    except (ValueError, TypeError):
        return None
    return numbers if all(math.isfinite(x) for x in numbers) else None


def _detected_junctions(records):
    """One display mark per detected object; no inference from wire degree."""
    marks, missing = [], []
    for obj in records:
        if obj.get('category') not in {'line_connector', 'line_connection'}:
            continue
        location, position_source = None, None
        for key in ('point', 'center'):
            if (location := _coordinates(obj.get(key), 2)) is not None:
                position_source = 'detected_'+key
                break
        if location is None:
            bbox = _coordinates(obj.get('bbox'), 4)
            if bbox and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                location = ((bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)
                position_source = 'detected_bbox_center'
        if location is None:
            missing.append({'type': 'detected_junction_without_position', 'object_id': obj['id']})
        else:
            marks.append({'object_id': obj['id'], 'category': obj['category'],
                          'source_point': list(location), 'position_source': position_source})
    return marks, missing


def _atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class _Canvas:
    """共用矢量场景，SVG 与 PNG 使用同一组绘制指令。"""

    def __init__(self, width, height):
        self.width, self.height, self.items = width, height, []
        self.view_box = None
        self.output_scale = 1.0

    def line(self, points, color='#111827', width=2, dashed=False):
        self.items.append(('line', points, color, width, dashed))

    def rect(self, box, color='#111827', fill='white', width=2):
        self.items.append(('rect', box, color, fill, width))

    def circle(self, point, radius, color='#111827', fill='white'):
        self.items.append(('circle', point, radius, color, fill))

    def text(self, point, content, size=12, color='#111827', anchor='start'):
        self.items.append(('text', point, str(content), size, color, anchor))

    @staticmethod
    def _font(size):
        """紧边界测量与 PNG 绘制共用字体，避免裁掉标签或中文文字。"""
        from PIL import ImageFont
        paths = ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
                 'C:/Windows/Fonts/arial.ttf')
        for path in paths:
            if Path(path).exists():
                return ImageFont.truetype(path, size)
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    @property
    def viewport(self):
        return self.view_box or (0, 0, self.width, self.height)

    @property
    def pixel_size(self):
        return tuple(max(1, math.ceil(value*self.output_scale)) for value in self.viewport[2:])

    def compact(self, padding=24, output_scale=0.75):
        """按绘制内容裁去边缘留白，再统一缩小输出，不重新布线。

        输入为已有矢量指令，输出仅改变视口；网表、布线路径和审计坐标
        保持不变。padding 为缩放前像素，默认 24，给字体及笔画留安全边。
        PNG 使用实际字体边界；没有 Pillow 的 SVG-only 环境退回保守
        字宽估计，不因此安装依赖或影响矢量导出。
        """
        bounds, fonts = [], {}
        for item in self.items:
            kind = item[0]
            if kind == 'line':
                points, stroke = item[1], item[3]/2+1
                if not points:
                    continue
                xs, ys = zip(*points)
                bounds.append((min(xs)-stroke, min(ys)-stroke,
                               max(xs)+stroke, max(ys)+stroke))
            elif kind == 'rect':
                x1, y1, x2, y2 = item[1]
                stroke = item[4]/2+1
                bounds.append((x1-stroke, y1-stroke, x2+stroke, y2+stroke))
            elif kind == 'circle':
                x, y = item[1]
                radius = item[2]+1
                bounds.append((x-radius, y-radius, x+radius, y+radius))
            else:
                _, (x, y), content, size, _, anchor = item
                try:
                    if size not in fonts:
                        fonts[size] = self._font(size)
                    font = fonts[size]
                    length = font.getlength(content)
                    left, top, right, bottom = font.getbbox(content, anchor='ls')
                except ImportError:
                    length = len(content)*size
                    left, top, right, bottom = -size*0.2, -size*1.3, length+size*0.2, size*0.4
                x -= length if anchor == 'end' else length/2 if anchor == 'middle' else 0
                bounds.append((x+left-2, y+top-2, x+right+2, y+bottom+2))
        if bounds:
            x1 = math.floor(min(b[0] for b in bounds)-padding)
            y1 = math.floor(min(b[1] for b in bounds)-padding)
            x2 = math.ceil(max(b[2] for b in bounds)+padding)
            y2 = math.ceil(max(b[3] for b in bounds)+padding)
            self.view_box = (x1, y1, max(1, x2-x1), max(1, y2-y1))
        self.output_scale = output_scale

    def svg(self):
        width, height = self.pixel_size
        x, y, vw, vh = self.viewport
        result = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                  f'height="{height}" viewBox="{x} {y} {vw} {vh}">',
                  f'<rect x="{x}" y="{y}" width="{vw}" height="{vh}" fill="white"/>',
                  '<g font-family="DejaVu Sans,Arial,sans-serif" stroke-linejoin="round" '
                  'stroke-linecap="round">']
        for item in self.items:
            kind = item[0]
            if kind == 'line':
                _, points, color, width, dashed = item
                coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
                dash = ' stroke-dasharray="5,4"' if dashed else ''
                result.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                              f'stroke-width="{width}"{dash}/>')
            elif kind == 'rect':
                _, (x1, y1, x2, y2), color, fill, width = item
                result.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" '
                              f'stroke="{color}" fill="{fill}" stroke-width="{width}"/>')
            elif kind == 'circle':
                _, (x, y), radius, color, fill = item
                result.append(f'<circle cx="{x}" cy="{y}" r="{radius}" stroke="{color}" '
                              f'fill="{fill}"/>')
            else:
                _, (x, y), content, size, color, anchor = item
                result.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                              f'text-anchor="{anchor}" stroke="none">{escape(content)}</text>')
        return '\n'.join(result + ['</g></svg>'])

    def png(self, path):
        # Pillow 为项目已有依赖；矢量导出本身不依赖 Pillow 或模型环境。
        from PIL import Image, ImageDraw
        vx, vy, vw, vh = self.viewport
        image = Image.new('RGB', (math.ceil(vw), math.ceil(vh)), 'white')
        draw = ImageDraw.Draw(image)
        fonts = {}
        for item in self.items:
            kind = item[0]
            if kind == 'line':
                _, points, color, width, dashed = item
                points = [(x-vx, y-vy) for x, y in points]
                if not dashed:
                    draw.line(points, fill=color, width=max(1, round(width)))
                else:
                    for a, b in zip(points, points[1:]):
                        distance = math.dist(a, b)
                        for offset in range(0, math.ceil(distance), 9):
                            end = min(offset + 5, distance)
                            if distance:
                                draw.line([tuple(a[k] + (b[k]-a[k])*t/distance for k in (0, 1))
                                           for t in (offset, end)], fill=color, width=round(width))
            elif kind == 'rect':
                _, box, color, fill, width = item
                box = (box[0]-vx, box[1]-vy, box[2]-vx, box[3]-vy)
                draw.rectangle(box, fill=fill, outline=color, width=round(width))
            elif kind == 'circle':
                _, (x, y), radius, color, fill = item
                x, y = x-vx, y-vy
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill, outline=color)
            else:
                _, (x, y), content, size, color, anchor = item
                x, y = x-vx, y-vy
                if size not in fonts:
                    fonts[size] = self._font(size)
                font = fonts[size]
                length = draw.textlength(content, font=font)
                x -= length if anchor == 'end' else length/2 if anchor == 'middle' else 0
                draw.text((x, y), content, font=font, fill=color, anchor='ls')
        if image.size != self.pixel_size:
            image = image.resize(self.pixel_size, Image.Resampling.LANCZOS)
        image.save(path, format='PNG')


class NetlistVisualizer:
    """输入 new_netlist.v2，输出 SVG、PNG 和重绘审计记录。

    网络连接只取 nets.members；任何名称相同、空间临近都不会新增电气连接。
    器件使用已有框的相对布局；网络采用避障栅格树布线。布线无法通过时，
    使用同网 ID 标签表达连接，而不是画出误导性的跨器件/跨网络直线。
    无坐标的语义引脚单列，不将列表顺序当作真实位置或补造接触点。
    """

    def __init__(self, scale=3.0, grid_px=12, max_dimension=3600,
                 output_scale=0.75, canvas_padding_px=24, junction_radius_px=6):
        # scale：源坐标到显示像素的倍率，默认 3 便于阅读密集引脚；不影响电气关系。
        # grid_px：布线格距（显示像素），默认 12；更小可穿过窄通道但计算开销增大。
        # max_dimension：主体绘图区最大边长（像素），默认 3600；底部待定位清单另计。
        # 该限制避免异常坐标导致巨大位图；缩放不改变成员关系，但过小会使标签拥挤。
        # output_scale：完成布线后的统一输出倍率，默认 0.75，即缩小 25%；
        # 不改变布线栅格或路径，SVG 保留矢量细节；需更大图时可设为 1。
        # canvas_padding_px：内容边缘留白，单位为缩放前像素，默认 24；
        # 标签、标题及底部诊断清单都计入内容范围，不能只裁器件框。
        # junction_radius_px：检测到的连接点黑圆点半径，缩放前像素，默认 6；
        # 比原半径 3 更醒目。限制在 3～8px，避免遮住邻近不同网络的跨线断口。
        if not math.isfinite(scale) or scale <= 0 or grid_px < 4 or max_dimension < 640:
            raise ValueError('需要 scale>0、grid_px>=4、max_dimension>=640')
        if (not math.isfinite(output_scale) or not 0 < output_scale <= 1
                or not math.isfinite(canvas_padding_px) or canvas_padding_px < 8
                or not math.isfinite(junction_radius_px) or not 3 <= junction_radius_px <= 8):
            raise ValueError('需要 0<output_scale<=1、canvas_padding_px>=8、3<=junction_radius_px<=8')
        self.scale, self.grid, self.max_dimension = scale, int(grid_px), int(max_dimension)
        self.output_scale = float(output_scale)
        self.canvas_padding = int(canvas_padding_px)
        self.junction_radius = float(junction_radius_px)

    @staticmethod
    def _index(records, kind):
        result = {}
        for record in records:
            key = record.get('id')
            if not isinstance(key, str) or not key or key in result:
                raise ValueError(f'{kind} ID 缺失或重复: {key}')
            result[key] = record
        return result

    def build(self, data):
        """仅使用正式字段建立显示场景；不修改传入字典。"""
        if data.get('schema_version') != 'new_netlist.v2':
            raise ValueError('可视化要求正式 new_netlist.v2，不能读取旧网表或调试视图')
        components = self._index(data.get('components', []), '器件')
        objects = self._index(data.get('topology_objects', []), '辅助对象')
        if set(components) & set(objects):
            raise ValueError('器件与辅助对象 ID 重复')
        terminals = self._index(data.get('terminals', []), '端点')
        nets = self._index(data.get('nets', []), '网络')
        annotations = self._index(data.get('terminal_annotations', []), '端点标注')
        net_members = {n['id']: {m.get('terminal_id') for m in n.get('members', [])} for n in nets.values()}
        geometry = data.get('wire_geometry', {})
        physical_groups = geometry.get('physical_nets', [])
        source_layout = bool(physical_groups)
        if source_layout:
            if geometry.get('coordinate_system') != 'source_image_pixels':
                raise ValueError('导线几何坐标系不支持')
            seen_groups, seen_tids = set(), set()
            for group in physical_groups:
                gid, nid, tids = group['id'], group['net_id'], group['terminal_ids']
                if gid in seen_groups or not set(tids) <= net_members.get(nid, set()):
                    raise ValueError('导线几何与电气网络成员不一致')
                seen_groups.add(gid)
                if seen_tids.intersection(tids):
                    raise ValueError('端点属于多个物理导线区域')
                seen_tids.update(tids)
                for path in group.get('paths', []):
                    if len(path.get('points', [])) < 2 or any(not _coordinates(p, 2) for p in path['points']):
                        raise ValueError('原始导线路径无效')
                for junction in group.get('junctions', []):
                    if not _coordinates(junction.get('point'), 2) or junction.get('degree', 0) < 3:
                        raise ValueError('原始汇合点无效')
            if seen_tids != set().union(*net_members.values()):
                raise ValueError('导线几何遗漏网络端点')
        for label in annotations.values():
            tids = label.get('terminal_ids') or [label.get('terminal_id')]
            if (label.get('terminal_id') not in tids or not set(tids) <= net_members.get(label.get('net_id'), set())
                    or any(t not in terminals or terminals[t].get('net_id') != label.get('net_id') for t in tids)):
                raise ValueError('端点标注没有可靠的既有端点/网络引用')
            if not _coordinates(label.get('bbox'), 4):
                raise ValueError('端点标注缺少有效原文框')
        # 名称+附加电压块复用原有名称的文字框，器件标签不再重复绘制该名称。
        block_names = {}
        for label in annotations.values():
            if label.get('role') != 'terminal_note':
                continue
            cid = terminals[label['terminal_id']].get('component_id')
            component = components.get(cid, {})
            names = {a.get('content') for a in component.get('text_attributes', [])
                     if a.get('role') == 'terminal_name'}
            for member in label.get('source_text_members', []):
                if (member.get('role') == 'bound_terminal_name' and member.get('component_id') == cid
                        and member.get('text') in names and _coordinates(member.get('bbox'), 4)):
                    block_names.setdefault(cid, set()).add(member['text'])
        pins = self._index([p for c in components.values() for p in c.get('pins', [])], '引脚')
        pin_owners = {p['id']: c['id'] for c in components.values() for p in c.get('pins', [])}
        for tid, terminal in terminals.items():
            cid, pid = terminal.get('component_id'), terminal.get('pin_id')
            if cid is not None and cid not in components and cid not in objects:
                raise ValueError(f'端点引用不存在的器件: {tid} -> {cid}')
            if pid is not None and pin_owners.get(pid) != cid:
                raise ValueError(f'端点引脚与器件归属不一致: {tid}')
        warnings, missing = [], []
        detected_junctions, junction_warnings = _detected_junctions([*objects.values(), *components.values()])
        warnings.extend(junction_warnings)
        boxes = {key: _coordinates(c.get('bbox'), 4) for key, c in components.items()}
        boxes = {key: b for key, b in boxes.items() if b and b[2] > b[0] and b[3] > b[1]}
        source_points = [p for b in boxes.values() for p in (b[:2], b[2:])]
        source_points += [p for t in terminals.values() if (p := _coordinates(t.get('point'), 2))]
        source_points += [p for a in annotations.values() for b in [_coordinates(a.get('bbox'), 4)]
                          if b for p in (b[:2], b[2:])]
        # 接触点也纳入范围，避免锚点略超出器件框时被画布裁剪。
        source_points += [p for pin in pins.values() for contact in pin.get('contacts', [])
                          if (p := _coordinates(contact.get('anchor_point'), 2))]
        source_points += [p for group in physical_groups for path in group.get('paths', [])
                          for p in path['points']]
        source_points += [j['source_point'] for j in detected_junctions]
        lo = [min((p[k] for p in source_points), default=0) for k in (0, 1)]
        hi = [max((p[k] for p in source_points), default=200) for k in (0, 1)]
        factor = min(self.scale, (self.max_dimension-340)/max(1, hi[0]-lo[0]),
                     (self.max_dimension-220)/max(1, hi[1]-lo[1]))
        point = lambda p: (round((p[0]-lo[0])*factor+100, 2),
                           round((p[1]-lo[1])*factor+110, 2))
        # 右侧额外留标签区，避免端口名和参数被画布边缘截断。
        width = max(640, math.ceil((hi[0]-lo[0])*factor+340))
        height = max(400, math.ceil((hi[1]-lo[1])*factor+220))
        display_boxes = {key: (*point(b[:2]), *point(b[2:])) for key, b in boxes.items()}
        internal_pad_nets={}
        ground_ports={p['terminal_id'] for p in data.get('external_ports',[]) if p['kind']=='ground_reference'}
        pad_groups = ({g['id']: {'members': [{'terminal_id': t, 'pin_id': terminals[t].get('pin_id'),
                        'component_id': terminals[t].get('component_id')} for t in g['terminal_ids']]}
                      for g in physical_groups} if source_layout else nets)
        for nid,net in pad_groups.items():
            members=net.get('members',[])
            if len(members)!=2: continue
            for m in members:
                pin=pins.get(m.get('pin_id'),{});box=boxes.get(m.get('component_id'))
                raw=_coordinates(terminals.get(m['terminal_id'],{}).get('point'),2)
                if not box or pin.get('role') not in {'thermal_pad','die_pad'} or not raw: continue
                if not (box[0]<raw[0]<box[2] and box[1]<raw[1]<box[3]): continue
                other=next(q for q in members if q is not m);t=terminals[other['terminal_id']]
                ground=components.get(t.get('component_id'),{}).get('category')=='ground' or t['id'] in ground_ports
                q=_coordinates(t.get('point'),2)
                if ground and q and box[0]<q[0]<box[2] and box[1]<q[1]<box[3]:
                    internal_pad_nets[nid]=[m['terminal_id'],t['id']]
        internal_pad_terminals={t for pair in internal_pad_nets.values() for t in pair}
        canvas = _Canvas(width, height)
        canvas.text((20, 25), 'NETLIST RECONSTRUCTION', 18)
        canvas.text((20, 46), 'Same net ID = connected; crossing gap = NOT connected; ? = unknown pin', 12, '#475569')
        canvas.text((20, 65), 'Original wire positions and directions; ground references share an electrical net'
                    if source_layout else 'Re-routed from net membership; source geometry unavailable', 11, '#475569')
        terminal_anchors, stubs = {}, {}
        pin_contacts = {}
        for cid, component in components.items():
            if cid not in display_boxes:
                warnings.append({'type': 'invalid_component_bbox', 'component_id': cid})
            for pin in component.get('pins', []):
                for contact in pin.get('contacts', []):
                    tid = contact.get('terminal_id')
                    if tid not in terminals:
                        raise ValueError(f'接触点引用不存在的端点: {tid}')
                    if terminals[tid].get('pin_id') not in (None, pin['id']):
                        raise ValueError(f'端点与引脚引用不一致: {tid}')
                    if tid in pin_contacts:
                        raise ValueError(f'端点被重复记录为接触点: {tid}')
                    pin_contacts[tid] = contact
                if not pin.get('contacts'):
                    missing.append({'component_id': cid, 'pin_id': pin['id'],
                                    'number': pin.get('number'), 'name': pin.get('name'),
                                    'status': pin.get('status')})
        for tid, terminal in terminals.items():
            contact = pin_contacts.get(tid, {})
            raw = (_coordinates(contact.get('anchor_point'), 2)
                   or _coordinates(terminal.get('point'), 2))
            if raw is None:
                warnings.append({'type': 'missing_terminal_coordinate', 'terminal_id': tid})
                continue
            anchor = point(raw)
            terminal_anchors[tid] = anchor
            box = display_boxes.get(terminal.get('component_id'))
            if box and tid not in internal_pad_terminals and not source_layout:
                distances = (abs(anchor[0]-box[0]), abs(anchor[0]-box[2]),
                             abs(anchor[1]-box[1]), abs(anchor[1]-box[3]))
                side = min(range(4), key=lambda k: distances[k])
                # 仅显示层拉出两个栅格长的引脚短线，为避障路线提供框外起点。
                outward = ((-1, 0), (1, 0), (0, -1), (0, 1))[side]
                boundary = ((min(anchor[0], box[0]), anchor[1]),
                            (max(anchor[0], box[2]), anchor[1]),
                            (anchor[0], min(anchor[1], box[1])),
                            (anchor[0], max(anchor[1], box[3])))[side]
                end = (boundary[0]+outward[0]*self.grid*2,
                       boundary[1]+outward[1]*self.grid*2)
                stubs[tid] = [anchor, boundary, end]
            else:
                stubs[tid] = [anchor, anchor]
        # 异网允许正交跨线，但禁止共线、接入异网分叉点；跨线留白明确表示不连接。
        # 文本不作为器件障碍：原文框可能覆盖线尾，阻挡它会使真实端点无法出线。
        # 标注与线尾重叠时在绘制阶段稍作偏移，不改变布线入口或电气关系。
        router = _Router(width, height, self.grid, list(display_boxes.values()))
        routes, used, pin_nets, net_labels, junctions = [], {}, {}, [], []
        internal_pad_routes=[]
        # 在开始布线前预留所有网络的引脚短线，防止先布的网络穿过后布网络的引脚。
        # 未归网端点同样保留占位，不能被其它网络的路线冒充已连接。
        terminal_nets = {m.get('terminal_id'): nid for nid, n in nets.items()
                         for m in n.get('members', [])}
        for tid, stub in stubs.items():
            end_cell = router.cell(stub[-1])
            display_stub = stub + [(router.position(end_cell)[0], stub[-1][1]),
                                   router.position(end_cell)]
            router.reserve_polyline(terminal_nets.get(tid, 'OPEN:'+tid), display_stub)
        for index, (nid, net) in enumerate(nets.items()):
            color = COLORS[index % len(COLORS)]
            tids = []
            for member in net.get('members', []):
                tid = member.get('terminal_id')
                if tid not in terminals:
                    raise ValueError(f'网络 {nid} 引用不存在的端点 {tid}')
                if tid in used and used[tid] != nid:
                    raise ValueError(f'同一端点属于多个网络: {tid}')
                used[tid] = nid
                terminal = terminals[tid]
                for key in ('component_id', 'pin_id'):
                    if member.get(key) != terminal.get(key):
                        raise ValueError(f'网络成员与端点 {key} 不一致: {tid}')
                if terminal.get('net_id') != nid:
                    raise ValueError(f'网络成员与端点 net_id 不一致: {tid}')
                pid = member.get('pin_id')
                if pid:
                    if pid not in pins:
                        raise ValueError(f'网络引用不存在的引脚: {pid}')
                    pin_nets.setdefault(pid, set()).add(nid)
                if tid not in tids and tid in stubs:
                    tids.append(tid)
            route = {'net_id': nid, 'status': net.get('status'), 'terminal_ids': tids,
                     'color': color, 'paths': [], 'crossings': [], 'label_only_terminal_ids': []}
            if source_layout:
                route['layout'] = 'source_wire_geometry'
                route['physical_net_ids'] = []
                for group in physical_groups:
                    if group['net_id'] != nid:
                        continue
                    gid = group['id']
                    route['physical_net_ids'].append(gid)
                    if gid in internal_pad_nets:
                        if sum(g['net_id'] == nid for g in physical_groups) == 1:
                            route['layout'] = 'internal_pad_wire'
                        path = [terminal_anchors[t] for t in internal_pad_nets[gid]]
                        route['paths'].append(path)
                        internal_pad_routes.append({'paths': [path], 'color': color})
                    else:
                        for source_path in group.get('paths', []):
                            path = [point(p) for p in source_path['points']]
                            canvas.line(path, color)
                            route['paths'].append(path)
                    if not group.get('paths') and gid not in internal_pad_nets:
                        route['label_only_terminal_ids'].extend(group['terminal_ids'])
                    for tid in group['terminal_ids']:
                        if tid not in terminal_anchors:
                            continue
                        anchor = terminal_anchors[tid]
                        raw = _coordinates(terminals[tid].get('point'), 2)
                        if raw and tid not in internal_pad_terminals:
                            # Only bridge the actual mask-to-symbol gap. No grid extension.
                            canvas.line([anchor, point(raw)], color)
                        canvas.circle(anchor, 2, color,
                                      color if terminals[tid].get('component_id') else 'white')
                    named_endpoint = any(terminals[t].get('component_id') for t in group['terminal_ids'])
                    named_endpoint = named_endpoint or any(p['terminal_id'] in group['terminal_ids']
                                       for p in data.get('external_ports', []))
                    if group['terminal_ids'] and named_endpoint:
                        located = [t for t in group['terminal_ids'] if t in terminal_anchors]
                        preferred = [t for t in located if (t in ground_ports or
                                     components.get(terminals[t].get('component_id'), {}).get('category') == 'ground')]
                        if not net.get('name'):
                            preferred = [t for t in located if
                                         components.get(terminals[t].get('component_id'), {}).get('category') == 'chip']
                        tid = next(iter(preferred or located), None)
                        if tid:
                            x, y = terminal_anchors[tid]
                            label = f"{net.get('name')} ({nid})" if net.get('name') else nid
                            box = display_boxes.get(terminals[tid].get('component_id'))
                            left = bool(net.get('name')) or bool(box and abs(x-box[0]) < abs(x-box[2]))
                            net_labels.append(((x-5 if left else x+5, y-6), label, color,
                                               'end' if left else 'start'))
                if route['label_only_terminal_ids']:
                    warnings.append({'type': 'source_geometry_missing', 'net_id': nid,
                                     'terminal_ids': route['label_only_terminal_ids']})
                if not tids:
                    warnings.append({'type': 'net_without_drawable_endpoint', 'net_id': nid})
                routes.append(route)
                continue
            if nid in internal_pad_nets:
                path=[terminal_anchors[t] for t in internal_pad_nets[nid]]
                route['paths']=[path];route['layout']='internal_pad_wire'
                internal_pad_routes.append(route);routes.append(route)
                net_labels.append(((path[-1][0]+5,path[-1][1]-5),nid,color,'start'))
                continue
            tree = set()
            endpoint_cells = {tid: router.cell(stubs[tid][-1]) for tid in tids}
            router.reserve_endpoints(nid, list(endpoint_cells.values()))
            for tid in tids:
                start = endpoint_cells[tid]
                path = router.connect(start, tree, nid)
                if path is None:
                    route['label_only_terminal_ids'].append(tid)
                else:
                    tree.update(path)
                    polyline = [router.position(cell) for cell in path]
                    if len(polyline) > 1:
                        canvas.line(polyline, color)
                        for crossing, direction in router.crossings(path, nid):
                            cx, cy = router.position(crossing)
                            dx, dy = direction
                            canvas.circle((cx, cy), 4, 'white', 'white')
                            canvas.line([(cx-dx*5, cy-dy*5), (cx+dx*5, cy+dy*5)], color)
                            route['crossings'].append({'point': [cx, cy],
                                                      'other_net_ids': sorted(router.owners[crossing]-{nid}),
                                                      'electrically_connected': False})
                        route['paths'].append(polyline)
                    router.occupy(path, nid)
                # 格点与真实锚点间的小偏移仅是显示短线，真实端点坐标不写回网表。
                stub = stubs[tid]
                display_stub = stub + [(router.position(start)[0], stub[-1][1]),
                                       router.position(start)]
                canvas.line(display_stub, color)
                canvas.circle(terminal_anchors[tid], 3.0, color,
                              color if terminals[tid].get('component_id') else 'white')
                end = stub[-1]
                if end[0] < stub[0][0]:
                    net_labels.append(((end[0]-4, end[1]-5), nid, color, 'end'))
                elif end[1] > stub[0][1]:
                    net_labels.append(((end[0]+4, end[1]+13), nid, color, 'start'))
                else:
                    net_labels.append(((end[0]+4, end[1]-5), nid, color, 'start'))
            if route['label_only_terminal_ids']:
                warnings.append({'type': 'route_uses_net_labels', 'net_id': nid,
                                 'terminal_ids': route['label_only_terminal_ids']})
            if not tids:
                warnings.append({'type': 'net_without_drawable_endpoint', 'net_id': nid})
            routes.append(route)
        for pid, memberships in pin_nets.items():
            if len(memberships) > 1:
                warnings.append({'type': 'same_pin_in_multiple_nets', 'pin_id': pid,
                                 'net_ids': sorted(memberships)})
        if source_layout:
            colors = {r['net_id']: r['color'] for r in routes}
            for crossing in geometry.get('crossings', []):
                raw = _coordinates(crossing.get('point'), 2)
                parts = crossing.get('partitions', [])
                if raw is None or len(parts) < 2 or any(p.get('net_id') not in nets for p in parts):
                    raise ValueError('原始跨线引用无效')
                center = point(raw)
                over = parts[-1]
                canvas.circle(center, 4, 'white', 'white')
                for target in over['directions']:
                    target = point(target)
                    distance = math.dist(center, target)
                    if distance:
                        end = tuple(center[k]+(target[k]-center[k])*min(1., 7/distance) for k in (0, 1))
                        canvas.line([center, end], colors[over['net_id']])
                record = {'point': list(center), 'electrically_connected': False,
                          'source_node_id': crossing.get('source_node_id'),
                          'physical_net_ids': [p['physical_net_id'] for p in parts],
                          'other_net_ids': sorted({p['net_id'] for p in parts})}
                next(r for r in routes if r['net_id'] == over['net_id'])['crossings'].append(record)
        for tid, anchor in terminal_anchors.items():
            if tid not in used:
                canvas.circle(anchor, 4, '#dc2626')
                canvas.text((anchor[0]+6, anchor[1]-5), 'OPEN '+tid, 9, '#dc2626')
        for cid, component in components.items():
            if cid in display_boxes:
                self._symbol(canvas, component, display_boxes[cid], terminal_anchors, terminals,
                             block_names=block_names.get(cid, set()))
        for route in internal_pad_routes:
            canvas.line(route['paths'][0],route['color'])
        for port in data.get('external_ports', []):
            tid=port['terminal_id'];anchor=terminal_anchors.get(tid)
            if tid not in terminals or terminals[tid].get('net_id')!=port['net_id']:
                raise ValueError('端口引用与网络成员不一致')
            if not anchor: continue
            if port['kind']=='closed_external_port':
                canvas.rect((anchor[0]-4,anchor[1]-4,anchor[0]+4,anchor[1]+4))
            elif port['kind']=='ground_reference' and not terminals[tid].get('component_id'):
                x,y=anchor
                for offset,half in ((0,12),(5,8),(10,4)):
                    canvas.line([(x-half,y+offset),(x+half,y+offset)])
        # 每个检测连接点绘制一次，使用检测位置的同一坐标变换，不吸附到分叉。
        # 电气汇合关系仍来自 nets.members，拓扑分叉不会自动增加显示黑点。
        junctions = [{**j, 'point': list(point(j['source_point']))} for j in detected_junctions]
        for junction in junctions:
            canvas.circle(junction['point'], self.junction_radius, '#000000', '#000000')
        # 最后绘制网名，左侧文字向外对齐，避免被随后绘制的芯片白底遮掉一半。
        for label_point, nid, color, align in net_labels:
            canvas.text(label_point, nid, 9, color, align)
        label_layout = []
        for label in annotations.values():
            # 重绘保留原文相对于真实线端的位置；接触锚点与骨架线尾略有偏移时平移补偿。
            # 这只是显示位置，不把文字框当接触点，不将同名标签的网络自动合并。
            tid = label['terminal_id']
            original = _coordinates(label.get('original_terminal_point'), 2) or _coordinates(terminals[tid].get('point'), 2)
            anchor = terminal_anchors.get(tid)
            offset = (anchor[0]-point(original)[0], anchor[1]-point(original)[1]) if anchor and original else (0, 0)
            content = str(label['text'])
            members = [m for m in label.get('source_text_members',[]) if _coordinates(m.get('bbox'),4)] or [label]
            first_box = _coordinates(members[0]['bbox'],4)
            first_bottom = point((first_box[0],first_box[3]))[1]+offset[1]
            block_shift = 0
            if anchor and point((first_box[0],first_box[1]))[1]+offset[1] <= anchor[1] <= first_bottom:
                block_shift = anchor[1]-8-first_bottom
            display_lines = []
            for member in members:
                bbox = _coordinates(member.get('bbox'), 4)
                if bbox is None:
                    continue
                tx, ty = point((bbox[0], bbox[3]))
                tx, ty = tx+offset[0], ty+offset[1]+block_shift
                size = max(11, min(20, round((bbox[3]-bbox[1])*factor*0.65)))
                line_text = str(member.get('text', content))
                canvas.text((tx, ty), line_text, size, '#0f172a')
                display_lines.append(dict(text=line_text, display_point=[tx,ty]))
            label_layout.append({'annotation_id': label['id'], 'terminal_id': tid,
                                 'net_id': label['net_id'], 'text': content,
                                 'display_point': display_lines[0]['display_point'], 'display_lines': display_lines})
        # 无接触点的引脚与无法定位的器件单列，避免在芯片边缘虚构编号及坐标。
        rows = [f"UNLOCATED  {p['component_id']}  pin={p['number'] if p['number'] is not None else '?'} "
                f"{p['name'] or '?'}  ({p['status']})" for p in missing]
        rows += [f"NO BBOX  {cid}  {c.get('category')}" for cid, c in components.items()
                 if cid not in display_boxes]
        rows += [f"NO DRAWABLE ENDPOINT  {r['net_id']} ({r['status']})" for r in routes
                 if not r['terminal_ids']]
        canvas.height += 38 + 17*len(rows)
        canvas.text((20, height+8), f'{len(components)} components | {len(nets)} nets | '
                    f'{len(missing)} unlocated pins | {len(warnings)} review warnings', 12, '#475569')
        for row, text in enumerate(rows):
            canvas.text((20, height+30+17*row), text, 11, '#b91c1c')
        # 先完成原布局与布线，再调整输出视口；不能通过缩小布局重新推断任何电气关系。
        canvas.compact(padding=self.canvas_padding, output_scale=self.output_scale)
        audit = {'schema_version': 'netlist_visualization.v1',
                 'input_schema': data['schema_version'], 'source_image_used': False,
                 'connection_source': 'nets.members', 'layout_scale': factor,
                 'wire_layout_source': 'wire_geometry' if source_layout else 'membership_router',
                 'source_origin': lo,
                 'physical_wire_nets': len(physical_groups) if source_layout else len(nets),
                 'components': len(components), 'nets': len(nets), 'terminals': len(terminals),
                 'unassigned_terminal_ids': [tid for tid, t in terminals.items()
                                             if t.get('component_id') is None],
                 'unlocated_pins': missing, 'routes': routes, 'warnings': warnings,
                 'terminal_annotations': label_layout,
                 'junctions': junctions,
                 'junction_source': 'detected_line_connection_objects',
                 'detected_junction_count': len(detected_junctions)+len(junction_warnings),
                 'drawn_junction_count': len(junctions),
                 'junction_style': {'color': '#000000', 'fill': '#000000',
                                    'radius_px_before_scale': self.junction_radius},
                 'canvas': {'view_box': list(canvas.viewport),
                            'output_scale': self.output_scale,
                            'width_px': canvas.pixel_size[0], 'height_px': canvas.pixel_size[1],
                            'padding_px_before_scale': self.canvas_padding,
                            'audit_coordinates': 'layout_before_viewport_and_output_scale'},
                 'limitations': [('导线按原始坐标绘制，器件符号仍使用类别示意画法' if source_layout
                                  else '原始导线路径未保存在正式网表，图中路线为显示重规划'),
                                 '同网标签表达相连；布线失败不补造电气连接',
                                 '缺失器件或引脚只能显示网表已有结果，不能恢复上游遗漏']}
        return canvas, audit

    @staticmethod
    def _symbol(canvas, component, box, anchors, terminals, block_names=()):
        """按已确定类别绘制符号；无法确认的类别用带类别名的矩形表示。"""
        x1, y1, x2, y2 = box
        cx, cy = (x1+x2)/2, (y1+y2)/2
        category = component.get('category', 'unknown')
        contacts = [(tid, a) for tid, a in anchors.items()
                    if terminals[tid].get('component_id') == component['id']]
        # 元件朝向仅用于显示；优先已有接触点，缺少两个接触点时取框的长轴。
        horizontal = x2-x1 >= y2-y1
        if len(contacts) >= 2:
            xs, ys = zip(*(a for _, a in contacts))
            horizontal = max(xs)-min(xs) >= max(ys)-min(ys)
        def oriented(u, v):
            return (cx+u, cy+v) if horizontal else (cx+v, cy+u)
        if category == 'chip':
            canvas.rect(box, fill='#f8fafc')
            model = (component.get('chip_model') or {}).get('primary_model') or 'UNKNOWN MODEL'
            # 型号过长时分行显示，不删改型号字符串。
            span = max(8, int((x2-x1)/8))
            chunks = [model[i:i+span] for i in range(0, len(model), span)]
            for i, chunk in enumerate(chunks):
                canvas.text((cx, cy+(i-(len(chunks)-1)/2)*16), chunk, 13, anchor='middle')
            for pin in component.get('pins', []):
                label = ('PAD '+(pin.get('name') or 'GND')) if pin.get('role') in {
                    'thermal_pad','die_pad','unnumbered_ground_pad'} else f"{pin['number'] if pin.get('number') is not None else '?'} {pin.get('name') or '?'}"
                for contact in pin.get('contacts', []):
                    a = anchors.get(contact.get('terminal_id'))
                    if not a:
                        continue
                    if pin.get('role') in {'thermal_pad','die_pad'} and x1<a[0]<x2 and y1<a[1]<y2:
                        canvas.text((a[0],a[1]-7),label,10,'#111827','middle')
                        continue
                    side = min(range(4), key=lambda k: (abs(a[0]-x1), abs(a[0]-x2),
                                                       abs(a[1]-y1), abs(a[1]-y2))[k])
                    if a[0]<x1 or a[0]>x2 or a[1]<y1 or a[1]>y2:
                        # The official compact netlist keeps the authoritative
                        # contact coordinates, rather than assignment debug
                        # metadata. Connect this assigned port to its own body
                        # with one display stem; never change net membership.
                        boundary=((x1,a[1]),(x2,a[1]),(a[0],y1),(a[0],y2))[side]
                        canvas.line([boundary,a])
                    positions = ((x1+7, a[1]+4, 'start'), (x2-7, a[1]+4, 'end'),
                                 (a[0], y1+16, 'middle'), (a[0], y2-9, 'middle'))
                    tx, ty, align = positions[side]
                    canvas.text((tx, ty), label, 10, '#111827', align)
        elif category == 'ground':
            for _, a in contacts:
                canvas.line([a, (cx, cy-6)])
            for offset, half in ((-6, 15), (0, 10), (6, 5)):
                canvas.line([(cx-half, cy+offset), (cx+half, cy+offset)])
        elif category in (SYMBOL_ENDPOINT_CATEGORIES | {'arrow'}):
            for _, a in contacts:
                canvas.line([a, (cx, cy)])
            if category in CIRCLE_CATEGORIES:
                canvas.circle((cx, cy), max(4, min(x2-x1, y2-y1)/2))
            elif category in SYMBOL_ENDPOINT_CATEGORIES:
                canvas.line([(x1, cy), (x2, cy)])
            else:
                # 箭头朝向只从接触位置确定，不赋予电流方向或输入输出语义。
                sign = 1 if not contacts or contacts[0][1][0] < cx else -1
                canvas.line([(cx-sign*7, cy-6), (cx+sign*7, cy), (cx-sign*7, cy+6)])
        else:
            extent = min(32, max(12, (x2-x1 if horizontal else y2-y1)/2))
            for _, a in contacts:
                u = (a[0]-cx) if horizontal else (a[1]-cy)
                canvas.line([a, oriented(-extent if u < 0 else extent, 0)])
            if category == 'capacitor':
                canvas.line([oriented(-extent, 0), oriented(-4, 0)])
                canvas.line([oriented(4, 0), oriented(extent, 0)])
                for u in (-4, 4):
                    canvas.line([oriented(u, -13), oriented(u, 13)], width=3)
            elif category == 'resistor':
                canvas.line([oriented(-extent, 0), oriented(-extent+5, 0)])
                canvas.line([oriented(extent-5, 0), oriented(extent, 0)])
                canvas.line([oriented(-extent+5, -6), oriented(extent-5, -6),
                             oriented(extent-5, 6), oriented(-extent+5, 6),
                             oriented(-extent+5, -6)])
            elif category == 'inductor':
                points = [oriented(-extent+2*extent*i/48, -8*abs(math.sin(i*math.pi/12)))
                          for i in range(49)]
                canvas.line(points)
            elif category in ('diode', 'zener_diode', 'LED'):
                # 极性没有在精简网表中可靠表示，不能把显示方向冒充真实阳极/阴极。
                # 采用中性占位符而不是随意画一个带方向的二极管符号。
                canvas.rect((cx-18, cy-10, cx+18, cy+10))
                canvas.text((cx, cy+4), 'D ?', 11, anchor='middle')
                canvas.text((cx, y2+16), 'polarity unspecified', 9, '#b91c1c', 'middle')
            elif category == 'motor':
                canvas.circle((cx, cy), 16)
                canvas.text((cx, cy+5), 'M', 14, anchor='middle')
            else:
                canvas.rect((cx-22, cy-12, cx+22, cy+12))
                canvas.text((cx, cy+4), category, 10, anchor='middle')
        attributes = [str(a['content']) for a in component.get('text_attributes', [])
                      if a.get('content') not in (None, '')
                      and not (a.get('role') == 'terminal_name' and a['content'] in block_names)]
        # 内部 Cxxxx 是追踪标识，不伪装成原图位号 R1/C1/U1。
        if category == 'chip':
            canvas.text((cx, y1-10), component['id'], 10, '#64748b', 'middle')
        elif attributes or not block_names:
            label = ' / '.join(dict.fromkeys(attributes)) or category
            # 标签每行最多 28 字符，保留全文；右侧 240px 留白适配默认 12px 字号。
            lines = [row[i:i+28] for row in label.splitlines() for i in range(0, len(row), 28)]
            for index, line in enumerate(lines):
                canvas.text((x2+8, cy-4+index*15), line, 12)
            canvas.text((x2+8, cy+12+15*(len(lines)-1)), component['id'], 9, '#64748b')
        else:
            canvas.text((x2+8, cy+12), component['id'], 9, '#64748b')

    def render(self, netlist_path, output_dir=None, png=True):
        """只读输入网表；输出目录默认是本图的 netlist_visualization 子目录。"""
        path = Path(netlist_path)
        data = json.loads(path.read_text(encoding='utf-8'))
        canvas, audit = self.build(data)
        root = Path(output_dir) if output_dir is not None else path.parent/'netlist_visualization'
        root.mkdir(parents=True, exist_ok=True)
        svg_path = root/'new_netlist_schematic.svg'
        _atomic_text(svg_path, canvas.svg())
        outputs = {'svg': str(svg_path)}
        if png:
            png_path = root/'new_netlist_schematic.png'
            # 原子替换 PNG，避免中断后误把不完整图片当作当前结果。
            with tempfile.NamedTemporaryFile(dir=root, suffix='.png', delete=False) as stream:
                temp = Path(stream.name)
            try:
                canvas.png(temp)
                os.replace(temp, png_path)
                outputs['png'] = str(png_path)
            finally:
                if temp.exists():
                    temp.unlink()
        audit['input_netlist'] = str(path)
        audit['outputs'] = dict(outputs)
        audit_path = root/'visualization_debug.json'
        _atomic_text(audit_path, json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
        outputs['debug'] = str(audit_path)
        return outputs


class _Router:
    """栅格 A* 将本网络端点接入已有树，禁止跨网络共线或分叉点合并。

    该算法只生成显示路径，不计算新的网络成员。端点离器件很近或通道
    被占满时允许失败，交由同网标签明确表达已知连接，避免错误短接。
    """

    def __init__(self, width, height, step, boxes):
        self.step = step
        self.nx, self.ny = math.ceil(width/step), math.ceil(height/step)
        self.blocked, self.owners, self.reserved, self.edges = set(), {}, {}, {}
        for x1, y1, x2, y2 in boxes:
            for x in range(max(0, math.floor((x1-5)/step)), min(self.nx, math.ceil((x2+5)/step)+1)):
                for y in range(max(0, math.floor((y1-5)/step)), min(self.ny, math.ceil((y2+5)/step)+1)):
                    self.blocked.add((x, y))

    def cell(self, point):
        return tuple(round(value/self.step) for value in point)

    def position(self, cell):
        return tuple(value*self.step for value in cell)

    def reserve_endpoints(self, nid, cells):
        for cell in cells:
            self.reserved.setdefault(cell, set()).add(nid)

    def reserve_polyline(self, nid, points):
        for a, b in zip(points, points[1:]):
            # 按半格间距采样显示短线，把实际锚点与布线格点之间的路线也纳入避让。
            count = max(1, math.ceil(math.dist(a, b)/(self.step/2)))
            self.reserve_endpoints(nid, [self.cell(tuple(a[k]+(b[k]-a[k])*i/count
                                                       for k in (0, 1)))
                                         for i in range(count+1)])

    def occupy(self, path, nid):
        for cell in path:
            self.owners.setdefault(cell, set()).add(nid)
        for a, b in zip(path, path[1:]):
            self.edges.setdefault(a, {}).setdefault(nid, set()).add(b)
            self.edges.setdefault(b, {}).setdefault(nid, set()).add(a)

    def _foreign_axis(self, cell, nid):
        """仅单条异网直线允许跨越；异网端点、拐点、交点均不得接入。"""
        foreign = self.owners.get(cell, set())-{nid}
        if len(foreign) != 1 or cell in self.reserved:
            return None
        neighbors = self.edges.get(cell, {}).get(next(iter(foreign)), set())
        if len(neighbors) != 2:
            return None
        a, b = neighbors
        if a[0] == cell[0] == b[0]:
            return 'vertical'
        if a[1] == cell[1] == b[1]:
            return 'horizontal'
        return None

    def crossings(self, path, nid):
        return [(cell, (path[i+1][0]-cell[0], path[i+1][1]-cell[1]))
                for i, cell in enumerate(path[1:-1], 1)
                if self.owners.get(cell, set())-{nid}]

    def connect(self, start, tree, nid):
        if (start in self.blocked or self.owners.get(start, set())-{nid}
                or self.reserved.get(start, {nid}) != {nid}):
            return None
        if not tree or start in tree:
            return [start]
        # 到树包围盒的曼哈顿距离是可采纳下界，避免逐点扫描树导致平方开销。
        xs, ys = zip(*tree)
        bounds = min(xs), min(ys), max(xs), max(ys)
        def heuristic(cell):
            x, y = cell
            return max(bounds[0]-x, 0, x-bounds[2]) + max(bounds[1]-y, 0, y-bounds[3])
        queue, cost, parent = [(heuristic(start), 0, start)], {start: 0}, {}
        # 最多访问画布格点数，不依赖无界搜索或外部求解器。
        while queue:
            _, distance, cell = heapq.heappop(queue)
            if distance != cost[cell]:
                continue
            if cell in tree:
                path = [cell]
                while cell != start:
                    cell = parent[cell]
                    path.append(cell)
                return list(reversed(path))
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                nxt = cell[0]+dx, cell[1]+dy
                if not (1 <= nxt[0] < self.nx-1 and 7 <= nxt[1] < self.ny-1):
                    continue
                if nxt in self.blocked:
                    continue
                if self.reserved.get(nxt, {nid}) != {nid}:
                    continue
                current_foreign = self.owners.get(cell, set())-{nid}
                if current_foreign:
                    # 跨线点只能沿进入方向直行，防止在异网导线上拐弯或形成 T 接。
                    previous = parent[cell]
                    if (dx, dy) != (cell[0]-previous[0], cell[1]-previous[1]):
                        continue
                foreign = self.owners.get(nxt, set())-{nid}
                if foreign:
                    axis = self._foreign_axis(nxt, nid)
                    if axis is None or (axis == 'horizontal' and dy == 0) or (axis == 'vertical' and dx == 0):
                        continue
                # 跨线增加 8 格代价，优先绕开；无法绕开时使用留白跨线符号。
                candidate = distance+1+(8 if foreign else 0)
                if candidate < cost.get(nxt, math.inf):
                    cost[nxt], parent[nxt] = candidate, cell
                    heapq.heappush(queue, (candidate+heuristic(nxt), candidate, nxt))
        return None


def visualize_netlist(netlist_path, output_dir=None, **kwargs):
    """供生成流程调用的轻量入口，不加载 OCR、检测模型或 GPU。"""
    png = kwargs.pop('png', True)
    return NetlistVisualizer(**kwargs).render(netlist_path, output_dir, png=png)


def main():
    parser = argparse.ArgumentParser(description='从 new_netlist.json 在白底画布独立重绘电路图')
    parser.add_argument('netlist', type=Path, help='正式 new_netlist.v2 JSON 文件')
    parser.add_argument('--output-dir', type=Path, help='默认输出到本图 netlist_visualization 目录')
    parser.add_argument('--scale', type=float, default=3.0, help='源坐标放大倍数，默认 3')
    parser.add_argument('--grid-px', type=int, default=12, help='显示布线栅格间距，单位像素，默认 12')
    parser.add_argument('--output-scale', type=float, default=0.75, help='布线后统一输出倍率，范围 (0,1]，默认 0.75')
    parser.add_argument('--canvas-padding-px', type=int, default=24, help='内容边缘留白，缩放前像素，默认 24')
    parser.add_argument('--junction-radius-px', type=float, default=6, help='黑色实心连接点半径，缩放前像素，默认 6')
    parser.add_argument('--svg-only', action='store_true', help='只生成 SVG，无需 Pillow')
    args = parser.parse_args()
    print(json.dumps(visualize_netlist(args.netlist, args.output_dir, scale=args.scale,
                                      grid_px=args.grid_px, output_scale=args.output_scale,
                                      canvas_padding_px=args.canvas_padding_px,
                                      junction_radius_px=args.junction_radius_px, png=not args.svg_only),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
