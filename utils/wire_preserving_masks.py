"""Build erasure/guard masks while retaining measured narrow terminal leads.

Detection polygons identify symbols, not exact symbol bodies. A straight narrow
ink run crossing a polygon boundary is retained until it reaches a broad glyph
stroke or a real blank. No blank pixel is filled and separate device bodies are
never joined. The same evidence is used by input erasure and skeleton guards.
"""
from __future__ import annotations

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES, CIRCLE_CATEGORIES)


import cv2
import numpy as np
from .drawing_ports import inline_marker


TWO_PIN = {'resistor', 'capacitor', 'inductor', 'diode', 'zener_diode', 'fuse',
           'motor', 'varistor', 'mov'}
TERMINAL_SYMBOLS = SYMBOL_ENDPOINT_CATEGORIES | {'ground'}


def _terminal_side_branches(ink, raw, preserved, decisions):
    """Keep an original bus joining a measured lead inside an oversized box.

    A transverse stroke must continue at least 9 pixels outside the symbol,
    remain within 2 pixels of its measured terminal, and be at most 3 pixels
    thick. This opens existing ink only; device strokes farther inside stay shut.
    """
    result=np.zeros_like(raw)
    for lead in decisions:
        vertical=lead['side'] in ('up','down')
        x,y=lead['start']
        straight=cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_OPEN,
                                 np.ones((1,12) if vertical else (12,1),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(straight,8)
        seeds=np.zeros_like(raw)
        cv2.circle(seeds,(x,y),2,1,-1)
        _,local_labels=cv2.connectedComponents(((seeds>0)&ink).astype(np.uint8),8)
        attached=local_labels[y,x]
        if not attached:continue
        selected=np.unique(labels[(local_labels==attached)&(straight>0)])
        for label in selected[selected>0]:
            xx,yy,ww,hh,_=stats[label]
            if (hh if vertical else ww)>3:continue
            stroke=labels==label
            if np.count_nonzero(stroke & (raw==0))<9:continue
            # Only the terminal collar is eligible, even for a long bus.
            normal=np.indices(raw.shape)[0 if vertical else 1]
            collar=np.abs(normal-(y if vertical else x))<=2
            result[stroke & collar]=255
            lead['terminal_bus_witness']=dict(source='continuous_original_terminal_side_branch',
                                              point=[int(x),int(y)],outside_ink_pixels=int(np.count_nonzero(stroke & (raw==0))))
            # A real bus widens the perpendicular stroke at the junction and
            # splits _thin_runs into two pieces. Retain its continuous normal
            # stem as well so the device contact ends at the glyph, rather than
            # at the bus junction. Long straight original ink excludes zigzags;
            # the 12px collar cannot open distant device strokes.
            stem=cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_OPEN,
                                 np.ones((12,1) if vertical else (1,12),np.uint8))
            _,stem_labels=cv2.connectedComponents(stem,8)
            stem_id=stem_labels[y,x]
            if stem_id:
                tangent=np.indices(raw.shape)[1 if vertical else 0]
                eligible=(stem_labels==stem_id)&(np.abs(normal-(y if vertical else x))<=12)&(np.abs(tangent-(x if vertical else y))<=1)
                result[eligible]=255
    return result


def component_mask(shape, component):
    mask = np.zeros(shape[:2], np.uint8)
    points = component.get('segmentation', component.get('mask_coords')) or []
    if len(points) >= 3:
        cv2.fillPoly(mask, [np.asarray(points, np.int32)], 255)
    else:
        bbox = component.get('bbox', component.get('bbox_coords'))
        if bbox and len(bbox) == 4:
            cv2.rectangle(mask, tuple(map(int, bbox[:2])), tuple(map(int, bbox[2:])), 255, -1)
    return mask


def _thin_runs(ink, raw, category, bbox, max_width_px=5, exterior_px=24, blocked=None):
    """Return original pixels on narrow, straight runs that cross a mask edge."""
    if category not in TWO_PIN | TERMINAL_SYMBOLS:
        return np.zeros_like(raw), []
    yy, xx = np.where(raw)
    if not len(xx):
        return np.zeros_like(raw), []
    x1, y1, x2, y2 = int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())
    width, height = x2-x1+1, y2-y1+1
    ring_body = np.zeros_like(raw)
    if category in CIRCLE_CATEGORIES:
        # The empty ring is a symbol body. Its curved sides are not straight
        # terminal leads, even when an oversized detection box contains them.
        roi = ((~ink[y1:y2+1, x1:x2+1]).astype(np.uint8)*255)
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        holes = []
        for contour in contours:
            x,y,ww,hh = cv2.boundingRect(contour)
            if (min(ww,hh) >= 2 and cv2.contourArea(contour) >= 3
                    and x > 0 and y > 0 and x+ww < width and y+hh < height):
                holes.append((x,y,ww,hh))
        if holes:
            hx1 = min(x for x,y,ww,hh in holes)+x1-3
            hy1 = min(y for x,y,ww,hh in holes)+y1-3
            hx2 = max(x+ww-1 for x,y,ww,hh in holes)+x1+3
            hy2 = max(y+hh-1 for x,y,ww,hh in holes)+y1+3
            cv2.rectangle(ring_body,(hx1,hy1),(hx2,hy2),255,-1)
    sides = ('left', 'right', 'up', 'down')
    box_width = bbox[2]-bbox[0] if bbox else width
    box_height = bbox[3]-bbox[1] if bbox else height
    if category == 'capacitor' or (category in TWO_PIN and max(box_width,box_height) >= 1.35*min(box_width,box_height)):
        vertical = box_height > box_width
        if category == 'capacitor':
            vertical = not vertical
        sides = ('up', 'down') if vertical else ('left', 'right')
    kept = np.zeros_like(raw)
    records, candidate_pixels, seen = [], [], set()
    h, w = ink.shape
    for side in sides:
        horizontal = side in ('left', 'right')
        edge = {'left': x1, 'right': x2, 'up': y1, 'down': y2}[side]
        direction = -1 if side in ('left', 'up') else 1
        extent = width if horizontal else height
        lower, upper = (y1, y2) if horizontal else (x1, x2)
        # Exclude tangential ends so frame corners cannot masquerade as leads.
        padding = max(2, int((upper-lower+1)*0.15))
        inset = max(1, int(round(extent*0.5)))
        for tangent in range(lower+padding, upper-padding+1):
            samples = []
            for offset in range(-inset, exterior_px+1):
                normal = edge + direction*offset
                x, y = (normal, tangent) if horizontal else (tangent, normal)
                if not (0 <= x < w and 0 <= y < h) or not ink[y, x]:
                    samples.append((offset, [], False))
                    continue
                # Measure the actual contiguous perpendicular ink width.
                a = b = tangent
                limit = h if horizontal else w
                def dark(t):
                    return bool(ink[t, normal] if horizontal else ink[normal, t])
                while a > 0 and tangent-a <= max_width_px and dark(a-1):
                    a -= 1
                while b+1 < limit and b-tangent <= max_width_px and dark(b+1):
                    b += 1
                pixels = [(normal, t) if horizontal else (t, normal) for t in range(a, b+1)]
                samples.append((offset, pixels, b-a+1 <= max_width_px))
            runs, current = [], []
            for sample in samples:
                if sample[2]:
                    current.append(sample)
                else:
                    if current:
                        runs.append(current)
                    current = []
            if current:
                runs.append(current)
            for run in runs:
                exterior_widths = [len(ps) for off,ps,_ in run if 1 <= off <= 8]
                reference_width = min(exterior_widths) if exterior_widths else 2
                lead_width = min(max_width_px, reference_width)
                # Wide shoulders belong to the glyph. Trim them before they
                # create transverse stubs and extra skeleton endpoints.
                while run and len(run[0][1]) > lead_width:
                    run = run[1:]
                if not run:
                    continue
                offsets = [r[0] for r in run]
                if len(run) < 3:
                    continue
                if max(offsets) < 1:
                    # A very oversized mask can contain the whole visible
                    # terminal stub. Require a broad inward glyph attachment;
                    # ground/arrow tips cannot authorize such an opening.
                    preceding = next((s for s in samples if s[0] == min(offsets)-1), None)
                    attached = bool(preceding and preceding[1] and not preceding[2])
                    if category not in (CIRCLE_CATEGORIES | {'capacitor'}) or not attached:
                        continue
                if min(offsets) > 0:
                    continue
                pixels = {p for _, ps, _ in run for p in ps}
                if not any(raw[y,x] for x,y in pixels):
                    continue
                visible = [ps for _, ps, _ in run if any(not ring_body[y,x] for x,y in ps)]
                if category in CIRCLE_CATEGORIES and len(visible) < 3:
                    continue
                if not visible:
                    continue
                signature = (side, tuple(sorted(pixels)))
                if signature in seen:
                    continue
                seen.add(signature)
                first = [p for p in visible[0] if not ring_body[p[1],p[0]]]
                anchor = first[len(first)//2]
                if blocked is not None and blocked[anchor[1],anchor[0]]:
                    continue
                candidate_pixels.append({(x,y) for x,y in pixels if not ring_body[y,x]})
                records.append({'side': side, 'start': list(anchor),
                                'end': list(run[-1][1][len(run[-1][1])//2]),
                                'length_px': len(run), 'max_width_px': max(len(r[1]) for r in run),
                                'source': 'continuous_narrow_original_ink'})
    if category in TWO_PIN or (category in TERMINAL_SYMBOLS and records):
        # A two-terminal symbol has one entry per normal side. Separate short
        # runs near a curved plate/zigzag are glyph strokes, not extra ports.
        if category in TERMINAL_SYMBOLS:
            if category in CIRCLE_CATEGORIES:
                # A circle with real arms on both sides is an inline pin/port
                # glyph. Its through-connection semantics belong to topology;
                # moving just one endpoint would change the existing network.
                for a,b in (('left','right'),('up','down')):
                    axis = 1 if a == 'left' else 0
                    first = [r for r in records if r['side']==a
                             and r['end'][1-axis] < (x1 if a=='left' else y1)]
                    second = [r for r in records if r['side']==b
                              and r['end'][1-axis] > (x2 if b=='right' else y2)]
                    if any(abs(p['start'][axis]-q['start'][axis]) <= max_width_px
                           for p in first for q in second):
                        return np.zeros_like(raw), []
            # Ground, Circle and T-shape have one electrical terminal. A ring
            # arc or nearby OCR stroke cannot compete with the main lead.
            selected = [max(range(len(records)),key=lambda i: records[i]['length_px'])]
        else:
            selected = []
            for side in sides:
                choices = [i for i, record in enumerate(records) if record['side'] == side]
                if choices:
                    selected.append(max(choices, key=lambda i: records[i]['length_px']))
        kept[:] = 0
        for index in selected:
            for x,y in candidate_pixels[index]:
                kept[y,x] = 255
        records = [records[i] for i in selected]
    return kept, records


def _independent_guard_passages(ink, body, guard, chip_guard):
    """放行外扩保护区误遮的独立直线，返回放行掩膜及原图证据。

    输入为原图墨迹、实际器件主体、外扩保护区和芯片保护区；仅检查主体外
    原先连续的水平或竖直线。不要求线路连接当前器件，适用于贴近符号的旁路。
    两侧各至少 9px 已露出直线，线宽最多 3px，遮挡长度最多 24px；这些像素
    阈值沿用既有细线/短局部区尺度，并增加双侧证据以排除符号笔画。短线或
    转角不满足时保持保护；不放行主体、芯片保护区、交叉口或真实空白。
    """
    opening = np.zeros_like(guard)
    records = []
    exterior_px, max_width_px, max_hidden_px = 9, 3, 24
    for horizontal in (True, False):
        kernel = (1, 2*exterior_px+1) if horizontal else (2*exterior_px+1, 1)
        straight = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN,
                                   np.ones(kernel, np.uint8))
        eligible = (straight > 0) & (body == 0) & (chip_guard == 0)
        e = eligible if horizontal else eligible.T
        g = guard if horizontal else guard.T
        original = ink if horizontal else ink.T
        out = opening if horizontal else opening.T
        perpendicular = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN,
            np.ones((12, 1) if horizontal else (1, 12), np.uint8))
        perpendicular = perpendicular if horizontal else perpendicular.T
        for row in np.flatnonzero(np.any(e & (g > 0), axis=1)):
            hidden = np.flatnonzero(e[row] & (g[row] > 0))
            cuts = np.where(np.diff(hidden) > 1)[0]+1
            for run in np.split(hidden, cuts):
                a, b = int(run[0]), int(run[-1])
                if a < exterior_px or b+exterior_px >= e.shape[1] or b-a+1 > max_hidden_px:
                    continue
                if not (np.all(e[row, a-exterior_px:a]) and
                        np.all(g[row, a-exterior_px:a] == 0) and
                        np.all(e[row, b+1:b+1+exterior_px]) and
                        np.all(g[row, b+1:b+1+exterior_px] == 0)):
                    continue
                # 独立垂直长线可能形成交叉口，交给已有交叉证据规则处理。
                if np.any(perpendicular[row, a-2:b+3]):
                    continue
                widths = []
                for col in range(a-1, b+2):
                    width = 1
                    for direction in (-1, 1):
                        for offset in range(1, max_width_px+1):
                            yy = row+direction*offset
                            if not 0 <= yy < original.shape[0] or not original[yy, col]:
                                break
                            width += 1
                    widths.append(width)
                if max(widths) > max_width_px:
                    continue
                out[row, a:b+1] = 255
                records.append({
                    'source': 'continuous_original_independent_straight_wire',
                    'start': [a, int(row)] if horizontal else [int(row), a],
                    'end': [b, int(row)] if horizontal else [int(row), b],
                    'orientation': 'H' if horizontal else 'V',
                    'exterior_px_per_side': exterior_px,
                    'max_width_px': max(widths),
                    'opened_guard_pixels': b-a+1,
                })
    return opening, records


def build_wire_preserving_masks(source_image, components, shape=None,
                               component_margin=0, chip_margin=False):
    """Return body mask, expanded guard, retained ink and auditable decisions."""
    if shape is None:
        if source_image is None:
            raise ValueError('A source image or mask shape is required')
        shape = source_image.shape[:2]
    body = np.zeros(shape[:2], np.uint8)
    guard = np.zeros_like(body)
    chip_guard = np.zeros_like(body)
    leads = np.zeros_like(body)
    ink = None if source_image is None else ((np.min(source_image, axis=2)
            if source_image.ndim == 3 else source_image) < 180)
    records, raw_pixels = [], 0
    for component in components or []:
        if component.get('category', component.get('class_name')) != 'chip':
            continue
        raw = component_mask(shape,component)
        bbox = component.get('bbox',component.get('bbox_coords'))
        margin = max(0,int(component_margin))
        if chip_margin and bbox:
            margin = max(margin,min(8,max(3,int(round(np.hypot(bbox[2]-bbox[0],bbox[3]-bbox[1])*0.025)))))
        expanded = cv2.dilate(raw,np.ones((2*margin+1,2*margin+1),np.uint8)) if margin else raw
        chip_guard = cv2.bitwise_or(chip_guard,expanded)
    for index, component in enumerate(components or []):
        category = component.get('category', component.get('class_name'))
        if category in {'line', 'line_connector'}:
            continue
        raw = component_mask(shape, component)
        bbox = component.get('bbox', component.get('bbox_coords'))
        preserved, decisions = _thin_runs(ink, raw, category, bbox, blocked=chip_guard) if ink is not None else (np.zeros_like(raw), [])
        if ink is not None and category in TWO_PIN and decisions:
            preserved=cv2.bitwise_or(preserved,_terminal_side_branches(ink,raw,preserved,decisions))
        through = inline_marker(source_image, component,components)
        if through:
            for x,y in through['path']:
                preserved[y,x]=255
        effective = raw.copy()
        effective[preserved > 0] = 0
        body = cv2.bitwise_or(body, effective)
        margin = max(0, int(component_margin))
        if chip_margin and category == 'chip' and bbox:
            margin = max(margin, min(8, max(3, int(round(np.hypot(bbox[2]-bbox[0], bbox[3]-bbox[1])*0.025)))))
        expanded = cv2.dilate(raw, np.ones((2*margin+1, 2*margin+1), np.uint8)) if margin else raw
        guard = cv2.bitwise_or(guard, expanded)
        if category == 'chip':
            chip_guard = cv2.bitwise_or(chip_guard, expanded)
        leads = cv2.bitwise_or(leads, preserved)
        raw_pixels += int(np.count_nonzero(raw))
        if decisions:
            records.append({'component_index': index, 'category': category,
                            'bbox': list(bbox) if bbox else None, 'leads': decisions,
                            'retained_inside_mask_pixels': int(np.count_nonzero((raw > 0) & (preserved > 0)))})
    # A lead through a different device's actual body cannot open that body.
    leads[body > 0] = 0
    leads[chip_guard > 0] = 0
    # Inflation must not cut the junction immediately outside an entry. Open a
    # collar only outside actual bodies; no source pixels or blank gaps are drawn.
    margin = max(0, int(component_margin))
    guard_opening = cv2.dilate(leads, np.ones((2*margin+1,2*margin+1),np.uint8)) if margin else leads.copy()
    guard_opening[(body > 0) | (chip_guard > 0)] = 0
    guard[guard_opening > 0] = 0
    # A mask collar can reach a bus at the bend of a measured terminal lead.
    # Retain the existing straight source stroke connected to that lead, even
    # when the bend lies farther along the collar than its dilation radius.
    # This only opens guards outside actual bodies; it never draws a wire.
    bus_opening = np.zeros_like(body)
    if ink is not None and margin and np.any(leads):
        seeds = cv2.dilate(leads, np.ones((7,7),np.uint8)) > 0
        for kernel_shape in ((1,12),(12,1)):
            straight = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN,
                                       np.ones(kernel_shape,np.uint8))
            count, labels = cv2.connectedComponents(straight, connectivity=8)
            selected = np.unique(labels[seeds & (straight > 0)])
            selected = selected[selected > 0]
            if not len(selected):continue
            eligible=np.isin(labels,selected) & (body==0) & (chip_guard==0)
            horizontal=kernel_shape[0]==1
            e=eligible if horizontal else eligible.T
            g=guard if horizontal else guard.T
            opening=bus_opening if horizontal else bus_opening.T
            perpendicular=cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_OPEN,
                np.ones((12,1) if horizontal else (1,12),np.uint8))
            perpendicular=perpendicular if horizontal else perpendicular.T
            for row in np.flatnonzero(np.any(e,axis=1)):
                hidden=np.flatnonzero(e[row] & (g[row]>0))
                if not len(hidden):continue
                cuts=np.where(np.diff(hidden)>1)[0]+1
                for run in np.split(hidden,cuts):
                    a,b=int(run[0]),int(run[-1])
                    # Only a collar-created interruption between two already
                    # exposed parts of the same measured stroke may be opened.
                    # A glyph shoulder or an arm ending at a body stays closed.
                    if a<3 or b+3>=e.shape[1] or b-a+1>24:continue
                    # Opening a collar beside an independent perpendicular
                    # stroke can introduce a new crossover/junction decision.
                    # Leave such intersections to explicit crossing evidence.
                    if np.any(perpendicular[row,a-2:b+3]):continue
                    if (np.all(e[row,a-3:a]) and np.all(g[row,a-3:a]==0)
                            and np.all(e[row,b+1:b+4]) and np.all(g[row,b+1:b+4]==0)):
                        opening[row,a:b+1]=255
        bus_opening[(body > 0) | (chip_guard > 0)] = 0
        guard[bus_opening > 0] = 0
    independent_opening = np.zeros_like(body)
    independent_records = []
    if ink is not None and margin:
        independent_opening, independent_records = _independent_guard_passages(
            ink, body, guard, chip_guard)
        guard[independent_opening > 0] = 0
    # Keep the assignment evidence consistent with the pixels that survived
    # overlapping bodies and the chip guard, rather than exposing blocked ports.
    for record in records:
        record['leads'] = [lead for lead in record['leads']
                           if leads[lead['start'][1], lead['start'][0]]]
        raw = component_mask(shape, components[record['component_index']])
        record['retained_inside_mask_pixels'] = int(np.count_nonzero((raw > 0) & (leads > 0)))
    records = [record for record in records if record['leads']]
    return body, guard, leads, {'source': 'original_image_boundary_runs',
        'raw_mask_pixels_sum': raw_pixels, 'retained_ink_pixels': int(np.count_nonzero(leads)),
        'measured_lead_bus_guard_opening_pixels': int(np.count_nonzero(bus_opening)),
        'independent_wire_guard_opening_pixels': int(np.count_nonzero(independent_opening)),
        'independent_wire_guard_passages': independent_records,
        'component_leads': records,
        'inline_markers': [p for c in components or [] if (p := inline_marker(source_image,c,components))]}
