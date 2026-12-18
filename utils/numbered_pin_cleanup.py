"""保留脚号清理外扩区中经原图与冻结导线图共同证实的真实引线。"""


def number_frame_cleanup_region(source_ink, bbox, frame_padding_px):
    """返回原清理范围及原图框边证据；坐标和外扩量均为原图像素。

    OCR框不能证明框外存在矩形边。只有四条边均位于OCR框外、各自墨迹
    覆盖至少75%时才记录编号外框，防止将其边线当作待保留引线。清理范围
    保持既有取值，真实引线由独立的双重像素见证保护，不补线、不修改OCR。
    frame_padding_px是框边搜索半径，调用方按字高限制，默认最多4像素；
    """
    x1, y1, x2, y2 = map(int, bbox)
    padding = max(0, int(frame_padding_px))
    fallback = {'erase_bbox': [x1-padding, y1-padding, x2+padding, y2+padding],
                'padding_px': padding, 'policy': 'expanded_number_cleanup'}
    if source_ink is None or frame_padding_px < 1:
        return fallback
    height, width = source_ink.shape
    radius = int(frame_padding_px)
    candidates = []
    # 四边必须真正包围OCR框，不能把数字0/8自身的闭合笔画当成编号外框，
    # 也不能只凭附近的一条水平引线或芯片竖边认定存在矩形。
    for left in range(max(0, x1-radius), min(width, x1)):
        for right in range(max(0, x2+1), min(width, x2+radius+1)):
            for top in range(max(0, y1-radius), min(height, y1)):
                for bottom in range(max(0, y2+1), min(height, y2+radius+1)):
                    scores = [float(source_ink[top, left:right+1].mean()),
                              float(source_ink[bottom, left:right+1].mean()),
                              float(source_ink[top:bottom+1, left].mean()),
                              float(source_ink[top:bottom+1, right].mean())]
                    if min(scores) >= .75:
                        candidates.append((sum(scores), -(right-left)*(bottom-top),
                                           [left, top, right, bottom], scores))
    if not candidates:
        return fallback
    _, _, frame, scores = max(candidates)
    # 保持既有清理范围；框边透明化仍由后续编号框处理负责。
    return {**fallback, 'observed_frame_bbox': frame, 'frame_edge_support': scores}


def preserve_number_padding_lead(masked_ink, source_ink, pair, chip_bbox, region, texts, text_padding_px):
    """返回可保留的真实像素坐标及证据，不生成空白区连线。

    只处理OCR核心及普通文字抗锯齿边缘以外、编号额外外扩区内的引线。
    线必须在原图和清理前导线图中同时连续，沿已绑定引脚侧别抵达芯片边；
    外侧还须有至少3像素直线，或6像素垂直转角臂作为独立见证。中段线宽
    最多3像素；框边、多个分离支持行、其他OCR区和不足9像素的短笔画均不保护。
    这些像素随后仍受器件/未知符号保护掩膜限制，不改变名称或编号。
    """
    if source_ink is None or masked_ink is None or region.get('observed_frame_bbox'):
        return [], None
    side = {'top': 'up', 'bottom': 'down'}.get(pair.get('side'), pair.get('side'))
    if side not in {'left', 'right', 'up', 'down'} or not chip_bbox:
        return [], None
    box = list(map(int, pair['pin_no_bbox']))
    padding = region['padding_px']
    ordinary = max(0, int(text_padding_px))
    if padding <= ordinary:
        return [], None
    horizontal = side in {'left', 'right'}
    axis, tangent = (0, 1) if horizontal else (1, 0)
    inward = 1 if side in {'left', 'up'} else -1
    edge = int(chip_bbox[axis if inward == 1 else axis+2])
    outer = box[axis]-padding-1 if inward == 1 else box[axis+2]+padding+1
    if (edge-outer)*inward < 8:
        return [], None
    height, width = source_ink.shape
    risks = [list(map(int, t.get('coord', t.get('bbox')))) for t in texts or []
             if t.get('coord', t.get('bbox'))]

    def point(a, b):
        return (a, b) if horizontal else (b, a)

    def observed(a, b, check_text=True):
        x, y = point(a, b)
        if not (0 <= x < width and 0 <= y < height and source_ink[y, x] and masked_ink[y, x]):
            return False
        return not check_text or not any(q[0]-ordinary <= x <= q[2]+ordinary
                                         and q[1]-ordinary <= y <= q[3]+ordinary for q in risks)

    accepted = []
    for row in range(max(0, box[tangent]-padding), min(height if horizontal else width, box[tangent+2]+padding+1)):
        if box[tangent]-ordinary <= row <= box[tangent+2]+ordinary:
            continue
        run = list(range(outer, edge+inward, inward))
        if not all(observed(a, row) for a in run):
            continue
        # 在线段中部测量实际垂直墨迹宽度，避开转角和芯片边框本身。
        narrow = True
        for a in run[len(run)//3:max(len(run)//3+1, 2*len(run)//3)]:
            low = high = row
            while row-low < 3 and observed(a, low-1, False):
                low -= 1
            while high-row < 3 and observed(a, high+1, False):
                high += 1
            if high-low+1 > 3:
                narrow = False
                break
        if not narrow:
            continue
        straight = all(observed(outer-inward*d, row) for d in range(3))
        elbow = [direction for direction in (-1, 1)
                 if all(observed(outer, row+direction*d) for d in range(7))]
        if not straight and len(elbow) != 1:
            continue
        accepted.append((row, run, 'straight_external_ink' if straight else 'observed_external_elbow'))
    if not accepted or any(b[0] != a[0]+1 for a, b in zip(accepted, accepted[1:])) or len(accepted) > 3:
        return [], None
    points = [point(a, row) for row, run, _ in accepted for a in run]
    return points, {'pin_no': pair.get('pin_no'), 'side': side, 'source_bbox': box,
                    'row_band': [accepted[0][0], accepted[-1][0]],
                    'outer_point': list(point(outer, accepted[0][0])),
                    'chip_edge_point': list(point(edge, accepted[0][0])),
                    'witness': accepted[0][2], 'source': 'frozen_and_original_continuous_ink'}
