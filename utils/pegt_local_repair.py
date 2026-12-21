"""冻结上游输入下的局部墨迹修复：生成 EE/EB/PB/PP 候选并约束选择。

仅恢复原图可达路径，不跨真正空白，不修改器件类别或引脚语义。
接触入口从原图外侧线迹生成，文字框不能充当导通证据。
"""

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES)

from dataclasses import asdict, dataclass
import heapq
from math import hypot
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from .wire_preserving_masks import build_wire_preserving_masks


@dataclass(frozen=True)
class RepairConfig:
    # 距离单位均为原图 px；32px 覆盖本批短断裂，避免跨远处线路。
    radius_px: int = 32
    # 器件外侧至少连续 4px 线迹才形成入口；加大更保守但会漏极短线。
    entry_run_px: int = 4
    # 入口横向最多 5px，防止把框边、地符号横条当作垂直引线。
    entry_width_px: int = 5
    # A* 仅在候选周围 5px 走廊搜索，最多展开 6000 点，不做整图寻路。
    roi_padding_px: int = 5
    max_search_nodes: int = 6000
    # 每图最多保留 160 个已验证候选，限制求解规模；触顶时记录审计标记。
    max_candidates: int = 160
    # 仅接受已证明最优的候选选择；超时保留原图，不强连。
    solve_seconds: float = 0.75
    # 最优方案与禁用候选后的竞争方案至少相差该整数分才提交。
    ambiguity_margin: int = 20


def source_ink(image):
    """保留抗锯齿和深色彩线；180 是深色通道阈值，不进行模糊抹掉细线。"""
    signal = np.min(image, axis=2) if image.ndim == 3 else image
    return (signal < 180).astype(np.uint8)


def raster_mask(shape, components, source_image=None):
    if source_image is not None:
        return (build_wire_preserving_masks(source_image, components, shape=shape)[0] > 0).astype(np.uint8)
    result = np.zeros(shape, np.uint8)
    for c in components:
        if c.get('category') in {'line', 'line_connector'}:
            continue
        polygon = c.get('segmentation') or []
        if len(polygon) >= 3:
            cv2.fillPoly(result, [np.asarray(polygon, np.int32)], 1)
        else:
            x1, y1, x2, y2 = map(int, c['bbox'])
            cv2.rectangle(result, (x1, y1), (x2, y2), 1, -1)
    return result


def ink_path(ink, start, end, forbidden=None, config=None):
    """在局部原图墨迹上做 8 邻域 A*；没有连续路径返回 None，不跨空白。

    允许起止点在 1px 内吸附原图墨迹，容忍细化坐标误差；记录真实路径。
    路径长度限制为直距 1.6 倍加 6px，允许直角，不允许绕文字/框长距离。
    """
    cfg = config or RepairConfig()
    h, w = ink.shape
    start = tuple(int(round(v)) for v in start)
    end = tuple(int(round(v)) for v in end)
    pad = cfg.roi_padding_px
    x1, x2 = max(0, min(start[0], end[0])-pad), min(w-1, max(start[0], end[0])+pad)
    y1, y2 = max(0, min(start[1], end[1])-pad), min(h-1, max(start[1], end[1])+pad)
    limit = hypot(end[0]-start[0], end[1]-start[1])*1.6 + 6

    def allowed(p):
        x, y = p
        return x1 <= x <= x2 and y1 <= y <= y2 and ink[y, x] and (forbidden is None or not forbidden[y, x])

    def snap(p):
        options = [(hypot(dx, dy), (p[0]+dx, p[1]+dy))
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1) if allowed((p[0]+dx, p[1]+dy))]
        return min(options)[1] if options else None

    a, b = snap(start), snap(end)
    if a is None or b is None:
        return None
    queue = [(hypot(a[0]-b[0], a[1]-b[1]), 0.0, a)]
    costs, parent = {a: 0.0}, {}
    visited = 0
    while queue and visited < cfg.max_search_nodes:
        _, cost, p = heapq.heappop(queue)
        if cost > costs[p]+1e-9:
            continue
        visited += 1
        if p == b:
            path = [p]
            while p != a:
                p = parent[p]
                path.append(p)
            path.reverse()
            return {'path': path, 'length_px': round(cost, 4), 'expanded_nodes': visited,
                    'snap_start_px': hypot(a[0]-start[0], a[1]-start[1]),
                    'snap_end_px': hypot(b[0]-end[0], b[1]-end[1])}
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            q = p[0]+dx, p[1]+dy
            if not allowed(q):
                continue
            nc = cost + (1.41421356237 if dx and dy else 1.0)
            if nc > limit or nc >= costs.get(q, float('inf')):
                continue
            costs[q], parent[q] = nc, p
            heapq.heappush(queue, (nc+hypot(q[0]-b[0], q[1]-b[1]), nc, q))
    return None


def exterior_witness(image, symbol_box, chip_box, side, coord, run=4, semantic_row_verified=False):
    """共享接触必须有符号外且芯片外的连续法向线迹，框边不能作证据。

    默认至少 4 个中心墨迹采样，且均不落在双方主体内；无足够间隙保守拒绝。
    """
    ink = source_ink(image)
    x1, y1, x2, y2 = map(int, chip_box)
    ax1, ay1, ax2, ay2 = map(int, symbol_box)
    h, w = ink.shape
    if side in ('left', 'right'):
        y = int(round(coord[1]))
        lo, hi = (ax2+1, x1-1) if side == 'left' else (x2+1, ax1-1)
        points = [(x,y) for x in range(lo, hi+1)]
        stem = [(ax1-d,y) if side=='left' else (ax2+d,y) for d in range(1,run+1)]
    else:
        x = int(round(coord[0]))
        lo, hi = (ay2+1, y1-1) if side == 'up' else (y2+1, ay1-1)
        points = [(x,y) for y in range(lo, hi+1)]
        stem = [(x,ay1-d) if side=='up' else (x,ay2+d) for d in range(1,run+1)]
    def narrow_ink(p):
        x,y=p
        if not (0<=x<w and 0<=y<h):
            return False
        # 1px 吸附容忍细化/边界错位；横截面超过 6px 则视为符号/框边风险。
        choices=sorted((abs(dx)+abs(dy),x+dx,y+dy) for dx in (-1,0,1) for dy in (-1,0,1)
                       if 0<=x+dx<w and 0<=y+dy<h and ink[y+dy,x+dx])
        for _,xx,yy in choices:
            tx,ty=(0,1) if side in ('left','right') else (1,0)
            width=1
            for direction in (-1,1):
                for d in range(1,7):
                    qx,qy=xx+tx*d*direction,yy+ty*d*direction
                    if not (0<=qx<w and 0<=qy<h and ink[qy,qx]):
                        break
                    width+=1
            if width<=6:
                return True
        return False
    support = [narrow_ink((x,y)) for x,y in points if 0 <= x < w and 0 <= y < h]
    longest = current = 0
    for yes in support:
        current = current+1 if yes else 0
        longest = max(longest, current)
    stem_support=[narrow_ink((x,y)) for x,y in stem if 0<=x<w and 0<=y<h]
    # 极贴边端口间隙不足 4px 时，间隙全部有墨迹且符号另一侧有独立引线。
    # 不能仅由双方框边的 1px 墨迹通过审核。
    narrow=bool(support) and all(support) and len(stem_support)==run and all(stem_support)
    patch_support=[bool(np.any(ink[max(0,y-1):min(h,y+2),max(0,x-1):min(w,x+2)]))
                   for x,y in points if 0<=x<w and 0<=y<h]
    # 箭头尖端贴边画法：独立外侧线干 + 至多 3px 全部近墨迹间隙。
    # 4px 间隙还要求已有语义行支持，不能把未知地三角接成新芯片脚。
    tip_stem=len(stem_support)==run and all(stem_support)
    tip=tip_stem and bool(patch_support) and (
        (len(patch_support)<=3 and all(patch_support)) or
        (semantic_row_verified and len(patch_support)<=4 and sum(not v for v in patch_support)<=1))
    return {'outside_samples': len(support), 'longest_ink_run_px': longest,
            'external_stem_samples':sum(stem_support),
            'semantic_row_verified':bool(semantic_row_verified),'terminal_tip_rendering':bool(tip),
            'accepted': narrow or tip or (len(support)>=run and longest>=run and np.mean(support)>=0.85)}


def hollow_terminal_witness(image, point):
    """确认边界附近真实空心端子画法，不把检测类别 Circle 本身当证据。

    搜索半径 12px；孔洞直径 3～14px、面积至少 8px²、圆度 >=0.65，
    孔洞中心距接触 <=6px。只供已确认语义行和独立引线共同门控使用。
    """
    ink=source_ink(image)
    x,y=map(lambda v:int(round(v)),point)
    x1,y1=max(0,x-12),max(0,y-12)
    crop=ink[y1:min(ink.shape[0],y+13),x1:min(ink.shape[1],x+13)]
    count,labels,stats,centers=cv2.connectedComponentsWithStats((1-crop).astype(np.uint8),8)
    for i in range(1,count):
        xx,yy,ww,hh,area=stats[i]
        if xx==0 or yy==0 or xx+ww==crop.shape[1] or yy+hh==crop.shape[0]:
            continue
        if not (3<=ww<=14 and 3<=hh<=14 and area>=8):
            continue
        contours,_=cv2.findContours((labels==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        perimeter=cv2.arcLength(contours[0],True)
        circularity=4*np.pi*cv2.contourArea(contours[0])/max(1,perimeter*perimeter)
        if circularity>=0.65 and hypot(centers[i][0]+x1-x,centers[i][1]+y1-y)<=6:
            return True
    return False


class LocalEvidenceRepair:
    """候选验证后用 CP-SAT 选择兼容路径；无法证明无歧义则不修复。"""

    def __init__(self, config=None):
        self.config = config or RepairConfig()

    def _ports(self, ink, components):
        cfg = self.config
        h, w = ink.shape
        body = raster_mask(ink.shape, components, np.where(ink, 0, 255).astype(np.uint8))
        ports = []
        for ci, c in enumerate(components):
            if c.get('category') in {'line', 'line_connector'}:
                continue
            polygon=c.get('segmentation') or []
            if len(polygon)>=3:
                pts=np.asarray(polygon)
                x1,y1=map(int,np.floor(pts.min(axis=0)))
                x2,y2=map(int,np.ceil(pts.max(axis=0)))
            else:
                x1,y1,x2,y2 = map(int, c['bbox'])
            for side, origin, normal, lower, upper in (
                    ('left',x1,(-1,0),y1+3,y2-3), ('right',x2,(1,0),y1+3,y2-3),
                    ('up',y1,(0,-1),x1+3,x2-3), ('down',y2,(0,1),x1+3,x2-3)):
                hits = []
                for t in range(max(0,lower), min(h-1 if normal[0] else w-1,upper)+1):
                    p = (origin,t) if normal[0] else (t,origin)
                    samples=[]
                    for d in range(1, cfg.entry_run_px+1):
                        xx,yy = p[0]+normal[0]*d, p[1]+normal[1]*d
                        samples.append(0 <= xx < w and 0 <= yy < h and ink[yy,xx] and not body[yy,xx])
                    if all(samples):
                        hits.append(t)
                groups=[]
                for t in hits:
                    if not groups or t > groups[-1][-1]+1:
                        groups.append([])
                    groups[-1].append(t)
                for group in groups:
                    if len(group)>cfg.entry_width_px:
                        continue
                    t=group[len(group)//2]
                    point=(origin,t) if normal[0] else (t,origin)
                    if not (0<=point[0]<w and 0<=point[1]<h):
                        continue
                    ports.append({'id':len(ports), 'component_index':ci, 'side':side,
                                  'point':point, 'normal':normal, 'entry_width_px':len(group)})
        return ports

    def refine(self, skeleton, image, components=None, texts=None, exclusions=None, guard_mask=None):
        began=time.monotonic()
        cfg=self.config
        components=components or []
        audit={'config':asdict(cfg), 'candidates':[], 'accepted':[], 'rejected':[],
               'solver':'not_needed', 'ports':[], 'source_mode':'continuous_original_ink'}
        if image is None:
            audit['fallback_reason']='missing_source_image'
            return skeleton.copy(), audit
        ink=source_ink(image)
        cleaned=(skeleton>0).astype(np.uint8)
        # 只隔离 OCR 明确识别为加号、且没有框外延伸的独立小分量。
        # 未识别的加号、短线、闭环等均不按形状自动删除，保留待审。
        removed_noise=[]
        count,noise_labels,stats,_=cv2.connectedComponentsWithStats(cleaned,8)
        for text in texts or []:
            if str(text.get('text','')).strip()!='+':
                continue
            box=text.get('coord',text.get('bbox'))
            if not box:
                continue
            bx1,by1,bx2,by2=map(int,box)
            for i in range(1,count):
                xx,yy,ww,hh,area=stats[i]
                if (area<=50 and ww<=18 and hh<=18 and bx1-1<=xx and by1-1<=yy
                        and xx+ww-1<=bx2+1 and yy+hh-1<=by2+1):
                    cleaned[noise_labels==i]=0
                    removed_noise.append(dict(source_text='+',bbox=[int(xx),int(yy),int(xx+ww-1),int(yy+hh-1)],
                                              pixels=int(area),reason='explicit_isolated_explanatory_symbol'))
        audit['isolated_noise_rejections']=removed_noise
        body_mask=raster_mask(ink.shape, components, image)
        risk=np.zeros_like(ink)
        for region in exclusions or []:
            box=region.get('bbox',region.get('source_bbox'))
            if box:
                x1,y1,x2,y2=map(int,box)
                cv2.rectangle(risk,(x1-1,y1-1),(x2+1,y2+1),1,-1)
        # 文本风险区硬屏蔽；本模块不恢复 OCR 框内的笔画或推断透明化。
        for text in texts or []:
            box=text.get('coord',text.get('bbox'))
            if box:
                cv2.rectangle(risk,tuple(map(int,box[:2])),tuple(map(int,box[2:])),1,-1)
        # 已有三向及以上交汇附近不允许新路径合流，保留 PEGT 的半边分区。
        from .segment_tracer import SegmentTracer
        padded=np.pad(cleaned,1)
        for y,x in np.argwhere(cleaned):
            if SegmentTracer._crossing_number(padded,int(x)+1,int(y)+1)>=3:
                cv2.circle(risk,(int(x),int(y)),3,1,-1)
        base_forbidden=np.maximum(body_mask,risk)
        forbidden=base_forbidden.copy()
        if guard_mask is not None:
            forbidden=np.maximum(forbidden,(guard_mask>0).astype(np.uint8))
        n=cv2.filter2D(cleaned,-1,np.ones((3,3),np.uint8))-cleaned
        endpoints=[(int(x),int(y)) for y,x in np.argwhere((cleaned>0)&(n<=1))]
        _,labels,wire_stats,_=cv2.connectedComponentsWithStats(cleaned,8)
        ports=self._ports(ink,components)
        audit['ports']=ports
        # 同一物理入口的已有线迹只计一个槽，不按分支数扣减容量。
        baseline_slots={}
        anchored_labels=set()
        for p in ports:
            live=False
            wire_labels=set()
            for d in range(1,13):
                xx=p['point'][0]+p['normal'][0]*d;yy=p['point'][1]+p['normal'][1]*d
                if 0<=xx<cleaned.shape[1] and 0<=yy<cleaned.shape[0] and np.any(cleaned[max(0,yy-1):yy+2,max(0,xx-1):xx+2]):
                    live=True
                    for yy2,xx2 in np.argwhere(cleaned[max(0,yy-1):yy+2,max(0,xx-1):xx+2]):
                        label=int(labels[max(0,yy-1)+yy2,max(0,xx-1)+xx2])
                        anchored_labels.add(label)
                        wire_labels.add(label)
                    break
            p['already_present']=live
            p['wire_labels']=sorted(wire_labels)
            if live:
                baseline_slots[p['component_index']]=baseline_slots.get(p['component_index'],0)+1
        two_pin={'resistor','capacitor','inductor','diode','zener_diode','fuse','motor','varistor','mov'}
        audit['component_slot_budgets']={str(i):max(0,(2 if c.get('category') in two_pin else 1)-baseline_slots.get(i,0))
                                        for i,c in enumerate(components)
                                        if c.get('category') in two_pin|SYMBOL_ENDPOINT_CATEGORIES|{'ground','arrow'}}
        candidates=[]
        seen=set()
        destinations=set()

        def offer(kind,a,b,resources,port_ids=()):
            if len(candidates)>=cfg.max_candidates:
                audit['candidate_limit_reached']=True
                return
            a,b=tuple(a),tuple(b)
            if components and kind in ('EE','EB') and not ({int(labels[a[1],a[0]]),int(labels[b[1],b[0]])}&anchored_labels):
                return
            dist=hypot(a[0]-b[0],a[1]-b[1])
            if dist<1 or dist>cfg.radius_px:
                return
            if kind=='PB' and original_four_arm_crossing(ink,b):
                # 清理可能把四向交叉删成两/三向，局部补入第四臂会改变
                # 半边分区。此类接入必须留给交点求解，不能默认为 T 连接。
                audit['rejected'].append({'type':kind,'start':a,'end':b,
                                          'reason':'unresolved_original_four_arm_crossing'})
                return
            sig=tuple(sorted((a,b)))
            if sig in seen:
                return
            seen.add(sig)
            local=forbidden.copy() if port_ids else forbidden
            for pi in port_ids:
                p=ports[pi]
                # 只给已验证入口开放窄法向通道；EE/EB 不得恢复保护带中的框边。
                corridor=np.zeros_like(ink)
                endp=(p['point'][0]+p['normal'][0]*12,p['point'][1]+p['normal'][1]*12)
                cv2.line(corridor,p['point'],endp,1,1)
                local[(corridor>0)&(base_forbidden==0)]=0
                entry=np.zeros_like(ink);cv2.circle(entry,p['point'],1,1,-1)
                local[(entry>0)&(risk==0)]=0
            evidence=ink_path(ink,a,b,local,cfg)
            if evidence is None:
                audit['rejected'].append({'type':kind,'start':a,'end':b,'reason':'no_safe_original_ink_path'})
                return
            # 同一电气连接的相邻像素落点视为一个解释，避免虚假的一像素歧义。
            if kind in ('EE','EB'):
                key=('wire',*sorted((int(labels[a[1],a[0]]),int(labels[b[1],b[0]]))))
            elif kind=='PB':
                key=('port',port_ids[0],int(labels[b[1],b[0]]))
            else:
                key=('ports',*sorted(port_ids))
            if key in destinations:
                return
            path=evidence['path']
            # 新路径应从线尾向外离开，不能反向沿加号等短笔画绕到别的导线。
            # 点积下限 0.25 允许斜线和短拐角，但拒绝回头恢复字形。
            def leaves_endpoint(point,route):
                x,y=point
                previous=point;current=point;walk=[]
                for _ in range(4):
                    xx,yy=current
                    neighbours=[(xx+dx,yy+dy) for dx in (-1,0,1) for dy in (-1,0,1)
                                if (dx or dy) and 0<=xx+dx<cleaned.shape[1] and 0<=yy+dy<cleaned.shape[0]
                                and cleaned[yy+dy,xx+dx] and (xx+dx,yy+dy)!=previous]
                    if len(neighbours)!=1:
                        break
                    previous,current=current,neighbours[0];walk.append(current)
                if not walk:
                    return False
                inward=np.asarray(walk[-1],float)-np.asarray(point,float)
                outward=np.asarray(route[min(3,len(route)-1)],float)-np.asarray(point,float)
                denominator=float(np.linalg.norm(inward)*np.linalg.norm(outward))
                return denominator>0 and float(np.dot(-inward,outward))/denominator>=0.25
            if kind in ('EE','EB') and not leaves_endpoint(a,path):
                audit['rejected'].append({'type':kind,'start':a,'end':b,'reason':'path_turns_back_into_endpoint'})
                return
            if kind=='EE' and not leaves_endpoint(b,list(reversed(path))):
                audit['rejected'].append({'type':kind,'start':a,'end':b,'reason':'path_turns_back_into_endpoint'})
                return
            new=[p for p in path if not cleaned[p[1],p[0]]]
            if not new:
                return
            # 路径主体必须局限在损伤处；不能沿远处现有长线绕行。
            if len(path)>dist*1.6+8:
                return
            value=max(1,200-int(round(evidence['length_px']*2)))
            destinations.add(key)
            candidates.append({'id':len(candidates),'type':kind,'start':a,'end':b,
                               'resources':list(resources),'port_ids':list(port_ids),
                               'new_pixels':len(new),'score':value,**evidence})

        if endpoints:
            tree=cKDTree(endpoints)
            pairs=sorted((hypot(endpoints[i][0]-endpoints[j][0],endpoints[i][1]-endpoints[j][1]),i,j)
                         for i,j in tree.query_pairs(cfg.radius_px))
            for _,i,j in pairs:
                a,b=endpoints[i],endpoints[j]
                if labels[a[1],a[0]]==labels[b[1],b[0]]:
                    continue
                offer('EE',a,b,[f'e:{i}',f'e:{j}'])
            # EB 仅寻找其它骨架分量的最近中部点，避免无目的全图两两搜索。
            pixels=[(int(x),int(y)) for y,x in np.argwhere(cleaned)]
            ptree=cKDTree(pixels)
            for i,a in enumerate(endpoints):
                close=ptree.query_ball_point(a,cfg.radius_px)
                targets=sorted((hypot(pixels[j][0]-a[0],pixels[j][1]-a[1]),pixels[j]) for j in close
                               if labels[pixels[j][1],pixels[j][0]]!=labels[a[1],a[0]]
                               and n[pixels[j][1],pixels[j][0]]==2)
                for _,b in targets[:3]:
                    offer('EB',a,b,[f'e:{i}',f'b:{b}'])
        if ports:
            ptree=cKDTree([p['point'] for p in ports])
            ys,xs=np.where(cleaned)
            pixels=list(zip(xs.tolist(),ys.tolist()))
            stree=cKDTree(pixels) if pixels else None
            for pi,p in enumerate(ports):
                a=p['point']
                for pj in ptree.query_ball_point(a,cfg.radius_px):
                    q=ports[pj]
                    if pj<=pi or q['component_index']==p['component_index']:
                        continue
                    if any(wire_stats[label,cv2.CC_STAT_AREA]>=3
                           for label in set(p['wire_labels'])&set(q['wire_labels'])):
                        # 原骨架已表达该短连接时不移动两个接触，避免重复补线。
                        continue
                    delta=np.asarray(q['point'])-np.asarray(a)
                    norm=float(np.linalg.norm(delta)) or 1
                    if np.dot(delta,p['normal'])/norm<0.8 or np.dot(-delta,q['normal'])/norm<0.8:
                        continue
                    offer('PP',a,q['point'],[f'p:{pi}',f'p:{pj}'],(pi,pj))
                if stree:
                    # “法向 12px 内存在骨架”不等于已生成该器件接触：
                    # 短支线擦除后，主干仍可能靠近入口，但主干中部不是端点。
                    # 只在法向走廊内已有端点时跳过 PB；保留源墨迹、保护区、
                    # 容量与第三支路审核，不能据附近任意主干直接补线。
                    present_endpoint=any(
                        0<hypot(e[0]-a[0],e[1]-a[1])<=12
                        and float(np.dot(np.asarray(e)-np.asarray(a),p['normal']))/
                            max(1,hypot(e[0]-a[0],e[1]-a[1]))>=0.8
                        for e in endpoints)
                    if present_endpoint:
                        continue
                    targets=sorted((hypot(pixels[j][0]-a[0],pixels[j][1]-a[1]),pixels[j])
                                   for j in stree.query_ball_point(a,min(cfg.radius_px,12)))
                    for dist,b in targets[:3]:
                        delta=np.asarray(b)-np.asarray(a)
                        # 3～12px 的入口—主干短支线也允许复原；近于 3px
                        # 可由原边界分配表达，不重复移动接触。只接有主干方向
                        # 的点，不把孤立噪点当作已验证接入目标。
                        if dist>=3 and n[b[1],b[0]]>=2 and np.dot(delta,p['normal'])/dist>=0.8:
                            offer('PB',a,b,[f'p:{pi}',f'b:{b}'],(pi,))
        audit['candidates']=candidates
        selected=self._select(candidates,audit)
        result=cleaned.copy()
        for i in selected:
            c=candidates[i]
            trial=result.copy()
            points=[c['start'],*c['path'],c['end']]
            cv2.polylines(trial,[np.asarray(points,np.int32)],False,1,1)
            # 新增像素不得与第三条已有线路意外接触；除目标端局部之外拒绝。
            valid=True
            approved_path=set(c['path'])
            for x,y in c['path']:
                if result[y,x] or min(hypot(x-c['start'][0],y-c['start'][1]),hypot(x-c['end'][0],y-c['end'][1]))<=2:
                    continue
                patch=result[max(0,y-1):y+2,max(0,x-1):x+2]
                if any((max(0,x-1)+xx,max(0,y-1)+yy) not in approved_path
                       for yy,xx in np.argwhere(patch)):
                    valid=False
                    break
            if not valid:
                audit['rejected'].append({'id':i,'reason':'unexpected_third_branch_contact'})
                continue
            result=trial
            audit['accepted'].append(c)
        audit['seconds']=round(time.monotonic()-began,4)
        return (result*255).astype(np.uint8),audit

    def _select(self,candidates,audit):
        if not candidates:
            return []
        # 同一资源最多选一条新路径；资源表示局部入口，不禁止芯片多脚同网。
        groups={}
        for c in candidates:
            for r in c['resources']:
                groups.setdefault(r,[]).append(c['id'])
        competing={i for ids in groups.values() if len(ids)>1 for i in ids}
        by_component={}
        for port in audit.get('ports',[]):
            if port.get('already_present'):
                continue
            ids=[c['id'] for c in candidates if port['id'] in c.get('port_ids',[])]
            if ids:
                by_component.setdefault(str(port['component_index']),[]).append(ids)
        for component_id,slots in by_component.items():
            if len(slots)>audit.get('component_slot_budgets',{}).get(component_id,len(slots)):
                competing.update(i for ids in slots for i in ids)
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            audit['solver']='unavailable_conservative_fallback'
            return [c['id'] for c in candidates if c['id'] not in competing]
        model=cp_model.CpModel()
        variables=[model.new_bool_var(f'repair_{c["id"]}') for c in candidates]
        for ids in groups.values():
            model.add_at_most_one(variables[i] for i in ids)
        # 接触选择与修复互相依赖：只有选中路径才能激活新物理槽。
        slot_vars={}
        for port in audit.get('ports',[]):
            ids=[c['id'] for c in candidates if port['id'] in c.get('port_ids',[])]
            if not ids or port.get('already_present'):
                continue
            x=model.new_bool_var(f'contact_slot_{port["id"]}')
            model.add_max_equality(x,[variables[i] for i in ids])
            slot_vars.setdefault(str(port['component_index']),[]).append(x)
        for component_id,slots in slot_vars.items():
            if component_id in audit.get('component_slot_budgets',{}):
                model.add(sum(slots)<=audit['component_slot_budgets'][component_id])
        model.maximize(sum(c['score']*variables[c['id']] for c in candidates))
        solver=cp_model.CpSolver()
        solver.parameters.max_time_in_seconds=self.config.solve_seconds
        solver.parameters.num_search_workers=1
        solver.parameters.random_seed=0
        status=solver.solve(model)
        audit['solver']=solver.status_name(status)
        if status!=cp_model.OPTIMAL:
            audit['fallback_reason']='no_proven_optimal_selection'
            return []
        selected=[i for i,x in enumerate(variables) if solver.value(x)]
        # 局部等价候选不强选；禁用已选候选后的最优差距不足则拒绝。
        accepted=[]
        optimum=solver.objective_value
        selection_start=time.monotonic()
        for i in selected:
            if i not in competing:
                accepted.append(i)
                continue
            remaining=self.config.solve_seconds-(time.monotonic()-selection_start)
            if remaining<=0:
                continue
            solver.parameters.max_time_in_seconds=remaining
            alternate=model.clone()
            alternate.add(variables[i]==0)
            status2=solver.solve(alternate)
            if status2==cp_model.OPTIMAL and optimum-solver.objective_value>=self.config.ambiguity_margin:
                accepted.append(i)
            else:
                audit['rejected'].append({'id':i,'reason':'ambiguous_or_unproven_selection'})
        return accepted


def original_four_arm_crossing(ink,point):
    """检查原图四向连续臂，防止清理后降阶交叉被新支线误判为 T 接点。

    每臂采样距中心 5～8px，避开小实心点的中心膨胀，横向容忍 1px；
    任意 1px 中心偏移存在
    四臂即保守拒绝 PB。包含实心点的四臂也暂不补入，需交点联合求解。
    """
    h,w=ink.shape
    x,y=map(lambda v:int(round(v)),point)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            arms=[]
            for nx,ny in ((1,0),(-1,0),(0,1),(0,-1)):
                samples=[]
                for d in range(5,9):
                    xx,yy=x+dx+nx*d,y+dy+ny*d
                    if not (0<=xx<w and 0<=yy<h):
                        samples.append(False)
                    else:
                        patch=ink[yy:yy+1,max(0,xx-1):min(w,xx+2)] if ny else ink[max(0,yy-1):min(h,yy+2),xx:xx+1]
                        samples.append(bool(np.any(patch)))
                arms.append(all(samples))
            if all(arms):
                return True
    return False
