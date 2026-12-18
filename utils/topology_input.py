"""从冻结擦除图、原图和已有识别框构造独立导线输入，不改动前置产物。"""

import cv2
import numpy as np
from .wire_preserving_masks import build_wire_preserving_masks


def build_topology_input(masked_image, source_image, components=None, texts=None,
                         chip_resolution=None, text_padding_px=1, frame_padding_px=4,
                         enable_gap_repair=True):
    """清理文字及符号画法，恢复有证据的导线，并记录数字框透明化推断。

    输入均为既有结果；输出为新图和审计记录。文字外扩默认 1px 用于清理
    抗锯齿，数字框外扩上限4px且受字高四分之一限制。清理外扩区内经原图
    与冻结导线图共同证实的窄引线仍予保留；框边和数字残笔不作为导线。
    几何清理不改变OCR内容或语义关系。
    连接符恢复区域取真实掩膜及 1px 接缝；文字框中的连续直线另按
    原图像素恢复。数字框内部采用有框边/外侧引线证据的透明化推断，
    与原图像素恢复分开记录。所有结果只写入独立导线图。
    enable_gap_repair 默认 True 保持完整方法；False 禁止文字区跨线恢复、
    数字框透明补线和断口交叉补线，仍保留连接符、实测器件引线与框边清理。
    """
    if masked_image is None:
        raise ValueError('缺少固定导线图像')
    output = masked_image.copy()
    h, w = output.shape[:2]
    erase = np.zeros((h, w), np.uint8)

    def rectangle(mask, bbox, padding):
        if bbox is None or len(bbox) != 4:
            return
        x1,y1,x2,y2 = map(int, bbox)
        cv2.rectangle(mask, (max(0,x1-padding),max(0,y1-padding)),
                      (min(w-1,x2+padding),min(h-1,y2+padding)),255,-1)

    for text in texts or []:
        rectangle(erase, text.get('coord', text.get('bbox')), text_padding_px)
    frames = []
    from .numbered_pin_cleanup import number_frame_cleanup_region, preserve_number_padding_lead
    # 仅保留冻结图已有的原图引线，不以OCR外扩区本身作为导通证据。
    frame_ink = ((np.min(source_image, axis=2) if source_image.ndim == 3 else source_image) < 180
                 if source_image is not None else None)
    masked_ink = (np.min(masked_image, axis=2) if masked_image.ndim == 3 else masked_image) < 180
    preserved_number_ink = np.zeros((h, w), np.uint8)
    number_lead_records = []
    for pair in (chip_resolution or {}).get('pairs', []):
        bbox = pair.get('pin_no_bbox')
        # embedded/declared 框不是数字独立框，不扩大或虚构其子框。
        if pair.get('method') != 'spatial' or not bbox or len(bbox) != 4:
            continue
        padding = min(frame_padding_px, max(1, int(round((bbox[3]-bbox[1])*0.25))))
        region = number_frame_cleanup_region(frame_ink, bbox, padding)
        rectangle(erase, region['erase_bbox'], 0)
        frames.append({'source_bbox': list(bbox), **region})
        points, evidence = preserve_number_padding_lead(
            masked_ink, frame_ink, pair, (chip_resolution or {}).get('debug', {}).get('chip_bbox'),
            region, texts, text_padding_px)
        if points:
            for x, y in points:
                preserved_number_ink[y, x] = 255
            number_lead_records.append(evidence)
    removed = int(np.count_nonzero((erase>0) & np.any(output<240,axis=2))) if output.ndim==3 else int(np.count_nonzero((erase>0)&(output<240)))
    output[erase>0] = 255

    protected, _, terminal_leads, terminal_mask_audit = build_wire_preserving_masks(
        source_image, components, shape=(h,w))
    keep = (preserved_number_ink > 0) & (protected == 0) & (erase > 0)
    output[keep] = masked_image[keep]
    preserved_number_count = int(np.count_nonzero(keep))
    restoration = np.zeros_like(protected)
    for component in components or []:
        category = component.get('category')
        if category == 'line':
            continue
        local = np.zeros_like(protected)
        polygon = component.get('segmentation') or []
        if len(polygon)>=3:
            cv2.fillPoly(local,[np.asarray(polygon,np.int32)],255)
        else:
            rectangle(local,component.get('bbox'),0)
        if category == 'line_connector':
            restoration = cv2.bitwise_or(restoration,cv2.dilate(local,np.ones((3,3),np.uint8)))
    unresolved_regions=[]
    if source_image is not None and source_image.ndim==3:
        # 上游漏检的浅色实心符号体仍会留下边框伪导线。仅保护面积
        # >=4000px²、两边 >=40px、矩形度 >=0.85 的浅色块，且块内
        # 至少有三个既有 OCR 框；不创建器件、不修改原分割或文本结果。
        # 最小通道 >100 排除深色导线，色差 >25 排除灰色底图/白纸。
        color=((np.min(source_image,axis=2)>100)&
               (np.max(source_image,axis=2)-np.min(source_image,axis=2)>25)).astype(np.uint8)*255
        color=cv2.morphologyEx(color,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(color,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x,y,ww,hh=cv2.boundingRect(contour);area=cv2.contourArea(contour)
            if min(ww,hh)<40 or area<4000 or area/(ww*hh)<0.85:
                continue
            local=np.zeros((h,w),np.uint8);cv2.drawContours(local,[contour],-1,255,-1)
            if np.count_nonzero((local>0)&(protected>0))>0.25*np.count_nonzero(local):
                continue
            members=[]
            for text in texts or []:
                box=text.get('coord',text.get('bbox'))
                if box and x<(box[0]+box[2])/2<x+ww and y<(box[1]+box[3])/2<y+hh:
                    members.append(dict(text=text.get('text'),source_bbox=box))
            if len(members)<3:
                continue
            # 浅色填充与深色外框之间可能有白色内边距；外扩 8px
            # 覆盖这层外框，并在记录中保存原色块框与实际保护框。
            margin=8
            local=cv2.dilate(local,np.ones((2*margin+1,2*margin+1),np.uint8))
            protected=cv2.bitwise_or(protected,local)
            output[local>0]=255
            unresolved_regions.append(dict(bbox=[max(0,x-margin),max(0,y-margin),min(w-1,x+ww-1+margin),min(h-1,y+hh-1+margin)],
                                           source_color_bbox=[x,y,x+ww-1,y+hh-1],margin_px=margin,area_px2=float(area),
                                           source_texts=members,status='unresolved_symbol_region'))
    from .unresolved_body_frames import guard_unresolved_frames
    unresolved_regions.extend(guard_unresolved_frames(output,source_image,protected,components,texts))
    from .unresolved_pack_frames import guard_pack_frames
    unresolved_regions.extend(guard_pack_frames(output,source_image,protected,components,texts))
    restoration[(protected>0)|(erase>0)] = 0
    restored = 0
    wire_restoration = 0
    annotation_bridges = []
    disabled_annotation_bridges = []
    pin_pads = []
    if source_image is not None:
        if source_image.shape != output.shape:
            raise ValueError('原图与冻结图尺寸/通道不一致')
        changed = np.any(source_image != output,axis=2) if output.ndim==3 else source_image != output
        restored = int(np.count_nonzero((restoration>0)&changed))
        output[restoration>0] = source_image[restoration>0]
        source_ink = (np.min(source_image,axis=2)<180).astype(np.uint8) if source_image.ndim==3 else (source_image<180).astype(np.uint8)
        # OCR 框可能同时框住文字旁的真实线：只恢复穿过框且延伸到框外
        # 至少 3px 的原图直线。9px 开运算排除短笔画，不凭空画线。
        for horizontal in (True,False):
            if not enable_gap_repair:
                break
            kernel=np.ones((1,9) if horizontal else (9,1),np.uint8)
            long_ink=cv2.morphologyEx(source_ink,cv2.MORPH_OPEN,kernel)
            count,labels,stats,_=cv2.connectedComponentsWithStats(long_ink,8)
            for label in range(1,count):
                x,y,ww,hh,area=stats[label]
                mask=labels==label
                if not np.any(mask & (erase>0)):
                    continue
                # 线必须穿出文字擦除区，避免把完整位于 OCR 框内的字恢复。
                outside=np.count_nonzero(mask & (erase==0) & (protected==0))
                length=ww if horizontal else hh
                # 文字框也可能覆盖从图边到器件的整条线；长度至少 24px、
                # 厚度不超过 3px 且在器件外有至少 24px 原图线时仍可恢复。
                boundary_wire = length>=24 and (hh if horizontal else ww)<=3 and np.count_nonzero(mask & (protected==0))>=24 and np.any(mask & (protected>0))
                if (outside<3 and not boundary_wire) or length<9:
                    continue
                accepted=mask & (erase>0) & (protected==0)
                wire_restoration+=int(np.count_nonzero(accepted))
                output[accepted]=source_image[accepted]
        # 空心方块只提供一个原图测得的引脚入口。先去掉整个框边，
        # 再保留真实外接线；兼容跨边方块和包进引线的过大芯片掩膜。
        from .chip_pin_pad_geometry import normalize_pin_pads
        pin_pads = normalize_pin_pads(output, source_image, components, chip_resolution, protected)
        # 数字小矩形只是脚号标注；确认四边框和外侧真实引线后，将其
        # 透明化为一条穿过标注框的导线，保留推断证据而非还原数字笔画。
        chip_box=(chip_resolution or {}).get('debug',{}).get('chip_bbox')
        if chip_box:
            for pair in (chip_resolution or {}).get('pairs',[]):
                box=pair.get('pin_no_bbox');side=pair.get('side')
                if pair.get('method')!='spatial' or not box or side not in ('left','right','up','down'):
                    continue
                horizontal=side in ('left','right')
                if not horizontal:
                    continue
                bx1,by1,bx2,by2=map(int,box)
                # 搜索数字附近的四条框边，边线覆盖至少 0.75，且框高不
                # 超过文字高 + 10px；不把数字上方普通编号当矩形。
                xx=range(max(0,bx1-5),min(w,bx1+2))
                xx2=range(max(0,bx2-1),min(w,bx2+6))
                yy=range(max(0,by1-5),min(h,by1+2))
                yy2=range(max(0,by2-1),min(h,by2+6))
                candidates=[]
                for left in xx:
                    for right in xx2:
                        for top in yy:
                            for bottom in yy2:
                                if right<=left or bottom<=top:
                                    continue
                                scores=[np.mean(source_ink[top,left:right+1]),np.mean(source_ink[bottom,left:right+1]),
                                        np.mean(source_ink[top:bottom+1,left]),np.mean(source_ink[top:bottom+1,right])]
                                if min(scores)>=0.75:
                                    candidates.append((sum(scores),left,top,right,bottom))
                if not candidates:
                    continue
                _,left,top,right,bottom=max(candidates)
                if side=='left':
                    boundary=int(chip_box[0]);outer=left
                    close=abs(right-boundary)<=6
                    sample=slice(max(0,outer-6),outer+1)
                else:
                    boundary=int(chip_box[2]);outer=right
                    close=abs(left-boundary)<=6
                    sample=slice(outer,min(w,outer+7))
                if not close:
                    continue
                rows=[(float(np.mean(source_ink[row,sample])),row) for row in range(top+2,bottom-1)]
                if not rows:
                    continue
                score=max(value for value,_ in rows)
                if score<0.72:
                    continue
                # 粗引线可能连续多行同分；原先 max((分数,行号)) 会取最
                # 下方一行，偏离骨架中心并产生平行短线。按连续支持带的
                # 中心选行；多条独立支持带不透明化，避免误合并真实引脚。
                supported=[row for value,row in rows if value>=max(0.72,score-0.05)]
                bands=[]
                for value in supported:
                    if not bands or value>bands[-1][-1]+1:
                        bands.append([value])
                    else:
                        bands[-1].append(value)
                if len(bands)!=1:
                    continue
                row=int(round(float(np.mean(bands[0]))))
                a,b=sorted((outer,boundary))
                # A numbered frame has exactly the same non-electrical edges
                # as an empty pad. Clear the confirmed four sides before
                # replacing this annotation by its single transparent path.
                output[max(0,top-1):min(h,bottom+2),max(0,left-1):min(w,right+2)] = 255
                if enable_gap_repair:
                    cv2.line(output,(a,row),(b,row),(0,0,0) if output.ndim==3 else 0,1)
                # 数字框擦除外扩最多 4px、矩形擦除再外扩 1px；恢复外侧
                # 已验证的 6px 原图引线以跨过接缝。只恢复支持带中的真实
                # 墨迹，且不进入其他器件掩膜；不以空白区补线制造连接。
                sx1,sx2=(max(0,outer-6),outer) if side=='left' else (outer,min(w-1,outer+6))
                for yy in bands[0]:
                    for xx in range(sx1,sx2+1):
                        if source_ink[yy,xx] and not protected[yy,xx]:
                            output[yy,xx]=source_image[yy,xx]
                records = annotation_bridges if enable_gap_repair else disabled_annotation_bridges
                records.append(dict(pin_no=pair.get('pin_no'),source_bbox=box,
                                               detected_frame=[left,top,right,bottom],side=side,
                                               start=[outer,row],end=[boundary,row],arm_ink_support=score,
                                               arm_center_band=[bands[0][0],bands[0][-1]],
                                               origin='pin_number_annotation_transparency'))
    if source_image is not None:
        from .numbered_pin_entries import restore_numbered_frame_entries
        pin_pads.extend(restore_numbered_frame_entries(output, source_image, components,
            chip_resolution, pin_pads, annotation_bridges, protected, texts))
    # Restore measured terminal leads after text/frame cleanup. Only existing
    # source pixels are copied; device bodies and unresolved regions stay closed.
    if source_image is not None:
        keep = (terminal_leads > 0) & (protected == 0)
        output[keep] = source_image[keep]
    from .schematic_annotations import annotation_regions
    drawing_annotations = annotation_regions(source_image if source_image is not None else masked_image, components, texts)
    for region in drawing_annotations:
        x1,y1,x2,y2 = region['bbox']
        output[y1:y2+1,x1:x2+1] = 255
    from .unresolved_round_symbols import isolate_round_sources
    unresolved_round = isolate_round_sources(output,source_image,protected,components)
    unresolved_regions.extend(unresolved_round)
    from .inline_symbol_isolation import isolate_inline_symbols
    inline_symbols = isolate_inline_symbols(output, source_image, protected, texts)
    from .gapped_crossings import restore_gapped_crossings
    gapped_crossings = (restore_gapped_crossings(output, source_image, protected, texts, components)
                       if enable_gap_repair else [])
    # 记录擦除损伤来源，不把风险区域本身作为导线存在的正证据。
    cleanup_damage=[]
    if source_image is not None:
        source_dark=np.min(source_image,axis=2)<180 if source_image.ndim==3 else source_image<180
        output_dark=np.min(output,axis=2)<180 if output.ndim==3 else output<180
        for text in texts or []:
            box=text.get('coord',text.get('bbox'))
            if not box:
                continue
            x1,y1,x2,y2=map(int,box)
            x1,y1=max(0,x1-text_padding_px),max(0,y1-text_padding_px)
            x2,y2=min(w-1,x2+text_padding_px),min(h-1,y2+text_padding_px)
            if x2<x1 or y2<y1:
                continue
            original=source_dark[y1:y2+1,x1:x2+1]
            final=output_dark[y1:y2+1,x1:x2+1]
            cleanup_damage.append(dict(reason='ocr_text_risk_region',bbox=[x1,y1,x2,y2],
                                       text=text.get('text'),original_ink_pixels=int(np.count_nonzero(original)),
                                       remaining_ink_pixels=int(np.count_nonzero(final)),
                                       removed_ink_pixels=int(np.count_nonzero(original & ~final))))
    return output, {'text_cleanup_pixels':removed,'pin_number_frames':frames,
                    'number_padding_lead_preservation': number_lead_records,
                    'preserved_number_padding_pixels': preserved_number_count,
                    'isolated_inline_symbols':inline_symbols+unresolved_round,
                    'terminal_mask_preservation': terminal_mask_audit,
                    'pin_relation_chip_bbox':(chip_resolution or {}).get('debug',{}).get('chip_bbox'),
                    'cleanup_damage_regions':cleanup_damage,
                    'restored_connector_pixels':restored,
                    'restored_text_crossing_wire_pixels':wire_restoration,
                    'pin_annotation_bridges':annotation_bridges,
                    'disabled_annotation_bridges':disabled_annotation_bridges,
                    'removed_pin_pad_rectangles':pin_pads,
                    'restored_gapped_crossings':gapped_crossings,
                    'excluded_drawing_annotations':drawing_annotations,
                    'protected_unresolved_symbol_regions':unresolved_regions,
                    'restoration_region_pixels':int(np.count_nonzero(restoration)),
                    'source':'fixed_image_and_upstream_masks',
                    'parameters':{'text_padding_px':text_padding_px,'frame_padding_px':frame_padding_px,
                                  'enable_gap_repair':bool(enable_gap_repair)}}
