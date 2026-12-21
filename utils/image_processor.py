from endpoint_categories import (CIRCLE_CATEGORIES)

import cv2
import numpy as np
from ultralytics import YOLO
from .fasttext_classifier import FastTextComponentClassifier
from .post_fasttext_tackle import (
    apply_post_fasttext_tackle,
)
from .chip_text_resolver import resolve_chip_texts
from .chip_pin_visualizer import save_pin_match_visualization
from .chip_pin_matcher import (
    build_chip_pin_bindings,
    attach_chip_pin_bindings_to_matches,
    write_chip_pin_bindings,
    exclude_chip_bound_texts,
)
from .text_component_matcher import TextComponentMatcher
from .chip_text_policy import prepare_downstream_text_inputs, write_chip_collected_texts
from .inference_timing import record_pipeline_time
import os
import json
from pathlib import Path

# 消融实验配置
try:
    from experiment.ablation_study.ablation_config import ABLATION
    ABLATION_AVAILABLE = True
except ImportError:
    ABLATION_AVAILABLE = False

class ImageProcessor:
    """类ImageProcessor：负责实现相关处理逻辑。"""
    
    def __init__(self, pin_matcher=None, ablation=None, enable_arrow_ground_vlm=True,
                 allowed_component_categories=None):
        """缓存模型实例，每张图片的处理结果仍使用独立的局部变量。"""
        if pin_matcher is not None and pin_matcher not in {"full", "ablation"}:
            raise ValueError("引脚匹配后端必须为 full 或 ablation")
        if ablation is None:
            ablation = "pin_match" if pin_matcher == "ablation" else "none"
        if ablation not in {"none", "seg", "ocr", "pin_match", "component_text_match", "pegt",
                            "pegt_no_repair", "pegt_bfs"}:
            raise ValueError(f"未知消融配置: {ablation}")
        resolved_pin_matcher = "ablation" if ablation == "pin_match" else "full"
        if pin_matcher is not None and pin_matcher != resolved_pin_matcher:
            raise ValueError("引脚匹配后端与单模块消融配置冲突")
        self.ablation = ablation
        self.pin_matcher = resolved_pin_matcher
        self._full_image_ocr = None
        self._endpoint_model = None
        # 默认保留主流程后验；独立数据集可在实例层关闭，不修改全局配置。
        self.enable_arrow_ground_vlm = bool(enable_arrow_ground_vlm)
        # None保持普通流程；CI2N显式传入四类，在遮罩、芯片筛选和拓扑前剔除其它器件。
        self.allowed_component_categories = (None if allowed_component_categories is None
                                             else frozenset(allowed_component_categories))
        self._arrow_ground_reviewer = None
        self._fasttext_classifier = None
        self._fasttext_model_path = None

    def _prepare_component_segmentation(
            self, results, class_names, original_image, output_path,
            runtime_config, segmentation_conf):
        """将分割模型输出接入当前单模块消融配置，保持下游输入字段一致。"""
        if self.ablation == "seg":
            from Ablation_study.component_seg.pipeline_adapter import extract_raw_components
            return extract_raw_components(
                results, class_names, output_path,
                inference_config={
                    "conf": max(float(segmentation_conf), runtime_config.segmentation_min_conf),
                    "nms_iou": 0.45,
                    "model": str(runtime_config.segmentation_model_path),
                },
            )

        from .segmentation_fusion import extract_segmentation_results
        components = extract_segmentation_results(
            results, class_names, "original_image",
            class_conf_thresholds=runtime_config.segmentation_class_conf,
        )
        if self.allowed_component_categories is not None:
            components = [c for c in components if c.get("class_name") in self.allowed_component_categories]
        # VLM post-validation temporarily disabled.
        # if self.enable_arrow_ground_vlm:
        #     from .arrow_ground_vlm import ArrowGroundVLMReviewer
        #     if self._arrow_ground_reviewer is None:
        #         self._arrow_ground_reviewer = ArrowGroundVLMReviewer()
        #     self._arrow_ground_reviewer.review(original_image, components, output_path)
        print("  arrow/ground VLM post-validation disabled")
        from .chip_pins_fix import ChipPinsFixer
        chip_count = sum(item.get("class_name") == "chip" for item in components)
        components = ChipPinsFixer.keep_primary_chip_instance(components)
        if chip_count > 1:
            selected_chip = ChipPinsFixer.select_primary_chip(components)
            print(
                "  检测到多个芯片候选，仅保留最高置信度芯片: "
                f"{float(selected_chip.get('confidence', 0.0)):.4f}"
            )
        return components
    
    def _resolve_chip_texts(self, successful_results, classification_results, chip_boxes, output_path):
        """按入口开关选择引脚解析后端，返回同一接口供绑定、拓扑与网表消费。"""
        if self.pin_matcher == "ablation":
            from Ablation_study.pin_match.pipeline_adapter import resolve_chip_texts_ablation
            return resolve_chip_texts_ablation(
                successful_results, classification_results, chip_boxes, output_path
            )
        return resolve_chip_texts(
            successful_results, classification_results, chip_boxes, output_path
        )

    def load_image(self, image_path: str) -> np.ndarray:
        """函数load_image：执行对应的数据处理逻辑。"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        return image

    def _get_text_component_matcher(self):
        """绑定消融直接选择距离后端，不受旧后端环境变量或联合参数覆盖。"""
        if self.ablation == "component_text_match":
            from Ablation_study.component_text_match.pipeline_adapter import DistanceHungarianMatcher
            return DistanceHungarianMatcher()
        return TextComponentMatcher()

    def _get_line_connection_detector(self):
        """PEGT 消融只替换拓扑后端，前置四模块和共同网表组装器继续正常执行。"""
        if self.ablation == "pegt_no_repair":
            from Ablation_study.pegt.repair.pipeline_adapter import NoRepairTopologyDetector
            return NoRepairTopologyDetector()
        if self.ablation == "pegt_bfs":
            from Ablation_study.pegt.junction.pipeline_adapter import BFSJunctionTopologyDetector
            return BFSJunctionTopologyDetector()
        if self.ablation == "pegt":
            from Ablation_study.pegt.pipeline_adapter import BFSTopologyDetector
            return BFSTopologyDetector()
        from .line_connection_detector import LineConnectionDetector
        return LineConnectionDetector()

    def _bind_component_texts(self, matcher, text_data, component_data, chip_pin_bindings):
        """消融原样传入全部文本和对象；完整组继续排除及回接前置芯片绑定。"""
        if self.ablation == "component_text_match":
            # 用户定义的纯距离对照不优先收纳芯片，也不先删除芯片已配对文本。
            matches, _, _ = matcher.optimal_text_component_matching(text_data, component_data)
            return matches
        generic_text_data = exclude_chip_bound_texts(text_data, chip_pin_bindings)
        matches, _, _ = matcher.optimal_text_component_matching(generic_text_data, component_data)
        return attach_chip_pin_bindings_to_matches(matches, text_data, chip_pin_bindings)

    def _get_full_image_ocr(self):
        """只在首次使用时选择并缓存 OCR 后端，逐图输出仍独立保存。"""
        if self._full_image_ocr is None:
            if self.ablation == "ocr":
                from Ablation_study.ocr.pipeline_adapter import InitialOCRProcessor
                processor_type = InitialOCRProcessor
            else:
                from .full_image_ocr import FullImageOCRProcessor
                processor_type = FullImageOCRProcessor
            # 0.5/0.8 是完整组保留与分级的默认分数界限；消融组仅记录分级，
            # 不用它们筛除初始有效候选。倍率默认 1.0，与完整组共用原图坐标映射。
            self._full_image_ocr = processor_type(
                score_threshold=float(os.environ.get('FULL_IMAGE_OCR_SCORE_THRESHOLD', '0.5')),
                high_conf_threshold=float(os.environ.get('FULL_IMAGE_OCR_HIGH_THRESHOLD', '0.8')),
                image_scale=float(os.environ.get('FULL_IMAGE_OCR_SCALE', '1.0')),
                keep_all_candidates=False,
            )
        return self._full_image_ocr
    
    def save_image(self, image: np.ndarray, output_path: str) -> None:
        """函数save_image：执行对应的数据处理逻辑。"""
        cv2.imwrite(output_path, image)
    
    @record_pipeline_time
    def process_detection_and_segmentation(self, image_path: str, segmentation_model,
                                          output_dir: str,
                                          segmentation_conf: float = 0.5,
                                          enable_endpoint_detection: bool = True,
                                          line_connector_model=None) -> None:
        """执行器件检测、固定 OCR、文本分类、芯片解析及后续绑定。

        segmentation_conf 为器件分割模型的最低检测置信度，默认 0.5；
        enable_endpoint_detection 控制是否运行端点模型，默认启用。
        同一处理器缓存模型实例，但每张图片的文本、匹配及输出状态相互独立。
        """
        # 加载原始图像
        original_image = self.load_image(image_path)
        image_filename = Path(image_path).stem
        
        # 创建输出目录结构
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        preview_dir = output_path / "Preview_results"
        preview_dir.mkdir(parents=True, exist_ok=True)
        full_image_text_results = []
        full_image_ocr = self._get_full_image_ocr()
        
        # 创建子目录
        original_dir = output_path / "original"
        segmented_dir = output_path / "segmented"
        classes_dir = output_path / "classes"
        
        original_dir.mkdir(exist_ok=True)
        segmented_dir.mkdir(exist_ok=True)
        classes_dir.mkdir(exist_ok=True)
        
        # 获取类别ID
        from .component_categories import base_category, class_thresholds
        class_names_10class = {int(k): str(v) for k, v in segmentation_model.names.items()}
        class_dirs = {}
        for class_id, class_name in class_names_10class.items():
            class_dir = classes_dir / class_name
            class_dir.mkdir(exist_ok=True)
            class_dirs[class_id] = class_dir
        line_connector_dir = classes_dir / 'line_connector'
        line_connector_dir.mkdir(exist_ok=True)
        class_dirs["line_connector"] = line_connector_dir
        
        # 保存原始图像
        original_output_path = original_dir / f"{image_filename}_original.jpg"
        self.save_image(original_image, str(original_output_path))
        
        # 2类别模型的类别名称定义（用于detection_results目录）
        from .background_detector import get_background_color_advanced
        bg_color = get_background_color_advanced(original_image)
        if original_image.ndim == 3:
            bg_mask = np.full_like(original_image, bg_color)
        else:
            bg_mask = np.full_like(original_image, bg_color, dtype=original_image.dtype)

        # 四类实验不允许连接符、T形或圆形端点框重新进入后续掩码和网表。
        if self.allowed_component_categories is not None:
            enable_endpoint_detection = False
        # 12类别模型的类别名称定义（用于classes目录）
        if line_connector_model is None and self.allowed_component_categories is None:
            if not hasattr(self, '_line_connector_model'):
                from .config import Config
                line_connector_model_path = Config().line_connector_model_path
                if not line_connector_model_path.exists():
                    raise FileNotFoundError(
                        f"line_connector分割模型不存在: {line_connector_model_path}"
                    )
                self._line_connector_model = YOLO(str(line_connector_model_path))
            line_connector_model = self._line_connector_model

        from .config import Config
        runtime_config = Config()
        line_connector_results = []
        if self.allowed_component_categories is None:
            line_connector_results = line_connector_model.predict(
                source=original_image, conf=runtime_config.line_connector_conf,
                iou=0.35, imgsz=736, save=False, verbose=False,
            )
        # ── 步骤1: 端点检测 (T形 + 圆形) —— 在去除文本/元件之前 ──
        endpoint_boxes = []  # 存储要移除的端点框
        endpoint_data = []   # 存储端点数据，用于后续连接关系分析
        
        if enable_endpoint_detection:
            try:
                from .endpoint_detector import detect_endpoints, endpoint_result_payload
                
                # 在原始图像上检测端点
                import torch
                device = 0 if torch.cuda.is_available() else 'cpu'
                # 端点模型跟随处理器缓存，不在每张图片上重复读取权重。
                endpoint_model_path = Path(__file__).parent.parent / 'runs' / 'endDetect' / 'best.pt'
                if self._endpoint_model is None and endpoint_model_path.exists():
                    self._endpoint_model = YOLO(str(endpoint_model_path))
                endpoint_result = detect_endpoints(
                    cleaned_image=original_image,
                    endpoint_model_path=endpoint_model_path,
                    device=device,
                    save_dir=None,  # 不在这里保存，统一在后面处理
                    image_filename=None,
                    endpoint_model=self._endpoint_model,
                )
                
                # All model classes share the existing endpoint processing path.
                for ep in endpoint_result['endpoints']:
                    bbox = (ep['x1'], ep['y1'], ep['x2'], ep['y2'])
                    endpoint_boxes.append({
                        'x1': ep['x1'], 'y1': ep['y1'], 'x2': ep['x2'], 'y2': ep['y2'],
                        'type': ep['category'], 'conf': ep['conf'],
                    })
                    endpoint_data.append({
                        'category': ep['category'], 'bbox': bbox, 'conf': ep['conf'],
                        'segmentation': [], 'source_class_id': ep['class_id'],
                        'source_class_name': ep['class_name'],
                    })
                print(f"  端点检测完成: {len(endpoint_data)} 个，{endpoint_result['class_counts']}")

                # 保存端点检测标注图（在去除之前的原始图上）
                endpoints_dir = output_path / "endpoints"
                endpoints_dir.mkdir(exist_ok=True)
                annotated_path = endpoints_dir / f"{image_filename}_endpoints_detected.jpg"
                self.save_image(endpoint_result['annotated_image'], str(annotated_path))
                self.save_image(
                    endpoint_result['annotated_image'],
                    str(preview_dir / "Endpoint detection result.png"),
                )
                print(f"  端点标注图已保存: {annotated_path}")
                
                # 保存JSON结果
                result_data = endpoint_result_payload(endpoint_result, image_filename)
                json_path = endpoints_dir / f"{image_filename}_endpoints.json"
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(result_data, f, indent=2, ensure_ascii=False)
                print(f"  端点数据已保存: {json_path}")
                
            except ImportError:
                print("  警告: 无法导入endpoint_detector，跳过端点检测")
            except Exception as e:
                print(f"  端点检测出错: {e}")
        
        # 根据class_names_2class确定类别名称
        endpoint_mask = np.zeros(original_image.shape[:2], dtype=np.uint8)
        height, width = original_image.shape[:2]
        for ep_box in endpoint_boxes:
            x1 = max(0, min(int(ep_box['x1']), width))
            x2 = max(0, min(int(ep_box['x2']), width))
            y1 = max(0, min(int(ep_box['y1']), height))
            y2 = max(0, min(int(ep_box['y2']), height))
            if x2 <= x1 or y2 <= y1:
                continue
            if ep_box['type'] in CIRCLE_CATEGORIES:
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
                cv2.ellipse(endpoint_mask, center, axes, 0, 0, 360, 255, -1)
            else:
                cv2.rectangle(endpoint_mask, (x1, y1), (x2, y2), 255, -1)

        # 如果是text类别，扩大检测框
        runtime_config = Config()
        runtime_config.segmentation_class_conf = class_thresholds(
            class_names_10class, runtime_config.segmentation_class_conf)
        segmentation_results = segmentation_model(
            original_image,
            imgsz=960,
            conf=max(float(segmentation_conf), runtime_config.segmentation_min_conf),
            iou=0.45,
            classes=[k for k,v in class_names_10class.items()
                     if self.allowed_component_categories is None or base_category(v) in self.allowed_component_categories],
        )
        main_segmentation_info = self._prepare_component_segmentation(
            segmentation_results, class_names_10class, original_image,
            output_path, runtime_config, segmentation_conf,
        )
        if self.ablation != 'seg' and (self.allowed_component_categories is None
                                      or 'chip' in self.allowed_component_categories):
            from .colored_chip_recovery import recover_colored_chip
            recovered_chips = recover_colored_chip(
                original_image, main_segmentation_info, segmentation_model,
                class_names_10class, runtime_config.segmentation_class_conf,
            )
            if recovered_chips:
                from .colored_chip_recovery import box_iou
                # A large alternate body detection covering the same observed
                # chip must not erase its leads a second time.
                main_segmentation_info = [c for c in main_segmentation_info
                    if not any(box_iou(c['bbox_coords'], chip['bbox_coords']) > .45
                               for chip in recovered_chips)]
            main_segmentation_info.extend(recovered_chips)
            if recovered_chips:
                with open(output_path / 'colored_chip_recovery.json', 'w', encoding='utf-8') as f:
                    json.dump(recovered_chips, f, ensure_ascii=False, indent=2)
        if segmentation_results:
            segmentation_visual = segmentation_results[0].plot()
            self.save_image(
                segmentation_visual,
                str(segmented_dir / f"{image_filename}_segmented_original_raw.jpg"),
            )
            self.save_image(segmentation_visual, str(preview_dir / "yolo-seg result.png"))
        print(f"  原始完整图片分割完成: {len(main_segmentation_info)} 个候选")

        # 将端点检测框加入掩码（T形和圆形都要去除）
        # 获取类别ID
        from .chip_pins_fix import ChipPinsFixer
        primary_chip_boxes = ChipPinsFixer.select_primary_chip_box(
            main_segmentation_info
        )
        full_image_text_results = full_image_ocr.recognize(
            image_path,
            output_path,
            recognition_image=original_image,
            chip_boxes=primary_chip_boxes,
        )

        # 创建segmented_out目录，用于保存去掉分割内容的图像
        processed_image = original_image.copy()
        segmented_out_dir = output_path / "segmented_out"
        segmented_out_dir.mkdir(exist_ok=True)
        image_without_segments = original_image.copy()

        # line类别保持不变，chip类别进行特殊处理（检测封闭区域并变背景色），其他类别设置为背景色
        # 对chip类别进行特殊处理：使用proc_aa.py中的逻辑检测chip矩形框内的封闭区域并变背景色
        line_connector_count = 0
        line_connector_info = []
        for lc_result in line_connector_results:
            if lc_result.masks is None or lc_result.boxes is None:
                continue
            lc_boxes = lc_result.boxes.xyxy.cpu().tolist()
            lc_confidences = lc_result.boxes.conf.cpu().tolist()
            lc_classes = lc_result.boxes.cls.cpu().tolist()
            for mask, box, confidence, source_class_id in zip(
                lc_result.masks.xy, lc_boxes, lc_confidences, lc_classes
            ):
                if len(mask) == 0:
                    continue
                line_connector_count += 1
                h, w = processed_image.shape[:2]
                mask_img = np.zeros((h, w), dtype=np.uint8)
                mask_points = np.asarray([mask], dtype=np.int32)
                cv2.fillPoly(mask_img, mask_points, 255)
                class_mask_3ch = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2BGR)

                class_result = np.where(
                    class_mask_3ch == 255, original_image, 0
                )
                image_without_segments = np.where(
                    class_mask_3ch == 255, bg_mask, image_without_segments
                )

                bbox_coords = tuple(int(value) for value in box)
                line_connector_info.append({
                    'class_id': 10,
                    'class_name': 'line_connector',
                    'bbox_coords': bbox_coords,
                    'mask_coords': mask.astype(int).tolist(),
                    'confidence': float(confidence),
                    'source_class_id': int(source_class_id),
                    'source_class_name': lc_result.names[int(source_class_id)],
                })

                class_output_path = (
                    class_dirs["line_connector"]
                    / f"{image_filename}_line_connector_instance_"
                      f"{line_connector_count}_conf_{float(confidence):.2f}.jpg"
                )
                self.save_image(class_result, str(class_output_path))

        if line_connector_results:
            lc_visualization = line_connector_results[0].plot()
            lc_visualization_path = (
                segmented_dir / f"{image_filename}_line_connector_segmented.jpg"
            )
            self.save_image(lc_visualization, str(lc_visualization_path))
            self.save_image(
                lc_visualization,
                str(preview_dir / "Connection point detection result.png"),
            )

        segmentation_info = main_segmentation_info + line_connector_info
        final_ocr_count = full_image_ocr.save_final_results(
            image_path, output_path, full_image_text_results
        )
        print(f"  Final OCR artifacts updated: {final_ocr_count} texts")

        # 首先获取chip区域的边界框
        # 提取chip矩形框内的图像
        print(f"  保留原始图片分割结果: {len(segmentation_info)} 个最终组件")

        # 1. 提取chip矩形框内的黑色线段
        from .segmentation_fusion import rebuild_analysis_image
        mask_preservation = {}
        image_without_segments = rebuild_analysis_image(
            original_image, full_image_text_results, endpoint_mask,
            segmentation_info, bg_mask,
            endpoint_components=endpoint_data, diagnostics=mask_preservation,
        )
        segmented_out_path = segmented_out_dir / f"{image_filename}_without_segments.jpg"
        self.save_image(image_without_segments, str(segmented_out_path))
        (segmented_out_dir / 'mask_preservation.json').write_text(
            json.dumps(mask_preservation, ensure_ascii=False, indent=2), encoding='utf-8')

        # Chip矩形框内的黑色线段
        from .segmentation_fusion import draw_final_components
        final_segmentation_visual = draw_final_components(
            original_image, segmentation_info
        )
        self.save_image(
            final_segmentation_visual,
            str(segmented_dir / f"{image_filename}_segmented.jpg"),
        )
        gray = cv2.cvtColor(image_without_segments, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
        hough_lines_img = image_without_segments.copy()
        if lines is not None:
            for rho, theta in lines[:, 0]:
                a, b = np.cos(theta), np.sin(theta)
                x0, y0 = a * rho, b * rho
                cv2.line(
                    hough_lines_img,
                    (int(x0 + 1000 * (-b)), int(y0 + 1000 * a)),
                    (int(x0 - 1000 * (-b)), int(y0 - 1000 * a)),
                    (0, 0, 255), 2,
                )
        self.save_image(
            hough_lines_img,
            str(segmented_out_dir / f"{image_filename}_with_hough_lines.jpg"),
        )
        print(f"  独立line_connector模型检测到 {line_connector_count} 个实例")

        text_results = full_image_text_results
        chip_resolution = {"pairs": [], "model": {}}

        if text_results:
            # Chip矩形框内的扩展结果
            text_result_file = output_path / "text_results.txt"
            
            # 在原图上显示chip矩形框位置
            use_fasttext = not (ABLATION_AVAILABLE and ABLATION.disable_sa_ctpn)
            
            # 7. 【应用处理】将处理后的chip区域结果放回原图像的对应位置
            try:
                # 使用np.where来更新image_without_segments，只在chip扩展区域设置背景色
                if not use_fasttext:
                    print("[消融 w/o SA-CTPN] 跳过 FastText 分类器")
                    classifier = None
                else:
                    # 使用绝对路径来确保模型文件可以被找到
                    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.join('FastText', 'component_fasttext.bin'))
                    # 只缓存分类模型，不缓存各图片的分类结果。
                    if self._fasttext_classifier is None or self._fasttext_model_path != model_path:
                        self._fasttext_classifier = FastTextComponentClassifier(model_path)
                        self._fasttext_model_path = model_path
                    classifier = self._fasttext_classifier
                
                # 其他非line类别设置为背景色
                classification_results = []
                successful_results = [result for result in text_results if result.get('success')]
                if classifier is not None:
                    for result in successful_results:
                        extracted_content = result.get('extracted_content', str(result.get('data', '')))
                        classification_results.append(classifier.predict(extracted_content, text_bbox=result.get('bbox_coords'), chip_boxes=primary_chip_boxes))
                else:
                    classification_results = [{'predicted_label': '未知', 'confidence': 0.0, 'classification_source': 'disabled'} for _ in successful_results]

            except Exception as e:
                print(f"  FastText分类器初始化或预测失败: {e}")
                classification_results = [None] * len([r for r in text_results if r.get('success')])

            # 保存原始处理后的图像到segmented_out目录（因为没有分割内容可以移除）
            # 初始化文本处理器并识别text类别的文本
            match_dir = output_path / "match"
            match_dir.mkdir(parents=True, exist_ok=True)
            classification_results = apply_post_fasttext_tackle(
                classification_results,
            )
        # 在固定 OCR 结果上解析芯片文本角色及引脚关系，不重新识别图像。
            chip_resolution = self._resolve_chip_texts(
                successful_results,
                classification_results,
                primary_chip_boxes,
                output_path,
            )
            classification_results = chip_resolution["classifications"]
            pin_match_results = chip_resolution["pairs"]

            matches = []
            chip_pin_bindings = []
            
            # 写入结果文件
            with open(text_result_file, 'w', encoding='utf-8') as f:
                f.write("文本识别与分类结果:\n")  # 更新文件头
                
                # 跟踪分类结果的索引
                classification_idx = 0
                
                for result in text_results:
                    if result['success']:
                        # 收集所有text类别的裁剪图像数据
                        extracted_content = result.get('extracted_content', str(result.get('data', '')))
                        
                        # 获取对应的分类结果
                        classification_result = None
                        if classification_idx < len(classification_results):
                            classification_result = classification_results[classification_idx]
                            classification_idx += 1
                        
                        # 根据class_names_2class确定类别名称
                        raw_content = result.get("raw_extracted_content", extracted_content)
                        corrections = result.get("text_corrections", [])
                        bbox_coords = result["bbox_coords"]
                        if corrections:
                            correction_text = "; ".join(corrections)
                            f.write(f"OCR原始文本: {raw_content}, 规范化文本: {extracted_content}, 纠正规则: {correction_text}, 文本坐标: {bbox_coords}\n")
                        else:
                            f.write(f"文本结果: {extracted_content}, 文本坐标: {bbox_coords}\n")
                        
                        # 如果分类成功，写入分类结果
                        if classification_result:
                            f.write(f"分类结果: {classification_result['predicted_label']}, 置信度: {classification_result['confidence']}\n")
                        else:
                            f.write(f"分类结果: 未分类\n")
                    else:
                        f.write(f"图像名称: {result['image_name']}, 坐标: {result['bbox_coords']}, 识别失败: {result.get('error', 'Unknown error')}\n")
                
                # 添加分割结果
                if segmentation_info:
                    f.write("\n分割结果:\n")
                    for seg_info in segmentation_info:
                        f.write(f"类别: {seg_info['class_name']}, 检测框坐标: {seg_info['bbox_coords']}, 分割坐标: {seg_info['mask_coords'][:10]}... (置信度: {seg_info['confidence']:.2f})\n")  # 只显示前10个坐标点以避免输出过长
                            
                # 收集文本识别结果用于匹配
                match_dir = output_path / "match"
                match_dir.mkdir(parents=True, exist_ok=True)
                text_category_file = match_dir / "text_category.txt"
                category_file = open(text_category_file, "w", encoding="utf-8")

                text_data = []
                classification_idx = 0
                for result in text_results:
                    if result['success']:
                        extracted_content = result.get('extracted_content', str(result.get('data', '')))
                        classification_result = None
                        if classification_idx < len(classification_results):
                            classification_result = classification_results[classification_idx]
                        classification_idx += 1

                        # 如果是text类别，准备进行文本识别
                        if (classification_result and classification_result.get('predicted_label') not in (None, 'unknown', '未知')):
                            text_category = classification_result['predicted_label']
                            text_confidence = float(classification_result.get('confidence', 0.0))
                        else:
                            text_category = '其他'
                            text_confidence = 0.0

                        # 如果是text类别，扩大检测框
                        if (classification_result and
                                classification_result.get('predicted_label') not in (None, 'unknown', '未知')):
                            text_category = classification_result['predicted_label']
                            text_confidence = float(classification_result.get('confidence', 0.0))
                        else:
                            text_confidence = 0.8

                        classification_source = (classification_result or {}).get(
                            'classification_source', 'rule'
                        )
                        source_name = (
                            'fasttext' if classification_source == 'fasttext'
                            else 'principle'
                        )
                        # 仅为参与引脚名称距离筛选的文本附加归一化距离。
                        distance_suffix = ""
                        if classification_result and 'pin_filter_distance' in classification_result:
                            filter_distance = classification_result['pin_filter_distance']
                            distance_suffix = (
                                f", 距离: {filter_distance:.6f}"
                                if filter_distance is not None else ", 距离: 无法计算"
                            )
                        category_file.write(
                            f"文本内容: {extracted_content}, 文本框位置: {result['bbox_coords']}, "
                            f"属性: {text_category}, from: {source_name}{distance_suffix}\n"
                        )
                        text_data.append({
                            'text': extracted_content,
                            'coord': result['bbox_coords'],
                            'category': text_category,
                            'conf': text_confidence,
                            'ocr_source': result.get('ocr_source', 'full_image_ocr'),
                        })

                category_file.close()

                # 将芯片型号和已匹配的引脚编号、名称绑定到主芯片。
                chip_pin_bindings = build_chip_pin_bindings(
                    pin_match_results,
                    text_data,
                    primary_chip_boxes,
                    model_info=chip_resolution["model"],
                )
                write_chip_pin_bindings(chip_pin_bindings, output_path)

                # 收集元件检测结果用于匹配
                component_data = []
                for seg_info in segmentation_info:
                    if seg_info['bbox_coords']:
                        component_data.append({
                            'category': seg_info['class_name'],
                            'bbox': seg_info['bbox_coords'],
                            'conf': seg_info['confidence'],
                            'segmentation': seg_info['mask_coords'],
                            **{key: seg_info[key] for key in ('source_class_id', 'source_class_name') if key in seg_info}
                        })
                
                # 将端点检测结果也加入元件匹配
                for ep in endpoint_data:
                    component_data.append(ep)
                            
                # 如果有文本和元件数据，执行匹配
                matcher = self._get_text_component_matcher()
                if text_data or component_data:
                    matches = self._bind_component_texts(
                        matcher, text_data, component_data, chip_pin_bindings,
                    )

                    # 将匹配结果写入文件
                    match_result_str = matcher.format_match_results(matches)
                    f.write(match_result_str)
                                
                    # 如果有text类别的图像，进行并发文本识别
                    try:
                        visualization_path = matcher.save_visualization(matches, text_data, str(output_path))
                        print(f"  匹配可视化结果已保存到: {visualization_path}")
                    except Exception as e:
                        print(f"  保存可视化结果时出错: {e}")
                        # 保存文本识别结果到txt文件
                        try:
                            visualization_path = str(Path(output_path) / "matching_result.png")
                            matcher.visualize_matching_result(matches, text_data, 800, 600, visualization_path)
                            print(f"  匹配可视化结果已保存到: {visualization_path}")
                        except Exception as e2:
                            print(f"  备用保存方式也失败: {e2}")
            component_text_txt, component_text_png = matcher.save_component_text_match_artifacts(
                      matches, text_data, str(output_path), original_image
            )
            print(f"  器件-文本绑定明细已保存到: {component_text_txt}")
            print(f"  器件-文本绑定可视化已保存到: {component_text_png}")
            print(f"  文本识别结果已保存到: {text_result_file}")
            # 保留原始 OCR 与芯片归属供检查，只向下游传递过滤视图，
            # 防止“仅收纳”说明文字通过原始 OCR 输入再次参与处理。
            write_chip_collected_texts(matches, output_path)
            downstream_text_results, _ = prepare_downstream_text_inputs(text_results, matches)
            
            self._generate_topology_and_new_netlist(
                image_path=image_path, output_path=output_path,
                without_segments_path=segmented_out_dir / f"{image_filename}_without_segments.jpg",
                original_image=original_image, segmentation_info=segmentation_info,
                endpoint_data=endpoint_data, text_results=downstream_text_results,
                matches=matches, chip_resolution=chip_resolution,
                explanatory_texts=matcher.last_explanatory_texts,
                lack_component_texts=matcher.last_lack_component_texts,
            )

        # 没有成功 OCR 时也创建空的器件—文本产物，保证每个数据目录的输出结构一致。
        if not text_results:
            # 空 OCR 也保存明确的空引脚关系，保证统一评测保留该图而不是报缺文件。
            chip_resolution = self._resolve_chip_texts([], [], primary_chip_boxes, output_path)
            write_chip_pin_bindings([], output_path)
            empty_matcher = self._get_text_component_matcher()
            # 没有文字也保留全部分割器件及端点，体现器件允许零文本的约束。
            empty_components = [dict(category=s['class_name'], bbox=s['bbox_coords'],
                                     conf=s['confidence'], segmentation=s['mask_coords'],
                                     **{k: s[k] for k in ('source_class_id', 'source_class_name') if k in s})
                                for s in segmentation_info if s.get('bbox_coords')]
            empty_components.extend(endpoint_data)
            empty_matches, _, _ = empty_matcher.optimal_text_component_matching([], empty_components)
            empty_matcher.save_component_text_match_artifacts(
                empty_matches, [], str(output_path), original_image
            )
            # 空 OCR 不影响几何网络生成；前置语义为空时明确保留未知状态。
            self._generate_topology_and_new_netlist(
                image_path=image_path, output_path=output_path,
                without_segments_path=segmented_out_dir / f"{image_filename}_without_segments.jpg",
                original_image=original_image, segmentation_info=segmentation_info,
                endpoint_data=endpoint_data, text_results=[], matches=empty_matches,
                chip_resolution=chip_resolution, explanatory_texts=[], lack_component_texts=[],
            )

        # 此处仅输出诊断可视化，不重新修改匹配结果。
        # 即使 OCR 或芯片结果为空，也输出原图概览。
        try:
            visualization_path = save_pin_match_visualization(
                image_path, chip_resolution, output_path
            )
            print(f"  引脚匹配可视化已保存到: {visualization_path}")
        except Exception as e:
            print(f"  警告: 引脚匹配可视化生成失败: {e}")

        print(f"  分割结果已保存到: {output_path}")

    def _generate_topology_and_new_netlist(
            self, *, image_path, output_path, without_segments_path, original_image,
            segmentation_info, endpoint_data, text_results, matches, chip_resolution,
            explanatory_texts, lack_component_texts):
        """导线算法继续消费前置视图，新网表只组装绑定与拓扑的权威输出。"""
        from .new_netlist_generator import NewNetlistGenerator

        if not without_segments_path.exists():
            raise FileNotFoundError(f"未找到固定导线输入: {without_segments_path}")
        components = [dict(category=s['class_name'], bbox=s['bbox_coords'],
                           conf=s['confidence'], segmentation=s['mask_coords'],
                           **{k: s[k] for k in ('source_class_id', 'source_class_name') if k in s})
                      for s in segmentation_info if s.get('bbox_coords')]
        components.extend(endpoint_data)
        if self.allowed_component_categories is not None:
            if any(c["category"] not in self.allowed_component_categories for c in components):
                raise ValueError("四类实验出现范围外器件，拒绝进入导线拓扑")
        texts = [dict(text=t.get('extracted_content', str(t.get('data', ''))),
                      coord=t['bbox_coords'], conf=float(t.get('ocr_confidence', 0.8)))
                 for t in text_results if t.get('success')]
        result = self._get_line_connection_detector().detect_line_connections(
            str(without_segments_path), str(output_path / 'connect_process'), Path(image_path).stem,
            components=components, texts=texts,
            original_image=cv2.imread(str(without_segments_path)), source_image=original_image,
            chip_resolution=chip_resolution,
            topology_texts=self._topology_text_geometry(output_path, texts),
        )
        if result is None:
            raise RuntimeError('导线拓扑生成失败，不能输出空网表冒充成功')
        netlist = NewNetlistGenerator().generate(
            matches=matches, chip_resolution=chip_resolution, topology=result['topology'],
            connections=result['connections'], explanatory_texts=explanatory_texts,
            lack_component_texts=lack_component_texts,
            provenance={'image_path': str(image_path), 'input_mode': 'live_pipeline',
                        'pin_matcher': self.pin_matcher,
                        'ablation_module': self.ablation if self.ablation != 'none' else None},
            output_dir=str(output_path), filename='new_netlist.json',
        )
        print(f"  新网表已生成: {output_path}/new_netlist.json")
        print(f"  新网表概要: {netlist['summary']}")
        # 两个源 JSON 均已落盘后直接转换，正常 OCR 与空 OCR 分支共用此出口。
        self._convert_generated_netlist(output_path)
        return netlist

    @staticmethod
    def _convert_generated_netlist(output_path):
        """自动导出单图目标网表；待复核/异常向上传递，避免主流程记录虚假成功。"""
        from tools.convert_existing_netlist import export_netlist

        output_path = Path(output_path)
        converted, audit, path = export_netlist(
            output_path / 'new_netlist.json', output_path)
        if audit['status'] != 'passed':
            raise RuntimeError(
                f"网表转换未通过核查，候选结果: {path}；"
                f"请查看 {output_path / 'conversion_audit.json'}")
        print(f"  转换后的目标网表已生成: {path}")
        print(f"  目标网表包含 {len(converted['components'])} 个对象、"
              f"{len(converted['connections'])} 条连接")
        return converted

    @staticmethod
    def _topology_text_geometry(output_path, fallback):
        """只读取本图已保存的完整 OCR 框供导线去噪，不重跑 OCR 或改绑定视图。"""
        import json
        ocr_path = Path(output_path) / 'ocr' / 'ocr_results.json'
        if not ocr_path.exists():
            return fallback
        saved = json.loads(ocr_path.read_text(encoding='utf-8'))
        return [dict(text=t.get('text'), coord=t.get('bbox'))
                for t in saved.get('final_results', []) if t.get('bbox')]
