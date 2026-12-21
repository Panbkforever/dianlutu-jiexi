#!/usr/bin/env python3
"""为完整电路图生成去文本/端点副本，并组装 11 类 YOLO-Seg 数据集。

脚本遵循当前正式推理流程的有效擦除逻辑：

1. 在专用 YOLO 环境预计算端点、line_connector 和第一阶段 chip 定位；
2. 在 gpu 环境对原图 OCR，用端点/连接点证据过滤并执行引脚带补识别；
3. 只擦除采用的 OCR 多边形和端点，明确不擦除 line_connector；
4. 将处理图加入原始数据集，并报告擦除区域与 GT 的潜在冲突。

只有完整电路图进入 OCR/端点流程；单器件图只保留原图，不做无意义的重复
扩增。默认按当前数据集命名约定筛选，也可以用显式清单覆盖。脚本不会修改源数据集。
"""

from __future__ import annotations

import sys as _endpoint_sys
from pathlib import Path as _EndpointPath
_endpoint_root = str(_EndpointPath(__file__).resolve().parents[1])
if _endpoint_root not in _endpoint_sys.path:
    _endpoint_sys.path.insert(0, _endpoint_root)
from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES, CIRCLE_CATEGORIES, endpoint_category)


import argparse
import csv
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
except ModuleNotFoundError as exc:  # 允许在未激活项目环境时正常查看 --help
    cv2 = None
    np = None
    CV_IMPORT_ERROR = exc
else:
    CV_IMPORT_ERROR = None


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
DEFAULT_CLASS_NAMES = {
    0: "arrow",
    1: "capacitor",
    2: "chip",
    3: "ground",
    4: "line",
    5: "motor",
    6: "resistor",
    7: "zener_diode",
    8: "mov",
    9: "fuse",
    10: "inductor",
}


@dataclass(frozen=True)
class SegInstance:
    """一条 YOLO-Seg 多边形标注。"""

    line_number: int
    class_id: int
    points: np.ndarray


@dataclass(frozen=True)
class ConflictRecord:
    """一个 GT 实例与擦除掩码的重叠统计。"""

    split: str
    image: str
    label_line: int
    class_id: int
    class_name: str
    gt_pixels: int
    removed_pixels: int
    removed_ratio: float
    text_removed_pixels: int
    endpoint_removed_pixels: int
    severity: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成处理后的 YOLO-Seg 数据集，并输出擦除区域与 GT 标签冲突报告。"
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=REPO_ROOT / "runs" / "yolo_v8_seg" / "seg_repaired18_20260924",
        help="源数据集根目录，要求包含 images/train、images/val、labels/train、labels/val。",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "runs" / "yolo_v8_seg" / "seg_stage2_mixed_20260924",
        help="新数据集输出目录；为避免覆盖，默认要求该目录不存在或为空。",
    )
    parser.add_argument(
        "--endpoint-model",
        type=Path,
        default=REPO_ROOT / "runs" / "endDetect" / "best.pt",
        help="triend/circlend 端点检测模型路径。",
    )
    parser.add_argument(
        "--line-connector-model",
        type=Path,
        default=REPO_ROOT / "runs" / "line_connector_seg" / "train" / "schematic_seg_run13" / "weights" / "best.pt",
        help="独立 line_connector 分割模型；只作为 OCR 后验过滤证据，不从处理图擦除。",
    )
    parser.add_argument(
        "--segmentation-model",
        type=Path,
        default=REPO_ROOT / "runs" / "yolo_v8_seg" / "training_runs" / "stage1_repaired18_yolov8x_736_20260924" / "weights" / "best.pt",
        help="第一阶段分割模型；只缓存 chip 框供引脚带 OCR 使用。",
    )
    parser.add_argument(
        "--prediction-cache",
        type=Path,
        default=None,
        help="几何模型预测缓存 JSONL。默认与输出目录同级，文件名带 geometric_predictions。",
    )
    parser.add_argument(
        "--prepare-cache-only",
        action="store_true",
        help="仅用 YOLO 环境预计算端点、连接点和 chip 定位，不加载 OCR、不生成数据集。",
    )
    parser.add_argument(
        "--full-image-manifest",
        type=Path,
        default=None,
        help=(
            "可选的完整电路图清单，每行写 train/文件名 或 val/文件名；"
            "不提供时按当前数据集约定，将不含中文字符的文件名视为完整电路图。"
        ),
    )
    parser.add_argument("--device", default=None, help="端点模型设备，例如 0、1 或 cpu；默认自动选择。")
    parser.add_argument("--endpoint-conf", type=float, default=0.25, help="端点检测置信度阈值。")
    parser.add_argument("--endpoint-iou", type=float, default=0.45, help="端点检测 NMS IoU 阈值。")
    parser.add_argument("--segmentation-conf", type=float, default=0.5, help="连接点和第一阶段分割置信度阈值。")
    parser.add_argument("--segmentation-imgsz", type=int, default=736, help="连接点和第一阶段分割推理尺寸。")
    parser.add_argument("--ocr-score", type=float, default=0.5, help="整图 OCR 最低置信度阈值。")
    parser.add_argument("--ocr-high-score", type=float, default=0.8, help="整图 OCR 高置信度阈值。")
    parser.add_argument("--ocr-scale", type=float, default=1.0, help="整图 OCR 输入缩放倍数。")
    parser.add_argument(
        "--warning-ratio",
        type=float,
        default=0.01,
        help="擦除像素占 GT 面积达到该比例时标为 warning。",
    )
    parser.add_argument(
        "--high-ratio",
        type=float,
        default=0.05,
        help="擦除像素占 GT 面积达到该比例时标为 high。",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=217,
        help="预期源图总数，不一致则在模型推理前终止；设为 0 可关闭检查。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖输出目录中的同名文件，但不会删除目录内其他文件。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅处理前 N 张图，用于冒烟测试；0 表示全部处理。",
    )
    return parser.parse_args()


def validate_thresholds(args: argparse.Namespace) -> None:
    """尽早拒绝会让报告失真的参数。"""
    if not 0.0 <= args.endpoint_conf <= 1.0:
        raise ValueError("--endpoint-conf 必须位于 [0, 1]")
    if not 0.0 <= args.endpoint_iou <= 1.0:
        raise ValueError("--endpoint-iou 必须位于 [0, 1]")
    if not 0.0 <= args.segmentation_conf <= 1.0:
        raise ValueError("--segmentation-conf 必须位于 [0, 1]")
    if args.segmentation_imgsz <= 0:
        raise ValueError("--segmentation-imgsz 必须大于 0")
    if not 0.0 <= args.ocr_score <= args.ocr_high_score <= 1.0:
        raise ValueError("OCR 阈值必须满足 0 <= ocr-score <= ocr-high-score <= 1")
    if args.ocr_scale <= 0:
        raise ValueError("--ocr-scale 必须大于 0")
    if not 0.0 <= args.warning_ratio <= args.high_ratio <= 1.0:
        raise ValueError("冲突阈值必须满足 0 <= warning-ratio <= high-ratio <= 1")
    if args.limit < 0:
        raise ValueError("--limit 不能小于 0")


def list_images(directory: Path) -> List[Path]:
    """列出目录直属层级的图像，并保证执行顺序稳定。"""
    if not directory.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {directory}")
    images = sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: (path.stem.casefold(), path.suffix.casefold()),
    )
    stems = Counter(path.stem for path in images)
    duplicate_stems = sorted(stem for stem, count in stems.items() if count > 1)
    if duplicate_stems:
        raise ValueError(f"同一目录存在重名图像（扩展名不同）: {duplicate_stems[:10]}")
    return images


def validate_source_dataset(source_root: Path, expected_count: int) -> Dict[str, List[Path]]:
    """检查数据集结构、图片数量以及图片和标签的一一对应。"""
    source_root = source_root.resolve()
    split_images: Dict[str, List[Path]] = {}
    missing_labels: List[str] = []
    orphan_labels: List[str] = []

    for split in ("train", "val"):
        image_dir = source_root / "images" / split
        label_dir = source_root / "labels" / split
        if not label_dir.is_dir():
            raise FileNotFoundError(f"标签目录不存在: {label_dir}")
        images = list_images(image_dir)
        split_images[split] = images
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in label_dir.glob("*.txt") if path.is_file()}
        missing_labels.extend(f"{split}/{stem}" for stem in sorted(image_stems - label_stems))
        orphan_labels.extend(f"{split}/{stem}" for stem in sorted(label_stems - image_stems))

    if missing_labels:
        raise ValueError(f"以下图片缺少标签文件: {missing_labels[:20]}")
    if orphan_labels:
        raise ValueError(f"以下标签找不到对应图片: {orphan_labels[:20]}")

    total = sum(len(items) for items in split_images.values())
    if expected_count and total != expected_count:
        raise ValueError(
            f"源数据集共有 {total} 张图，不是预期的 {expected_count} 张；"
            "请确认路径，或显式传入 --expected-count 0 关闭检查。"
        )
    return split_images


def select_full_images(
    split_images: Dict[str, List[Path]],
    manifest_path: Optional[Path],
) -> Tuple[Dict[str, List[Path]], str]:
    """选择需要进入 OCR/端点流程的完整电路图。"""
    available = {
        f"{split}/{path.name}": path
        for split, paths in split_images.items()
        for path in paths
    }
    if manifest_path is not None:
        manifest_path = manifest_path.resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"完整图清单不存在: {manifest_path}")
        selected_keys = []
        for line_number, raw_line in enumerate(
            manifest_path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            value = raw_line.strip()
            if not value or value.startswith("#"):
                continue
            value = value.replace("\\", "/")
            if value not in available:
                raise ValueError(
                    f"{manifest_path}:{line_number} 找不到对应源图: {value}"
                )
            selected_keys.append(value)
        if len(selected_keys) != len(set(selected_keys)):
            raise ValueError(f"完整图清单存在重复项: {manifest_path}")
        selection_method = f"manifest:{manifest_path}"
    else:
        selected_keys = [
            key for key in available if not CJK_PATTERN.search(Path(key).name)
        ]
        selection_method = "filename_without_cjk"

    selected_set = set(selected_keys)
    selected = {
        split: [path for path in paths if f"{split}/{path.name}" in selected_set]
        for split, paths in split_images.items()
    }
    if not any(selected.values()):
        raise ValueError("没有选中任何完整电路图")
    return selected, selection_method


def prepare_output(output_root: Path, overwrite: bool) -> None:
    """创建输出结构；默认不允许在非空目录中继续，避免混入旧结果。"""
    if output_root.exists() and any(output_root.iterdir()) and not overwrite:
        raise FileExistsError(
            f"输出目录非空: {output_root}。请更换目录，或确认后使用 --overwrite。"
        )
    directories = [
        output_root / "images" / "train",
        output_root / "images" / "val",
        output_root / "labels" / "train",
        output_root / "labels" / "val",
        output_root / "validation_original" / "images",
        output_root / "validation_original" / "labels",
        output_root / "validation_processed_full" / "images",
        output_root / "validation_processed_full" / "labels",
        output_root / "qc" / "previews" / "train",
        output_root / "qc" / "previews" / "val",
        output_root / "qc" / "ocr" / "train",
        output_root / "qc" / "ocr" / "val",
        output_root / "reports",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def read_seg_instances(label_path: Path, width: int, height: int) -> List[SegInstance]:
    """读取分割多边形；兼容 line_connector 的历史两点线段标注。"""
    instances: List[SegInstance] = []
    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5 or (len(parts) - 1) % 2:
            raise ValueError(f"{label_path}:{line_number} 不是有效的坐标序列")
        try:
            class_id = int(parts[0])
            coordinates = np.asarray([float(value) for value in parts[1:]], dtype=np.float32).reshape(-1, 2)
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_number} 包含非法数值") from exc
        if class_id not in DEFAULT_CLASS_NAMES:
            raise ValueError(f"{label_path}:{line_number} 含非法类别 {class_id}")
        if len(coordinates) < 3:
            raise ValueError(f"{label_path}:{line_number} 的分割多边形不足 3 个点")
        if np.any(coordinates < 0.0) or np.any(coordinates > 1.0):
            raise ValueError(f"{label_path}:{line_number} 存在超出 [0, 1] 的归一化坐标")
        points = np.empty_like(coordinates)
        points[:, 0] = np.clip(coordinates[:, 0] * width, 0, max(0, width - 1))
        points[:, 1] = np.clip(coordinates[:, 1] * height, 0, max(0, height - 1))
        instances.append(SegInstance(line_number=line_number, class_id=class_id, points=points))
    return instances


def polygon_mask(shape: Tuple[int, int], points: np.ndarray) -> np.ndarray:
    """把多边形或历史两点线段转换为 uint8 二值掩码。"""
    mask = np.zeros(shape, dtype=np.uint8)
    integer_points = np.rint(points).astype(np.int32)
    if len(integer_points) >= 3:
        cv2.fillPoly(mask, [integer_points], 255)
    elif len(integer_points) == 2:
        cv2.line(mask, tuple(integer_points[0]), tuple(integer_points[1]), 255, 3)
    return mask


def normalized_polygon(points: Any, width: int, height: int) -> Optional[np.ndarray]:
    """清理模型返回的多边形坐标，裁剪到当前图像范围。"""
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] != 2:
        return None
    if not np.isfinite(array).all():
        return None
    array[:, 0] = np.clip(array[:, 0], 0, max(0, width - 1))
    array[:, 1] = np.clip(array[:, 1], 0, max(0, height - 1))
    if abs(float(cv2.contourArea(array))) < 1.0:
        return None
    return array


def unique_ocr_polygons(text_results: Sequence[Dict[str, Any]], width: int, height: int) -> List[np.ndarray]:
    """拆分文本会共享父框；去重后只擦除一次父框。"""
    polygons: List[np.ndarray] = []
    seen = set()
    for result in text_results:
        if result.get("defer_mask") or result.get("mask_enabled") is False:
            continue
        polygon = normalized_polygon(result.get("mask_polygon", result.get("polygon", [])), width, height)
        if polygon is None:
            continue
        # 与正式推理流程一致：OpenCV 前直接转 int32（向零截断），不做四舍五入。
        key = tuple(polygon.astype(np.int32).reshape(-1).tolist())
        if key in seen:
            continue
        seen.add(key)
        polygons.append(polygon)
    return polygons


def endpoint_predictions(model: Any, image: np.ndarray, conf: float, iou: float, device: str) -> List[Dict[str, Any]]:
    """执行一次端点检测，按模型类别名返回全部端点框。"""
    height, width = image.shape[:2]
    names = model.names
    names = names if isinstance(names, dict) else dict(enumerate(names))
    detections: List[Dict[str, Any]] = []
    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        save=False,
        show=False,
        verbose=False,
        device=device,
    )
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        for box, class_value, score_value in zip(
            boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()
        ):
            class_id = int(class_value)
            if class_id not in names or endpoint_category(names[class_id]) not in SYMBOL_ENDPOINT_CATEGORIES:
                continue
            # 与 utils/image_processor.py 当前逻辑保持一致，四个坐标均直接取 int。
            x1, y1, x2, y2 = map(int, box)
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": names[class_id],
                    "confidence": float(score_value),
                    "bbox": [x1, y1, x2, y2],
                }
            )
    return detections


def geometric_predictions(
    image: np.ndarray,
    endpoint_model: Any,
    connector_model: Any,
    segmentation_model: Any,
    device: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """在专用 YOLO 环境中提取 OCR 所需的几何证据。"""
    endpoints = endpoint_predictions(
        endpoint_model, image, args.endpoint_conf, args.endpoint_iou, device
    )
    connector_polygons: List[List[List[float]]] = []
    connector_results = connector_model.predict(
        source=image,
        conf=args.segmentation_conf,
        iou=0.35,
        imgsz=args.segmentation_imgsz,
        save=False,
        verbose=False,
        device=device,
    )
    for result in connector_results:
        if result.masks is None:
            continue
        for polygon in result.masks.xy:
            points = np.asarray(polygon, dtype=np.float32)
            if points.ndim == 2 and len(points) >= 3:
                connector_polygons.append(points.tolist())

    chip_candidates: List[Dict[str, Any]] = []
    segmentation_results = segmentation_model.predict(
        source=image,
        conf=args.segmentation_conf,
        iou=0.45,
        imgsz=args.segmentation_imgsz,
        save=False,
        verbose=False,
        device=device,
    )
    for result in segmentation_results:
        if result.boxes is None:
            continue
        for box, class_value, score_value in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            if int(class_value) != 2:
                continue
            chip_candidates.append({
                "class_id": 2,
                "class_name": "chip",
                "bbox_coords": [int(value) for value in box],
                "confidence": float(score_value),
                "segmentation_source": "stage1_original",
            })
    return {
        "endpoints": endpoints,
        "connector_polygons": connector_polygons,
        "chip_candidates": chip_candidates,
    }


def write_prediction_cache(
    cache_path: Path,
    jobs: Sequence[Tuple[str, Path]],
    endpoint_model: Any,
    connector_model: Any,
    segmentation_model: Any,
    device: str,
    args: argparse.Namespace,
) -> None:
    """原子写入几何预测缓存，避免中断后留下看似完整的文件。"""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".incomplete")
    with temporary.open("w", encoding="utf-8") as handle:
        for index, (split, image_path) in enumerate(jobs, start=1):
            print(f"[{index}/{len(jobs)}] cache {split}/{image_path.name}")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法读取图像: {image_path}")
            height, width = image.shape[:2]
            record = {
                "split": split,
                "image": image_path.name,
                "width": width,
                "height": height,
                **geometric_predictions(
                    image, endpoint_model, connector_model, segmentation_model,
                    device, args,
                ),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    temporary.replace(cache_path)


def load_prediction_cache(
    cache_path: Path, jobs: Sequence[Tuple[str, Path]]
) -> Dict[str, Dict[str, Any]]:
    """严格校验缓存恰好覆盖当前完整图清单。"""
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"几何预测缓存不存在: {cache_path}；请先在 YOLO 环境运行 --prepare-cache-only"
        )
    records: Dict[str, Dict[str, Any]] = {}
    for line_number, raw_line in enumerate(
        cache_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        key = f"{record.get('split')}/{record.get('image')}"
        if key in records:
            raise ValueError(f"缓存第 {line_number} 行重复: {key}")
        records[key] = record
    expected = {f"{split}/{path.name}" for split, path in jobs}
    missing = sorted(expected - set(records))
    extra = sorted(set(records) - expected)
    if missing or extra:
        raise ValueError(
            f"缓存与完整图清单不一致: missing={missing[:10]}, extra={extra[:10]}"
        )
    return records


def build_removal_masks(
    shape: Tuple[int, int],
    text_polygons: Sequence[np.ndarray],
    endpoints: Sequence[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """分别构造文本、端点及二者并集掩码。"""
    height, width = shape
    text_mask = np.zeros((height, width), dtype=np.uint8)
    endpoint_mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in text_polygons:
        cv2.fillPoly(text_mask, [polygon.astype(np.int32)], 255)
    for endpoint in endpoints:
        x1, y1, x2, y2 = endpoint["bbox"]
        if endpoint_category(endpoint.get("class_name")) in CIRCLE_CATEGORIES:
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
            cv2.ellipse(endpoint_mask, center, axes, 0, 0, 360, 255, -1)
        else:
            endpoint_mask[y1:y2, x1:x2] = 255
    union_mask = cv2.bitwise_or(text_mask, endpoint_mask)
    return text_mask, endpoint_mask, union_mask


def severity_for_ratio(ratio: float, warning_ratio: float, high_ratio: float) -> str:
    if ratio >= high_ratio:
        return "high"
    if ratio >= warning_ratio:
        return "warning"
    if ratio > 0:
        return "low"
    return "none"


def inspect_conflicts(
    split: str,
    image_name: str,
    instances: Sequence[SegInstance],
    shape: Tuple[int, int],
    text_mask: np.ndarray,
    endpoint_mask: np.ndarray,
    union_mask: np.ndarray,
    warning_ratio: float,
    high_ratio: float,
) -> List[ConflictRecord]:
    """逐实例计算擦除占 GT 面积的比例。"""
    records: List[ConflictRecord] = []
    for instance in instances:
        gt_mask = polygon_mask(shape, instance.points)
        gt_pixels = int(np.count_nonzero(gt_mask))
        if gt_pixels == 0:
            removed_pixels = text_pixels = endpoint_pixels = 0
            ratio = 0.0
        else:
            removed_pixels = int(np.count_nonzero(cv2.bitwise_and(gt_mask, union_mask)))
            text_pixels = int(np.count_nonzero(cv2.bitwise_and(gt_mask, text_mask)))
            endpoint_pixels = int(np.count_nonzero(cv2.bitwise_and(gt_mask, endpoint_mask)))
            ratio = removed_pixels / gt_pixels
        records.append(
            ConflictRecord(
                split=split,
                image=image_name,
                label_line=instance.line_number,
                class_id=instance.class_id,
                class_name=DEFAULT_CLASS_NAMES.get(instance.class_id, f"class_{instance.class_id}"),
                gt_pixels=gt_pixels,
                removed_pixels=removed_pixels,
                removed_ratio=ratio,
                text_removed_pixels=text_pixels,
                endpoint_removed_pixels=endpoint_pixels,
                severity=severity_for_ratio(ratio, warning_ratio, high_ratio),
            )
        )
    return records


def apply_background(image: np.ndarray, removal_mask: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """使用项目当前的背景色估计方法填充擦除区域。"""
    from utils.background_detector import get_background_color_advanced

    background = get_background_color_advanced(image)
    if isinstance(background, tuple):
        color = tuple(int(value) for value in background)
        fill = np.full_like(image, color)
    else:
        color = (int(background),)
        fill = np.full_like(image, color[0])
    processed = image.copy()
    processed[removal_mask == 255] = fill[removal_mask == 255]
    return processed, color


def draw_preview(
    original: np.ndarray,
    processed: np.ndarray,
    instances: Sequence[SegInstance],
    text_polygons: Sequence[np.ndarray],
    endpoints: Sequence[Dict[str, Any]],
    conflicts: Sequence[ConflictRecord],
) -> np.ndarray:
    """生成原图冲突标记与处理图的并排质检预览。"""
    left = original.copy()
    right = processed.copy()
    conflict_by_line = {record.label_line: record for record in conflicts}
    severity_colors = {
        "none": (80, 180, 80),
        "low": (0, 220, 220),
        "warning": (0, 140, 255),
        "high": (0, 0, 255),
    }

    for polygon in text_polygons:
        points = np.rint(polygon).astype(np.int32)
        overlay = left.copy()
        cv2.fillPoly(overlay, [points], (255, 120, 0))
        left = cv2.addWeighted(overlay, 0.28, left, 0.72, 0)
        cv2.polylines(left, [points], True, (255, 80, 0), 2, cv2.LINE_AA)

    for endpoint in endpoints:
        x1, y1, x2, y2 = endpoint["bbox"]
        overlay = left.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (180, 0, 255), -1)
        left = cv2.addWeighted(overlay, 0.28, left, 0.72, 0)
        cv2.rectangle(left, (x1, y1), (x2, y2), (180, 0, 255), 2)

    for instance in instances:
        points = np.rint(instance.points).astype(np.int32)
        conflict = conflict_by_line[instance.line_number]
        color = severity_colors[conflict.severity]
        cv2.polylines(left, [points], True, color, 2, cv2.LINE_AA)
        x = int(points[:, 0].min())
        y = max(16, int(points[:, 1].min()) - 4)
        label = f"{conflict.class_name}:{conflict.removed_ratio:.1%}"
        cv2.putText(left, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    cv2.putText(left, "original + removal/GT", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 220), 2)
    cv2.putText(right, "processed", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 220), 2)
    separator = np.full((original.shape[0], 8, 3), 230, dtype=np.uint8)
    if left.ndim == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if right.ndim == 2:
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    return np.concatenate([left, separator, right], axis=1)


def safe_write_image(path: Path, image: np.ndarray) -> None:
    """检查 OpenCV 写图结果，避免静默产生缺失样本。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"图像保存失败: {path}")


def copy_file(source: Path, destination: Path, overwrite: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"目标文件已存在: {destination}")
    shutil.copy2(source, destination)


def output_names(image_path: Path) -> Tuple[str, str]:
    """返回原图副本与处理图文件名；标签名使用对应 stem。"""
    return f"original__{image_path.name}", f"processed__{image_path.name}"


def copy_original_sample(
    split: str,
    image_path: Path,
    source_root: Path,
    output_root: Path,
    overwrite: bool,
) -> None:
    """把一张原图及其标签复制到混合训练/验证集，且不做任何预处理。"""
    original_name, _ = output_names(image_path)
    label_path = source_root / "labels" / split / f"{image_path.stem}.txt"
    copy_file(image_path, output_root / "images" / split / original_name, overwrite)
    copy_file(
        label_path,
        output_root / "labels" / split / f"{Path(original_name).stem}.txt",
        overwrite,
    )


def write_dataset_yaml(output_root: Path) -> None:
    """写出正式训练使用的 YOLO 数据配置。"""
    lines = [
        f"path: {output_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend(f"  {class_id}: {name}" for class_id, name in DEFAULT_CLASS_NAMES.items())
    (output_root / "segment_processed_v2.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    full_val_lines = [
        f"path: {output_root.resolve()}",
        "train: images/train",
        "val: validation_processed_full/images",
        "names:",
    ]
    full_val_lines.extend(
        f"  {class_id}: {name}" for class_id, name in DEFAULT_CLASS_NAMES.items()
    )
    (output_root / "segment_processed_full_val.yaml").write_text(
        "\n".join(full_val_lines) + "\n", encoding="utf-8"
    )


def write_conflict_csv(path: Path, records: Sequence[ConflictRecord]) -> None:
    fieldnames = list(ConflictRecord.__dataclass_fields__)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def summarize(
    source_root: Path,
    output_root: Path,
    split_images: Dict[str, List[Path]],
    full_images: Dict[str, List[Path]],
    selection_method: str,
    image_reports: Sequence[Dict[str, Any]],
    conflicts: Sequence[ConflictRecord],
    elapsed_seconds: float,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """汇总实际输出规模、完整图处理结果和标签重叠情况。"""
    severity_counts = Counter(record.severity for record in conflicts)
    image_severity: Dict[Tuple[str, str], str] = {}
    severity_order = {"none": 0, "low": 1, "warning": 2, "high": 3}
    for record in conflicts:
        key = (record.split, record.image)
        previous = image_severity.get(key, "none")
        if severity_order[record.severity] > severity_order[previous]:
            image_severity[key] = record.severity

    class_stats: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[ConflictRecord]] = defaultdict(list)
    for record in conflicts:
        grouped[record.class_name].append(record)
    for class_name, items in sorted(grouped.items()):
        class_stats[class_name] = {
            "instances": len(items),
            "overlap_instances": sum(item.removed_pixels > 0 for item in items),
            "warning_instances": sum(item.severity == "warning" for item in items),
            "high_instances": sum(item.severity == "high" for item in items),
            "mean_removed_ratio": float(np.mean([item.removed_ratio for item in items])),
            "max_removed_ratio": max(item.removed_ratio for item in items),
        }

    expected_processed = sum(len(items) for items in full_images.values())
    error_reports = [report for report in image_reports if report.get("status") == "error"]
    successful_reports = [report for report in image_reports if report.get("status") == "ok"]
    high_images = sorted(
        f"{split}/{name}" for (split, name), severity in image_severity.items() if severity == "high"
    )
    actual_counts = {
        "train_images": len(list_images(output_root / "images" / "train")),
        "train_labels": len(list((output_root / "labels" / "train").glob("*.txt"))),
        "mixed_val_images": len(list_images(output_root / "images" / "val")),
        "mixed_val_labels": len(list((output_root / "labels" / "val").glob("*.txt"))),
        "processed_full_val_images": len(
            list_images(output_root / "validation_processed_full" / "images")
        ),
        "processed_full_val_labels": len(
            list((output_root / "validation_processed_full" / "labels").glob("*.txt"))
        ),
        "original_full_val_images": len(
            list_images(output_root / "validation_original" / "images")
        ),
        "original_full_val_labels": len(
            list((output_root / "validation_original" / "labels").glob("*.txt"))
        ),
    }
    generation_complete = (
        not error_reports
        and len(successful_reports) == expected_processed
        and not args.limit
    )
    return {
        "source_root": str(source_root.resolve()),
        "output_root": str(output_root.resolve()),
        "source_counts": {split: len(items) for split, items in split_images.items()},
        "selection_method": selection_method,
        "selected_full_image_counts": {
            split: len(items) for split, items in full_images.items()
        },
        "single_component_counts": {
            split: len(split_images[split]) - len(full_images[split])
            for split in split_images
        },
        "expected_processed_full_images": expected_processed,
        "attempted_full_images": len(image_reports),
        "successful_processed_full_images": len(successful_reports),
        "failed_full_images": len(error_reports),
        "actual_output_counts": actual_counts,
        "ocr_text_regions": sum(report.get("ocr_text_regions", 0) for report in successful_reports),
        "endpoint_regions": sum(report.get("endpoint_regions", 0) for report in successful_reports),
        "removed_pixels": sum(report.get("removed_pixels", 0) for report in successful_reports),
        "overlap_instances_by_severity": dict(sorted(severity_counts.items())),
        "high_overlap_images": high_images,
        "high_overlap_image_count": len(high_images),
        "class_overlaps": class_stats,
        "errors": error_reports,
        "thresholds": {
            "endpoint_conf": args.endpoint_conf,
            "endpoint_iou": args.endpoint_iou,
            "ocr_score": args.ocr_score,
            "ocr_high_score": args.ocr_high_score,
            "ocr_scale": args.ocr_scale,
            "warning_ratio": args.warning_ratio,
            "high_ratio": args.high_ratio,
        },
        "generation_complete": generation_complete,
        "manual_review_required": bool(high_images),
        "training_ready": generation_complete and not high_images,
        "training_ready_note": (
            "生成完整；请复核 high_overlap_images 后再决定是否训练"
            if generation_complete
            else "生成不完整，请先处理 errors"
        ),
        "elapsed_seconds": elapsed_seconds,
    }


def process_one(
    split: str,
    image_path: Path,
    source_root: Path,
    output_root: Path,
    ocr_processor: Any,
    ocr_refiner: Any,
    evidence: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[ConflictRecord]]:
    """处理一张图片，写入数据集样本及完整质检材料。"""
    started_at = time.perf_counter()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    height, width = image.shape[:2]
    label_path = source_root / "labels" / split / f"{image_path.stem}.txt"
    instances = read_seg_instances(label_path, width, height)
    if evidence.get("width") != width or evidence.get("height") != height:
        raise ValueError(
            f"缓存尺寸与图像不一致: cache={evidence.get('width')}x{evidence.get('height')}, "
            f"image={width}x{height}"
        )

    endpoints = evidence.get("endpoints", [])
    connector_polygons = evidence.get("connector_polygons", [])
    _, endpoint_mask, _ = build_removal_masks((height, width), [], endpoints)
    connector_mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in connector_polygons:
        points = normalized_polygon(polygon, width, height)
        if points is not None:
            cv2.fillPoly(connector_mask, [points.astype(np.int32)], 255)
    endpoint_data = [
        {
            "category": endpoint_category(item["class_name"]),
            "bbox": item["bbox"],
            "bbox_coords": item["bbox"],
            "conf": item.get("confidence", 0.0),
        }
        for item in endpoints
    ]

    ocr_output = output_root / "qc" / "ocr" / split / image_path.stem
    text_results = ocr_processor.recognize(str(image_path), ocr_output)
    text_results = ocr_refiner.refine_with_endpoints(text_results, endpoint_data)
    text_results = ocr_refiner.refine_with_graphic_masks(
        text_results, endpoint_mask, connector_mask
    )
    pin_results = ocr_processor.recognize_chip_pin_numbers(
        str(image_path), evidence.get("chip_candidates", []), text_results,
        recognition_image=image,
    )
    if pin_results:
        text_results.extend(pin_results)
    text_polygons = unique_ocr_polygons(text_results, width, height)
    text_mask, endpoint_mask, removal_mask = build_removal_masks(
        (height, width), text_polygons, endpoints
    )
    processed, background_color = apply_background(image, removal_mask)
    conflicts = inspect_conflicts(
        split=split,
        image_name=image_path.name,
        instances=instances,
        shape=(height, width),
        text_mask=text_mask,
        endpoint_mask=endpoint_mask,
        union_mask=removal_mask,
        warning_ratio=args.warning_ratio,
        high_ratio=args.high_ratio,
    )

    original_name, processed_name = output_names(image_path)
    processed_destination = output_root / "images" / split / processed_name
    processed_label_destination = output_root / "labels" / split / f"{Path(processed_name).stem}.txt"
    safe_write_image(processed_destination, processed)
    copy_file(label_path, processed_label_destination, args.overwrite)

    if split == "val":
        copy_file(
            processed_destination,
            output_root / "validation_processed_full" / "images" / processed_name,
            args.overwrite,
        )
        copy_file(
            label_path,
            output_root / "validation_processed_full" / "labels" / f"{Path(processed_name).stem}.txt",
            args.overwrite,
        )

    preview = draw_preview(image, processed, instances, text_polygons, endpoints, conflicts)
    preview_path = output_root / "qc" / "previews" / split / f"{image_path.stem}.jpg"
    safe_write_image(preview_path, preview)

    report = {
        "status": "ok",
        "split": split,
        "image": image_path.name,
        "width": width,
        "height": height,
        "gt_instances": len(instances),
        "ocr_output_records": len(text_results),
        "pin_ocr_records": len(pin_results),
        "ocr_text_regions": len(text_polygons),
        "endpoint_regions": len(endpoints),
        "connector_regions": len(connector_polygons),
        "chip_candidates": len(evidence.get("chip_candidates", [])),
        "endpoint_detections": endpoints,
        "background_color_bgr": list(background_color),
        "removed_pixels": int(np.count_nonzero(removal_mask)),
        "removed_ratio_of_image": float(np.count_nonzero(removal_mask) / removal_mask.size),
        "high_conflict_instances": sum(item.severity == "high" for item in conflicts),
        "warning_conflict_instances": sum(item.severity == "warning" for item in conflicts),
        "preview": str(preview_path.resolve()),
        "processed_image": str(processed_destination.resolve()),
        "elapsed_seconds": time.perf_counter() - started_at,
    }
    return report, conflicts


def main() -> int:
    args = parse_args()
    validate_thresholds(args)
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    endpoint_model_path = args.endpoint_model.resolve()
    connector_model_path = args.line_connector_model.resolve()
    segmentation_model_path = args.segmentation_model.resolve()
    cache_path = (
        args.prediction_cache.resolve()
        if args.prediction_cache is not None
        else output_root.parent / f"{output_root.name}_geometric_predictions.jsonl"
    )

    split_images = validate_source_dataset(source_root, args.expected_count)
    full_images, selection_method = select_full_images(
        split_images, args.full_image_manifest
    )
    if CV_IMPORT_ERROR is not None:
        raise RuntimeError(
            "缺少 OpenCV 或 NumPy，请先激活项目训练/推理环境后再执行脚本"
        ) from CV_IMPORT_ERROR
    full_keys = {
        f"{split}/{path.name}"
        for split, paths in full_images.items()
        for path in paths
    }
    jobs = [(split, path) for split in ("train", "val") for path in full_images[split]]
    if args.limit:
        jobs = jobs[: args.limit]

    if args.prepare_cache_only:
        for name, path in (
            ("端点", endpoint_model_path),
            ("line_connector", connector_model_path),
            ("第一阶段分割", segmentation_model_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{name}模型不存在: {path}")
        if cache_path.exists() and not args.overwrite:
            raise FileExistsError(f"缓存已存在: {cache_path}；确认后使用 --overwrite")
        import torch
        from ultralytics import YOLO

        device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")
        print(f"YOLO几何证据预计算: {len(jobs)} 张，device={device}")
        write_prediction_cache(
            cache_path,
            jobs,
            YOLO(str(endpoint_model_path)),
            YOLO(str(connector_model_path)),
            YOLO(str(segmentation_model_path)),
            device,
            args,
        )
        print(f"几何预测缓存完成: {cache_path}")
        return 0

    evidence_by_key = load_prediction_cache(cache_path, jobs)
    prepare_output(output_root, args.overwrite)
    for split, paths in split_images.items():
        for image_path in paths:
            copy_original_sample(
                split, image_path, source_root, output_root, args.overwrite
            )
            if split == "val" and f"{split}/{image_path.name}" in full_keys:
                label_path = source_root / "labels" / split / f"{image_path.stem}.txt"
                copy_file(
                    image_path,
                    output_root / "validation_original" / "images" / image_path.name,
                    args.overwrite,
                )
                copy_file(
                    label_path,
                    output_root / "validation_original" / "labels" / label_path.name,
                    args.overwrite,
                )

    reports_dir = output_root / "reports"
    selected_lines = [
        f"{split}/{path.name}"
        for split in ("train", "val")
        for path in full_images[split]
    ]
    single_lines = [
        f"{split}/{path.name}"
        for split in ("train", "val")
        for path in split_images[split]
        if f"{split}/{path.name}" not in full_keys
    ]
    (reports_dir / "full_images_selected.txt").write_text(
        "\n".join(selected_lines) + "\n", encoding="utf-8"
    )
    (reports_dir / "single_components_skipped.txt").write_text(
        "\n".join(single_lines) + "\n", encoding="utf-8"
    )
    print(
        f"完整图选择方式: {selection_method}；"
        f"train={len(full_images['train'])}, val={len(full_images['val'])}"
    )

    # 构建阶段只加载 PaddleOCR；YOLO 证据来自专用训练环境生成的缓存。
    from utils.full_image_ocr import FullImageOCRProcessor
    from utils.ocr_evidence_refiner import OCREvidenceRefiner

    print(f"加载整图 OCR，score={args.ocr_score}, high={args.ocr_high_score}, scale={args.ocr_scale}")
    ocr_processor = FullImageOCRProcessor(
        score_threshold=args.ocr_score,
        high_conf_threshold=args.ocr_high_score,
        image_scale=args.ocr_scale,
    )
    ocr_refiner = OCREvidenceRefiner()
    image_reports: List[Dict[str, Any]] = []
    conflicts: List[ConflictRecord] = []
    started_at = time.perf_counter()

    for index, (split, image_path) in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] {split}/{image_path.name}")
        try:
            report, image_conflicts = process_one(
                split=split,
                image_path=image_path,
                source_root=source_root,
                output_root=output_root,
                ocr_processor=ocr_processor,
                ocr_refiner=ocr_refiner,
                evidence=evidence_by_key[f"{split}/{image_path.name}"],
                args=args,
            )
            image_reports.append(report)
            conflicts.extend(image_conflicts)
        except Exception as exc:
            error_report = {
                "status": "error",
                "split": split,
                "image": image_path.name,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            image_reports.append(error_report)
            print(f"  失败: {type(exc).__name__}: {exc}", file=sys.stderr)

    with (reports_dir / "per_image.jsonl").open("w", encoding="utf-8") as handle:
        for report in image_reports:
            handle.write(json.dumps(report, ensure_ascii=False) + "\n")
    write_conflict_csv(reports_dir / "conflicts.csv", conflicts)

    review_lines = sorted(
        {
            f"{record.split}/{record.image}"
            for record in conflicts
            if record.severity == "high"
        }
    )
    (reports_dir / "review_required.txt").write_text(
        "\n".join(review_lines) + ("\n" if review_lines else ""), encoding="utf-8"
    )
    summary = summarize(
        source_root=source_root,
        output_root=output_root,
        split_images=split_images,
        full_images=full_images,
        selection_method=selection_method,
        image_reports=image_reports,
        conflicts=conflicts,
        elapsed_seconds=time.perf_counter() - started_at,
        args=args,
    )
    (reports_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_dataset_yaml(output_root)

    print("\n生成结束")
    print(
        f"  完整图处理成功: {summary['successful_processed_full_images']}/"
        f"{summary['attempted_full_images']}"
    )
    print(f"  high 重叠图片: {summary['high_overlap_image_count']}")
    print(f"  实际输出: {summary['actual_output_counts']}")
    print(f"  汇总报告: {reports_dir / 'summary.json'}")
    print(f"  待复核清单: {reports_dir / 'review_required.txt'}")
    print(f"  数据配置: {output_root / 'segment_processed_v2.yaml'}")
    if summary["failed_full_images"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
