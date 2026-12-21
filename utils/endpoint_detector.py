"""Detect endpoint symbols using the names embedded in the model."""

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from endpoint_categories import (ENDPOINT_CATEGORIES, CIRCLE_CATEGORIES, T_SHAPE_CATEGORIES, endpoint_category)


def get_background_color_advanced(image):
    h, w = image.shape[:2]
    corners = [image[0, 0], image[0, w-1], image[h-1, 0], image[h-1, w-1]]
    return tuple(np.mean(corners, axis=0).astype(int).tolist())


def endpoint_result_payload(result, image_filename):
    """Save every class; retain the previous two result keys for old readers."""
    return {key: result[key] for key in (
        'endpoints', 'by_class', 'class_counts', 't_shapes', 'circles'
    )} | {'image': image_filename}


def detect_endpoints(cleaned_image, endpoint_model_path=None, device='cpu',
                     save_dir=None, image_filename=None, endpoint_model=None):
    if endpoint_model_path is None:
        endpoint_model_path = Path(__file__).parent.parent / 'runs' / 'endDetect' / 'best.pt'
    if endpoint_model is None and not Path(endpoint_model_path).exists():
        print(f'警告: 端点检测模型不存在 - {endpoint_model_path}')
        return {'endpoints': [], 'by_class': {}, 'class_counts': {},
                't_shapes': [], 'circles': [], 'annotated_image': cleaned_image}
    if endpoint_model is None:
        endpoint_model = YOLO(str(endpoint_model_path))
    results = endpoint_model.predict(
        source=cleaned_image, conf=0.25, iou=0.45, save=False,
        show=False, verbose=False, device=device,
    )
    endpoints, by_class = [], {}
    annotated_image = cleaned_image.copy()
    bg_color = get_background_color_advanced(cleaned_image)
    for result in results:
        names = result.names
        iterable = names.values() if isinstance(names, dict) else names
        for name in iterable:
            category = endpoint_category(name)
            if category in ENDPOINT_CATEGORIES:
                by_class.setdefault(category, [])
        if result.boxes is None or not len(result.boxes):
            continue
        for box, cls_id, conf in zip(
            result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            cls_id = int(cls_id)
            name = names[cls_id]
            category = endpoint_category(name)
            if category not in ENDPOINT_CATEGORIES:
                raise ValueError(f'未配置的端点类别: {name}')
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            record = {'category': category, 'class_name': str(name), 'class_id': cls_id,
                      'x': cx, 'y': cy, 'cx': cx, 'cy': cy,
                      'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                      'conf': round(float(conf), 3)}
            endpoints.append(record)
            by_class.setdefault(category, []).append(record)
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), bg_color, -1)
            color = (0, 255, 0) if category in CIRCLE_CATEGORIES else (0, 0, 255)
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 3)
            cv2.putText(annotated_image, f'{category} {float(conf):.2f}', (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    result = {'endpoints': endpoints, 'by_class': by_class,
              'class_counts': {name: len(items) for name, items in by_class.items()},
              't_shapes': [p for p in endpoints if p['category'] in T_SHAPE_CATEGORIES],
              'circles': [p for p in endpoints if p['category'] in CIRCLE_CATEGORIES],
              'annotated_image': annotated_image}
    print(f'端点检测完成: 共 {len(endpoints)} 个，分类统计 {result["class_counts"]}')
    if save_dir and image_filename:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f'{image_filename}_endpoints.jpg'), annotated_image)
        with (save_dir / f'{image_filename}_endpoints.json').open('w', encoding='utf-8') as f:
            json.dump(endpoint_result_payload(result, image_filename), f, indent=2, ensure_ascii=False)
    return result
