"""
BlueScan AI – Drone Object Detection Pipeline
Phase 2: Detection Models (Drone Team)
========================================
YOLOv8/v9 fine-tuning pipeline for marine debris detection
from UAV/drone imagery.

Debris classes:
  0: plastic_bottle
  1: plastic_bag
  2: fishing_net
  3: rope
  4: wood_debris
  5: mixed_waste
  6: foam_polystyrene

Pipeline:
  1. Dataset aggregation (MARIDA, SeaDronesSee, OceanWaste)
  2. Annotation format unification → YOLO format
  3. Albumentations augmentation pipeline
  4. YOLOv8 fine-tuning
  5. NMS post-processing
  6. Evaluation (mAP50, Precision, Recall)
"""

import os
import json
import shutil
import random
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single debris detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]   # (x1, y1, x2, y2) – pixel coords
    bbox_xywhn: Tuple[float, float, float, float]  # Normalized (cx, cy, w, h)
    lat: Optional[float] = None
    lon: Optional[float] = None
    area_m2: Optional[float] = None


CLASS_NAMES = [
    "plastic_bottle",
    "plastic_bag",
    "fishing_net",
    "rope",
    "wood_debris",
    "mixed_waste",
    "foam_polystyrene",
]

CLASS_COLORS = {
    0: (255, 100, 100),   # plastic_bottle  – red
    1: (255, 200, 50),    # plastic_bag     – yellow
    2: (50, 150, 255),    # fishing_net     – blue
    3: (150, 50, 255),    # rope            – purple
    4: (100, 200, 100),   # wood_debris     – green
    5: (255, 150, 50),    # mixed_waste     – orange
    6: (200, 200, 200),   # foam            – light gray
}


# -----------------------------------------------------------------------
# Dataset Aggregation & Format Conversion
# -----------------------------------------------------------------------

class DatasetAggregator:
    """
    Aggregates multiple drone datasets into a unified YOLO format.
    
    Supported input formats:
      - COCO JSON
      - Pascal VOC XML
      - YOLO txt (native)
      - Roboflow export
    
    Output structure:
      images/
        train/, val/, test/
      labels/
        train/, val/, test/
    """

    # Dataset-specific class remapping
    DATASET_CLASS_MAPS = {
        'marida': {
            'Marine Debris': 5,       # mixed_waste
            'Dense Sargassum': -1,    # skip (not debris)
            'Floating Algae': -1,     # skip
        },
        'seadronessee': {
            'debris': 5,              # mixed_waste
            'plastic': 0,             # plastic_bottle
            'net': 2,                 # fishing_net
        },
        'roboflow_oceanwaste': {
            'bottle': 0,
            'bag': 1,
            'net': 2,
            'rope': 3,
            'wood': 4,
            'waste': 5,
            'foam': 6,
        }
    }

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self._init_dirs()

    def _init_dirs(self):
        for split in ['train', 'val', 'test']:
            (self.output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    def from_coco(self, coco_json: str, images_dir: str, dataset_name: str = 'roboflow_oceanwaste', split: str = 'train'):
        """Convert COCO annotation format to YOLO."""
        with open(coco_json) as f:
            coco = json.load(f)
        
        class_map = self.DATASET_CLASS_MAPS.get(dataset_name, {})
        
        # Build image_id → annotations mapping
        img_to_anns: Dict[int, List] = {}
        for ann in coco['annotations']:
            img_to_anns.setdefault(ann['image_id'], []).append(ann)
        
        # Build category_id → class_name
        cat_id_to_name = {c['id']: c['name'] for c in coco['categories']}
        
        converted = 0
        for img_info in coco['images']:
            img_id = img_info['id']
            img_filename = img_info['file_name']
            W, H = img_info['width'], img_info['height']
            
            anns = img_to_anns.get(img_id, [])
            yolo_lines = []
            
            for ann in anns:
                cat_name = cat_id_to_name.get(ann['category_id'], '').lower()
                class_id = class_map.get(cat_name, -1)
                if class_id < 0:
                    continue
                
                # COCO bbox: [x, y, width, height] → YOLO [cx, cy, w, h] normalized
                x, y, w, h = ann['bbox']
                cx = (x + w / 2) / W
                cy = (y + h / 2) / H
                wn = w / W
                hn = h / H
                yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}")
            
            if not yolo_lines:
                continue
            
            # Copy image
            src_path = Path(images_dir) / img_filename
            if src_path.exists():
                shutil.copy(src_path, self.output_dir / 'images' / split / img_filename)
            
            # Write label
            label_path = self.output_dir / 'labels' / split / (Path(img_filename).stem + '.txt')
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_lines))
            
            converted += 1
        
        logger.info(f"[Dataset] Converted {converted} images from {dataset_name} ({split} split)")

    def split_dataset(self, images_dir: str, labels_dir: str, ratios: Tuple = (0.70, 0.15, 0.15)):
        """Split an existing flat dataset into train/val/test."""
        images = sorted(Path(images_dir).glob("*.[jpJP][pnPN][gG]"))
        random.shuffle(images)
        
        n = len(images)
        splits = {
            'train': images[:int(ratios[0] * n)],
            'val': images[int(ratios[0] * n):int((ratios[0] + ratios[1]) * n)],
            'test': images[int((ratios[0] + ratios[1]) * n):]
        }
        
        for split_name, img_list in splits.items():
            for img_path in img_list:
                shutil.copy(img_path, self.output_dir / 'images' / split_name / img_path.name)
                label_path = Path(labels_dir) / (img_path.stem + '.txt')
                if label_path.exists():
                    shutil.copy(label_path, self.output_dir / 'labels' / split_name / label_path.name)
        
        logger.info(f"[Dataset] Split {n} images → train:{len(splits['train'])} val:{len(splits['val'])} test:{len(splits['test'])}")

    def write_yaml(self, output_path: str):
        """Write YOLO dataset.yaml configuration file."""
        yaml_content = f"""# BlueScan AI – Drone Detection Dataset
path: {self.output_dir.absolute()}
train: images/train
val: images/val
test: images/test

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
        with open(output_path, 'w') as f:
            f.write(yaml_content)
        logger.info(f"[Dataset] YAML written to {output_path}")


# -----------------------------------------------------------------------
# Augmentation Pipeline
# -----------------------------------------------------------------------

class DroneAugmentation:
    """
    Albumentations-based augmentation pipeline for drone debris detection.
    Optimized for marine UAV conditions (glare, wave patterns, varying altitude).
    """

    def __init__(self, config: Dict):
        self.config = config
        self.transform = self._build_transform()

    def _build_transform(self):
        try:
            import albumentations as A
            from albumentations.pytorch import ToTensorV2
            
            aug_cfg = self.config.get('augmentation', {})
            
            return A.Compose([
                # Geometric
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=aug_cfg.get('degrees', 10), p=0.5),
                A.HorizontalFlip(p=aug_cfg.get('fliplr', 0.5)),
                A.VerticalFlip(p=aug_cfg.get('flipud', 0.05)),
                A.ShiftScaleRotate(
                    shift_limit=aug_cfg.get('translate', 0.1),
                    scale_limit=aug_cfg.get('scale', 0.5),
                    rotate_limit=0, p=0.5
                ),
                A.Perspective(scale=(0.01, 0.05), p=0.2),
                
                # Photometric – marine-specific
                A.RandomBrightnessContrast(
                    brightness_limit=0.3,
                    contrast_limit=0.3, p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=int(aug_cfg.get('hsv_h', 0.015) * 180),
                    sat_shift_limit=int(aug_cfg.get('hsv_s', 0.7) * 255),
                    val_shift_limit=int(aug_cfg.get('hsv_v', 0.4) * 255), p=0.5
                ),
                # Simulate water surface glare
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                # Simulate UAV altitude haze
                A.GaussianBlur(blur_limit=(1, 5), p=0.2),
                A.GaussNoise(var_limit=(10, 50), p=0.2),
                # Simulate water reflections
                A.CLAHE(p=0.2),
                A.ToFloat(max_value=255),
                ToTensorV2(),
            ], bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3
            ))
        except ImportError:
            logger.warning("albumentations not installed – no augmentation applied")
            return None

    def __call__(self, image: np.ndarray, bboxes: List, class_labels: List):
        if self.transform is None:
            return image, bboxes, class_labels
        
        transformed = self.transform(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels
        )
        return transformed['image'], transformed['bboxes'], transformed['class_labels']


# -----------------------------------------------------------------------
# YOLOv8 Trainer
# -----------------------------------------------------------------------

class DroneDetectionTrainer:
    """
    YOLOv8/v9 fine-tuning trainer for marine debris detection.
    Wraps Ultralytics YOLO API for streamlined training.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.model_arch = config['model']['architecture']
        self.pretrained = config['model']['pretrained']
        self.model = None

    def setup(self):
        """Initialize YOLO model."""
        try:
            from ultralytics import YOLO
            
            weights = self.config['model']['pretrained_weights'] if self.pretrained else self.model_arch + '.yaml'
            self.model = YOLO(weights)
            logger.info(f"[Drone] YOLO model loaded: {weights}")
        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            raise

    def train(self, dataset_yaml: str) -> Dict:
        """
        Fine-tune YOLOv8 on drone debris dataset.
        
        Args:
            dataset_yaml: Path to YOLO dataset.yaml
            
        Returns:
            Training results dict
        """
        if self.model is None:
            self.setup()
        
        train_cfg = self.config['training']
        aug_cfg = self.config.get('augmentation', {})
        
        results = self.model.train(
            data=dataset_yaml,
            epochs=train_cfg['epochs'],
            imgsz=train_cfg['image_size'],
            batch=train_cfg['batch_size'],
            lr0=train_cfg['learning_rate'],
            weight_decay=train_cfg['weight_decay'],
            optimizer=train_cfg['optimizer'].upper(),
            momentum=train_cfg.get('momentum', 0.937),
            warmup_epochs=train_cfg['warmup_epochs'],
            cos_lr=train_cfg['cosine_lr'],
            label_smoothing=train_cfg['label_smoothing'],
            iou=train_cfg['iou_threshold'],
            conf=train_cfg['conf_threshold'],
            # Augmentation parameters
            mosaic=aug_cfg.get('mosaic', 1.0),
            mixup=aug_cfg.get('mixup', 0.15),
            copy_paste=aug_cfg.get('copy_paste', 0.3),
            degrees=aug_cfg.get('degrees', 10.0),
            translate=aug_cfg.get('translate', 0.1),
            scale=aug_cfg.get('scale', 0.5),
            shear=aug_cfg.get('shear', 2.0),
            flipud=aug_cfg.get('flipud', 0.05),
            fliplr=aug_cfg.get('fliplr', 0.5),
            hsv_h=aug_cfg.get('hsv_h', 0.015),
            hsv_s=aug_cfg.get('hsv_s', 0.7),
            hsv_v=aug_cfg.get('hsv_v', 0.4),
            project=self.config['output']['checkpoint_dir'],
            name='bluescan_drone',
            save=True,
            exist_ok=True,
            device='0' if _cuda_available() else 'cpu',
        )
        
        logger.info("[Drone] ✅ Training complete")
        return results

    def evaluate(self, dataset_yaml: str) -> Dict[str, float]:
        """Evaluate on test set."""
        if self.model is None:
            self.setup()
        
        results = self.model.val(
            data=dataset_yaml,
            split='test',
            conf=self.config['training']['conf_threshold'],
            iou=self.config['training']['iou_threshold'],
        )
        
        metrics = {
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
        }
        logger.info(f"[Drone] Evaluation: {metrics}")
        return metrics

    def predict(
        self,
        image_path: str,
        conf_threshold: float = 0.25,
        geo_transform: Optional[Any] = None,
    ) -> List[Detection]:
        """
        Run inference on a single drone image.
        
        Args:
            image_path: Path to drone image
            conf_threshold: Detection confidence threshold
            geo_transform: Optional geotransform for lat/lon projection
            
        Returns:
            List of Detection objects
        """
        if self.model is None:
            self.setup()
        
        results = self.model.predict(image_path, conf=conf_threshold, verbose=False)
        
        img = Image.open(image_path)
        W, H = img.size
        detections = []
        
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                conf = float(box.conf)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                cx = (x1 + x2) / 2 / W
                cy = (y1 + y2) / 2 / H
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                
                det = Detection(
                    class_id=cls_id,
                    class_name=CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else 'unknown',
                    confidence=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                    bbox_xywhn=(cx, cy, bw, bh),
                )
                
                # Project to geographic coordinates if geotransform provided
                if geo_transform:
                    lon, lat = _pixel_to_geo(cx * W, cy * H, geo_transform)
                    det.lat = lat
                    det.lon = lon
                
                detections.append(det)
        
        return detections

    def export(self, format: str = 'onnx'):
        """Export model to deployment format."""
        if self.model is None:
            self.setup()
        self.model.export(format=format)
        logger.info(f"[Drone] Model exported to {format}")

    def load_weights(self, path: str):
        """Load fine-tuned weights."""
        from ultralytics import YOLO
        self.model = YOLO(path)
        logger.info(f"[Drone] Loaded weights from {path}")


# -----------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _pixel_to_geo(px: float, py: float, geo_transform) -> Tuple[float, float]:
    """Convert pixel coordinates to geographic coordinates."""
    # geo_transform: (origin_x, pixel_width, 0, origin_y, 0, -pixel_height)
    lon = geo_transform[0] + px * geo_transform[1]
    lat = geo_transform[3] + py * geo_transform[5]
    return lon, lat
