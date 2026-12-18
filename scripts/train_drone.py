#!/usr/bin/env python3
"""
BlueScan AI – Drone Detection Training Script
Usage: python scripts/train_drone.py --config configs/drone_config.yaml
"""

import sys
import logging
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-8s | %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train drone debris detection model")
    parser.add_argument('--config', default='configs/drone_config.yaml')
    parser.add_argument('--dataset-yaml', default='dataset/drone/dataset.yaml')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    try:
        from drone.detection_model import DroneDetectionTrainer, DatasetAggregator

        dataset_yaml = Path(args.dataset_yaml)
        if not dataset_yaml.exists():
            logger.info("[Setup] Creating YOLO dataset YAML...")
            aggregator = DatasetAggregator("dataset/drone/unified")
            aggregator.write_yaml(str(dataset_yaml))

        trainer = DroneDetectionTrainer(config)
        trainer.setup()

        results = trainer.train(str(dataset_yaml))
        metrics = trainer.evaluate(str(dataset_yaml))

        logger.info(f"[Train] mAP50: {metrics['mAP50']:.4f}")
        logger.info(f"[Train] Precision: {metrics['precision']:.4f}")
        logger.info(f"[Train] Recall: {metrics['recall']:.4f}")
        logger.info("[Train] ✅ Drone detection training complete!")

    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("Install with: pip install ultralytics")
        sys.exit(1)


if __name__ == "__main__":
    main()
