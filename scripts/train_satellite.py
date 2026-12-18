#!/usr/bin/env python3
"""
BlueScan AI – Satellite Segmentation Training Script
Usage: python scripts/train_satellite.py --config configs/satellite_config.yaml
"""

import sys
import logging
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train satellite segmentation model")
    parser.add_argument('--config', default='configs/satellite_config.yaml')
    parser.add_argument('--resume', default=None, help='Resume from checkpoint')
    parser.add_argument('--generate-synthetic', action='store_true', help='Generate synthetic dataset')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from satellite.preprocessor import SentinelPreprocessor

    if args.generate_synthetic:
        logger.info("[Setup] Generating synthetic satellite patches for testing...")
        preprocessor = SentinelPreprocessor(config)
        raw_dir = Path(config['data']['raw_dir'])
        raw_dir.mkdir(parents=True, exist_ok=True)

        scene_dir = raw_dir / "synthetic_scene_001"
        scene_dir.mkdir(exist_ok=True)
        scene = preprocessor.process_scene(scene_dir)
        logger.info(f"[Setup] Synthetic scene generated: {scene.scene_id}")

    try:
        from torch.utils.data import DataLoader
        from satellite.segmentation_model import SatelliteDebrisDataset, SatelliteSegmentationTrainer

        processed_dir = config['data']['processed_dir']
        mask_dir = config['data']['mask_dir']

        # Create datasets
        train_ds = SatelliteDebrisDataset(processed_dir, mask_dir, split='train')
        val_ds = SatelliteDebrisDataset(processed_dir, mask_dir, split='val')

        if len(train_ds) == 0:
            logger.error("[Train] No training data found. Run with --generate-synthetic flag first.")
            sys.exit(1)

        train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'],
                                  shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'],
                                shuffle=False, num_workers=4)

        trainer = SatelliteSegmentationTrainer(config)
        history = trainer.train(train_loader, val_loader, resume_from=args.resume)

        if config['output'].get('export_onnx'):
            onnx_path = str(Path(config['output']['checkpoint_dir']) / 'satellite_model.onnx')
            trainer.export_onnx(onnx_path)

        logger.info("[Train] ✅ Satellite training complete!")

    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("Install with: pip install torch segmentation-models-pytorch")
        sys.exit(1)


if __name__ == "__main__":
    main()
