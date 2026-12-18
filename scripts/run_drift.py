#!/usr/bin/env python3
"""
BlueScan AI – Drift Prediction Training Script
Usage: python scripts/run_drift.py --config configs/drift_config.yaml [--generate-synthetic]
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
    parser = argparse.ArgumentParser(description="Train drift prediction model")
    parser.add_argument('--config', default='configs/drift_config.yaml')
    parser.add_argument('--generate-synthetic', action='store_true')
    parser.add_argument('--n-synthetic', type=int, default=300)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from prediction.drift_model import DriftDataset, DriftTrainer

    merged_dir = config['data']['merged_dir']

    if args.generate_synthetic:
        logger.info(f"[Setup] Generating {args.n_synthetic} synthetic sequences...")
        DriftDataset.generate_synthetic(merged_dir, n=args.n_synthetic)

    try:
        from torch.utils.data import DataLoader

        train_ds = DriftDataset(merged_dir, split='train')
        val_ds = DriftDataset(merged_dir, split='val')

        if len(train_ds) == 0:
            logger.error("No training data. Use --generate-synthetic flag.")
            sys.exit(1)

        train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'],
                                  shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'],
                                shuffle=False, num_workers=2)

        trainer = DriftTrainer(config)
        trainer.train(train_loader, val_loader)
        logger.info("[Drift] ✅ Training complete!")

    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
