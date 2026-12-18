#!/usr/bin/env python3
"""
BlueScan AI – Dataset Setup Script
Downloads and organizes all datasets.
Usage: python scripts/setup_dataset.py --aoi configs/aoi_config.yaml
"""

import sys
import logging
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-8s | %(message)s')
logger = logging.getLogger(__name__)


def create_directories():
    """Create the full dataset directory structure."""
    dirs = [
        "dataset/satellite/raw",
        "dataset/satellite/processed",
        "dataset/satellite/masks",
        "dataset/drone/images",
        "dataset/drone/annotations",
        "dataset/ocean_data/currents",
        "dataset/ocean_data/wind",
        "dataset/ais_data",
        "dataset/spatiotemporal_merged",
        "models/satellite",
        "models/drone",
        "models/drift",
        "outputs/satellite_debris_maps",
        "outputs/hotspots",
        "outputs/drift_forecasts",
        "outputs/cleanup_routes",
        "logs/satellite",
        "logs/drone",
        "logs/drift",
        "dashboard/data",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info(f"[Setup] Created {len(dirs)} directories")


def generate_synthetic_datasets():
    """Generate all synthetic datasets for testing without real data."""
    logger.info("[Setup] Generating synthetic datasets...")

    # Satellite patches
    from satellite.preprocessor import SentinelPreprocessor
    import yaml
    with open("configs/satellite_config.yaml") as f:
        sat_cfg = yaml.safe_load(f)
    preprocessor = SentinelPreprocessor(sat_cfg)

    for i in range(3):
        scene_dir = Path(f"dataset/satellite/raw/synthetic_scene_{i:03d}")
        scene_dir.mkdir(exist_ok=True)
        scene = preprocessor.process_scene(scene_dir)
        logger.info(f"[Setup] Satellite scene {i+1}/3 generated")

    # Drift sequences
    from prediction.drift_model import DriftDataset
    DriftDataset.generate_synthetic("dataset/spatiotemporal_merged", n=200)
    logger.info("[Setup] Drift sequences generated")

    logger.info("[Setup] ✅ All synthetic datasets ready!")


def main():
    parser = argparse.ArgumentParser(description="BlueScan dataset setup")
    parser.add_argument('--aoi', default='configs/aoi_config.yaml')
    parser.add_argument('--synthetic', action='store_true', default=True,
                        help='Generate synthetic datasets (no real data needed)')
    parser.add_argument('--download-sentinel', action='store_true',
                        help='Download real Sentinel-2 data (requires credentials)')
    args = parser.parse_args()

    logger.info("[Setup] === BlueScan AI Dataset Setup ===")
    create_directories()

    if args.synthetic:
        generate_synthetic_datasets()

    if args.download_sentinel:
        import os
        user = os.environ.get("COPERNICUS_USER", "")
        password = os.environ.get("COPERNICUS_PASS", "")
        if not user or not password:
            logger.error("[Setup] Set COPERNICUS_USER and COPERNICUS_PASS environment variables")
            return

        with open(args.aoi) as f:
            aoi_cfg = yaml.safe_load(f)

        from satellite.preprocessor import SentinelDownloader
        downloader = SentinelDownloader(user, password)

        for region in aoi_cfg['aoi_regions'][:1]:  # Download first region only
            logger.info(f"[Setup] Downloading Sentinel-2 for {region['name']}")
            downloader.download_tiles(
                bbox=region['bbox'],
                start_date=aoi_cfg['sentinel2']['start_date'],
                end_date=aoi_cfg['sentinel2']['end_date'],
                cloud_cover_max=aoi_cfg['sentinel2']['cloud_cover_max'],
            )

    logger.info("[Setup] ✅ Dataset setup complete!")


if __name__ == "__main__":
    main()
