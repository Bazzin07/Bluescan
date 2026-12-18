"""
BlueScan AI – Satellite Data Preprocessor
Phase 1: Data Ingestion & Preprocessing
=========================================
Handles Sentinel-2 tile preprocessing:
  - Cloud masking via Scene Classification Layer (SCL)
  - Water body segmentation using NDWI
  - Spectral band normalization
  - Floating Debris Index (FDI) computation
  - Patch tiling for model-ready tensors
"""

import os
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SatelliteScene:
    """Container for a single Sentinel-2 scene."""
    scene_id: str
    bands: Dict[str, np.ndarray]   # {'B02': array, 'B03': array, ...}
    metadata: Dict
    cloud_mask: Optional[np.ndarray] = None
    water_mask: Optional[np.ndarray] = None
    fdi_map: Optional[np.ndarray] = None
    debris_probability: Optional[np.ndarray] = None


class SentinelPreprocessor:
    """
    End-to-end preprocessing pipeline for Sentinel-2 imagery.
    
    Pipeline:
    1. Load raw bands from GeoTIFF
    2. Apply cloud & shadow masking (SCL-based)
    3. Normalize reflectance (0–1 range)
    4. Compute water body mask (NDWI / MNDWI)
    5. Compute Floating Debris Index (FDI)
    6. Tile into overlapping patches
    7. Save model-ready numpy tensors
    """

    # Sentinel-2 L2A band wavelengths (nm)
    BAND_WAVELENGTHS = {
        'B02': 490, 'B03': 560, 'B04': 665,
        'B05': 705, 'B06': 740, 'B07': 783,
        'B08': 842, 'B8A': 865, 'B11': 1610, 'B12': 2190
    }

    # SCL classes to mask out (clouds, shadows, snow)
    CLOUD_SCL_CLASSES = {3, 8, 9, 10, 11}   # Cloud shadow, cloud med/high, cirrus, snow

    # Reflectance scaling factor for L2A products
    REFLECTANCE_SCALE = 10000.0

    def __init__(self, config: Dict):
        self.config = config
        self.patch_size = config['data']['patch_size']
        self.overlap = config['data']['overlap']
        self.bands = config['data']['bands']
        self.raw_dir = Path(config['data']['raw_dir'])
        self.processed_dir = Path(config['data']['processed_dir'])
        self.mask_dir = Path(config['data']['mask_dir'])
        
        # Ensure output directories exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Cloud Masking
    # ------------------------------------------------------------------

    def apply_cloud_mask(self, scene: SatelliteScene, scl_array: np.ndarray) -> SatelliteScene:
        """
        Generate binary cloud mask from Scene Classification Layer.
        
        SCL Classes:
          0=No Data, 1=Saturated, 2=Dark Areas, 3=Cloud Shadow,
          4=Vegetation, 5=Bare Soil, 6=Water, 7=Unclassified,
          8=Cloud Medium, 9=Cloud High, 10=Thin Cirrus, 11=Snow/Ice
        
        Returns mask where True = valid pixel (not cloud/shadow).
        """
        cloud_mask = ~np.isin(scl_array, list(self.CLOUD_SCL_CLASSES))
        
        # Morphological dilation to catch cloud edges
        from scipy.ndimage import binary_dilation
        cloud_mask = binary_dilation(~cloud_mask, iterations=5)
        cloud_mask = ~cloud_mask
        
        scene.cloud_mask = cloud_mask.astype(np.uint8)
        logger.info(f"[Cloud Mask] Valid pixel ratio: {cloud_mask.mean():.3f}")
        return scene

    # ------------------------------------------------------------------
    # Spectral Normalization
    # ------------------------------------------------------------------

    def normalize_bands(self, scene: SatelliteScene) -> SatelliteScene:
        """Normalize L2A reflectance values to [0, 1] range."""
        normalized = {}
        for band_name, band_data in scene.bands.items():
            data = band_data.astype(np.float32) / self.REFLECTANCE_SCALE
            data = np.clip(data, 0.0, 1.0)
            normalized[band_name] = data
        scene.bands = normalized
        logger.info(f"[Normalize] Normalized {len(normalized)} bands to [0, 1]")
        return scene

    # ------------------------------------------------------------------
    # Water Body Segmentation
    # ------------------------------------------------------------------

    def compute_water_mask(self, scene: SatelliteScene) -> SatelliteScene:
        """
        Compute water mask using Modified NDWI (MNDWI).
        
        MNDWI = (Green - SWIR1) / (Green + SWIR1)
        Water: MNDWI > 0.0
        
        Also uses NDWI = (Green - NIR) / (Green + NIR) for coastal zones.
        """
        green = scene.bands['B03']
        nir = scene.bands['B08']
        swir1 = scene.bands['B11']
        
        eps = 1e-8
        
        # MNDWI (better for turbid coastal water)
        mndwi = (green - swir1) / (green + swir1 + eps)
        
        # NDWI (traditional water index)
        ndwi = (green - nir) / (green + nir + eps)
        
        # Water when either index indicates water
        water_mask = ((mndwi > 0.0) | (ndwi > 0.1)).astype(np.uint8)
        
        # Apply cloud mask 
        if scene.cloud_mask is not None:
            water_mask = water_mask * scene.cloud_mask
        
        scene.water_mask = water_mask
        scene.bands['MNDWI'] = mndwi
        scene.bands['NDWI'] = ndwi
        
        water_pct = water_mask.mean() * 100
        logger.info(f"[Water Mask] Water coverage: {water_pct:.1f}%")
        return scene

    # ------------------------------------------------------------------
    # Floating Debris Index
    # ------------------------------------------------------------------

    def compute_fdi(self, scene: SatelliteScene) -> SatelliteScene:
        """
        Compute Floating Debris Index (FDI).
        
        FDI = NIR - (RE + SWIR1 × (NIR_wl / SWIR1_wl) × (1 - factor))
        
        Based on: Biermann et al. (2020) - Remote Sensing of Environment
        
        High FDI values indicate surface floating material.
        FDI > 0.05: Potential debris accumulation
        FDI > 0.10: High-confidence debris
        """
        nir = scene.bands['B08']       # 842nm
        re = scene.bands.get('B06',    # Red Edge (740nm) – fallback to Red
              scene.bands.get('B04', scene.bands['B04']))
        swir1 = scene.bands['B11']     # 1610nm
        
        # Wavelength correction factor
        nir_wl = self.BAND_WAVELENGTHS['B08']
        swir1_wl = self.BAND_WAVELENGTHS['B11']
        lambdaFactor = (nir_wl - 665) / (swir1_wl - 665)
        
        # FDI computation
        fdi = nir - (re + (swir1 - re) * lambdaFactor)
        
        # Apply water mask (debris only on water)
        if scene.water_mask is not None:
            fdi = fdi * scene.water_mask
        
        scene.fdi_map = fdi.astype(np.float32)
        scene.bands['FDI'] = fdi
        
        # Debris probability thresholding
        debris_prob = np.clip((fdi - 0.02) / 0.15, 0.0, 1.0)
        scene.debris_probability = debris_prob.astype(np.float32)
        
        fdi_max = fdi.max()
        fdi_95 = np.percentile(fdi[scene.water_mask > 0], 95) if scene.water_mask is not None else fdi.max()
        logger.info(f"[FDI] Max: {fdi_max:.4f} | 95th pct: {fdi_95:.4f}")
        return scene

    # ------------------------------------------------------------------
    # Patch Tiling
    # ------------------------------------------------------------------

    def tile_into_patches(
        self,
        scene: SatelliteScene,
        save_dir: Optional[Path] = None,
    ) -> List[Dict]:
        """
        Tile scene into overlapping patches for model training/inference.
        
        Args:
            scene: Preprocessed SatelliteScene
            save_dir: Optional directory to save patches as .npy files
            
        Returns:
            List of patch metadata dicts
        """
        stride = self.patch_size - self.overlap
        band_list = [scene.bands[b] for b in self.bands if b in scene.bands]
        tensor = np.stack(band_list, axis=0)  # (C, H, W)
        C, H, W = tensor.shape
        
        patches = []
        patch_idx = 0
        
        for row in range(0, H - self.patch_size + 1, stride):
            for col in range(0, W - self.patch_size + 1, stride):
                patch = tensor[:, row:row+self.patch_size, col:col+self.patch_size]
                
                # Skip patches that are mostly cloud
                if scene.cloud_mask is not None:
                    cloud_patch = scene.cloud_mask[row:row+self.patch_size, col:col+self.patch_size]
                    if cloud_patch.mean() < 0.5:  # >50% cloudy
                        continue
                
                # Skip patches with no water
                if scene.water_mask is not None:
                    water_patch = scene.water_mask[row:row+self.patch_size, col:col+self.patch_size]
                    if water_patch.mean() < 0.1:   # <10% water
                        continue
                
                patch_meta = {
                    'scene_id': scene.scene_id,
                    'patch_idx': patch_idx,
                    'row_start': row,
                    'col_start': col,
                    'size': self.patch_size,
                    'bands': self.bands,
                    'has_fdi': scene.fdi_map is not None,
                }
                
                if save_dir:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    np.save(save_dir / f"{scene.scene_id}_patch_{patch_idx:05d}.npy", patch)
                    
                    # Save FDI patch
                    if scene.fdi_map is not None:
                        fdi_patch = scene.fdi_map[row:row+self.patch_size, col:col+self.patch_size]
                        np.save(save_dir / f"{scene.scene_id}_fdi_{patch_idx:05d}.npy", fdi_patch)
                
                patches.append(patch_meta)
                patch_idx += 1
        
        logger.info(f"[Tiling] Generated {patch_idx} valid patches from scene {scene.scene_id}")
        return patches

    # ------------------------------------------------------------------
    # Full Pipeline
    # ------------------------------------------------------------------

    def process_scene(self, scene_dir: Path) -> SatelliteScene:
        """
        Run the complete preprocessing pipeline on a Sentinel-2 scene.
        
        Args:
            scene_dir: Path to SAFE directory or folder with band TIFFs
            
        Returns:
            Fully preprocessed SatelliteScene
        """
        logger.info(f"[Pipeline] Processing scene: {scene_dir.name}")
        
        # 1. Load bands  (requires rasterio in production)
        scene = self._load_scene(scene_dir)
        
        # 2. Load and apply SCL cloud mask
        scl = self._load_scl(scene_dir)
        if scl is not None:
            scene = self.apply_cloud_mask(scene, scl)
        
        # 3. Normalize reflectance
        scene = self.normalize_bands(scene)
        
        # 4. Water body segmentation
        scene = self.compute_water_mask(scene)
        
        # 5. Floating Debris Index
        scene = self.compute_fdi(scene)
        
        # 6. Tile into patches
        patch_dir = self.processed_dir / scene.scene_id
        patches = self.tile_into_patches(scene, save_dir=patch_dir)
        
        logger.info(f"[Pipeline] ✅ Scene {scene.scene_id} processed → {len(patches)} patches")
        return scene

    # ------------------------------------------------------------------
    # Internal Helpers (stub – replace with rasterio in production)
    # ------------------------------------------------------------------

    def _load_scene(self, scene_dir: Path) -> SatelliteScene:
        """Load Sentinel-2 bands from GeoTIFF files using rasterio."""
        try:
            import rasterio
            bands = {}
            metadata = {}
            
            for band_name in self.bands + ['B05', 'B06']:
                tif_path = list(scene_dir.glob(f"*{band_name}*.tif"))
                if tif_path:
                    with rasterio.open(tif_path[0]) as src:
                        bands[band_name] = src.read(1).astype(np.float32)
                        if not metadata:
                            metadata = dict(src.meta)
            
            if not bands:
                logger.warning(f"No tif files found in {scene_dir} – generating synthetic data for testing")
                return self._generate_synthetic_scene(scene_dir.name)
                
            return SatelliteScene(
                scene_id=scene_dir.name,
                bands=bands,
                metadata=metadata
            )
        except ImportError:
            logger.warning("rasterio not installed – generating synthetic data for testing")
            return self._generate_synthetic_scene(scene_dir.name)

    def _load_scl(self, scene_dir: Path) -> Optional[np.ndarray]:
        """Load Scene Classification Layer."""
        try:
            import rasterio
            scl_paths = list(scene_dir.glob("*SCL*.tif"))
            if scl_paths:
                with rasterio.open(scl_paths[0]) as src:
                    return src.read(1).astype(np.uint8)
        except Exception:
            pass
        return None

    def _generate_synthetic_scene(self, scene_id: str, size: int = 1024) -> SatelliteScene:
        """Generate synthetic scene for testing without real data."""
        np.random.seed(42)
        bands = {}
        for b in self.bands:
            if b in ('B02', 'B03', 'B04'):
                bands[b] = np.random.uniform(0.02, 0.15, (size, size)).astype(np.float32)
            elif b == 'B08':
                bands[b] = np.random.uniform(0.005, 0.08, (size, size)).astype(np.float32)
            else:
                bands[b] = np.random.uniform(0.001, 0.06, (size, size)).astype(np.float32)
        
        # Inject synthetic debris patches
        for _ in range(20):
            r, c = np.random.randint(100, size - 100, 2)
            r_sz, c_sz = np.random.randint(10, 50, 2)
            bands['B08'][r:r+r_sz, c:c_sz+c] += 0.15
        
        return SatelliteScene(
            scene_id=scene_id,
            bands=bands,
            metadata={"synthetic": True, "size": size}
        )


# -----------------------------------------------------------------------
# Sentinel-2 Downloader
# -----------------------------------------------------------------------

class SentinelDownloader:
    """
    Downloads Sentinel-2 tiles from Copernicus Open Access Hub.
    Uses sentinelsat library.
    """

    def __init__(self, user: str, password: str, api_url: str = "https://scihub.copernicus.eu/dhus"):
        self.user = user
        self.password = password
        self.api_url = api_url

    def download_tiles(
        self,
        bbox: List[float],
        start_date: str,
        end_date: str,
        cloud_cover_max: int = 20,
        output_dir: str = "dataset/satellite/raw",
    ) -> List[str]:
        """
        Download Sentinel-2 L2A products for a bounding box.
        
        Args:
            bbox: [lon_min, lat_min, lon_max, lat_max]
            start_date: "YYYY-MM-DD"
            end_date: "YYYY-MM-DD"
            cloud_cover_max: Maximum cloud cover percentage
            output_dir: Local storage directory
            
        Returns:
            List of downloaded scene paths
        """
        try:
            from sentinelsat import SentinelAPI, geojson_to_wkt, read_geojson
            from shapely.geometry import box
            from shapely.wkt import dumps
            
            api = SentinelAPI(self.user, self.password, self.api_url)
            
            footprint = dumps(box(*bbox))
            
            products = api.query(
                area=footprint,
                date=(start_date, end_date),
                platformname='Sentinel-2',
                producttype='S2MSI2A',
                cloudcoverpercentage=(0, cloud_cover_max)
            )
            
            logger.info(f"[Download] Found {len(products)} Sentinel-2 products")
            
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            api.download_all(products, directory_path=output_dir)
            
            return list(products.keys())
            
        except ImportError:
            logger.error("sentinelsat not installed. Run: pip install sentinelsat")
            return []
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return []
