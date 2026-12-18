"""
BlueScan AI – Hotspot Mapper
Phase 3: Hotspot Mapping & Prediction
=======================================
Converts detection outputs (satellite + drone) into geospatial
hotspot maps using:
  - DBSCAN clustering
  - Kernel Density Estimation (KDE)
  - Weighted accumulation maps
  - GeoJSON export for dashboard integration

Inputs:
  - Georeferenced satellite debris probability maps
  - Drone detection lat/lon coordinates
  - FDI values (debris density proxy)

Outputs:
  - Hotspot cluster polygons (GeoJSON)
  - KDE density rasters
  - Ranked hotspot priority list
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json

logger = logging.getLogger(__name__)


@dataclass
class DebrisPoint:
    """Single georeferenced debris detection."""
    lat: float
    lon: float
    confidence: float
    source: str          # 'satellite' | 'drone'
    class_name: str = "mixed_waste"
    fdi_value: float = 0.0
    timestamp: str = ""


@dataclass
class DebrisHotspot:
    """Detected debris hotspot cluster."""
    cluster_id: int
    center_lat: float
    center_lon: float
    radius_km: float
    density_score: float     # 0–1 normalized
    point_count: int
    total_fdi: float
    priority: str            # 'critical' | 'high' | 'medium' | 'low'
    bbox: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    points: List[DebrisPoint] = field(default_factory=list)


class HotspotMapper:
    """
    Geospatial hotspot detection and density mapping.
    
    Algorithm:
    1. Aggregate detection points from satellite + drone
    2. Apply DBSCAN clustering to identify spatial clusters
    3. Compute KDE over water surface
    4. Rank hotspots by density and urgency
    5. Export as GeoJSON layers
    """

    PRIORITY_THRESHOLDS = {
        'critical': 0.75,
        'high': 0.50,
        'medium': 0.25,
        'low': 0.0
    }

    def __init__(
        self,
        eps_km: float = 2.0,         # DBSCAN neighborhood radius in km
        min_samples: int = 5,         # DBSCAN minimum cluster size
        grid_resolution: float = 0.01, # KDE grid resolution in degrees
        bandwidth_km: float = 5.0,    # KDE bandwidth in km
    ):
        self.eps_km = eps_km
        self.min_samples = min_samples
        self.grid_resolution = grid_resolution
        self.bandwidth_km = bandwidth_km
        
        # Convert km to degrees (approximate)
        self.eps_deg = eps_km / 111.0
        self.bandwidth_deg = bandwidth_km / 111.0

    # ------------------------------------------------------------------
    # DBSCAN Clustering
    # ------------------------------------------------------------------

    def cluster_dbscan(self, points: List[DebrisPoint]) -> List[DebrisHotspot]:
        """
        Apply DBSCAN to detect spatial debris clusters.
        
        Uses Haversine distance metric for accurate ocean coordinates.
        
        Args:
            points: List of georeferenced debris detections
            
        Returns:
            List of DebrisHotspot clusters
        """
        if len(points) < self.min_samples:
            logger.warning(f"[DBSCAN] Too few points ({len(points)}) for clustering")
            return []
        
        try:
            from sklearn.cluster import DBSCAN
        except ImportError:
            logger.error("scikit-learn not installed")
            return []
        
        # Convert to radians for Haversine distance
        coords = np.array([[p.lat, p.lon] for p in points])
        coords_rad = np.radians(coords)
        
        eps_rad = self.eps_deg * np.pi / 180.0
        
        db = DBSCAN(
            eps=eps_rad,
            min_samples=self.min_samples,
            algorithm='ball_tree',
            metric='haversine',
            n_jobs=-1
        ).fit(coords_rad)
        
        labels = db.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        logger.info(f"[DBSCAN] Found {n_clusters} clusters, {n_noise} noise points")
        
        hotspots = []
        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            cluster_points = [p for p, m in zip(points, mask) if m]
            
            lats = [p.lat for p in cluster_points]
            lons = [p.lon for p in cluster_points]
            confidences = [p.confidence for p in cluster_points]
            fdi_vals = [p.fdi_value for p in cluster_points]
            
            center_lat = np.mean(lats)
            center_lon = np.mean(lons)
            
            # Radius: max distance from centroid
            distances = [
                _haversine_km(center_lat, center_lon, p.lat, p.lon)
                for p in cluster_points
            ]
            radius_km = np.max(distances) if distances else 0.1
            
            density_score = min(1.0, len(cluster_points) / 100.0 * np.mean(confidences))
            
            priority = 'low'
            for prio, threshold in self.PRIORITY_THRESHOLDS.items():
                if density_score >= threshold:
                    priority = prio
                    break
            
            hotspot = DebrisHotspot(
                cluster_id=cluster_id,
                center_lat=center_lat,
                center_lon=center_lon,
                radius_km=radius_km,
                density_score=density_score,
                point_count=len(cluster_points),
                total_fdi=sum(fdi_vals),
                priority=priority,
                bbox=(min(lons), min(lats), max(lons), max(lats)),
                points=cluster_points
            )
            hotspots.append(hotspot)
        
        # Sort by density (highest first)
        hotspots.sort(key=lambda h: h.density_score, reverse=True)
        return hotspots

    # ------------------------------------------------------------------
    # Kernel Density Estimation
    # ------------------------------------------------------------------

    def compute_kde(
        self,
        points: List[DebrisPoint],
        bbox: Tuple[float, float, float, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Gaussian KDE over the study area.
        
        Args:
            points: Debris locations
            bbox: (lon_min, lat_min, lon_max, lat_max)
            
        Returns:
            (lon_grid, lat_grid, density_grid) – ready for plotting/export
        """
        lon_min, lat_min, lon_max, lat_max = bbox
        
        lon_range = np.arange(lon_min, lon_max, self.grid_resolution)
        lat_range = np.arange(lat_min, lat_max, self.grid_resolution)
        lon_grid, lat_grid = np.meshgrid(lon_range, lat_range)
        
        if len(points) == 0:
            return lon_grid, lat_grid, np.zeros_like(lon_grid)
        
        try:
            from scipy.stats import gaussian_kde
            
            coords = np.array([[p.lon, p.lat] for p in points]).T
            weights = np.array([p.confidence * (1 + p.fdi_value) for p in points])
            
            # Weighted KDE
            kde = gaussian_kde(coords, bw_method=self.bandwidth_deg, weights=weights)
            
            grid_pts = np.vstack([lon_grid.ravel(), lat_grid.ravel()])
            density = kde(grid_pts).reshape(lon_grid.shape)
            
            # Normalize 0–1
            if density.max() > 0:
                density = density / density.max()
            
            logger.info(f"[KDE] Density grid computed: {lon_grid.shape} cells")
            return lon_grid, lat_grid, density.astype(np.float32)
            
        except ImportError:
            logger.error("scipy not installed")
            return lon_grid, lat_grid, np.zeros_like(lon_grid)

    # ------------------------------------------------------------------
    # Satellite Mask → Point Cloud
    # ------------------------------------------------------------------

    def mask_to_points(
        self,
        debris_mask: np.ndarray,
        transform,               # rasterio affine transform
        probability_threshold: float = 0.3,
        max_points: int = 10000,
    ) -> List[DebrisPoint]:
        """
        Convert binary satellite debris mask to sparse point cloud.
        
        Args:
            debris_mask: (H, W) probability array
            transform: Rasterio affine geotransform
            probability_threshold: Min probability to include
            max_points: Maximum number of points (random sample)
            
        Returns:
            List of DebrisPoint with lat/lon coordinates
        """
        row_idxs, col_idxs = np.where(debris_mask >= probability_threshold)
        
        if len(row_idxs) == 0:
            return []
        
        # Sample if too many points
        if len(row_idxs) > max_points:
            sample_idx = np.random.choice(len(row_idxs), max_points, replace=False)
            row_idxs = row_idxs[sample_idx]
            col_idxs = col_idxs[sample_idx]
        
        points = []
        for row, col in zip(row_idxs, col_idxs):
            try:
                # Use rasterio transform
                lon, lat = transform * (col + 0.5, row + 0.5)
            except Exception:
                lon, lat = float(col) / 1000.0, float(row) / 1000.0  # fallback
            
            prob = float(debris_mask[row, col])
            points.append(DebrisPoint(
                lat=lat, lon=lon,
                confidence=prob,
                source='satellite',
                fdi_value=prob * 0.1,
            ))
        
        logger.info(f"[Mask→Points] {len(points)} debris points from satellite mask")
        return points

    # ------------------------------------------------------------------
    # GeoJSON Export
    # ------------------------------------------------------------------

    def to_geojson(self, hotspots: List[DebrisHotspot]) -> Dict:
        """Export hotspots as GeoJSON FeatureCollection."""
        features = []
        
        for hs in hotspots:
            # Approximate circle as polygon
            circle_coords = _circle_polygon(hs.center_lon, hs.center_lat, hs.radius_km)
            
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [circle_coords]
                },
                "properties": {
                    "cluster_id": hs.cluster_id,
                    "priority": hs.priority,
                    "density_score": round(hs.density_score, 4),
                    "point_count": hs.point_count,
                    "center_lat": round(hs.center_lat, 6),
                    "center_lon": round(hs.center_lon, 6),
                    "radius_km": round(hs.radius_km, 2),
                    "total_fdi": round(hs.total_fdi, 4),
                }
            }
            features.append(feature)
        
        return {
            "type": "FeatureCollection",
            "features": features,
            "metadata": {
                "total_hotspots": len(hotspots),
                "critical": sum(1 for h in hotspots if h.priority == 'critical'),
                "high": sum(1 for h in hotspots if h.priority == 'high'),
            }
        }

    def save_geojson(self, hotspots: List[DebrisHotspot], output_path: str):
        """Save hotspot GeoJSON to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        geojson = self.to_geojson(hotspots)
        with open(output_path, 'w') as f:
            json.dump(geojson, f, indent=2)
        logger.info(f"[GeoJSON] Saved {len(hotspots)} hotspots to {output_path}")

    def save_kde_geotiff(
        self,
        lon_grid: np.ndarray,
        lat_grid: np.ndarray,
        density: np.ndarray,
        output_path: str
    ):
        """Save KDE density map as GeoTIFF."""
        try:
            import rasterio
            from rasterio.transform import from_bounds
            
            lon_min = lon_grid.min()
            lon_max = lon_grid.max()
            lat_min = lat_grid.min()
            lat_max = lat_grid.max()
            
            transform = from_bounds(lon_min, lat_min, lon_max, lat_max, *density.shape[::-1])
            
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            with rasterio.open(
                output_path, 'w',
                driver='GTiff',
                height=density.shape[0],
                width=density.shape[1],
                count=1,
                dtype=density.dtype,
                crs='EPSG:4326',
                transform=transform,
            ) as dst:
                dst.write(density, 1)
            
            logger.info(f"[GeoTIFF] KDE raster saved to {output_path}")
            
        except ImportError:
            np.save(output_path.replace('.tif', '.npy'), density)
            logger.info(f"[KDE] rasterio unavailable – saved as .npy")


# -----------------------------------------------------------------------
# Accumulation Map Builder
# -----------------------------------------------------------------------

class AccumulationMapper:
    """
    Builds temporal debris accumulation maps by overlaying multiple
    detection epochs. Produces weighted density maps showing where
    debris consistently appears.
    
    Uses exponential time-weighting: recent detections weighted higher.
    """

    def __init__(self, grid_bbox: Tuple, grid_resolution: float = 0.01, decay: float = 0.85):
        self.grid_bbox = grid_bbox  # (lon_min, lat_min, lon_max, lat_max)
        self.grid_resolution = grid_resolution
        self.decay = decay
        self._grid = None
        self._n_epochs = 0

    def add_epoch(self, density_grid: np.ndarray, timestamp: Optional[str] = None):
        """Add one time epoch with exponential decay weighting."""
        if self._grid is None:
            self._grid = np.zeros_like(density_grid, dtype=np.float32)
        
        # Exponential decay of previous epochs
        self._grid *= self.decay
        self._grid += density_grid.astype(np.float32)
        self._n_epochs += 1
        logger.debug(f"[Accumulation] Added epoch {self._n_epochs} (ts={timestamp})")

    def get_map(self) -> np.ndarray:
        """Get normalized accumulation map."""
        if self._grid is None:
            return np.zeros((100, 100), dtype=np.float32)
        acc = self._grid.copy()
        if acc.max() > 0:
            acc /= acc.max()
        return acc

    def get_hotspot_mask(self, threshold: float = 0.5) -> np.ndarray:
        """Binary mask of persistent hotspot areas."""
        return (self.get_map() >= threshold).astype(np.uint8)


# -----------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute Haversine distance in kilometers between two points."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def _circle_polygon(center_lon: float, center_lat: float, radius_km: float, n_pts: int = 36) -> List:
    """Approximate a circle as a polygon in lon/lat coordinates."""
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=True)
    lat_r = radius_km / 111.0
    lon_r = radius_km / (111.0 * np.cos(np.radians(center_lat)) + 1e-8)
    coords = [
        [center_lon + lon_r * np.cos(a), center_lat + lat_r * np.sin(a)]
        for a in angles
    ]
    return coords
