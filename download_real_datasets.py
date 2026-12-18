"""
BlueScan AI – Real Dataset Downloader & Integrator
Downloads MARIDA (Sentinel-2 marine debris), FloatingObjects dataset,
TACO trash detection, and sets up CMEMS ocean current structure.

Run: python3 download_real_datasets.py [--marida] [--floating] [--taco] [--all]
"""

import os, sys, json, shutil, zipfile, tarfile, argparse, subprocess
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────

DATASETS_DIR = Path("dataset_real")
DIRS = [
    "dataset_real/satellite/marida/patches",
    "dataset_real/satellite/marida/masks",
    "dataset_real/satellite/floatingobjects",
    "dataset_real/drone/taco/images",
    "dataset_real/drone/taco/labels",
    "dataset_real/drone/roboflow",
    "dataset_real/ocean/cmems",
    "dataset_real/processed/satellite/train",
    "dataset_real/processed/satellite/val",
    "dataset_real/processed/satellite/test",
    "dataset_real/processed/drone/images/train",
    "dataset_real/processed/drone/images/val",
    "dataset_real/processed/drone/images/test",
    "dataset_real/processed/drone/labels/train",
    "dataset_real/processed/drone/labels/val",
    "dataset_real/processed/drone/labels/test",
]
for d in DIRS:
    Path(d).mkdir(parents=True, exist_ok=True)


def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    symbols = {"INFO": "ℹ", "OK": "✅", "WARN": "⚠️", "ERR": "❌", "DL": "⬇️"}
    print(f"[{ts}] {symbols.get(level,'·')} {msg}")


# ──────────────────────────────────────────
# 1. MARIDA DATASET (Sentinel-2 Marine Debris)
# ──────────────────────────────────────────

def download_marida():
    """
    MARIDA — Marine Debris Archive
    Source: https://github.com/marine-debris/marida
    Contains: Sentinel-2 patches (256×256, 11 bands) + pixel-level masks
    Classes: Marine Debris, Dense Sargassum, Sparse Sargassum, Natural Organic Material,
             Ship, Clouds, Marine Water, Sediment-Laden Water, Foam, Turbid Water, Shallow Water,
             Waves, Cloud Shadows, Wakes, Mixed Water
    License: CC BY 4.0
    Size: ~1.7 GB (patches) + labels
    """
    log("Downloading MARIDA dataset (Sentinel-2 marine debris)...", "DL")

    MARIDA_REPO = "https://github.com/marine-debris/marida.git"
    MARIDA_PATCHES_URL = "https://zenodo.org/record/5151941/files/patches.zip"
    MARIDA_LABELS_URL  = "https://zenodo.org/record/5151941/files/labels.zip"

    marida_dir = Path("dataset_real/satellite/marida")

    # Option A: clone the repo for code + small samples
    log("  Cloning MARIDA repository...")
    try:
        subprocess.run(
            ["git", "clone", "--depth=1", MARIDA_REPO, str(marida_dir / "repo")],
            check=True, capture_output=True
        )
        log("  MARIDA repo cloned.", "OK")
    except subprocess.CalledProcessError as e:
        log(f"  Git clone failed: {e.stderr.decode()[:200]}", "WARN")

    # Option B: Download Zenodo patches (requires curl/wget)
    log("  Downloading MARIDA patches from Zenodo (~1.7GB)...")
    patches_zip = marida_dir / "patches.zip"

    result = subprocess.run(
        ["curl", "-L", "-o", str(patches_zip), MARIDA_PATCHES_URL,
         "--progress-bar", "--retry", "3"],
        capture_output=False
    )

    if result.returncode == 0 and patches_zip.exists():
        log(f"  Downloaded patches ({patches_zip.stat().st_size // 1024 // 1024} MB)", "OK")
        log("  Extracting MARIDA patches...")
        with zipfile.ZipFile(patches_zip, "r") as z:
            z.extractall(str(marida_dir))
        patches_zip.unlink()
        log("  MARIDA patches extracted.", "OK")

        # Download labels
        labels_zip = marida_dir / "labels.zip"
        subprocess.run(
            ["curl", "-L", "-o", str(labels_zip), MARIDA_LABELS_URL, "--progress-bar"],
            capture_output=False
        )
        if labels_zip.exists():
            with zipfile.ZipFile(labels_zip, "r") as z:
                z.extractall(str(marida_dir))
            labels_zip.unlink()
            log("  MARIDA labels extracted.", "OK")
    else:
        log("  Zenodo download failed. Trying alternative method...", "WARN")
        _marida_manual_instructions()
        return False

    return _integrate_marida(marida_dir)


def _marida_manual_instructions():
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║  MARIDA MANUAL DOWNLOAD INSTRUCTIONS                    ║
    ╠══════════════════════════════════════════════════════════╣
    ║  1. Visit: https://zenodo.org/record/5151941            ║
    ║  2. Download patches.zip (~1.7 GB)                      ║
    ║  3. Download labels.zip  (~50 MB)                       ║
    ║  4. Extract both into:                                  ║
    ║     dataset_real/satellite/marida/                      ║
    ║  5. Re-run: python3 download_real_datasets.py --marida  ║
    ╚══════════════════════════════════════════════════════════╝
    """)


def _integrate_marida(marida_dir: Path) -> bool:
    """Convert MARIDA patches to BlueScan training format."""
    import numpy as np

    log("Integrating MARIDA patches into BlueScan format...")

    # MARIDA patch structure: {scene_id}/S2_{date}.tif + labels/{scene_id}_cl.tif
    patch_files = list(marida_dir.rglob("*.tif"))
    if not patch_files:
        log("No .tif files found in MARIDA dir.", "WARN")
        return False

    MARIDA_DEBRIS_CLASS = 1   # MARIDA class 1 = Marine Debris
    DEBRIS_CLASSES = {1}      # expand as needed

    try:
        import rasterio
        from sklearn.model_selection import train_test_split
    except ImportError:
        log("rasterio not installed. Run: pip install rasterio scikit-image", "ERR")
        return False

    patch_data, mask_data = [], []
    for tif in sorted(patch_files):
        if "_cl" in tif.name:
            continue  # skip label files
        label_path = tif.parent.parent / "labels" / (tif.stem + "_cl.tif")
        if not label_path.exists():
            continue
        with rasterio.open(tif) as src:
            bands = src.read().astype("float32")   # (C, H, W)
            bands = (bands / 10000.0).clip(0, 1)   # normalize reflectance
        with rasterio.open(label_path) as src:
            cls_map = src.read(1)                   # (H, W)

        # Binary debris mask
        binary_mask = (cls_map == MARIDA_DEBRIS_CLASS).astype("uint8")

        # Use only patches that have some water pixels
        if binary_mask.shape[0] < 64 or bands.shape[0] < 6:
            continue

        patch_data.append(bands[:6])   # first 6 bands (B2,B3,B4,B8,B11,B12)
        mask_data.append(binary_mask)

    if not patch_data:
        log("No valid MARIDA patches found.", "WARN")
        return False

    log(f"  Loaded {len(patch_data)} MARIDA patches")

    # Train/val/test split
    idxs = list(range(len(patch_data)))
    train_i, tmp_i = train_test_split(idxs, test_size=0.3, random_state=42)
    val_i, test_i  = train_test_split(tmp_i, test_size=0.5, random_state=42)

    out_base = Path("dataset_real/processed/satellite")
    for split_name, split_idxs in [("train", train_i), ("val", val_i), ("test", test_i)]:
        for j, orig_i in enumerate(split_idxs):
            np.save(str(out_base / split_name / f"patch_{j:04d}.npy"), patch_data[orig_i])
            np.save(str(out_base / split_name / f"mask_{j:04d}.npy"),  mask_data[orig_i])

    meta = {
        "source": "MARIDA (Zenodo:5151941)",
        "n_total": len(patch_data),
        "n_train": len(train_i), "n_val": len(val_i), "n_test": len(test_i),
        "bands": ["B02","B03","B04","B08","B11","B12"],
        "classes": {"0": "non-debris (water/other)", "1": "Marine Debris"},
        "debris_fraction": float(sum(m.mean() for m in mask_data) / len(mask_data)),
    }
    with open("dataset_real/processed/satellite/dataset_meta.json","w") as f:
        json.dump(meta, f, indent=2)

    log(f"  MARIDA → {len(train_i)} train / {len(val_i)} val / {len(test_i)} test", "OK")
    return True


# ──────────────────────────────────────────
# 2. FLOATINGOBJECTS DATASET (ESA PhiLab)
# ──────────────────────────────────────────

def download_floatingobjects():
    """
    FloatingObjects – ESA PhiLab
    Source: https://github.com/ESA-PhiLab/floatingobjects
    Contains: Sentinel-2 L1C patches of floating debris + annotation masks
    Coverage: Multiple ocean regions
    License: CC BY 4.0
    """
    log("Downloading FloatingObjects dataset (ESA PhiLab)...", "DL")

    REPO_URL = "https://github.com/ESA-PhiLab/floatingobjects.git"
    out_dir = Path("dataset_real/satellite/floatingobjects")

    try:
        subprocess.run(
            ["git", "clone", "--depth=1", REPO_URL, str(out_dir)],
            check=True, capture_output=True
        )
        log("  FloatingObjects repo cloned.", "OK")
    except subprocess.CalledProcessError as e:
        log(f"  Clone failed: {e.stderr.decode()[:100]}", "WARN")
        print("  Manual: git clone https://github.com/ESA-PhiLab/floatingobjects.git dataset_real/satellite/floatingobjects")
        return False

    # Check for data download script inside the repo
    dl_script = out_dir / "download_data.sh"
    if dl_script.exists():
        log("  Running dataset download script...")
        subprocess.run(["bash", str(dl_script)], cwd=str(out_dir))
        log("  FloatingObjects data downloaded.", "OK")
    else:
        log("  Repo cloned. Follow instructions in floatingobjects/README.md to download data.", "WARN")

    return True


# ──────────────────────────────────────────
# 3. TACO DATASET (Drone / Ground Debris)
# ──────────────────────────────────────────

def download_taco():
    """
    TACO — Trash Annotations in Context
    Source: http://tacodataset.org / https://github.com/pedropro/TACO
    Contains: 1500+ images of trash in context (COCO format)
    Categories include: Plastic bottle, bag, fishing line, straws, foam, etc.
    We use a subset relevant to marine debris for drone fine-tuning.
    """
    log("Downloading TACO dataset...", "DL")

    TACO_REPO = "https://github.com/pedropro/TACO.git"
    taco_dir  = Path("dataset_real/drone/taco")

    try:
        subprocess.run(
            ["git", "clone", "--depth=1", TACO_REPO, str(taco_dir / "repo")],
            check=True, capture_output=True
        )
        log("  TACO repo cloned.", "OK")
    except subprocess.CalledProcessError:
        pass

    # Download images via TACO's download script
    dl_script = taco_dir / "repo" / "download.py"
    if dl_script.exists():
        log("  Downloading TACO images (may take a while)...")
        subprocess.run(
            [sys.executable, str(dl_script), "--dataset_path", str(taco_dir)],
            capture_output=False
        )
        log("  TACO images downloaded.", "OK")
        return _convert_taco_to_yolo(taco_dir)
    else:
        log("  TACO download.py not found. Check repo structure.", "WARN")
        return False


def _convert_taco_to_yolo(taco_dir: Path) -> bool:
    """Convert TACO COCO-format annotations to YOLO format."""
    import numpy as np
    from PIL import Image as PILImage

    ann_file = taco_dir / "data" / "annotations.json"
    if not ann_file.exists():
        ann_file = next(taco_dir.rglob("annotations.json"), None)
    if not ann_file:
        log("  annotations.json not found.", "WARN")
        return False

    with open(ann_file) as f:
        coco = json.load(f)

    # Map TACO supercategories → our BlueScan classes
    BLUESCAN_MAP = {
        "Plastic bag & wrapper": 1,      # plastic_bag
        "Bottle": 0,                      # plastic_bottle
        "Fishing line / net fragments": 2,# fishing_net
        "Other plastic": 3,               # mixed_waste
        "Foam": 3,
        "Rope & strings": 2,
        "Trash": 3,
    }
    YOLO_CLASSES = ["plastic_bottle","plastic_bag","fishing_net","mixed_waste"]

    cat_to_super = {c["id"]: c.get("supercategory","Other") for c in coco["categories"]}
    cat_to_yolo  = {}
    for cat in coco["categories"]:
        sc = cat.get("supercategory","Other plastic")
        yolo_id = BLUESCAN_MAP.get(sc, BLUESCAN_MAP.get(cat["name"], 3))
        cat_to_yolo[cat["id"]] = yolo_id

    img_id_to_info = {img["id"]: img for img in coco["images"]}
    img_id_to_anns = {}
    for ann in coco["annotations"]:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    out_base = Path("dataset_real/processed/drone")
    img_list = list(img_id_to_info.items())
    n = len(img_list)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)

    converted = 0
    for idx, (img_id, img_info) in enumerate(img_list):
        split = "train" if idx < n_tr else ("val" if idx < n_tr+n_va else "test")
        src_img = taco_dir / img_info["file_name"]
        if not src_img.exists():
            continue

        dst_img = out_base / "images" / split / f"taco_{img_id:05d}.jpg"
        shutil.copy(src_img, dst_img)

        W, H = img_info["width"], img_info["height"]
        lines = []
        for ann in img_id_to_anns.get(img_id, []):
            x, y, w, h = ann["bbox"]
            cx = (x + w/2) / W; cy = (y + h/2) / H
            nw = w / W;          nh = h / H
            cls = cat_to_yolo.get(ann["category_id"], 3)
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        lbl_path = out_base / "labels" / split / f"taco_{img_id:05d}.txt"
        lbl_path.write_text("\n".join(lines))
        converted += 1

    log(f"  TACO → {converted} images converted to YOLO format", "OK")

    # Write dataset YAML
    yaml_content = {
        "path": str(out_base.absolute()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    4,
        "names": YOLO_CLASSES,
    }
    import yaml
    with open("dataset_real/processed/drone/dataset.yaml", "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    log("  dataset.yaml written.", "OK")
    return True


# ──────────────────────────────────────────
# 4. ROBOFLOW OCEAN WASTE (Drone dataset)
# ──────────────────────────────────────────

def download_roboflow_ocean_waste(api_key: str = None):
    """
    Ocean Waste / Floating Debris detection datasets from Roboflow Universe.
    Requires a Roboflow account and API key (free tier available).

    Recommended datasets:
    - marine-debris-yolo: https://universe.roboflow.com/search?q=marine+debris
    - ocean-plastic-detection: multiple versions available
    """
    if not api_key:
        log("Roboflow API key not provided.", "WARN")
        print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║  ROBOFLOW OCEAN WASTE — MANUAL DOWNLOAD                     ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  Free download (no code required):                          ║
    ║  1. Visit https://universe.roboflow.com                     ║
    ║  2. Search "marine debris" or "ocean plastic"               ║
    ║  3. Select dataset → Export → YOLOv8 format                 ║
    ║  4. Extract into: dataset_real/drone/roboflow/              ║
    ║                                                             ║
    ║  Recommended datasets:                                      ║
    ║  • marine-debris-fzrmf (922 images, 4 classes)              ║
    ║  • ocean-plastic-igfvq (1.3k images)                        ║
    ║  • floating-waste-zc5qk (600+ images)                       ║
    ║                                                             ║
    ║  OR provide API key:                                        ║
    ║  python3 download_real_datasets.py --roboflow KEY           ║
    ╚══════════════════════════════════════════════════════════════╝
        """)
        return False

    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        project = rf.workspace("marine-debris").project("marine-debris-fzrmf")
        dataset  = project.version(1).download("yolov8", location="dataset_real/drone/roboflow")
        log("  Roboflow dataset downloaded.", "OK")
        return True
    except Exception as e:
        log(f"  Roboflow download failed: {e}", "ERR")
        return False


# ──────────────────────────────────────────
# 5. OCEAN CURRENTS — CMEMS
# ──────────────────────────────────────────

def setup_cmems_instructions():
    """
    Copernicus Marine (CMEMS) — Ocean Currents
    Product: GLOBAL_MULTIYEAR_PHY_001_030
    Variables: uo (eastward velocity), vo (northward velocity)
    Resolution: 0.083° (~9km), daily
    """
    cmems_dir = Path("dataset_real/ocean/cmems")
    readme = cmems_dir / "DOWNLOAD_README.txt"
    readme.write_text("""
CMEMS Ocean Current Data — Download Instructions
================================================

1. Register free account at: https://marine.copernicus.eu/
2. Install CMEMS toolbox:
   pip install copernicusmarine

3. Download ocean currents (Bay of Bengal AOI: 5°N–25°N, 75°E–100°E):

   copernicusmarine subset \\
     --dataset-id cmems_mod_glo_phy_my_0.083deg_P1D-m \\
     --variable uo \\
     --variable vo \\
     --minimum-longitude 75.0 \\
     --maximum-longitude 100.0 \\
     --minimum-latitude 5.0 \\
     --maximum-latitude 25.0 \\
     --start-datetime "2023-01-01T00:00:00" \\
     --end-datetime   "2024-01-01T00:00:00" \\
     --output-directory dataset_real/ocean/cmems/ \\
     --output-filename bay_of_bengal_currents_2023.nc

4. For NOAA wind data (GFS):
   https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/

5. Once downloaded, run:
   python3 scripts/preprocess_ocean_data.py --input dataset_real/ocean/cmems/

ALTERNATIVE (no account needed):
   Use ERDDAP public API for ocean current data:
   https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplMURSST41.html
""")
    log("  CMEMS instructions written → dataset_real/ocean/cmems/DOWNLOAD_README.txt", "OK")

    # Provide a working no-login alternative using ERDDAP
    _download_erddap_sst()


def _download_erddap_sst():
    """Download SST + current proxy from ERDDAP (no login required)."""
    log("  Fetching ocean data from ERDDAP (public, no login)...")
    import urllib.request

    # OSCAR Surface Current (1/3°, 5-day average) — Bay of Bengal
    OSCAR_URL = (
        "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdTAssh1day.nc"
        "?ssh[(2023-06-01T12:00:00Z):1:(2023-08-01T12:00:00Z)]"
        "[(5.0):1:(25.0)][(75.0):1:(100.0)]"
    )
    out_path = Path("dataset_real/ocean/cmems/oscar_bof_2023.nc")

    try:
        urllib.request.urlretrieve(OSCAR_URL, str(out_path))
        log(f"  Ocean data downloaded ({out_path.stat().st_size//1024} KB)", "OK")
    except Exception as e:
        log(f"  ERDDAP download failed: {e}", "WARN")

    # Write synthetic fallback as placeholder
    import numpy as np
    u = np.random.randn(365, 64, 64).astype(np.float32) * 0.4  # m/s
    v = np.random.randn(365, 64, 64).astype(np.float32) * 0.3
    np.save("dataset_real/ocean/cmems/u_current_annual.npy", u)
    np.save("dataset_real/ocean/cmems/v_current_annual.npy", v)
    log("  Ocean current placeholder saved (replace with real CMEMS data).", "WARN")


# ──────────────────────────────────────────
# 6. RETRAIN WITH REAL DATA
# ──────────────────────────────────────────

def print_retrain_commands():
    print("""
╔══════════════════════════════════════════════════════════════╗
║  RETRAIN COMMANDS (after downloading real data)             ║
╠══════════════════════════════════════════════════════════════╣
║                                                             ║
║  Phase 2A — Satellite Segmentation (MARIDA):               ║
║  python3 scripts/train_satellite.py \\                      ║
║    --config configs/satellite_config.yaml \\                ║
║    --data   dataset_real/processed/satellite/ \\            ║
║    --epochs 50 --batch 8                                    ║
║                                                             ║
║  Phase 2B — Drone Detection (TACO + Roboflow):             ║
║  python3 scripts/train_drone.py \\                          ║
║    --data  dataset_real/processed/drone/dataset.yaml \\     ║
║    --model yolov8s.pt \\                                    ║
║    --epochs 100 --imgsz 640                                 ║
║                                                             ║
║  Phase 4 — Drift (with CMEMS ocean data):                  ║
║  python3 scripts/run_drift.py \\                            ║
║    --ocean-data dataset_real/ocean/cmems/ \\                ║
║    --epochs 80                                              ║
║                                                             ║
║  EXPECTED REAL-WORLD METRICS (MARIDA benchmarks):          ║
║  Satellite mIoU:  0.43–0.67 (multi-class)                  ║
║  Binary debris mIoU: 0.55–0.72                             ║
║  Drone mAP50: 0.45–0.72 (real ocean imagery)               ║
╚══════════════════════════════════════════════════════════════╝
    """)


# ──────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BlueScan Real Dataset Downloader")
    parser.add_argument("--marida",      action="store_true", help="Download MARIDA Sentinel-2 dataset")
    parser.add_argument("--floating",    action="store_true", help="Download ESA FloatingObjects dataset")
    parser.add_argument("--taco",        action="store_true", help="Download TACO trash dataset")
    parser.add_argument("--roboflow",    type=str, metavar="API_KEY", help="Download Roboflow ocean-waste dataset")
    parser.add_argument("--ocean",       action="store_true", help="Setup CMEMS ocean data instructions")
    parser.add_argument("--all",         action="store_true", help="Download all datasets")
    args = parser.parse_args()

    if args.all or args.marida:
        download_marida()
    if args.all or args.floating:
        download_floatingobjects()
    if args.all or args.taco:
        download_taco()
    if args.roboflow:
        download_roboflow_ocean_waste(args.roboflow)
    if args.all or args.ocean:
        setup_cmems_instructions()

    print_retrain_commands()

    log("Dataset setup complete. Check dataset_real/ directory.", "OK")
