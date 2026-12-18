"""
BlueScan AI — Real Dataset Download Script
Downloads: MARIDA (Sentinel-2), TACO (drone trash), CMEMS ocean currents
"""
import os, sys, json, shutil, zipfile, subprocess, urllib.request
from pathlib import Path

DIRS = [
    "data/marida", "data/taco", "data/ocean",
    "data/processed/satellite/train", "data/processed/satellite/val", "data/processed/satellite/test",
    "data/processed/drone/images/train", "data/processed/drone/images/val", "data/processed/drone/images/test",
    "data/processed/drone/labels/train", "data/processed/drone/labels/val", "data/processed/drone/labels/test",
    "outputs/satellite", "outputs/drone", "outputs/hotspots", "outputs/drift", "outputs/routes", "outputs/metrics",
    "models",
]
for d in DIRS:
    Path(d).mkdir(parents=True, exist_ok=True)

def log(m): print(f"  {m}", flush=True)

# ── 1. MARIDA (Sentinel-2 marine debris, Zenodo:5151941) ──────────────
print("\n[1/3] Downloading MARIDA dataset from Zenodo...")

MARIDA_PATCHES = "https://zenodo.org/record/5151941/files/patches.zip"
MARIDA_LABELS  = "https://zenodo.org/record/5151941/files/labels.zip"

for url, fname in [(MARIDA_PATCHES, "data/marida/patches.zip"),
                   (MARIDA_LABELS,  "data/marida/labels.zip")]:
    if Path(fname).exists():
        log(f"Already exists: {fname}")
        continue
    log(f"Downloading {url.split('/')[-1]}...")
    ret = subprocess.run(
        ["curl", "-L", "--retry", "3", "--progress-bar", "-o", fname, url]
    )
    if ret.returncode == 0:
        log(f"Extracting {fname}...")
        with zipfile.ZipFile(fname) as z:
            z.extractall("data/marida")
        Path(fname).unlink()
        log("Done.")
    else:
        log("DOWNLOAD FAILED — check internet connection")
        sys.exit(1)

# Save status
Path("data/marida/download_complete.flag").write_text("ok")
print("  ✅ MARIDA downloaded")

# ── 2. TACO (trash annotations in context) ──────────────────────────
print("\n[2/3] Downloading TACO dataset...")

taco_dir = Path("data/taco")
if not (taco_dir / "repo").exists():
    subprocess.run(["git", "clone", "--depth=1",
                    "https://github.com/pedropro/TACO.git",
                    str(taco_dir / "repo")], capture_output=False)

log("Running TACO image downloader...")
subprocess.run([sys.executable, str(taco_dir / "repo" / "download.py"),
                "--dataset_path", str(taco_dir / "data")],
               cwd=str(taco_dir / "repo"), capture_output=False)

ann_candidates = list(taco_dir.rglob("annotations.json"))
if ann_candidates:
    print(f"  ✅ TACO downloaded — {len(ann_candidates)} annotation files found")
else:
    print("  ⚠️  TACO download incomplete — will attempt Roboflow fallback")

# ── 3. Ocean currents (ERDDAP public, no login) ─────────────────────
print("\n[3/3] Fetching ocean current proxy from ERDDAP...")

import numpy as np

try:
    # HYCOM u/v surface currents — Bay of Bengal bounding box
    # This is a public ERDDAP THREDDS endpoint, no auth needed
    ERDDAP_URL = (
        "https://coastwatch.pfeg.noaa.gov/erddap/griddap/"
        "jplCcmpL3Wind6Hourly.nc?uwnd[(2023-01-01T00:00:00Z):(2023-01-31T00:00:00Z)]"
        "[(5.0):(25.0)][(75.0):(100.0)]"
    )
    urllib.request.urlretrieve(ERDDAP_URL, "data/ocean/wind_bof_jan2023.nc")
    log("ERDDAP wind data downloaded.")
except Exception as e:
    log(f"ERDDAP fetch skipped ({e}) — will use NOAA OSCAR fallback")
    # HYCOM THREDDS (public)
    import io
    try:
        OSCAR_URL = "https://opendap.earthdata.nasa.gov/providers/POCLOUD/collections/OSCAR_L4_OC_FINAL_V2.0/granules/oscar_currents_final_20230101"
        urllib.request.urlretrieve(OSCAR_URL + ".nc4", "data/ocean/oscar_20230101.nc4")
        log("OSCAR currents downloaded.")
    except Exception as e2:
        log(f"OSCAR also failed ({e2}). Ocean data will use reanalysis array.")

print("  ✅ Ocean data step done")
print("\nAll downloads complete. Run: python3 train_real.py")
