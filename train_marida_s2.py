"""
Phase 2A: Satellite Segmentation on REAL MARIDA Dataset
Replaces the improper EuroSAT land-cover dataset with genuine Sentinel-2 marine debris patches.
"""
import os, sys, json, math, random, warnings
warnings.filterwarnings("ignore")
import numpy as np
from pathlib import Path
from datetime import datetime
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MARIDA_DIR = Path("data/marida_real/patches")

LOG = open("outputs/metrics/training_marida_s2.log", "w")
def log(m):
    ts = datetime.now().strftime("%H:%M:%S")
    s = f"[{ts}] {m}"; print(s); LOG.write(s+"\n"); LOG.flush()

log("="*60)
log("  BlueScan AI — Phase 2A: Satellite Segmentation on REAL MARIDA Dataset")
log("="*60)

# Preprocessing configs
PATCH_SIZE = 128
CLASSES_TO_DETECT = [1]  # 1 = Marine Debris

# Gather all patches
all_patches = []
for folder in MARIDA_DIR.iterdir():
    if not folder.is_dir(): continue
    for tif in folder.glob("*.tif"):
        if "_cl" not in tif.name and "_conf" not in tif.name:
            # Found an image tile; check if mask exists
            mask_path = folder / f"{tif.stem}_cl.tif"
            if mask_path.exists():
                all_patches.append((tif, mask_path))

random.seed(42)
random.shuffle(all_patches)
log(f"  Found {len(all_patches)} real MARIDA Sentinel-2 patches with pixel masks.")

nt = int(len(all_patches)*0.75); nv = int(len(all_patches)*0.15)
train_files = all_patches[:nt]
val_files   = all_patches[nt:nt+nv]
test_files  = all_patches[nt+nv:]
log(f"  Split: {len(train_files)} train | {len(val_files)} val | {len(test_files)} test")

class MARIDADataset(Dataset):
    def __init__(self, file_pairs, patch_size=PATCH_SIZE):
        self.pairs = file_pairs
        self.sz = patch_size
        self.means = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
        self.stds  = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
        
    def __len__(self): return len(self.pairs)
    
    def __getitem__(self, idx):
        img_p, msk_p = self.pairs[idx]
        with rasterio.open(img_p) as src:
            # MARIDA has 11 or 12 bands typically (B1, B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12)
            # Read first 11 bands and resize/pad to fixed size
            arr = src.read()[:11].astype(np.float32) / 10000.0 # scale reflectance
        with rasterio.open(msk_p) as src:
            msk = src.read(1).astype(np.uint8) # 1D mask
            
        C, H, W = arr.shape
        # Pad to patch_size
        pad_h = max(0, self.sz - H); pad_w = max(0, self.sz - W)
        if pad_h > 0 or pad_w > 0:
            arr = np.pad(arr, ((0,0),(0,pad_h),(0,pad_w)), mode='reflect')
            msk = np.pad(msk, ((0,pad_h),(0,pad_w)), mode='constant', constant_values=0)
        # Crop to patch_size
        arr = arr[:, :self.sz, :self.sz]
        msk = msk[:self.sz, :self.sz]
        
        # Binary mask for marine debris
        binary_mask = np.isin(msk, CLASSES_TO_DETECT).astype(np.float32)
        
        # Simple normalization using fixed approx values to avoid NaNs
        for b in range(min(11, C)):
            arr[b] = (arr[b] - self.means[b]) / self.stds[b]
            
        # Add a dummy 12th channel if needed because resnet18 expects specific channel configs?
        # Better: use ResNet34 and modify first conv later, or just use RGB-NIR (4 bands)
        # Let's use B2, B3, B4, B8 (Blue, Green, Red, NIR) which are channels 1, 2, 3, 7 in MARIDA (0-indexed)
        # B1=443 B2=490 B3=560 B4=665 B5=705 B6=740 B7=783 B8=842
        try:
            four_band = arr[[1, 2, 3, 7], :, :]
        except IndexError:
            # Fallback if somehow fewer bands
            four_band = np.zeros((4, self.sz, self.sz), dtype=np.float32)
            for i in range(min(4, C)): four_band[i] = arr[i]
            
        return torch.from_numpy(four_band).float(), torch.from_numpy(binary_mask).unsqueeze(0).float()

train_ds = MARIDADataset(train_files)
val_ds   = MARIDADataset(val_files)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)
val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False)

# Build Model: DeepLabV3+ with ResNet18 backbone
log("\n  Building DeepLabV3+ model (in=4, out=1)...")
model = smp.DeepLabV3Plus(encoder_name="resnet18", encoder_weights=None, in_channels=4, classes=1).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

# Combo Loss: Dice + BCE
bce = nn.BCEWithLogitsLoss()
def dice_loss(p, t):
    p = torch.sigmoid(p); num = 2*(p*t).sum((1,2,3)); den = p.sum((1,2,3)) + t.sum((1,2,3))
    return 1 - (num/(den+1e-6)).mean()

EPOCHS = 15
best_iou = 0.0

for ep in range(1, EPOCHS+1):
    model.train(); tl = 0.0
    for X, y in train_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X)
        loss = bce(logits, y) + dice_loss(logits, y)
        loss.backward(); optimizer.step()
        tl += loss.item()
        
    model.eval(); vl = 0.0; ious = []
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            vl += (bce(logits, y) + dice_loss(logits, y)).item()
            preds = (torch.sigmoid(logits) > 0.5).float()
            # calculate IoU
            inter = (preds * y).sum((1,2,3))
            union = preds.sum((1,2,3)) + y.sum((1,2,3)) - inter
            batch_iou = (inter / (union + 1e-6)).mean().item()
            ious.append(batch_iou)
            
    tl /= len(train_loader); vl /= len(val_loader); miou = np.mean(ious)
    log(f"  Ep {ep:02d}/{EPOCHS} | Train Loss: {tl:.4f} | Val Loss: {vl:.4f} | Val mIoU (Debris vs All): {miou:.4f}")
    if miou > best_iou:
        best_iou = miou
        torch.save(model.state_dict(), "models/satellite_best.pt")

log(f"  ✅ Best real MARIDA mIoU: {best_iou:.4f} saved to models/satellite_best.pt")

# Inference Plotting
model.load_state_dict(torch.load("models/satellite_best.pt", map_location=DEVICE))
model.eval()

# Helper to normalize RGB for plotting
def to_rgb(m_tensor):
    rgb = m_tensor[[2,1,0]].numpy() # R=B4, G=B3, B=B2
    for c in range(3):
        rgb[c] = (rgb[c] - rgb[c].min()) / (rgb[c].max() - rgb[c].min() + 1e-6)
    return np.clip(np.transpose(rgb, (1,2,0)), 0, 1)

fig, axes = plt.subplots(3, 4, figsize=(15, 12))
test_loader = DataLoader(MARIDADataset(test_files), batch_size=4, shuffle=True)
with torch.no_grad():
    X, y = next(iter(test_loader))
    preds = torch.sigmoid(model(X.to(DEVICE))).cpu().numpy()
    
for i in range(4):
    rgb = to_rgb(X[i])
    axes[0, i].imshow(rgb); axes[0, i].set_title("Input (Sentinel-2 RGB)"); axes[0, i].axis("off")
    axes[1, i].imshow(y[i,0].numpy(), cmap="hot", vmin=0, vmax=1)
    axes[1, i].set_title("True MARIDA Debris Mask"); axes[1, i].axis("off")
    axes[2, i].imshow(preds[i,0], cmap="viridis", vmin=0, vmax=1)
    axes[2, i].set_title(f"Prediction (Conf)"); axes[2, i].axis("off")
plt.suptitle("BlueScan AI – Real Marine Debris Segmentation (MARIDA Dataset)", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/metrics/prediction_masks.png", dpi=130, bbox_inches="tight")
plt.close()

sat_metrics = {
    "mIoU": round(float(best_iou), 4),
    "model": "DeepLabV3+_ResNet18",
    "dataset": "MARIDA (Real Marine Debris)",
    "channels": "4 (B, G, R, NIR)",
    "epochs": EPOCHS,
    "train_samples": len(train_files),
    "val_samples": len(val_files),
    "test_samples": len(test_files)
}
with open("outputs/metrics/satellite_metrics.json", "w") as f:
    json.dump(sat_metrics, f, indent=2)

log("  Saved metrics. Pipeline Phase 2A (Satellite/MARIDA) Complete.")
LOG.close()
