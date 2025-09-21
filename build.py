# build.py — Multi-folder batch version
import os
import json
import math
import platform
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset, DataLoader

from config import ROOT_DIR, INDEX_DIR, MODEL_NAME, MIN_IMAGES_PER_DIR, BATCH_SIZE as CFG_BATCH, NUM_WORKERS as CFG_WORKERS
from utils import load_clip

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def list_image_paths(dir_path: Path):
    return [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]

class FlatImageDataset(Dataset):
    """Flatten all folders into a (path, dir_idx) list. __getitem__ returns (tensor, dir_idx, valid)."""
    def __init__(self, items, preprocess):
        self.items = items  # list[(Path, int)]
        self.preprocess = preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, dir_idx = self.items[idx]
        try:
            img = Image.open(p).convert("RGB")
            return self.preprocess(img), dir_idx, True
        except (UnidentifiedImageError, OSError):
            return None, dir_idx, False

def collate_valid(batch):
    """Filter out corrupted images; return (tensor_batch, dir_idx_tensor) or (None, None)."""
    tensors, dir_idxs = [], []
    for x, d, ok in batch:
        if ok:
            tensors.append(x)
            dir_idxs.append(d)
    if not tensors:
        return None, None
    return torch.stack(tensors, 0), torch.tensor(dir_idxs, dtype=torch.long)

@torch.no_grad()
def encode_and_aggregate(model, device, dataset: FlatImageDataset,
                         batch_size: int, num_workers: int,
                         pin_memory: bool, persistent_workers: bool, prefetch_factor: int,
                         n_dirs: int):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=collate_valid,
    )

    # Running sum and count for each folder
    sums = np.zeros((n_dirs, model.visual.output_dim), dtype=np.float32)
    counts = np.zeros((n_dirs,), dtype=np.int64)

    total_steps = math.ceil(max(1, len(dataset)) / batch_size)
    pbar = tqdm(loader, total=total_steps, desc="    Encoding & aggregating", leave=False)

    use_autocast = (device == "cuda")
    for batch, dir_idxs in pbar:
        if batch is None:
            continue
        batch = batch.to(device, non_blocking=True)
        if use_autocast:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                feats = model.encode_image(batch)
        else:
            feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)  # (B, D)
        feats = feats.float()  # ensure float32 for numpy conversion later

        # Group by dir_idx within the batch and sum (vectorized, avoids per-item for-loop)
        dir_idxs_np = dir_idxs.numpy()
        feats_np = feats.detach().cpu().numpy()

        # Find which directories are present in this batch
        uniq_dirs = np.unique(dir_idxs_np)
        for d in uniq_dirs:
            mask = (dir_idxs_np == d)
            sums[d] += feats_np[mask].sum(axis=0)
            counts[d] += mask.sum()

    # Compute average vector per folder and L2 normalize
    dir_vectors = []
    for d in range(n_dirs):
        if counts[d] == 0:
            dir_vectors.append(None)
        else:
            mean = sums[d] / max(1, counts[d])
            nrm = np.linalg.norm(mean)
            dir_vectors.append((mean / nrm).astype(np.float32) if nrm > 0 else None)
    return dir_vectors, counts

def _auto_tune(device):
    """Automatically adjust batch size / workers / prefetch based on environment."""
    cpu_cores = os.cpu_count() or 2
    batch = CFG_BATCH
    workers = CFG_WORKERS
    pin = (device == "cuda")
    persistent = (device == "cuda")
    prefetch = 2 if device == "cuda" else 2

    if device == "cpu":
        workers = 0 if workers is None else min(workers, 1)
        pin = False
        persistent = False
        if batch < 128:
            batch = 128
    else:
        if workers is None:
            workers = min(4, max(1, cpu_cores // 4))
    return batch, workers, pin, persistent, prefetch

def build_index():
    tqdm.write(f"🔧 PyTorch version: {torch.__version__}")
    model, preprocess, device = load_clip(MODEL_NAME)
    if device == "cuda" and torch.cuda.is_available():
        tqdm.write(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        tqdm.write("⚠ Using CPU")

    # Scan subfolders and create (path, dir_idx) list
    subdirs = [p for p in ROOT_DIR.iterdir() if p.is_dir()]
    # Filter out folders without enough images
    kept = []
    for d in subdirs:
        imgs = list_image_paths(d)
        if len(imgs) >= MIN_IMAGES_PER_DIR:
            kept.append((d, imgs))
    dir_names = [d.name for d, _ in kept]
    dir_index = {name: i for i, name in enumerate(dir_names)}

    # Flatten into a single dataset
    flat_items = []
    for d, imgs in kept:
        d_idx = dir_index[d.name]
        flat_items.extend((p, d_idx) for p in imgs)

    tqdm.write(f"Valid folders: {len(dir_names)}, total images: {len(flat_items)}")
    if not flat_items:
        tqdm.write("❌ No images to process")
        return

    batch, workers, pin, persistent, prefetch = _auto_tune(device)
    tqdm.write(f"Parameters: batch={batch}, workers={workers}, pin_memory={pin}, persistent_workers={persistent}, prefetch_factor={prefetch}")

    ds = FlatImageDataset(flat_items, preprocess)
    dir_vecs, counts = encode_and_aggregate(
        model, device, ds,
        batch, workers, pin, persistent, prefetch,
        n_dirs=len(dir_names)
    )

    # Remove folders with no valid images (rare, unless all images are corrupted)
    out_names, out_vecs = [], []
    for name, v, c in zip(dir_names, dir_vecs, counts):
        if v is not None and c > 0:
            out_names.append(name)
            out_vecs.append(v)

    if not out_vecs:
        tqdm.write("❌ All folders have invalid vectors, please check the data")
        return

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "dir_vectors.npy", np.vstack(out_vecs))
    with open(INDEX_DIR / "dir_names.json", "w", encoding="utf-8") as f:
        json.dump(out_names, f, ensure_ascii=False, indent=2)
    with open(INDEX_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"model_name": MODEL_NAME}, f)

    tqdm.write(f"✅ Done: {len(out_names)} folders written to {INDEX_DIR.resolve()}")
    tqdm.write(f"   (Processed across folders, total images: {len(flat_items)})")

if __name__ == "__main__":
    build_index()
