from pathlib import Path

# === Paths ===
ROOT_DIR = Path("/path/to/photo_albums")  # ← change to your dataset root directory
INDEX_DIR = Path("./index_dir")

# === CLIP model ===
MODEL_NAME = "ViT-B/32"   # CLIP model (try ViT-B/16 or ViT-L/14 for better accuracy)

# === Filtering ===
MIN_IMAGES_PER_DIR = 1

# === Performance ===
BATCH_SIZE = 128          # Batch size; adjust based on VRAM
NUM_WORKERS = 4           # Number of DataLoader workers; on Windows, 0–2 is recommended
