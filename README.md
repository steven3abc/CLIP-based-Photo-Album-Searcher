# 📸 Photo Album Search  
### *Image Dir Search*

Organize your photo collections into folders and search them with natural language keywords.  
This project builds a CLIP-based vector index for each album (folder) and lets you find the most relevant ones using text queries — with thumbnails displayed in a single window.

---

## ✨ Features
- **Album-level representation** – Each folder is summarized into a single embedding vector.
- **Batch GPU encoding** – Uses `torch` DataLoader with mixed precision (AMP) for speed.
- **Multi-core data loading** – Adjustable `NUM_WORKERS` and `prefetch_factor` for Windows/Linux.
- **Interactive search** – Type a keyword, instantly see Top-K albums with first-image thumbnails.
- **Local-first** – No external services or internet required. Pure `.npy` + `.json` index.

---

## 📦 Installation

It's recommended to use a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Main Dependencies
- `torch` (with CUDA support if available)
- `clip-anytorch` or `open_clip_torch`
- `numpy`
- `pillow`
- `tqdm`

---

## ⚙️ Configuration (`config.py`)

```python
from pathlib import Path

ROOT_DIR = Path("/path/to/photo_albums")  # Your album root directory
INDEX_DIR = Path("./index_dir")          # Where to save the index

MODEL_NAME = "ViT-B/32"                  # CLIP model (try ViT-B/16 or ViT-L/14 for better accuracy)

MIN_IMAGES_PER_DIR = 1                   # Minimum number of images per folder to index

BATCH_SIZE = 64                          # Adjust based on VRAM
NUM_WORKERS = 2                          # DataLoader workers (Windows: 2-6, Linux: up to half CPU cores)
PREFETCH_FACTOR = 4                      # Prefetch batches per worker
PIN_MEMORY = True
USE_AMP = True                           # Enable CUDA mixed precision for speed
```

---

## 🚀 Usage

### 1️⃣ Build the Index
```bash
python build.py
```
This will create:
- `index_dir/dir_vectors.npy`
- `index_dir/dir_names.json`
- `index_dir/meta.json`

### 2️⃣ Search Interactively
Command-line interface:
```bash
python retrieve.py
```

Graphical interface:
```bash
python retrieve_gui.py
```
Enter a keyword → see Top-K matching albums with first image thumbnails, all in one scrollable window.

---

## 🔧 Tips for Performance

- **8GB GPU:** `BATCH_SIZE=32~64`
- **12GB+ GPU:** `BATCH_SIZE=64~128`
- If GPU utilization is low, increase `BATCH_SIZE` and/or `PREFETCH_FACTOR`.
- Store albums on SSD for faster image loading.

---

## 🧠 Vector Aggregation

By default, album vectors are computed using **mean pooling** (average of image embeddings).  
Alternative methods (can be experimented with):
- **Weighted mean** – Reduce outlier influence by weighting more consistent images.
- **PCA first component** – Use the main direction of embeddings as album representation.
- **Medoid** – Choose the most “central” image embedding as the representative.

---

## 📜 License
MIT License – Free to use, modify, and share.
