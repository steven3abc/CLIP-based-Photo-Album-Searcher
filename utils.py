import json
import numpy as np
import torch
import clip
from pathlib import Path

def load_clip(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device, jit=False)
    model.eval()
    return model, preprocess, device

@torch.no_grad()
def encode_text(model, device, text: str) -> np.ndarray:
    tokens = clip.tokenize([text]).to(device)
    txt_feat = model.encode_text(tokens)
    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
    return txt_feat.cpu().numpy().astype(np.float32).squeeze(0)

def load_index(index_dir: Path):
    dir_matrix = np.load(index_dir / "dir_vectors.npy")
    with open(index_dir / "dir_names.json", "r", encoding="utf-8") as f:
        dir_names = json.load(f)
    with open(index_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return dir_matrix, dir_names, meta
