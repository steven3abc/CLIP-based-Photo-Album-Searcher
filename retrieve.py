import time
import numpy as np
from pathlib import Path
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

from utils import load_clip, encode_text, load_index
from config import INDEX_DIR, ROOT_DIR

# Parameters
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THUMBNAIL_MAX = (256, 256)   # Max thumbnail size (longest edge)
DEFAULT_TOPK = 5

def find_first_image(dir_path: Path):
    """Return the Path of the first image in the folder; return None if not found."""
    for p in sorted(dir_path.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            return p
    return None

class RetrieverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dir Search (Text → Folder)")
        self.geometry("980x720")

        # Load index and model at startup (avoid first-search stall)
        self.dir_matrix, self.dir_names, meta = load_index(INDEX_DIR)
        self.model, _, self.device = load_clip(meta["model_name"])

        # Top control bar
        top = ttk.Frame(self, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Keywords:").pack(side=tk.LEFT)
        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(top, textvariable=self.query_var, width=60)
        self.query_entry.pack(side=tk.LEFT, padx=(5, 10))
        self.query_entry.bind("<Return>", self.on_search)

        ttk.Label(top, text="Top-K:").pack(side=tk.LEFT)
        self.k_var = tk.IntVar(value=DEFAULT_TOPK)
        self.k_spin = ttk.Spinbox(top, from_=1, to=50, width=5, textvariable=self.k_var)
        self.k_spin.pack(side=tk.LEFT, padx=(5, 10))

        self.search_btn = ttk.Button(top, text="Search", command=self.on_search)
        self.search_btn.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(top, textvariable=self.status_var, foreground="#666").pack(side=tk.RIGHT)

        # Scrollable results area
        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(container, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.results_frame = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.results_frame, anchor="nw")

        self.results_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.bind("<MouseWheel>", self._on_mousewheel)           # Windows
        self.bind("<Button-4>", self._on_mousewheel_linux)       # Linux
        self.bind("<Button-5>", self._on_mousewheel_linux)       # Linux

        # Keep thumbnail references to prevent GC
        self._thumb_refs = []

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_mousewheel_linux(self, event):
        if event.num == 4:
            self.canvas.yview_scroll(-3, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(3, "units")

    def on_search(self, event=None):
        query = self.query_var.get().strip()
        if not query:
            self.status_var.set("Please enter a query")
            return
        k = max(1, int(self.k_var.get()))

        t0 = time.time()
        q_vec = encode_text(self.model, self.device, query)
        sims = self.dir_matrix @ q_vec
        idxs = np.argsort(-sims)[:k]
        dt_ms = (time.time() - t0) * 1000

        self.status_var.set(f"Done ({dt_ms:.2f} ms)")
        self.render_results(idxs, sims)

    def render_results(self, idxs, sims):
        # Clear previous results
        for w in list(self.results_frame.children.values()):
            w.destroy()
        self._thumb_refs.clear()

        # Create cards per item
        for rank, i in enumerate(idxs, 1):
            dir_name = self.dir_names[i]
            dir_path = ROOT_DIR / dir_name
            sim = float(sims[i])

            card = ttk.Frame(self.results_frame, padding=10)
            card.grid(row=rank-1, column=0, sticky="ew", padx=10, pady=8)
            card.columnconfigure(1, weight=1)

            # Thumbnail (show placeholder text if no image)
            thumb_label = ttk.Label(card)
            thumb_label.grid(row=0, column=0, rowspan=2, sticky="nw", padx=(0, 12))

            img_path = find_first_image(dir_path)
            if img_path is not None:
                try:
                    im = Image.open(img_path)
                    im.thumbnail(THUMBNAIL_MAX)
                    tkimg = ImageTk.PhotoImage(im)
                    thumb_label.configure(image=tkimg)
                    self._thumb_refs.append(tkimg)  # retain reference
                except Exception as e:
                    thumb_label.configure(text=f"(Cannot read image: {e})", width=36)
            else:
                thumb_label.configure(text="(No images in this folder)", width=36)

            # Text info
            title = ttk.Label(card, text=f"{rank}. {dir_name}", font=("Segoe UI", 12, "bold"))
            title.grid(row=0, column=1, sticky="nw")

            meta = ttk.Label(card, text=f"cos≈{sim:.4f}    Path: {dir_path}", foreground="#666")
            meta.grid(row=1, column=1, sticky="nw")

            # Open folder button (handy on Windows)
            def make_open_cmd(path=dir_path):
                return lambda: self.open_in_explorer(path)
            open_btn = ttk.Button(card, text="Open in File Explorer", command=make_open_cmd())
            open_btn.grid(row=0, column=2, rowspan=2, sticky="ne", padx=(12,0))

        # Adjust canvas scroll region
        self.after(50, lambda: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

    def open_in_explorer(self, path: Path):
        try:
            import os
            os.startfile(path)  # Windows
        except Exception as e:
            tk.messagebox.showerror("Error", f"Failed to open File Explorer: {e}")

def main():
    app = RetrieverApp()
    app.mainloop()

if __name__ == "__main__":
    main()
