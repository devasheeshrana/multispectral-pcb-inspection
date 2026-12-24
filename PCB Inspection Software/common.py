"""Shared constants + helpers for the PCB demo."""
import os, sqlite3
import numpy as np, cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "model")
DB_PATH = os.path.join(DATA, "pcb_inspection.db")
CLASSES = ["good", "cold_joint", "bridge"]
IMG = 64                      # crop size fed to CNN (slide 6: low-res for ESP32)
FLUX_FAIL_PCT = 10.0          # flux area above this => FAIL (demo threshold)

def load_bands(white_path, uv_path, ir_path):
    """Read 3 band images -> float32 array (IMG,IMG,5): W(R,G,B), UV(gray), IR(gray) in 0..1."""
    w = cv2.cvtColor(cv2.imread(white_path), cv2.COLOR_BGR2RGB)
    uv = cv2.imread(uv_path)                      # keep colour for flux
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    return stack_bands(w, uv, ir)

def stack_bands(w_rgb, uv_bgr, ir_gray):
    r = lambda x: cv2.resize(x, (IMG, IMG), interpolation=cv2.INTER_AREA)
    w = r(w_rgb).astype("float32") / 255
    uvg = r(cv2.cvtColor(uv_bgr, cv2.COLOR_BGR2GRAY)).astype("float32")[..., None] / 255
    ir = r(ir_gray).astype("float32")[..., None] / 255
    return np.concatenate([w, uvg, ir], axis=-1)

def flux_area_pct(uv_bgr):
    """Otsu threshold on the UV frame's green channel (fluorescence) -> % of pixels contaminated.
    Mirrors slide 6: 'Otsu UV thresholding for Flux Area %'. Returns (pct, mask)."""
    g = uv_bgr[..., 1]
    g = cv2.GaussianBlur(g, (5, 5), 0)
    t, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu always splits; reject if the 'bright' class is not truly fluorescent
    if g[mask > 0].size == 0 or g[mask > 0].mean() < 110 or (g[mask > 0].mean() - g[mask == 0].mean()) < 45:
        return 0.0, np.zeros_like(mask)
    return 100.0 * float((mask > 0).mean()), mask

def db():
    return sqlite3.connect(DB_PATH)
