"""Generate a SYNTHETIC tri-spectral solder-joint dataset + SQLite database.
No real PCB photos are used: joints are rendered procedurally in 3 bands (White / UV 365 nm / NIR 850 nm).
Schema follows Appendix A of the report (identity, acquisition, ground truth, inference)."""
import os, shutil, sqlite3, random, datetime
import numpy as np, cv2
from common import *

rng = np.random.default_rng(7); random.seed(7)
S = 128  # render size

SCHEMA = """
CREATE TABLE boards(board_id TEXT PRIMARY KEY, split TEXT, solder_alloy TEXT, flux_type TEXT, cleaning_state TEXT);
CREATE TABLE joints(joint_id TEXT PRIMARY KEY, board_id TEXT, position TEXT, label TEXT, flux_pct_true REAL,
                    reviewer TEXT, reviewed_on TEXT);
CREATE TABLE images(image_id INTEGER PRIMARY KEY AUTOINCREMENT, joint_id TEXT, band TEXT, source TEXT,
                    wavelength_nm INTEGER, exposure_ms INTEGER, geometry TEXT, path TEXT);
CREATE TABLE scans(scan_id INTEGER PRIMARY KEY AUTOINCREMENT, joint_id TEXT, scanned_at TEXT, operator TEXT,
                    model_version TEXT, predicted_class TEXT, confidence REAL, flux_area_pct REAL,
                    quality_score INTEGER, verdict TEXT, runtime_ms REAL, true_label TEXT, correct INTEGER);
"""

def noise(img, s): return np.clip(img + rng.normal(0, s, img.shape), 0, 255)

def render(label, flux_pct, gain):
    """Return (white_rgb, uv_bgr, ir_gray) uint8 for one joint: two pads + solder."""
    # --- geometry shared by all 3 bands (registered views) ---
    pw, ph, gap = rng.integers(26, 34), rng.integers(50, 64), rng.integers(14, 22)
    cx, cy = S//2 + rng.integers(-5, 6), S//2 + rng.integers(-5, 6)
    padL = (cx - gap//2 - pw, cy - ph//2, cx - gap//2, cy + ph//2)
    padR = (cx + gap//2, cy - ph//2, cx + gap//2 + pw, cy + ph//2)
    pads = np.zeros((S, S), np.uint8)
    for x0, y0, x1, y1 in (padL, padR): cv2.rectangle(pads, (x0, y0), (x1, y1), 255, -1)
    # solder blobs
    sol = np.zeros((S, S), np.uint8)
    def blob(box, scale=0.8, lumpy=0.0):
        x0, y0, x1, y1 = box
        c = ((x0+x1)//2, (y0+y1)//2); ax = (int((x1-x0)*scale/2)+rng.integers(0,3), int((y1-y0)*scale/2))
        if lumpy:
            pts = []
            for a in np.linspace(0, 2*np.pi, 14, endpoint=False):
                r = 1 + rng.normal(0, lumpy)
                pts.append([c[0] + ax[0]*np.cos(a)*r, c[1] + ax[1]*np.sin(a)*r])
            cv2.fillPoly(sol, [np.array(pts, np.int32)], 255)
        else: cv2.ellipse(sol, c, ax, 0, 0, 360, 255, -1)
    mild = (label == "cold_joint" and rng.random() < 0.45)      # hard case: nearly looks good in white light
    lump = (0.06 if mild else 0.16) if label == "cold_joint" else (0.04 if label=="good" else 0.05)
    blob(padL, 0.82 if (label != "cold_joint" or mild) else rng.uniform(.6,.85), lump)
    blob(padR, 0.82 if (label != "cold_joint" or mild) else rng.uniform(.6,.85), lump)
    if label == "bridge":
        thin = rng.random() < 0.3                                   # hard case: hairline bridge
        by = cy + rng.integers(-12, 12); bh = rng.integers(2, 4) if thin else rng.integers(6, 12)
        cv2.rectangle(sol, (padL[2]-8, by-bh//2), (padR[0]+8, by+bh//2), 255, -1)
        sol = cv2.GaussianBlur(sol, (5,5), 0); sol = (sol > 100).astype(np.uint8) * 255
    solf = cv2.GaussianBlur(sol, (0, 0), 3).astype("float32") / 255      # soft height proxy
    sol_m = sol > 0
    # --- flux blotches (random), brightness in UV ---
    flux = np.zeros((S, S), np.float32)
    if flux_pct > 0:
        target = flux_pct / 100 * S * S; area = 0
        while area < target:
            c = (int(rng.integers(10, S-10)), int(rng.integers(10, S-10)))
            ax = (int(rng.integers(5, 16)), int(rng.integers(4, 12)))
            m = np.zeros((S, S), np.uint8); cv2.ellipse(m, c, ax, int(rng.integers(0,180)), 0, 360, 255, -1)
            flux = np.maximum(flux, m / 255.); area = (flux > 0.5).sum()
        flux = cv2.GaussianBlur(flux, (0, 0), 1.5)
    # ---------- WHITE (RGB) ----------
    base = np.zeros((S, S, 3), np.float32); base[:] = np.array((28, 95, 40)) * gain            # green solder mask (RGB)
    base += rng.normal(0, 4, (S, S, 1)) + cv2.GaussianBlur(rng.normal(0, 6, (S, S)).astype("float32"), (0,0), 4)[..., None]
    base[pads > 0] = np.array((176, 112, 70)) * gain                                   # copper pads
    # solder: silver, brighter + specular for good; duller/greyer for cold
    spec = {"good": rng.uniform(.85, 1.0), "bridge": rng.uniform(.85, 1.0), "cold_joint": rng.uniform(.74, .98) if mild else rng.uniform(.74, .92)}[label]   # cold is only subtly duller in white light
    solder_rgb = np.array((205, 207, 210)) * spec * gain
    shade = (0.75 + 0.25 * solf)[..., None]
    base = np.where(sol_m[..., None], solder_rgb * shade, base)
    hl = np.zeros((S, S), np.float32)
    ys, xs = np.nonzero(sol_m)
    if len(xs):
        for _ in range(2 if label != "cold_joint" else 1):
            i = rng.integers(len(xs)); cv2.circle(hl, (int(xs[i]), int(ys[i])), int(rng.integers(2, 4)), 1, -1)
        hl = cv2.GaussianBlur(hl, (0,0), 1.2) * sol_m * (1.0 if label != "cold_joint" else 0.55)
    base += hl[..., None] * 55
    base += flux[..., None] * np.array((6, 10, 0))                                     # flux barely visible in white
    white = noise(base, 9).clip(0, 255).astype(np.uint8)
    # ---------- UV 365 nm (BGR) : dark violet, flux glows yellow-green ----------
    uv = np.zeros((S, S, 3), np.float32); uv[:] = np.array((70, 12, 28)) * gain                # BGR dark violet background
    uv[pads > 0] = (45, 10, 18)
    uv[sol_m] = (30, 14, 16)
    glow = np.array((40, 235, 215)) * gain                                              # BGR yellow-green
    uv = uv * (1 - flux[..., None]*0.85) + flux[..., None] * glow * 0.85
    uv += 6 * cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype("float32"), (0,0), 2)[..., None]
    uvb = noise(uv, 5).clip(0, 255).astype(np.uint8)
    # ---------- NIR 850 nm (gray) : specular smooth solder bright; cold = dim + grainy ----------
    ir = np.full((S, S), 55 * gain, np.float32); ir[pads > 0] = 85 * gain
    if label == "cold_joint":
        ir[sol_m] = rng.uniform(95, 140) * gain if mild else rng.uniform(70, 110) * gain
        ir = np.where(sol_m, ir + rng.normal(0, 22 if not mild else 12, (S, S)), ir)                     # grainy diffuse scatter
    else:
        ir[sol_m] = (rng.uniform(150, 185) + 50 * solf[sol_m]) * gain
    ir = cv2.GaussianBlur(ir, (0,0), 0.6)
    ir = noise(ir, 12).clip(0, 255).astype(np.uint8)
    return white, uvb, ir

def make():
    for d in ("images",): shutil.rmtree(os.path.join(DATA, d), ignore_errors=True)
    if os.path.exists(DB_PATH): os.remove(DB_PATH)
    os.makedirs(os.path.join(DATA, "images"), exist_ok=True)
    con = db(); con.executescript(SCHEMA)
    N_BOARDS, JOINTS = 150, 4
    order = list(range(N_BOARDS)); random.shuffle(order)
    split_of = {b: ("train" if i < 100 else "val" if i < 125 else "test") for i, b in enumerate(order)}
    cnt = 0
    for b in range(N_BOARDS):
        bid = f"B{b:03d}"; gain = float(rng.uniform(0.75, 1.15))              # per-board lighting/exposure variation
        flux_t = random.choice(["rosin", "no-clean", "water-soluble"]); cleaned = random.choice(["cleaned", "uncleaned"])
        con.execute("INSERT INTO boards VALUES (?,?,?,?,?)", (bid, split_of[b], "Sn63Pb37", flux_t, cleaned))
        for j in range(JOINTS):
            label = random.choices(CLASSES, [0.4, 0.3, 0.3])[0]
            has_flux = rng.random() < 0.35
            fp = float(rng.uniform(4, 30)) if has_flux else 0.0
            jid = f"{bid}_J{j+1}"; cnt += 1
            w, uv, ir = render(label, fp, gain)
            d = os.path.join(DATA, "images", split_of[b]); os.makedirs(d, exist_ok=True)
            paths = {}
            for band, im, src, wl in (("white", cv2.cvtColor(w, cv2.COLOR_RGB2BGR), "White LED 1W", 0),
                                      ("uv", uv, "UV LED", 365), ("ir", ir, "NIR LED", 850)):
                p = os.path.join(d, f"{jid}_{band}.png"); cv2.imwrite(p, im); paths[band] = p
                con.execute("INSERT INTO images(joint_id,band,source,wavelength_nm,exposure_ms,geometry,path) VALUES (?,?,?,?,?,?,?)",
                            (jid, band, src, wl, {"white": 30, "uv": 120, "ir": 60}[band], "45deg oblique" if band != "uv" else "45deg",
                             os.path.relpath(p, ROOT)))
            con.execute("INSERT INTO joints VALUES (?,?,?,?,?,?,?)",
                        (jid, bid, f"U{j+1}", label, fp, "synthetic-generator", datetime.date.today().isoformat()))
    con.commit()
    for t in ("boards", "joints", "images"):
        print(t, con.execute(f"select count(*) from {t}").fetchone()[0])
    print(con.execute("select b.split, j.label, count(*) from joints j join boards b using(board_id) group by 1,2").fetchall())
    con.close()

if __name__ == "__main__":
    make()
