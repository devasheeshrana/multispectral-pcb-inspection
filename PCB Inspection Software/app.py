"""Software-only demo of the Multi-Spectral PCB Solder & Flux Inspection System.
Run:  python app.py   ->  http://127.0.0.1:5000
Replaces the ESP32-CAM + LEDs with pre-rendered SYNTHETIC tri-band images; everything after capture
(INT8 CNN, Otsu flux %, score fusion, SQLite logging, OLED text) is the real pipeline."""
import os, io, json, time, sqlite3, datetime
from contextlib import closing
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np, cv2
from flask import Flask, jsonify, request, send_file, render_template_string, abort
from common import *

try:  from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:  from tflite_runtime.interpreter import Interpreter
    except ImportError:  from tensorflow.lite.python.interpreter import Interpreter

MODEL_VERSION = "pcb_cnn_int8_v1"
interp = Interpreter(model_path=os.path.join(MODEL_DIR, "pcb_cnn_int8.tflite")); interp.allocate_tensors()
IN, OUT = interp.get_input_details()[0], interp.get_output_details()[0]
app = Flask(__name__)

def ro():  # read-only connection for the SQL console
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

def img_path(jid, band):
    r = db().execute("SELECT path FROM images WHERE joint_id=? AND band=?", (jid, band)).fetchone()
    if not r: abort(404)
    return os.path.join(ROOT, r[0])

def classify(x):
    sc, zp = IN["quantization"]
    interp.set_tensor(IN["index"], np.clip(np.round(x / sc + zp), -128, 127).astype(np.int8)[None]); interp.invoke()
    o = interp.get_tensor(OUT["index"])[0].astype("float32"); s, z = OUT["quantization"]
    p = (o - z) * s; p = np.exp(p - p.max()) if p.min() < 0 or p.sum() > 1.5 else p
    return p / p.sum()

@app.route("/")
def index(): return render_template_string(PAGE)

@app.route("/api/samples")
def samples():
    rows = db().execute("""SELECT j.joint_id, j.position, b.board_id FROM joints j JOIN boards b USING(board_id)
                           WHERE b.split='test' ORDER BY j.joint_id""").fetchall()
    return jsonify([dict(joint_id=r[0], position=r[1], board=r[2]) for r in rows])

@app.route("/img/<jid>/<band>")
def img(jid, band): return send_file(img_path(jid, band))

@app.route("/api/scan", methods=["POST"])
def scan():
    jid = request.json["joint_id"]; t0 = time.perf_counter()
    paths = {b: img_path(jid, b) for b in ("white", "uv", "ir")}
    x = load_bands(paths["white"], paths["uv"], paths["ir"]); uv = cv2.imread(paths["uv"])
    flux, mask = flux_area_pct(uv)
    t1 = time.perf_counter(); p = classify(x); t2 = time.perf_counter()
    k = int(p.argmax()); cls = CLASSES[k]
    score = int(round(100 * p[0] * (1 - min(flux, 30) / 60)))
    verdict = "PASS" if (cls == "good" and flux < FLUX_FAIL_PCT) else "FAIL"
    runtime = (time.perf_counter() - t0) * 1000
    con = db(); j = con.execute("SELECT label, position FROM joints WHERE joint_id=?", (jid,)).fetchone()
    con.execute("""INSERT INTO scans(joint_id,scanned_at,operator,model_version,predicted_class,confidence,flux_area_pct,
                   quality_score,verdict,runtime_ms,true_label,correct) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (jid, datetime.datetime.now().isoformat(timespec="seconds"), "demo-user", MODEL_VERSION, cls, float(p[k]),
                 round(flux, 1), score, verdict, round(runtime, 1), j[0], int(cls == j[0])))
    con.commit(); sid = con.execute("SELECT last_insert_rowid()").fetchone()[0]; con.close()
    ok, buf = cv2.imencode(".png", cv2.addWeighted(uv, 1, cv2.merge([np.zeros_like(mask), np.zeros_like(mask), mask]), .5, 0))
    import base64
    return jsonify(scan_id=sid, joint=jid, position=j[1], predicted=cls, confidence=float(p[k]),
                   probs={c: float(v) for c, v in zip(CLASSES, p)}, flux_pct=round(flux, 1), score=score, verdict=verdict,
                   runtime_ms=round(runtime, 1), infer_ms=round((t2 - t1) * 1000, 2), true_label=j[0],
                   uv_overlay="data:image/png;base64," + base64.b64encode(buf.tobytes()).decode())

@app.route("/api/history")
def history():
    c = db(); c.row_factory = sqlite3.Row
    return jsonify([dict(r) for r in c.execute("SELECT * FROM scans ORDER BY scan_id DESC LIMIT 50")])

@app.get("/api/scans/<int:scan_id>/velxio")
def export_velxio(scan_id):
    with closing(db()) as con:
        row = con.execute(
            """SELECT joint_id, predicted_class, quality_score, flux_area_pct, verdict
               FROM scans WHERE scan_id=?""",
            (scan_id,),
        ).fetchone()
    if row is None:
        abort(404)

    joint, defect, score, flux, verdict = row
    header = (
        "// Saved result from the laptop inspection demo.\n"
        "constexpr Sample samples[] = {\n"
        f"  {{{json.dumps(joint)}, {json.dumps(defect)}, {int(score)}, "
        f"{float(flux):.1f}f, {json.dumps(verdict)}}},\n"
        "};\n"
    )
    source = Path(ROOT) / "Velxio ESP32-CAM"
    project = io.BytesIO()
    with ZipFile(project, "w", ZIP_DEFLATED) as archive:
        for filename in ("sketch.ino", "diagram.json", "libraries.txt"):
            archive.write(source / filename, filename)
        archive.writestr("sample_results.h", header)
    project.seek(0)
    return send_file(project, mimetype="application/zip", as_attachment=True,
                     download_name=f"PCB Inspector - {joint}.zip")

@app.route("/api/sql", methods=["POST"])
def sql():
    q = (request.json.get("q") or "").strip().rstrip(";")
    if not q.lower().startswith("select"): return jsonify(error="Only SELECT queries are allowed in the demo console."), 400
    try:
        cur = ro().execute(q); rows = cur.fetchmany(200)
        return jsonify(cols=[d[0] for d in cur.description], rows=rows)
    except Exception as e: return jsonify(error=str(e)), 400

@app.route("/api/metrics")
def metrics(): return send_file(os.path.join(MODEL_DIR, "metrics.json"))

@app.route("/results.png")
def results(): return send_file(os.path.join(MODEL_DIR, "results.png"))

@app.route("/api/reset", methods=["POST"])
def reset():
    c = db(); c.execute("DELETE FROM scans"); c.commit(); return jsonify(ok=True)

PAGE = open(os.path.join(ROOT, "static", "page.html"), encoding="utf-8").read() if os.path.exists(os.path.join(ROOT, "static", "page.html")) else ""

if __name__ == "__main__":
    print("Open http://127.0.0.1:5000"); app.run(port=5000, debug=False)
