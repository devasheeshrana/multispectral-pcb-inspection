"""Train compact CNN (Keras) on the board-wise split, compare White-only vs Tri-band fusion,
export INT8 TFLite (slide 5/7: <512 KB) and save metrics + plots."""
import os, json, time, sqlite3
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
from common import *

tf.random.set_seed(1); np.random.seed(1)

def load(split):
    con = db()
    rows = con.execute("""SELECT j.joint_id, j.label FROM joints j JOIN boards b USING(board_id) WHERE b.split=?""", (split,)).fetchall()
    X, y = [], []
    for jid, lab in rows:
        p = {b: os.path.join(DATA, "images", split, f"{jid}_{b}.png") for b in ("white", "uv", "ir")}
        X.append(load_bands(p["white"], p["uv"], p["ir"])); y.append(CLASSES.index(lab))
    return np.stack(X), np.array(y)

def build(ch):
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input((IMG, IMG, ch)),
        L.Conv2D(8, 3, padding="same", activation="relu"), L.MaxPool2D(),
        L.Conv2D(16, 3, padding="same", activation="relu"), L.MaxPool2D(),
        L.Conv2D(24, 3, padding="same", activation="relu"), L.MaxPool2D(),
        L.Conv2D(32, 3, padding="same", activation="relu"), L.GlobalAveragePooling2D(),
        L.Dropout(0.25), L.Dense(len(CLASSES), activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def augment(X):                      # training images only (slide 7, step 3)
    X = X.copy()
    if np.random.rand() < .5: X = X[:, :, ::-1]
    if np.random.rand() < .5: X = X[:, ::-1]
    return np.clip(X * np.random.uniform(.9, 1.1), 0, 1)

def fit(ch_idx, name, Xtr, ytr, Xva, yva, epochs=40):
    m = build(len(ch_idx)); best = (0, None); hist = {"acc": [], "val_acc": []}
    for ep in range(epochs):
        idx = np.random.permutation(len(Xtr))
        for i in range(0, len(idx), 32):
            b = idx[i:i+32]; m.train_on_batch(augment(Xtr[b][..., ch_idx]), ytr[b])
        tr = m.evaluate(Xtr[..., ch_idx], ytr, verbose=0)[1]; va = m.evaluate(Xva[..., ch_idx], yva, verbose=0)[1]
        hist["acc"].append(tr); hist["val_acc"].append(va)
        if va >= best[0]: best = (va, m.get_weights())
    m.set_weights(best[1]); print(f"[{name}] best val acc {best[0]:.3f}")
    return m, hist

def main():
    Xtr, ytr = load("train"); Xva, yva = load("val"); Xte, yte = load("test")
    print("shapes", Xtr.shape, Xva.shape, Xte.shape)
    out = {}
    white, fused = [0, 1, 2], [0, 1, 2, 3, 4]
    mw, hw = fit(white, "white-only", Xtr, ytr, Xva, yva)
    mf, hf = fit(fused, "tri-band fusion", Xtr, ytr, Xva, yva)
    res = {}
    for name, m, ch in (("White only", mw, white), ("Tri-band fusion (W+UV+IR)", mf, fused)):
        p = m.predict(Xte[..., ch], verbose=0).argmax(1)
        pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        res[name] = dict(accuracy=float((p == yte).mean()), precision=float(pr), recall=float(rc), f1=float(f1),
                         confusion=confusion_matrix(yte, p).tolist(),
                         per_class_recall=dict(zip(CLASSES, [float(x) for x in precision_recall_fscore_support(yte, p, zero_division=0)[1]])))
        print(name, {k: round(v, 3) for k, v in res[name].items() if isinstance(v, float)})
    # ---- INT8 TFLite of the fused model ----
    def rep():
        for i in range(0, 200): yield [Xtr[i:i+1].astype("float32")]
    conv = tf.lite.TFLiteConverter.from_keras_model(mf)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    tfl = conv.convert()
    path = os.path.join(MODEL_DIR, "pcb_cnn_int8.tflite"); open(path, "wb").write(tfl)
    mf.save(os.path.join(MODEL_DIR, "pcb_cnn_fp32.keras"))
    # evaluate INT8 model on test set + time it
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_content=tfl); it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    sc, zp = i_d["quantization"]; preds = []; t = []
    for x in Xte:
        q = np.clip(np.round(x / sc + zp), -128, 127).astype(np.int8)[None]
        t0 = time.perf_counter(); it.set_tensor(i_d["index"], q); it.invoke(); o = it.get_tensor(o_d["index"]); t.append(time.perf_counter() - t0)
        preds.append(o.argmax())
    preds = np.array(preds)
    res["INT8 TFLite (fused)"] = dict(accuracy=float((preds == yte).mean()), size_kb=len(tfl) / 1024,
                                      laptop_infer_ms=float(np.median(t) * 1000), confusion=confusion_matrix(yte, preds).tolist())
    print("INT8:", res["INT8 TFLite (fused)"]["accuracy"], f"{len(tfl)/1024:.1f} KB", f"{np.median(t)*1000:.2f} ms")
    res["meta"] = dict(classes=CLASSES, n_train=len(ytr), n_val=len(yva), n_test=len(yte), data="SYNTHETIC",
                       split="by physical board (100/25/25 boards)", input=f"{IMG}x{IMG}x5 (W RGB + UV + IR)")
    json.dump(res, open(os.path.join(MODEL_DIR, "metrics.json"), "w"), indent=2)
    # ---- plots ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, (n, cm) in zip(ax[:2], [(k, res[k]["confusion"]) for k in ("White only", "Tri-band fusion (W+UV+IR)")]):
        a.imshow(cm, cmap="Blues"); a.set_title(f"{n}\nacc {res[n]['accuracy']*100:.1f}%"); a.set_xticks(range(3)); a.set_yticks(range(3))
        a.set_xticklabels(CLASSES, rotation=20); a.set_yticklabels(CLASSES); a.set_xlabel("predicted"); a.set_ylabel("true")
        for i in range(3):
            for j in range(3): a.text(j, i, cm[i][j], ha="center", va="center", color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
    ax[2].plot(hw["val_acc"], label="White only (val)"); ax[2].plot(hf["val_acc"], label="Tri-band (val)")
    ax[2].plot(hf["acc"], "--", label="Tri-band (train)"); ax[2].set_xlabel("epoch"); ax[2].set_ylabel("accuracy"); ax[2].legend(); ax[2].set_title("Training curves")
    plt.suptitle("SYNTHETIC data - held-out boards", y=1.02); plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "results.png"), dpi=130, bbox_inches="tight")
    print(classification_report(yte, preds, target_names=CLASSES))

if __name__ == "__main__":
    main()
