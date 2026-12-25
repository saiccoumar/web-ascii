"""Turn the kNN / SVM binaries from train_classical.py into small ONNX graphs.

kNN and linear SVM are just matrix products, which onnxruntime-web runs with SIMD + threads
far faster than plain JS loops. The random forest stays in JS (rf_*.bin).

  knn_{raw,hog}.onnx : x [n, dim] -> labels [n, 5] (int64, nearest first; vote in JS)
  svm_{raw,hog}.onnx : x [n, dim] -> scores [n, pairs] (one-vs-one decision values; vote in JS)
                       plus svm_{raw,hog}.json with the class list.

Usage: .venv/bin/python export_classical_onnx.py   (after train_classical.py; removes the knn/svm .bin files)
"""
import json, struct
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper as h, numpy_helper as nh

M = Path(__file__).resolve().parents[1] / "web/models"


def save(graph, path):
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], producer_name="ascii-web")
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def knn(feat):
    buf = (M / f"knn_{feat}.bin").read_bytes()
    _, n, dim, k = struct.unpack_from("<4sIII", buf)
    labels = np.frombuffer(buf, np.uint8, n, 16).astype(np.int64)
    P = np.frombuffer(buf, np.uint8, n * dim, 16 + n).reshape(n, dim)
    pn = ((P.astype(np.float32) / 255) ** 2).sum(1).astype(np.float32)
    inits = [nh.from_array(np.ascontiguousarray(P.T), "PT_u8"), nh.from_array(pn, "pn"),
             nh.from_array(labels, "labels"), nh.from_array(np.array(1 / 255, np.float32), "s"),
             nh.from_array(np.array(-2, np.float32), "m2"), nh.from_array(np.array([k], np.int64), "k")]
    nodes = [
        h.make_node("Cast", ["PT_u8"], ["PT_f"], to=TensorProto.FLOAT),
        h.make_node("Mul", ["PT_f", "s"], ["PT"]),          # constant-folded at session init
        h.make_node("MatMul", ["x", "PT"], ["xp"]),
        h.make_node("Mul", ["xp", "m2"], ["xp2"]),
        h.make_node("Add", ["xp2", "pn"], ["d"]),           # |p|^2 - 2 x.p  (|x|^2 is constant per row)
        h.make_node("TopK", ["d", "k"], ["dv", "di"], largest=0, sorted=1),
        h.make_node("Gather", ["labels", "di"], ["out"]),
    ]
    g = h.make_graph(nodes, f"knn_{feat}", [h.make_tensor_value_info("x", TensorProto.FLOAT, ["n", dim])],
                     [h.make_tensor_value_info("out", TensorProto.INT64, ["n", k])], inits)
    save(g, M / f"knn_{feat}.onnx")
    # check against brute force on a few prototypes
    s = ort.InferenceSession(str(M / f"knn_{feat}.onnx"))
    q = P[:50].astype(np.float32) / 255
    got = s.run(None, {"x": q})[0]
    assert (got[:, 0] == labels[:50]).mean() > 0.95, "knn self-match failed"
    return {"k": k, "dim": dim, "n": n}


def svm(feat):
    buf = (M / f"svm_{feat}.bin").read_bytes()
    _, nc, dim, npairs = struct.unpack_from("<4sIII", buf)
    off = 16
    classes = np.frombuffer(buf, np.uint8, nc, off).tolist()
    off += nc; off += (-off) % 4
    W = np.frombuffer(buf, np.float32, npairs * dim, off).reshape(npairs, dim); off += npairs * dim * 4
    b = np.frombuffer(buf, np.float32, npairs, off)
    inits = [nh.from_array(np.ascontiguousarray(W.T), "WT"), nh.from_array(b.copy(), "b")]
    nodes = [h.make_node("MatMul", ["x", "WT"], ["xw"]), h.make_node("Add", ["xw", "b"], ["out"])]
    g = h.make_graph(nodes, f"svm_{feat}", [h.make_tensor_value_info("x", TensorProto.FLOAT, ["n", dim])],
                     [h.make_tensor_value_info("out", TensorProto.FLOAT, ["n", npairs])], inits)
    save(g, M / f"svm_{feat}.onnx")
    return {"classes": classes, "dim": dim, "pairs": npairs}


def main():
    meta = json.loads((M / "classical.json").read_text())
    for feat in ("raw", "hog"):
        info = knn(feat)
        meta[f"knn_{feat}"].update(info, bytes=(M / f"knn_{feat}.onnx").stat().st_size, format="onnx")
        info = svm(feat)
        (M / f"svm_{feat}.json").write_text(json.dumps({"classes": info["classes"]}))
        meta[f"svm_{feat}"].update(dim=info["dim"], pairs=info["pairs"], bytes=(M / f"svm_{feat}.onnx").stat().st_size, format="onnx")
        (M / f"knn_{feat}.bin").unlink(); (M / f"svm_{feat}.bin").unlink()
    (M / "classical.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
