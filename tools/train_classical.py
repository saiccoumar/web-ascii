"""Retrain compact kNN / linear SVM / random forest models for the browser.

The original ASCIIv2 sklearn pickles are 16-711 MB each, so they can't be shipped.
This script retrains them on the same dataset (archive/ascii_character_classification_10_x_10.csv),
with the same feature sets (raw pixels and skimage HOG with ppc=2, cpb=1), and writes
compact binary files that web/js/classical.js reads directly (no ONNX runtime needed).

Output: web/models/{knn,svm,rf}_{raw,hog}.bin plus web/models/classical.json (metadata + test accuracy).

Usage: .venv/bin/python train_classical.py [--rows 120000]
"""
import argparse, json, struct, time

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "ASCIIv2/archive/ascii_character_classification_10_x_10.csv"
OUT = ROOT / "web/models"
BUILD = ROOT / "tools/build"  # full sklearn models, for tests/classical_check.py (not shipped)
NCLS = 96


def hog_feats(X):
    return np.array([hog(x.reshape(10, 10), pixels_per_cell=(2, 2), cells_per_block=(1, 1),
                         feature_vector=True) for x in X], dtype=np.float32)


def write_knn(path, X, y, k):
    # uint8-quantized prototypes: features are in [0,1] for both raw pixels and L2-Hys HOG.
    q = np.clip(np.rint(X * 255), 0, 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", b"KNN1", len(X), X.shape[1], k))
        f.write(y.astype(np.uint8).tobytes())
        f.write(q.tobytes())


def write_svm(path, clf):
    # One-vs-one linear SVC, same as ASCIIv2's SVC(kernel='linear'), stored as explicit hyperplanes
    # (coef_ / intercept_) instead of support vectors. Pair order follows sklearn: (0,1), (0,2), ... (1,2) ...
    # A positive decision value votes for the first class of the pair; ties go to the lower class index (libsvm).
    classes = clf.classes_.astype(np.uint8)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", b"SVO1", len(classes), clf.coef_.shape[1], len(clf.coef_)))
        f.write(classes.tobytes()); f.write(b"\0" * ((-f.tell()) % 4))
        f.write(clf.coef_.astype(np.float32).tobytes()); f.write(clf.intercept_.astype(np.float32).tobytes())


def write_rf(path, clf, dim):
    # Per tree: feature (int16, -2 = leaf), threshold (f32), left/right (int32), then each node's class
    # distribution stored sparsely: offsets (int32, nn+1) into (class uint8, prob uint16/65535) pairs.
    # Inference sums leaf distributions over trees, i.e. sklearn's soft vote.
    classes = clf.classes_.astype(np.uint8)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", b"RF02", len(clf.estimators_), dim, NCLS))
        for est in clf.estimators_:
            t = est.tree_
            val = t.value[:, 0, :]
            val = val / val.sum(1, keepdims=True)
            leaf = t.children_left == -1
            offs, cls, prob = [0], [], []
            for i in range(t.node_count):
                if leaf[i]:
                    nz = np.nonzero(val[i] > 1e-6)[0]
                    cls += classes[nz].tolist(); prob += np.rint(val[i, nz] * 65535).astype(int).tolist()
                offs.append(len(cls))
            f.write(struct.pack("<II", t.node_count, len(cls)))
            for a in (t.feature.astype(np.int16), t.threshold.astype(np.float32),
                      t.children_left.astype(np.int32), t.children_right.astype(np.int32),
                      np.array(offs, np.int32), np.array(prob, np.uint16), np.array(cls, np.uint8)):
                f.write(a.tobytes())
            f.write(b"\0" * ((-f.tell()) % 4))  # keep 4-byte alignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)

    t = time.time()
    df = pd.read_csv(DATA, nrows=args.rows, dtype=np.float32)
    y = df.iloc[:, 0].to_numpy().astype(int)
    X = df.iloc[:, 1:].to_numpy(np.float32)
    print(f"loaded {X.shape} in {time.time()-t:.1f}s")
    Xh = hog_feats(X)
    print(f"hog {Xh.shape}")

    meta = {}
    for feat, F in (("raw", X), ("hog", Xh)):
        Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.2, random_state=42)

        # kNN: same k=5 as ASCIIv2, but only 12k prototypes (original: 20k float64 rows; stored here as uint8).
        n = 20000
        knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr[:n], ytr[:n])
        acc = (knn.predict(Xte[:4000]) == yte[:4000]).mean()
        write_knn(OUT / f"knn_{feat}.bin", Xtr[:n], ytr[:n], 5)
        joblib.dump(knn, BUILD / f"knn_{feat}.joblib")
        meta[f"knn_{feat}"] = {"acc": round(float(acc), 4), "prototypes": n}
        print(f"knn {feat}: {acc:.4f}")

        # SVM: ASCIIv2 used SVC(kernel='linear') (one-vs-one, ~4.5k hyperplanes + support vectors).
        # Same model, trained on the same 20k rows, but shipped as 4560 hyperplanes instead of support vectors.
        svm = SVC(kernel="linear").fit(Xtr[:20000], ytr[:20000])
        acc = (svm.predict(Xte) == yte).mean()
        write_svm(OUT / f"svm_{feat}.bin", svm)
        joblib.dump(svm, BUILD / f"svm_{feat}.joblib")
        meta[f"svm_{feat}"] = {"acc": round(float(acc), 4)}
        print(f"svm {feat}: {acc:.4f}")

        # Random forest: ASCIIv2 used 100 unbounded trees (~700 MB). Cap size.
        rf = RandomForestClassifier(n_estimators=40, max_depth=18, min_samples_leaf=3,
                                    n_jobs=-1, random_state=42).fit(Xtr[:60000], ytr[:60000])
        acc = (rf.predict(Xte) == yte).mean()
        write_rf(OUT / f"rf_{feat}.bin", rf, F.shape[1])
        joblib.dump(rf, BUILD / f"rf_{feat}.joblib")
        meta[f"rf_{feat}"] = {"acc": round(float(acc), 4), "trees": 40, "max_depth": 18}
        print(f"rf {feat}: {acc:.4f}")

    for k in meta:
        b = sum(p.stat().st_size for p in OUT.glob(k + ".bin"))
        meta[k]["bytes"] = b
    (OUT / "classical.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
