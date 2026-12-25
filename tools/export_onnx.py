"""Export ASCIIv2's 10x10 PyTorch models to ONNX for onnxruntime-web.

Every classifier is exported to output logits [N, 96]; the browser takes the argmax.
The autoencoder exports only its decoded tile [N, 1, 10, 10].
cnn's two 4096-wide FC layers make it 77 MB, so its MatMul/Gemm weights are int8 dynamically quantized.
After export, each model is checked against PyTorch on real tiles from the training CSV.

Usage: .venv/bin/python export_onnx.py
"""
import json, shutil, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "ASCIIv2"
OUT = ROOT / "web/models"
sys.path.insert(0, str(V2))
from model_architectures import CNN, BasicBlock, MobileNetV2, NeuralNetwork, ResNet, Autoencoder10  # noqa: E402


class Logits(nn.Module):
    """Drop the (logits, probas) tuple / softmax so every export emits plain logits."""
    def __init__(self, m, kind):
        super().__init__(); self.m, self.kind = m, kind

    def forward(self, x):
        if self.kind == "nn":       # NeuralNetwork already ends in softmax; argmax is the same
            return self.m(x.flatten(1))
        if self.kind == "ae":
            return self.m(x)[1]
        out = self.m(x)
        return out[0] if isinstance(out, tuple) else out


def load(cls_kwargs, path):
    cls, kw = cls_kwargs
    m = cls(**kw)
    m.load_state_dict(torch.load(V2 / "artifacts" / path, weights_only=True, map_location="cpu"))
    return m.eval()


MODELS = {
    "nn": ((NeuralNetwork, dict(input_size=100, hidden_size1=1024, hidden_size2=256, hidden_size3=64, output_size=96)),
           "nn_ascii_classifier_10_x_10.pth"),
    "cnn": ((CNN, dict(input_shape=(1, 10, 10), num_classes=96)), "cnn_ascii_classifier_10_x_10.pth"),
    "resnet": ((ResNet, dict(block=BasicBlock, layers=[2, 2, 2, 2], num_classes=96, grayscale=True)),
               "resnet18_ascii_classifier_10_x_10.pth"),
    "mobile": ((MobileNetV2, dict(num_classes=96, grayscale=True)), "mobilenetv2_ascii_classifier_10_x_10.pth"),
    "ae": ((Autoencoder10, {}), "autoencoder_ascii_10_x_10.pth"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(V2 / "archive/ascii_character_classification_10_x_10.csv", nrows=3000, dtype=np.float32)
    tiles = df.iloc[:, 1:].to_numpy(np.float32).reshape(-1, 1, 10, 10)
    labels = df.iloc[:, 0].to_numpy().astype(int)
    meta = {}
    for name, (spec, pth) in MODELS.items():
        model = Logits(load(spec, pth), name if name in ("nn", "ae") else "cls").eval()
        path = OUT / f"{name}.onnx"
        torch.onnx.export(model, torch.zeros(2, 1, 10, 10), str(path), input_names=["tiles"], output_names=["out"],
                          dynamic_axes={"tiles": {0: "n"}, "out": {0: "n"}}, opset_version=17, dynamo=False)
        if name == "cnn":
            # cnn_gpu.onnx keeps fp32 weights for WebGPU (int8 MatMulInteger has no WebGPU kernel
            # and would run on the CPU); cnn.onnx is int8 for the CPU fallback.
            gpu = OUT / "cnn_gpu.onnx"
            shutil.copyfile(path, gpu)
            q = OUT / "cnn.int8.onnx"
            quantize_dynamic(str(path), str(q), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
            path.unlink(); q.rename(path)
            g = ort.InferenceSession(str(gpu)).run(None, {"tiles": tiles})[0]
            meta["cnn_gpu"] = {"bytes": gpu.stat().st_size, "acc": float((g.argmax(1) == labels).mean())}
            print("cnn_gpu", meta["cnn_gpu"])

        with torch.no_grad():
            ref = model(torch.from_numpy(tiles)).numpy()
        got = ort.InferenceSession(str(path)).run(None, {"tiles": tiles})[0]
        info = {"bytes": path.stat().st_size}
        if name == "ae":
            info["max_abs_diff"] = float(np.abs(ref - got).max())
        else:
            info["argmax_agree"] = float((ref.argmax(1) == got.argmax(1)).mean())
            info["acc"] = float((got.argmax(1) == labels).mean())
        meta[name] = info
        print(name, info)
    (OUT / "dl.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
