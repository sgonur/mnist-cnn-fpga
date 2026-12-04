"""quantize: derive the integer constants the RTL needs from the trained weights.

Designed by: Rishikesh Sethuraman

The trained int8 weights in src/weights/*.mem stay as they are. What was
missing is everything that ties the layers together in integer arithmetic:
  * biases at the accumulator's scale (the .mem biases are each at their own
    scale, see weight_scaling.txt),
  * Requantize multipliers/shifts derived from calibrated activation ranges,
  * the input convention: the notebook trains on Normalize(0.5, 0.5), so
    x = p/127.5 - 1. The RTL feeds x_q = p - 128 (pixel XOR 0x80), so
    x = (x_q + 0.5)/127.5, and the 0.5 offset is folded into conv1's bias.

Outputs (all committed, so CI never needs MNIST):
  src/weights/conv1_bias_acc.mem, conv2_bias_acc.mem, fc_bias_acc.mem
  src/quant_params.svh            Requantize M/S localparams for cnn_core
  tests/data/quant_params.json    same constants for the Python tests
  tests/data/mnist_samples.npz    a few MNIST test images + labels + golden preds
  scripts/samples/*.png           those images as "drawn digit" screenshots

Usage:  python scripts/quantize.py            (downloads MNIST into data/mnist/)
"""

import argparse
import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import cnn_model as cm  # noqa: E402

WEIGHTS = ROOT / "src" / "weights"
MNIST_DIR = ROOT / "data" / "mnist"
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
M_BITS = 15  # Requantize SCALE_M is a signed 16-bit parameter


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_mnist():
    MNIST_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in MNIST_FILES.items():
        path = MNIST_DIR / name
        if not path.exists():
            print(f"downloading {name} ...")
            req = urllib.request.Request(MNIST_URL + name, headers={"User-Agent": "mnist-downloader"})
            with urllib.request.urlopen(req) as r:
                path.write_bytes(r.read())
        raw = gzip.decompress(path.read_bytes())
        if key.endswith("_x"):
            out[key] = np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)
        else:
            out[key] = np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)
    return out


def read_scales():
    """Parse weight_scaling.txt -> {'conv1 bias': 167.8, ...}."""
    scales, current = {}, None
    for line in (WEIGHTS / "weight_scaling.txt").read_text().splitlines():
        line = line.strip()
        if line.endswith(":") and not line.startswith("//"):
            current = line[:-1]
        m = re.match(r"// Scale factor \(float\): ([0-9.eE+-]+)", line)
        if m and current:
            scales[current] = float(m.group(1))
    return scales


# --------------------------------------------------------------------------
# Float reference (what the trained network computes, rebuilt as q / scale)
# --------------------------------------------------------------------------
def float_forward(images, f):
    x = images.reshape(-1, 1, 28, 28).astype(np.float64) / 127.5 - 1.0
    a1 = cm.conv_relu(cm.pad(x, cm.CONV1_P), f["w1"], f["b1"])
    p1 = cm.maxpool2(a1)
    a2 = cm.conv_relu(cm.pad(p1, cm.CONV2_P), f["w2"], f["b2"])
    p2 = cm.maxpool2(a2)
    scores = cm.flatten(p2) @ f["wfc"].T + f["bfc"]
    return a1, a2, scores


def choose_m_s(ratio):
    """Largest shift S such that M = round(ratio * 2^S) still fits M_BITS."""
    best = None
    for s in range(0, 32):
        m = int(round(ratio * (1 << s)))
        if m >= (1 << M_BITS):
            break
        best = (m, s)
    return best


def derive(f, s, a1_max, a2_max):
    """Integer biases and requant constants for given activation ranges."""
    s_in, s_w1, s_w2, s_fc = 127.5, s["conv1 weight"], s["conv2 weight"], s["fc weight"]
    s_a1, s_a2 = 255.0 / a1_max, 255.0 / a2_max
    w1q = f["w1q"]
    return {
        "b1": np.round(f["b1"] * s_in * s_w1 + 0.5 * w1q.reshape(cm.CONV1_F, -1).sum(1)).astype(np.int64),
        "b2": np.round(f["b2"] * s_a1 * s_w2).astype(np.int64),
        "bfc": np.round(f["bfc"] * s_a2 * s_fc).astype(np.int64),
        "m1s1": choose_m_s(s_a1 / (s_in * s_w1)),
        "m2s2": choose_m_s(s_a2 / (s_a1 * s_w2)),
        "s_a1": s_a1,
        "s_a2": s_a2,
    }


class _Prm:
    """A cm.Params lookalike built in memory (before the files are written)."""

    def __init__(self, f, d):
        self.w1, self.w2, self.wfc = f["w1q"], f["w2q"], f["wfcq"]
        self.b1, self.b2, self.bfc = d["b1"], d["b2"], d["bfc"]
        (self.m1, self.s1), (self.m2, self.s2) = d["m1s1"], d["m2s2"]


def int_accuracy(images, labels, prm, chunk=2000):
    correct = 0
    for i in range(0, len(images), chunk):
        st = cm.run_batch(images[i:i + chunk], prm)
        correct += int((st["l9_digit"] == labels[i:i + chunk]).sum())
    return correct / len(images)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def write_mem32(path, vals):
    path.write_text("".join(f"{int(v) & 0xFFFFFFFF:08x}\n" for v in vals))


def write_png_sample(path, img):
    """Upscale an MNIST digit to a 280x280 black-on-white 'screenshot'."""
    from PIL import Image, ImageFilter
    big = Image.fromarray(255 - img).resize((280, 280), Image.BICUBIC)
    big.filter(ImageFilter.GaussianBlur(1)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", type=int, default=5000, help="training images used for calibration")
    args = ap.parse_args()

    s = read_scales()
    f = {
        "w1q": cm.read_mem(WEIGHTS / "conv1_weight.mem").reshape(cm.CONV1_F, 1, 5, 5),
        "w2q": cm.read_mem(WEIGHTS / "conv2_weight.mem").reshape(cm.CONV2_F, 2, 3, 3),
        "wfcq": cm.read_mem(WEIGHTS / "fc_weight.mem").reshape(cm.FC_OUT, cm.FC_IN),
    }
    f["w1"] = f["w1q"] / s["conv1 weight"]
    f["w2"] = f["w2q"] / s["conv2 weight"]
    f["wfc"] = f["wfcq"] / s["fc weight"]
    f["b1"] = cm.read_mem(WEIGHTS / "conv1_bias.mem") / s["conv1 bias"]
    f["b2"] = cm.read_mem(WEIGHTS / "conv2_bias.mem") / s["conv2 bias"]
    f["bfc"] = cm.read_mem(WEIGHTS / "fc_bias.mem") / s["fc bias"]

    # The per-filter / per-pair split files the RTL loads must match the full files.
    w2 = cm.read_mem(WEIGHTS / "conv2_weight.mem")
    for i in range(3):
        assert (cm.read_mem(WEIGHTS / f"conv2_weightF{i}.mem") == w2[18 * i:18 * (i + 1)]).all(), f"conv2_weightF{i}.mem"
    wfc = cm.read_mem(WEIGHTS / "fc_weight.mem")
    for i in range(0, 10, 2):
        assert (cm.read_mem(WEIGHTS / f"fc_weight{i}{i + 1}.mem") == wfc[147 * i:147 * (i + 2)]).all(), f"fc_weight{i}{i + 1}.mem"
    print("split weight files match the full files")

    mn = load_mnist()
    cal_x = mn["train_x"][: args.calib]
    val_x, val_y = mn["train_x"][-5000:], mn["train_y"][-5000:]

    a1, a2, _ = float_forward(cal_x, f)
    _, _, fs = float_forward(mn["test_x"], f)
    float_acc = float((fs.argmax(1) == mn["test_y"]).mean())
    print(f"float accuracy (10k test):      {100 * float_acc:.2f} %")

    # Pick the calibration percentile on held-out TRAIN images, not the test set.
    best = None
    for pct in (99.9, 99.95, 99.99, 99.999, 100.0):
        d = derive(f, s, np.percentile(a1, pct), np.percentile(a2, pct))
        acc = int_accuracy(val_x, val_y, _Prm(f, d))
        print(f"  percentile {pct:>7}: int accuracy on 5k train hold-out {100 * acc:.2f} %")
        if best is None or acc > best[0]:
            best = (acc, pct, d)
    _, pct, d = best
    prm = _Prm(f, d)
    int_acc = int_accuracy(mn["test_x"], mn["test_y"], prm)
    print(f"chosen percentile {pct}: int accuracy (10k test): {100 * int_acc:.2f} %")
    (m1, s1), (m2, s2) = d["m1s1"], d["m2s2"]
    print(f"CONV1 M={m1} S={s1}   CONV2 M={m2} S={s2}")
    print(f"bias1={d['b1'].tolist()} bias2={d['b2'].tolist()} bias_fc={d['bfc'].tolist()}")

    # ---- write everything ----
    write_mem32(WEIGHTS / "conv1_bias_acc.mem", d["b1"])
    write_mem32(WEIGHTS / "conv2_bias_acc.mem", d["b2"])
    write_mem32(WEIGHTS / "fc_bias_acc.mem", d["bfc"])
    (ROOT / "src" / "quant_params.svh").write_text(
        "// Generated by scripts/quantize.py. Do not edit by hand; rerun the script.\n"
        "// Requantize constants: uint8 = clip((acc * M) >>> SHIFT, 0, 255).\n"
        f"// Calibrated at the {pct} percentile of post-ReLU activations.\n"
        f"localparam int CONV1_M     = {m1};\n"
        f"localparam int CONV1_SHIFT = {s1};\n"
        f"localparam int CONV2_M     = {m2};\n"
        f"localparam int CONV2_SHIFT = {s2};\n"
    )
    cm.DATA.mkdir(parents=True, exist_ok=True)
    (cm.DATA / "quant_params.json").write_text(json.dumps({
        "CONV1_M": m1, "CONV1_SHIFT": s1, "CONV2_M": m2, "CONV2_SHIFT": s2,
        "calibration_percentile": pct, "s_a1": d["s_a1"], "s_a2": d["s_a2"],
        "float_accuracy": float_acc, "int_accuracy": int_acc,
    }, indent=2) + "\n")

    # Two test images per digit for the RTL tests, plus one PNG per digit.
    idx = []
    for digit in range(10):
        idx += list(np.flatnonzero(mn["test_y"] == digit)[:2])
    imgs, labels = mn["test_x"][idx], mn["test_y"][idx]
    preds = cm.run_batch(imgs, prm)["l9_digit"]
    np.savez_compressed(cm.DATA / "mnist_samples.npz", images=imgs, labels=labels, golden=preds)
    print(f"samples: labels {labels.tolist()}\n         golden {preds.tolist()}")

    samples = ROOT / "scripts" / "samples"
    samples.mkdir(exist_ok=True)
    for digit in range(10):
        write_png_sample(samples / f"digit_{digit}.png", imgs[2 * digit])
    print("wrote bias .mem files, quant_params.svh, quant_params.json, samples")


if __name__ == "__main__":
    main()
