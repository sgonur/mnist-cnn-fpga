"""cnn_model: bit-exact integer reference model of the RTL CNN in src/.

Designed by: Rishikesh Sethuraman

This is the contract the RTL has to match. It is used ONLY by the tests (and
by `scripts/classify.py --check` as a labelled cross-check). The classifier
script itself always takes its answer from the RTL.

Integer pipeline (proposal Table I, layers 0-9):
  L0  x_q   = pixel XOR 0x80 as int8 (= pixel - 128), zero-pad 28x28 -> 32x32
  L1  acc1  = sum(w1 * x_q) + bias1          (5x5 correlation, PyTorch order)
  L3  ReLU  (fused into conv1)
      a1    = clip((acc1 * M1) >>> S1, 0, 255)      (Requantize, floor shift)
  L2  pool1 = 2x2 max of a1                  -> 2x14x14 uint8
  L4  zero-pad 14x14 -> 16x16, acc2 = sum(w2 * pool1) + bias2   (3x3)
  L6  ReLU  (fused into conv2), a2 = clip((acc2 * M2) >>> S2, 0, 255)
  L5  pool2 = 2x2 max of a2                  -> 3x7x7 uint8
  L7  flatten channel-major: index = c*49 + r*7 + col
  L8  scores = wfc @ flat + bias_fc
  L9  digit = argmax(scores), first max wins on ties (strict > in Argmax.sv)

ReLU before max-pool gives the same result as max-pool before ReLU, because
max(relu(a), relu(b)) == relu(max(a, b)).
"""

import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "src" / "weights"
DATA = Path(__file__).resolve().parent / "data"

IMG = 28
CONV1_K, CONV1_P, CONV1_F = 5, 2, 2
CONV2_K, CONV2_P, CONV2_F = 3, 1, 3
FC_IN, FC_OUT = 147, 10


# --------------------------------------------------------------------------
# Parameter loading
# --------------------------------------------------------------------------
def read_mem(path, bits=8):
    """Read a $readmemh file (one hex value per line) as signed integers."""
    vals = []
    for line in Path(path).read_text().splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        v = int(line, 16) & ((1 << bits) - 1)
        vals.append(v - (1 << bits) if v & (1 << (bits - 1)) else v)
    return np.array(vals, dtype=np.int64)


class Params:
    """All integer constants the RTL uses, read from the same files it reads."""

    def __init__(self, weights_dir=WEIGHTS, qparams=DATA / "quant_params.json"):
        weights_dir = Path(weights_dir)
        self.w1 = read_mem(weights_dir / "conv1_weight.mem").reshape(CONV1_F, 1, CONV1_K, CONV1_K)
        self.w2 = read_mem(weights_dir / "conv2_weight.mem").reshape(CONV2_F, 2, CONV2_K, CONV2_K)
        self.wfc = read_mem(weights_dir / "fc_weight.mem").reshape(FC_OUT, FC_IN)
        self.b1 = read_mem(weights_dir / "conv1_bias_acc.mem", 32)
        self.b2 = read_mem(weights_dir / "conv2_bias_acc.mem", 32)
        self.bfc = read_mem(weights_dir / "fc_bias_acc.mem", 32)
        q = json.loads(Path(qparams).read_text())
        self.m1, self.s1 = q["CONV1_M"], q["CONV1_SHIFT"]
        self.m2, self.s2 = q["CONV2_M"], q["CONV2_SHIFT"]


# --------------------------------------------------------------------------
# Layer functions. Tensors are int64 [N, C, H, W] unless noted.
# --------------------------------------------------------------------------
def prep(pixels):
    """uint8 pixels -> int8 values the RTL feeds conv1 (pixel XOR 0x80)."""
    return np.asarray(pixels, dtype=np.int64) - 128


def pad(x, p):
    """Zero-pad the last two axes by p on every side."""
    widths = [(0, 0)] * (x.ndim - 2) + [(p, p), (p, p)]
    return np.pad(x, widths)


def conv_relu(x, w, bias):
    """Valid correlation of an already padded x[N,C,Hp,Wp] with w[F,C,K,K],
    plus bias, then ReLU. Returns the accumulators [N,F,H,W]."""
    k = w.shape[-1]
    win = sliding_window_view(x, (k, k), axis=(2, 3))  # N,C,H,W,K,K
    acc = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))  # N,H,W,F
    acc = acc.transpose(0, 3, 1, 2) + bias.reshape(1, -1, 1, 1)
    return np.maximum(acc, 0)


def requant(acc, m, s):
    """Requantize.sv: clip((acc * M) >>> S, 0, 255). numpy >> is a floor shift."""
    return np.clip((np.asarray(acc, dtype=np.int64) * m) >> s, 0, 255)


def maxpool2(x):
    n, c, h, w = x.shape
    x = x[:, :, : 2 * (h // 2), : 2 * (w // 2)]
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def flatten(x):
    """Channel-major flatten, same as PyTorch x.view(N, -1)."""
    return x.reshape(x.shape[0], -1)


def fc(flat, wfc, bfc):
    return flat @ wfc.T + bfc


def argmax(scores):
    return np.argmax(scores, axis=-1)  # numpy returns the first max on ties


# --------------------------------------------------------------------------
# Whole network
# --------------------------------------------------------------------------
def run_batch(images, prm):
    """images: uint8 [N, 28, 28]. Returns a dict of every intermediate stage."""
    x = prep(np.asarray(images).reshape(-1, 1, IMG, IMG))
    st = {}
    st["l0_pad"] = pad(x, CONV1_P)                                  # N,1,32,32 int8
    st["l1_conv1"] = conv_relu(st["l0_pad"], prm.w1, prm.b1)        # N,2,28,28 acc (ReLU'd)
    st["l1_requant"] = requant(st["l1_conv1"], prm.m1, prm.s1)      # N,2,28,28 uint8
    st["l2_pool1"] = maxpool2(st["l1_requant"])                     # N,2,14,14
    st["l4_pad"] = pad(st["l2_pool1"], CONV2_P)                     # N,2,16,16
    st["l4_conv2"] = conv_relu(st["l4_pad"], prm.w2, prm.b2)        # N,3,14,14 acc (ReLU'd)
    st["l4_requant"] = requant(st["l4_conv2"], prm.m2, prm.s2)      # N,3,14,14 uint8
    st["l5_pool2"] = maxpool2(st["l4_requant"])                     # N,3,7,7
    st["l7_flat"] = flatten(st["l5_pool2"])                         # N,147
    st["l8_scores"] = fc(st["l7_flat"], prm.wfc, prm.bfc)           # N,10
    st["l9_digit"] = argmax(st["l8_scores"])                        # N
    return st


def run(image, prm=None):
    """One 28x28 (or 784-long) uint8 image. Returns the stages without the N axis."""
    prm = prm or Params()
    st = run_batch(np.asarray(image).reshape(1, IMG, IMG), prm)
    return {k: v[0] for k, v in st.items()}


def predict(image, prm=None):
    return int(run(image, prm)["l9_digit"])
