"""maxpool: 2x2 stride-2 max pooling on a raster-order valid/ready stream.

Input is linewidth_px_p x height_px_p pixels per frame, output is
(W//2) x (H//2) pixels per frame in raster order. Comparisons are signed
(signed_p = 1) or unsigned (signed_p = 0, the uint8 activations in cnn_core).
Odd sizes drop the trailing column/row (PyTorch floor behaviour).
channels_p lanes are pooled side by side, channel c in bits [c*width_p +: width_p];
each lane must match the model on its own.
"""

import random

import cocotb
import pytest

from common import param, run_cocotb, run_stream, start_clock_and_reset, to_signed


def maxpool_model(frame, w, h):
    """frame: flat list of h*w values in raster order."""
    out = []
    for r in range(0, 2 * (h // 2), 2):
        for c in range(0, 2 * (w // 2), 2):
            out.append(max(
                frame[r * w + c], frame[r * w + c + 1],
                frame[(r + 1) * w + c], frame[(r + 1) * w + c + 1],
            ))
    return out


async def stream_case(dut, p_valid, p_ready, frames=3, signed_vals=True, seed=0):
    w = param("linewidth_px_p", 24)
    h = param("height_px_p", w)
    bits = param("width_p", 16)
    chans = param("channels_p", 1)
    signed = param("signed_p", 1)
    await start_clock_and_reset(dut)

    rng = random.Random(seed)
    mask = (1 << bits) - 1
    if signed:
        lo = -(1 << (bits - 1)) if signed_vals else 0
        hi = (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, mask  # full unsigned range, so values >= 2^(bits-1) are exercised
    inputs, expected = [], []
    for _ in range(frames):
        lanes = [[rng.randint(lo, hi) for _ in range(w * h)] for _ in range(chans)]
        inputs += [sum((lanes[c][i] & mask) << (c * bits) for c in range(chans)) for i in range(w * h)]
        pooled = [maxpool_model(lane, w, h) for lane in lanes]
        expected += list(zip(*pooled))

    outs = await run_stream(dut, inputs, len(expected), p_valid, p_ready)
    for i, (got, exp) in enumerate(zip(outs, expected)):
        assert got.is_resolvable, f"output {i} is {got}"
        word = int(got)
        lanes = [(word >> (c * bits)) & mask for c in range(chans)]
        if signed:
            lanes = [to_signed(v, bits) for v in lanes]
        assert tuple(lanes) == exp, f"output {i}: got {lanes}, expected {list(exp)}"


@cocotb.test()
async def test_full_rate(dut):
    await stream_case(dut, 1.0, 1.0, seed=1)


@cocotb.test()
async def test_backpressure(dut):
    await stream_case(dut, 1.0, 0.3, seed=2)


@cocotb.test()
async def test_bubbles(dut):
    await stream_case(dut, 0.4, 1.0, seed=3)


@cocotb.test()
async def test_random(dut):
    await stream_case(dut, 0.7, 0.7, seed=4)


@cocotb.test()
async def test_relu_range(dut):
    """Non-negative inputs, as maxpool sees them after ReLU."""
    await stream_case(dut, 0.8, 0.8, signed_vals=False, seed=5)


@pytest.mark.parametrize(
    "linewidth_px_p,height_px_p,width_p,channels_p,signed_p",
    [
        (24, 24, 16, 1, 1), (8, 6, 8, 1, 1), (7, 5, 16, 1, 1), (2, 2, 16, 1, 1),
        (28, 28, 8, 2, 0),  # pool1 in cnn_core
        (14, 14, 8, 3, 0),  # pool2 in cnn_core
        (6, 4, 8, 3, 1), (5, 7, 8, 1, 0),
    ],
)
def test_maxpool(linewidth_px_p, height_px_p, width_p, channels_p, signed_p):
    run_cocotb(
        "maxpool",
        ["maxpool.sv", "elastic.sv"],
        "test_maxpool",
        {"linewidth_px_p": linewidth_px_p, "height_px_p": height_px_p, "width_p": width_p,
         "channels_p": channels_p, "signed_p": signed_p},
        tag=f"_w{linewidth_px_p}_h{height_px_p}_b{width_p}_c{channels_p}_s{signed_p}",
    )
