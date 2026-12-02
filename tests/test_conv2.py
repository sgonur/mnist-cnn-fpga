"""conv2: Second layer convolution with a 3x3 sliding window over two zero-padded input channels.

Input is a linewidth_px_p x height_px_p frame with two uint8 channels on
data1_i/data2_i (in the CNN: pool1's 2x14x14 output zero-padded to 16x16).
Every accepted pixel shifts the windows; only pixels at row >= 2 and col >= 2
start a 9-cycle MAC, so each frame gives (W-2) x (H-2) outputs per filter, in
raster order. Each output is ReLU(sum over both channels of w * window + bias)
for the three filters on data1_o..data3_o, held with valid_o until ready_i.

Every output is checked against tests/cnn_model.py (conv_relu, PyTorch kernel
order, biases from conv2_bias_acc.mem) over back-to-back frames: random uint8
frames, all-255 frames, real pool1 activations from MNIST, and random valid/ready.
"""

import cocotb
import numpy as np
import pytest

import cnn_model as cm
from common import param, run_cocotb, run_stream, start_clock_and_reset, to_signed

SOURCES = ["conv2.sv", "delaybuffer.sv", "elastic.sv", "ram_1r1w_sync.sv", "ReLU.sv", "MAC8_21.sv", "ram_2r1w_sync.sv"]
OUT_BITS = 22
PRM = cm.Params()


def frame_size():
    w = param("linewidth_px_p", 16)
    return w, param("height_px_p", w)


def random_frames(n, seed):
    w, h = frame_size()
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 2, h, w))


def mnist_frames(idx):
    """conv2's padded input for MNIST test digits, from the golden model."""
    imgs = np.load(cm.DATA / "mnist_samples.npz")["images"][idx]
    return cm.run_batch(imgs, PRM)["l4_pad"]


async def stream_case(dut, frames, p_valid=1.0, p_ready=1.0):
    """frames: int [N, 2, H, W] already padded. Streams all N back to back."""
    await start_clock_and_reset(dut)
    n, _, h, w = frames.shape
    oh, ow = h - 2, w - 2
    expected = cm.conv_relu(frames, PRM.w2, PRM.b2)                 # N,3,oh,ow
    expected = expected.transpose(0, 2, 3, 1).reshape(-1, 3)        # raster order
    pixels = frames.transpose(0, 2, 3, 1).reshape(-1, 2)
    inputs = [(int(a), int(b)) for a, b in pixels]

    outs = await run_stream(
        dut, inputs, len(expected), p_valid, p_ready,
        data_in=["data1_i", "data2_i"],
        data_out=["data1_o", "data2_o", "data3_o"],
        timeout_cycles=n * h * w * 40 + 1000,
    )
    for i, (got, exp) in enumerate(zip(outs, expected)):
        f, rest = divmod(i, oh * ow)
        r, c = divmod(rest, ow)
        assert all(g.is_resolvable for g in got), f"frame {f} out ({r},{c}) is {got}"
        got = tuple(to_signed(int(g), OUT_BITS) for g in got)
        assert got == tuple(int(e) for e in exp), (
            f"frame {f} out ({r},{c}): got {got}, expected {tuple(exp)}"
        )


@cocotb.test()
async def test_random_full_rate(dut):
    await stream_case(dut, random_frames(3, seed=1))


@cocotb.test()
async def test_saturated(dut):
    """All 255 on both channels: the largest accumulator magnitudes."""
    w, h = frame_size()
    await stream_case(dut, np.full((2, 2, h, w), 255))


@cocotb.test()
async def test_backpressure(dut):
    await stream_case(dut, random_frames(2, seed=2), p_valid=1.0, p_ready=0.3)


@cocotb.test()
async def test_random_handshake(dut):
    await stream_case(dut, random_frames(3, seed=3), p_valid=0.6, p_ready=0.6)


@cocotb.test()
async def test_mnist(dut):
    """Real pool1 activations, only when the DUT is built at the CNN's 16x16 size."""
    if frame_size() != (16, 16):
        return
    await stream_case(dut, mnist_frames([0, 5, 9, 18]), p_valid=0.8, p_ready=0.8)


@pytest.mark.parametrize("linewidth_px_p,height_px_p", [(16, 16), (6, 5)])
def test_conv2(linewidth_px_p, height_px_p):
    run_cocotb(
        "conv2",
        SOURCES,
        "test_conv2",
        {"linewidth_px_p": linewidth_px_p, "height_px_p": height_px_p, "width_p": 8},
        tag=f"_L{linewidth_px_p}_H{height_px_p}"
    )
