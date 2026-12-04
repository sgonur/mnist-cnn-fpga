"""flatten_fc: flatten the 3x7x7 pool2 map, fully connected 147 -> 10, then argmax.

Each frame is 49 beats (one pool2 pixel of all three channels on
data1_i/data2_i/data3_i per beat, raster order). The module writes them into
fc_buffer channel-major (index c*49 + r*7 + col), drops ready_o while it runs
147 MAC cycles, adds the bias, and presents digit_o + scores_o with valid_o
until ready_i.

Checks the digit, the ten scores and the flatten buffer against
tests/cnn_model.py: real pool2 activations from MNIST digits, random and
all-255 maps (largest accumulator), back to back and under random valid/ready.
"""

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

import cnn_model as cm
from common import run_cocotb, run_stream, start_clock_and_reset, to_signed

SOURCES = ["flatten_fc.sv", "Argmax.sv", "MAC8_21.sv", "ram_2r1w_sync.sv"]
ACC_BITS = 24
PRM = cm.Params()


def mnist_maps(idx):
    imgs = np.load(cm.DATA / "mnist_samples.npz")["images"][idx]
    return cm.run_batch(imgs, PRM)["l5_pool2"]  # N,3,7,7


def unpack_scores(v):
    v = int(v)
    return [to_signed(v >> (ACC_BITS * i), ACC_BITS) for i in range(10)]


async def stream_case(dut, maps, p_valid=1.0, p_ready=1.0):
    """maps: uint8 [N, 3, 7, 7]. Streams all N frames back to back."""
    await start_clock_and_reset(dut)
    flat = cm.flatten(maps)
    exp_scores = cm.fc(flat, PRM.wfc, PRM.bfc)
    exp_digit = cm.argmax(exp_scores)
    beats = maps.transpose(0, 2, 3, 1).reshape(-1, 3)
    inputs = [tuple(int(v) for v in b) for b in beats]

    outs = await run_stream(
        dut, inputs, len(maps), p_valid, p_ready,
        data_in=["data1_i", "data2_i", "data3_i"],
        data_out=["digit_o", "scores_o"],
        timeout_cycles=len(maps) * 49 * 40 + 1000,
    )
    for f, (digit, scores) in enumerate(outs):
        assert digit.is_resolvable and scores.is_resolvable, f"frame {f}: {digit} {scores}"
        got = unpack_scores(scores)
        assert got == [int(s) for s in exp_scores[f]], (
            f"frame {f} scores: got {got}, expected {exp_scores[f].tolist()}"
        )
        assert int(digit) == int(exp_digit[f]), f"frame {f}: digit {int(digit)}, expected {exp_digit[f]}"

    # The buffer of the last frame, in flatten order
    await RisingEdge(dut.clk_i)
    buf = [int(dut.fc_buffer[i].value) for i in range(cm.FC_IN)]
    assert buf == [int(v) for v in flat[-1]], "fc_buffer is not in channel-major flatten order"


@cocotb.test()
async def test_mnist_full_rate(dut):
    await stream_case(dut, mnist_maps(list(range(20))))


@cocotb.test()
async def test_mnist_random_handshake(dut):
    await stream_case(dut, mnist_maps([1, 4, 8, 12, 17]), p_valid=0.6, p_ready=0.5)


@cocotb.test()
async def test_random_maps(dut):
    rng = np.random.default_rng(7)
    await stream_case(dut, rng.integers(0, 256, size=(6, 3, 7, 7)), p_valid=0.8, p_ready=0.8)


@cocotb.test()
async def test_saturated(dut):
    """All 255: the largest accumulator magnitudes (needs the 24-bit MACs)."""
    await stream_case(dut, np.full((2, 3, 7, 7), 255), p_ready=0.4)


def test_flatten_fc():
    run_cocotb(
        "flatten_fc",
        SOURCES,
        "test_flatten_fc",
    )
