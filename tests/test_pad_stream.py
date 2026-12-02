"""pad_stream: zero padding on a raster-order valid/ready stream.

Designed by: Rishikesh Sethuraman

Each width_px_p x height_px_p input frame comes out as a
(W + 2P) x (H + 2P) frame with pad_p zero pixels on every side, in raster
order. Border beats are emitted without consuming input, so ready_o is low
on them. Checked against cnn_model.pad over several back-to-back frames, at
full rate, with backpressure, with bubbles and with random valid/ready
(run_stream also checks data_o holds while stalled).
"""

import cocotb
import numpy as np
import pytest

import cnn_model as cm
from common import param, run_cocotb, run_stream, start_clock_and_reset


async def stream_case(dut, p_valid, p_ready, frames=3, seed=0):
    w = param("width_px_p", 28)
    h = param("height_px_p", w)
    p = param("pad_p", 2)
    bits = param("width_p", 8)
    await start_clock_and_reset(dut)

    rng = np.random.default_rng(seed)
    # Non-zero inputs, so a dropped or misplaced pixel can't look like padding.
    x = rng.integers(1, 1 << bits, size=(frames, h, w), dtype=np.int64)
    expected = cm.pad(x, p).reshape(-1)
    outs = await run_stream(dut, [int(v) for v in x.reshape(-1)], len(expected),
                            p_valid, p_ready)
    ow = w + 2 * p
    for i, (got, exp) in enumerate(zip(outs, expected)):
        f, rest = divmod(i, (h + 2 * p) * ow)
        r, c = divmod(rest, ow)
        assert got.is_resolvable, f"frame {f} ({r},{c}) is {got}"
        assert int(got) == int(exp), f"frame {f} ({r},{c}): got {int(got)}, expected {exp}"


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


@pytest.mark.parametrize(
    "width_px_p,height_px_p,pad_p,width_p",
    # conv1 input (28 -> 32), conv2 input (2 packed channels, 14 -> 16), odd sizes
    [(28, 28, 2, 8), (14, 14, 1, 16), (5, 3, 1, 8), (4, 6, 3, 8)],
)
def test_pad_stream(width_px_p, height_px_p, pad_p, width_p):
    run_cocotb(
        "pad_stream",
        ["pad_stream.sv"],
        "test_pad_stream",
        {"width_px_p": width_px_p, "height_px_p": height_px_p, "pad_p": pad_p, "width_p": width_p},
        tag=f"_w{width_px_p}_h{height_px_p}_p{pad_p}_b{width_p}",
    )
