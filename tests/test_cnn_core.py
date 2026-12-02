"""cnn_core: CNN layers 1-9 as one valid/ready pipeline, pixels in, digit out.

Designed by: Rishikesh Sethuraman

Each frame is 784 uint8 pixels (28x28, raster order) on data_i. One
digit_o + scores_o comes out per frame with valid_o, held until ready_i.

The MNIST test digits in tests/data/mnist_samples.npz are streamed back to
back. The digit and scores must match cnn_model bit for bit, and a
LayerMonitor checks the stream between every pair of layers, so a mismatch is
reported at the layer where it starts. Agreement with the true MNIST labels is
logged (the golden model itself is not perfect).
"""

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

import cnn_model as cm
from common import run_cocotb, run_stream, start_clock_and_reset
from layer_monitor import CORE_SOURCES, LayerMonitor, golden_stages, unpack_scores

PRM = cm.Params()
SAMPLES = np.load(cm.DATA / "mnist_samples.npz")
CYCLES_PER_FRAME = 40000  # generous; conv1 needs about 23k cycles per frame


async def reset(dut, cycles=3):
    """Reset only (the clock is already running)."""
    dut.valid_i.value = 0
    dut.reset_i.value = 1
    for _ in range(cycles):
        await RisingEdge(dut.clk_i)
    dut.reset_i.value = 0


async def run_frames(dut, idx, p_valid=1.0, p_ready=1.0, start_clock=True):
    images = SAMPLES["images"][idx]
    stages = golden_stages(images, PRM)
    if start_clock:
        await start_clock_and_reset(dut)
    else:
        await reset(dut)
    mon = LayerMonitor(dut, dut.clk_i).start()
    pixels = [int(p) for p in images.reshape(-1)]
    outs = await run_stream(
        dut, pixels, len(idx), p_valid, p_ready,
        data_out=["digit_o", "scores_o"],
        timeout_cycles=len(idx) * CYCLES_PER_FRAME,
    )
    mon.stop()

    log = dut._log
    labels = SAMPLES["labels"][idx]
    for f, (digit, scores) in enumerate(outs):
        log.info(f"frame {f}: label {labels[f]} golden {stages['l9_digit'][f]} rtl {int(digit)}")
        assert int(digit) == int(stages["l9_digit"][f]), f"frame {f}: digit {int(digit)}, golden {stages['l9_digit'][f]}"
        assert unpack_scores(scores) == [int(s) for s in stages["l8_scores"][f]], f"frame {f}: scores differ"
    hits = sum(int(d) == int(l) for (d, _), l in zip(outs, labels))
    log.info(f"RTL agrees with the MNIST label on {hits}/{len(idx)} frames")
    log.info(f"longest input stall {mon.longest_stall} cycles; results at cycles {mon.result_cycles}")
    mon.check(log, stages)
    return mon


@cocotb.test()
async def test_all_samples(dut):
    """Every sample, back to back, full rate."""
    await run_frames(dut, list(range(len(SAMPLES["labels"]))))


@cocotb.test()
async def test_random_handshake(dut):
    """Bubbles on the input and backpressure on the digit output."""
    await run_frames(dut, [3, 10, 16], p_valid=0.5, p_ready=0.3)


@cocotb.test()
async def test_reset_mid_frame(dut):
    """Reset in the middle of a frame starts a new frame."""
    await start_clock_and_reset(dut)
    junk = np.random.default_rng(5).integers(0, 256, size=300)
    dut.ready_i.value = 1
    for p in junk:
        dut.valid_i.value = 1
        dut.data_i.value = int(p)
        await RisingEdge(dut.clk_i)
        while str(dut.ready_o.value) != "1":
            await RisingEdge(dut.clk_i)
    dut.valid_i.value = 0
    await run_frames(dut, [6, 13], start_clock=False)


def test_cnn_core():
    run_cocotb("cnn_core", CORE_SOURCES, "test_cnn_core")
