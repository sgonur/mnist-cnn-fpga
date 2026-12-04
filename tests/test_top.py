"""top: the whole CNN of proposal Table I (layers 0-9), end to end over the UART.

Designed by: Rishikesh Sethuraman

MNIST test digits are sent one byte at a time as 8N1 serial frames on
rx_serial_i, exactly as a PC would send them (784 bytes per image, raster
order). After each image the test waits for digit_valid_o and checks digit_o
and scores_o against the golden model. A LayerMonitor on top.core checks the
stream between every pair of layers on the way:

  L0 uart rx bytes, padded input   L1+L3 conv1 + ReLU   L2 pool1
  L4 padded conv2 input            L4+L6 conv2 + ReLU   L5 pool2
  L7 flatten buffer                L8 FC scores         L9 argmax digit

The run uses prescale_p = 4 (32 cycles per bit, 320 per byte) instead of the
real 108 so it finishes in a reasonable time. The core's longest stall
(~1700 cycles, at the end of a frame) is then longer than a byte, so each image
is sent after the previous digit comes out, as a PC sending one drawing at a
time would. The sticky UART error flags must stay low.
"""

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

import cnn_model as cm
from common import param, run_cocotb, start_clock_and_reset, uart_send_byte
from layer_monitor import TOP_SOURCES, LayerMonitor, golden_stages, unpack_scores

PRM = cm.Params()
SAMPLES = np.load(cm.DATA / "mnist_samples.npz")
IMAGES = [0, 9, 17]          # digits 0, 4, 8
DIGIT_TIMEOUT = 20000        # cycles from the last byte to digit_valid_o


def bit_cycles():
    return 8 * param("prescale_p", 4)


async def send_image(dut, image):
    for p in np.asarray(image).reshape(-1):
        await uart_send_byte(dut.rx_serial_i, int(p), bit_cycles(), dut.clk_i)


async def wait_digit(dut):
    """Return (digit_o, scores_o) from the top-level ports at digit_valid_o."""
    for _ in range(DIGIT_TIMEOUT):
        await RisingEdge(dut.clk_i)
        if str(dut.digit_valid_o.value) == "1":
            return int(dut.digit_o.value), unpack_scores(dut.scores_o.value)
    raise AssertionError(f"no digit_valid_o within {DIGIT_TIMEOUT} cycles of the last byte")


@cocotb.test()
async def test_end_to_end(dut):
    log = dut._log
    images = SAMPLES["images"][IMAGES]
    labels = SAMPLES["labels"][IMAGES]
    stages = golden_stages(images, PRM)

    dut.rx_serial_i.value = 1  # UART idle
    await start_clock_and_reset(dut)
    mon = LayerMonitor(dut.core, dut.clk_i).start()

    for f, image in enumerate(images):
        start = mon.cycle
        await send_image(dut, image)
        digit, scores = await wait_digit(dut)
        log.info(f"image {f}: label {labels[f]} golden {stages['l9_digit'][f]} rtl {digit} "
                 f"({mon.cycle - start} cycles)")
        log.info(f"  rtl scores {scores}")
        assert scores == [int(s) for s in stages["l8_scores"][f]], (
            f"image {f}: scores {scores}, golden {stages['l8_scores'][f].tolist()}"
        )
        assert digit == int(stages["l9_digit"][f]), f"image {f}: digit {digit}, golden {stages['l9_digit'][f]}"

    for _ in range(100):  # let anything left in flight show up in the monitor
        await RisingEdge(dut.clk_i)
    mon.stop()
    mon.check(log, stages)
    assert len(mon.results) == len(images), f"digit_valid_o pulsed {len(mon.results)} times"
    assert str(dut.rx_frame_error_o.value) == "0", "rx_frame_error_o set"
    assert str(dut.rx_overrun_error_o.value) == "0", "rx_overrun_error_o set"


@cocotb.test()
async def test_error_flags_sticky(dut):
    """A bad stop bit sets rx_frame_error_o until reset."""
    dut.rx_serial_i.value = 1
    await start_clock_and_reset(dut)
    assert str(dut.rx_frame_error_o.value) == "0"
    await uart_send_byte(dut.rx_serial_i, 0x42, bit_cycles(), dut.clk_i, stop_bit=0)
    for _ in range(4 * bit_cycles()):
        await RisingEdge(dut.clk_i)
    assert str(dut.rx_frame_error_o.value) == "1", "frame error not flagged"
    await uart_send_byte(dut.rx_serial_i, 0x42, bit_cycles(), dut.clk_i)  # good byte: still flagged
    assert str(dut.rx_frame_error_o.value) == "1", "frame error flag is not sticky"
    dut.reset_i.value = 1
    await RisingEdge(dut.clk_i)
    await RisingEdge(dut.clk_i)
    dut.reset_i.value = 0
    await RisingEdge(dut.clk_i)
    assert str(dut.rx_frame_error_o.value) == "0", "reset did not clear rx_frame_error_o"


def test_top():
    run_cocotb("top", TOP_SOURCES, "test_top", {"prescale_p": 4}, waves=False)
