"""conv1: First layer convolution with a 5x5 sliding window over a stream of zero-padded image pixels.

Input is a linewidth_px_p x height_px_p frame of signed int8 pixels (in the CNN:
the 28x28 image as pixel XOR 0x80, zero-padded to 32x32). Every accepted pixel
shifts the window; only pixels at row >= 4 and col >= 4 start a 25-cycle MAC,
so each frame gives (W-4) x (H-4) outputs per filter, in raster order. Each
output is ReLU(sum(w * window) + bias) for the two filters on data1_o/data2_o,
held with valid_o until ready_i.

Every output is checked against tests/cnn_model.py (conv_relu, PyTorch kernel
order, biases from conv1_bias_acc.mem) over back-to-back frames: random int8
frames, extreme values, real MNIST digits, and random valid/ready.
"""

import cocotb
import numpy as np
import pytest

import cnn_model as cm
from common import param, run_cocotb, run_stream, start_clock_and_reset, to_signed

SOURCES = ["conv1.sv", "delaybuffer.sv", "elastic.sv", "ram_1r1w_sync.sv", "ReLU.sv", "MAC8_21.sv", "ram_2r1w_sync.sv"]
OUT_BITS = 21
PRM = cm.Params()


def frame_size():
    w = param("linewidth_px_p", 32)
    return w, param("height_px_p", w)


def random_frames(n, seed):
    w, h = frame_size()
    rng = np.random.default_rng(seed)
    return rng.integers(-128, 128, size=(n, 1, h, w))


def mnist_frames(idx):
    """MNIST test digits as conv1 sees them: prep (XOR 0x80) and pad by 2."""
    imgs = np.load(cm.DATA / "mnist_samples.npz")["images"][idx]
    return cm.pad(cm.prep(imgs.reshape(-1, 1, cm.IMG, cm.IMG)), cm.CONV1_P)


async def stream_case(dut, frames, p_valid=1.0, p_ready=1.0):
    """frames: int [N, 1, H, W] already padded. Streams all N back to back."""
    await start_clock_and_reset(dut)
    n, _, h, w = frames.shape
    oh, ow = h - 4, w - 4
    expected = cm.conv_relu(frames, PRM.w1, PRM.b1)                 # N,2,oh,ow
    expected = expected.transpose(0, 2, 3, 1).reshape(-1, 2)        # raster order
    inputs = [int(v) & 0xFF for v in frames.reshape(-1)]

    outs = await run_stream(
        dut, inputs, len(expected), p_valid, p_ready,
        data_out=["data1_o", "data2_o"],
        timeout_cycles=n * h * w * 80 + 1000,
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
    await stream_case(dut, random_frames(2, seed=1))


@cocotb.test()
async def test_extremes(dut):
    """All +127, then all -128: the largest accumulator magnitudes."""
    w, h = frame_size()
    frames = np.stack([np.full((1, h, w), 127), np.full((1, h, w), -128)])
    await stream_case(dut, frames)


@cocotb.test()
async def test_backpressure(dut):
    await stream_case(dut, random_frames(2, seed=2), p_valid=1.0, p_ready=0.3)


@cocotb.test()
async def test_random_handshake(dut):
    await stream_case(dut, random_frames(2, seed=3), p_valid=0.6, p_ready=0.6)


@cocotb.test()
async def test_mnist(dut):
    """Real digits, only when the DUT is built at the CNN's 32x32 size."""
    if frame_size() != (32, 32):
        return
    await stream_case(dut, mnist_frames([0, 7, 15]), p_valid=0.9, p_ready=0.8)


    await FallingEdge(reset_i)
    await FallingEdge(clk_i)
    dut.ready_i.value = 1

    # Wait for all ramdelay buffers and windows to be filled with zeros(due to icarus X's)
    for i in range(120):
      dut.data_i.value = 0
      dut.valid_i.value = 1
      await RisingEdge(clk_i)
      dut.valid_i.value = 0
      await with_timeout(RisingEdge(dut.valid_o), 1000, 'ns')
      await RisingEdge(clk_i)


    for i in range(28*28):
      dut.data_i.value = random.randint(0, 255)
      mac_sum = 0
      dut.valid_i.value = 1
      await RisingEdge(clk_i)
      dut.valid_i.value = 0
      await with_timeout(FallingEdge(dut.ready_o),1000,'ns')
      print(f"window0: {dut.window0.value}, filterweight1: {dut.filterweight1_o.value}")
      await RisingEdge(dut.valid_o)
      await RisingEdge(clk_i)
      await Timer(100, unit="ps") #for good measure

      #with test.mem

      # mac_sum += int(dut.window0.value) * to_signed(0x01, 8)
      # print(f"mac_sum after window0: {mac_sum}")
      # mac_sum += int(dut.window1.value) * to_signed(0x02, 8)
      # print(f"mac_sum after window1: {mac_sum}")
      # mac_sum += int(dut.window2.value) * to_signed(0x03, 8)
      # print(f"mac_sum after window2: {mac_sum}")
      # mac_sum += int(dut.window3.value) * to_signed(0x04, 8)
      # print(f"mac_sum after window3: {mac_sum}")
      # mac_sum += int(dut.window4.value) * to_signed(0x05, 8)
      # print(f"mac_sum after window4: {mac_sum}")
      # mac_sum += int(dut.window5.value) * to_signed(0x06, 8)
      # print(f"mac_sum after window5: {mac_sum}")
      # mac_sum += int(dut.window6.value) * to_signed(0x07, 8)
      # mac_sum += int(dut.window7.value) * to_signed(0x08, 8)
      # mac_sum += int(dut.window8.value) * to_signed(0x09, 8)
      # mac_sum += int(dut.window9.value) * to_signed(0x0A, 8)
      # mac_sum += int(dut.window10.value) * to_signed(0x0B, 8)
      # mac_sum += int(dut.window11.value) * to_signed(0x0C, 8)
      # mac_sum += int(dut.window12.value) * to_signed(0x0D, 8)
      # mac_sum += int(dut.window13.value) * to_signed(0x0E, 8)
      # mac_sum += int(dut.window14.value) * to_signed(0x0F, 8)
      # mac_sum += int(dut.window15.value) * to_signed(0x10, 8)
      # mac_sum += int(dut.window16.value) * to_signed(0x11, 8)
      # mac_sum += int(dut.window17.value) * to_signed(0x12, 8)
      # mac_sum += int(dut.window18.value) * to_signed(0x13, 8)
      # mac_sum += int(dut.window19.value) * to_signed(0x14, 8)
      # mac_sum += int(dut.window20.value) * to_signed(0x15, 8)
      # mac_sum += int(dut.window21.value) * to_signed(0x16, 8)
      # mac_sum += int(dut.window22.value) * to_signed(0x17, 8)
      # mac_sum += int(dut.window23.value) * to_signed(0x18, 8)
      # mac_sum += int(dut.window24.value) * to_signed(0x19, 8)


      #reference MAC calculation for filter1
      mac_sum += int(dut.window0.value) * to_signed(0x96, 8)
      print(f"mac_sum after window0: {mac_sum}")
      mac_sum += int(dut.window1.value) * to_signed(0x90, 8)
      print(f"mac_sum after window1: {mac_sum}")
      mac_sum += int(dut.window2.value) * to_signed(0x97, 8)
      print(f"mac_sum after window2: {mac_sum}")
      mac_sum += int(dut.window3.value) * to_signed(0xab, 8)
      print(f"mac_sum after window3: {mac_sum}")
      mac_sum += int(dut.window4.value) * to_signed(0x12, 8)
      print(f"mac_sum after window4: {mac_sum}")
      mac_sum += int(dut.window5.value) * to_signed(0xf3, 8)
      print(f"mac_sum after window5: {mac_sum}")
      mac_sum += int(dut.window6.value) * to_signed(0xde, 8)
      mac_sum += int(dut.window7.value) * to_signed(0xe8, 8)
      mac_sum += int(dut.window8.value) * to_signed(0xe1, 8)
      mac_sum += int(dut.window9.value) * to_signed(0xfc, 8)
      mac_sum += int(dut.window10.value) * to_signed(0x32, 8)
      mac_sum += int(dut.window11.value) * to_signed(0xf6, 8)
      mac_sum += int(dut.window12.value) * to_signed(0x08, 8)
      mac_sum += int(dut.window13.value) * to_signed(0x00, 8)
      mac_sum += int(dut.window14.value) * to_signed(0x16, 8)
      mac_sum += int(dut.window15.value) * to_signed(0x43, 8)
      mac_sum += int(dut.window16.value) * to_signed(0x21, 8)
      mac_sum += int(dut.window17.value) * to_signed(0x01, 8)
      mac_sum += int(dut.window18.value) * to_signed(0x36, 8)
      mac_sum += int(dut.window19.value) * to_signed(0x58, 8)
      mac_sum += int(dut.window20.value) * to_signed(0x03, 8)
      mac_sum += int(dut.window21.value) * to_signed(0x11, 8)
      mac_sum += int(dut.window22.value) * to_signed(0x5c, 8)
      mac_sum += int(dut.window23.value) * to_signed(0x62, 8)
      mac_sum += int(dut.window24.value) * to_signed(0x4d, 8)
      mac_sum += 0x60 #bias
      mac_sum = max(mac_sum, 0) #ReLU
      print(f"mac_sum: {mac_sum}")
      actual_val = to_signed(int(dut.data1_o.value), 21)
      assert actual_val == mac_sum, f"Output mismatch: expected {mac_sum}, got {actual_val} at time {get_sim_time('ns')} ns"
      print(f"Successful pass: {mac_sum}, i= {i}")





            
            
        

    


    



@pytest.mark.parametrize("linewidth_px_p", [28])
def test_conv1(linewidth_px_p):
    run_cocotb(
        "conv1",
        SOURCES,
        "test_conv1",
        {"linewidth_px_p": linewidth_px_p, "height_px_p": height_px_p, "width_p": 8},
        tag=f"_L{linewidth_px_p}_H{height_px_p}"
    )
