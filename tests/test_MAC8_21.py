"""MAC8_21: acc <= acc + data_i * $signed(weight_i) each cycle, reset clears.

Designed by: Rishikesh Sethuraman

data_i is unsigned (signed_data_p = 0, the uint8 activations of conv2 and the
FC layer) or signed (signed_data_p = 1, conv1's int8 input pixels). mac_o is
the registered acc_width_p-bit signed accumulator, wrapping on overflow.
Checked at the widths the CNN uses: 21 bits (conv1, conv2) and 24 bits (FC).
"""

import random

import cocotb
import pytest
from cocotb.triggers import RisingEdge, Timer

from common import param, run_cocotb, start_clock_and_reset, to_signed


def widths():
    return param("acc_width_p", 21), param("signed_data_p", 0)


def data_range():
    _, signed_data = widths()
    return (-128, 127) if signed_data else (0, 255)


async def read_mac(dut):
    await Timer(1, unit="ns")  # let the post-edge register value settle
    v = dut.mac_o.value
    assert v.is_resolvable, f"mac_o is not driven / unresolved: {v}"
    return to_signed(int(v), widths()[0])


async def drive_and_check(dut, pairs):
    bits = widths()[0]
    acc = 0
    for data, weight in pairs:
        dut.data_i.value = data & 0xFF
        dut.weight_i.value = weight & 0xFF
        await RisingEdge(dut.clk_i)
        acc = to_signed(acc + data * weight, bits)
        got = await read_mac(dut)
        assert got == acc, f"after data={data} weight={weight}: mac_o={got}, expected {acc}"
    return acc


@cocotb.test()
async def test_reset_clears(dut):
    dut.data_i.value = 0
    dut.weight_i.value = 0
    await start_clock_and_reset(dut)
    assert await read_mac(dut) == 0

    # Accumulate something, then a mid-stream reset must clear it again.
    await drive_and_check(dut, [(100, 100), (50, -3)])
    dut.reset_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.reset_i.value = 0
    assert await read_mac(dut) == 0


@cocotb.test()
async def test_single_products(dut):
    """Extreme single products: unsigned data must not be sign-extended, signed data must."""
    lo, hi = data_range()
    for data in (lo, hi, lo + 1, hi - 1, 0, 1):
        for weight in (-128, 127, -1, 1):
            dut.data_i.value = 0
            dut.weight_i.value = 0
            await start_clock_and_reset(dut)
            await drive_and_check(dut, [(data, weight)])


@cocotb.test()
async def test_conv_length_sums(dut):
    """25 and 147 worst-case products: the conv1 and FC sums must not wrap."""
    lo, hi = data_range()
    bits, _ = widths()
    for n in (25, 147):
        for data, weight in ((hi, 127), (lo, -128), (hi, -128)):
            dut.data_i.value = 0
            dut.weight_i.value = 0
            await start_clock_and_reset(dut)
            acc = await drive_and_check(dut, [(data, weight)] * n)
            if n == 25 or bits >= 24:
                assert acc == n * data * weight, f"{n} x {data}*{weight} wrapped to {acc}"


@cocotb.test()
async def test_random_accumulate(dut):
    """Random accumulation, model wraps at acc_width_p like the RTL."""
    lo, hi = data_range()
    rng = random.Random(7)
    dut.data_i.value = 0
    dut.weight_i.value = 0
    await start_clock_and_reset(dut)
    pairs = [(rng.randint(lo, hi), rng.randint(-128, 127)) for _ in range(1000)]
    await drive_and_check(dut, pairs)


@pytest.mark.parametrize("acc_width_p,signed_data_p", [(21, 0), (21, 1), (24, 0)])
def test_MAC8_21(acc_width_p, signed_data_p):
    run_cocotb(
        "MAC8_21",
        ["MAC8_21.sv"],
        "test_MAC8_21",
        {"acc_width_p": acc_width_p, "signed_data_p": signed_data_p},
        tag=f"_a{acc_width_p}_s{signed_data_p}",
    )
