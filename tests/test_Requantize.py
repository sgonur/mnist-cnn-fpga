"""Requantize: data_o = clip((data_i * SCALE_M) >>> SHIFT_VAL, 0, 255), combinational.

Designed by: Rishikesh Sethuraman

data_i is a signed ACCUM_WIDTH-bit accumulator, SCALE_M a signed 16-bit
multiplier and >>> an arithmetic (floor) shift. Checked against
cnn_model.requant at the module defaults and at the CONV1/CONV2 constants
from quant_params.json: corners, both sides of every saturation boundary,
negatives, and random values.
"""

import json
import random

import cocotb
import pytest
from cocotb.triggers import Timer

import cnn_model as cm
from common import param, run_cocotb, to_signed


def model(x, m, s):
    return int(cm.requant(x, m, s))


async def check(dut, x):
    w, s, m = param("ACCUM_WIDTH", 21), param("SHIFT_VAL", 12), param("SCALE_M", 167)
    dut.data_i.value = x & ((1 << w) - 1)
    await Timer(1, unit="ns")
    got = dut.data_o.value
    assert got.is_resolvable, f"data_o is {got} for data_i={x}"
    assert int(got) == model(x, to_signed(m, 16), s), (
        f"requant({x}) = {int(got)}, expected {model(x, to_signed(m, 16), s)} (M={m} S={s})"
    )


def interesting(w, m, s):
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    vals = {0, 1, -1, lo, hi, lo + 1, hi - 1}
    # Both sides of each output step near 0, 1, 254 and 255 (and the 256 saturation edge).
    for target in (1, 2, 254, 255, 256):
        x = (target << s) // m
        vals.update(x + d for d in range(-2, 3))
    return sorted(v for v in vals if lo <= v <= hi)


@cocotb.test()
async def test_corners(dut):
    w, s, m = param("ACCUM_WIDTH", 21), param("SHIFT_VAL", 12), param("SCALE_M", 167)
    for x in interesting(w, to_signed(m, 16), s):
        await check(dut, x)


@cocotb.test()
async def test_random(dut):
    w = param("ACCUM_WIDTH", 21)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    rng = random.Random(3)
    for _ in range(4000):
        await check(dut, rng.randint(lo, hi))


@cocotb.test()
async def test_in_range(dut):
    """Values that land inside 0..255, where rounding errors would show."""
    s, m = param("SHIFT_VAL", 12), param("SCALE_M", 167)
    top = (256 << s) // max(to_signed(m, 16), 1)
    w = param("ACCUM_WIDTH", 21)
    top = min(top, (1 << (w - 1)) - 1)
    rng = random.Random(4)
    for _ in range(2000):
        await check(dut, rng.randint(0, top))


def _cases():
    q = json.loads((cm.DATA / "quant_params.json").read_text())
    return [
        (21, 12, 167),                                # module defaults
        (21, q["CONV1_SHIFT"], q["CONV1_M"]),         # after conv1
        (22, q["CONV2_SHIFT"], q["CONV2_M"]),         # after conv2
    ]


@pytest.mark.parametrize("accum_width,shift,scale_m", _cases())
def test_Requantize(accum_width, shift, scale_m):
    run_cocotb(
        "Requantize",
        ["Requantize.sv"],
        "test_Requantize",
        {"ACCUM_WIDTH": accum_width, "SHIFT_VAL": shift, "SCALE_M": scale_m},
        tag=f"_w{accum_width}_s{shift}_m{scale_m}",
    )
